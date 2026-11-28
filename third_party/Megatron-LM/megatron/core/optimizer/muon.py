# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron muon optimizer wrapper to handle tensor-parallel."""

import logging
import math
from typing import Any, Callable, Dict, List, Literal, Optional

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.optimizer_param_scheduler import ParamGroupOverride
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import get_pg_size, log_single_rank

from . import _get_param_groups, get_megatron_optimizer
from .layer_wise_optimizer import LayerWiseDistributedOptimizer
from .optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
    MegatronOptimizer,
)
from .optimizer_config import OptimizerConfig, ParamKey

try:
    from emerging_optimizers.orthogonalized_optimizers import (
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz_tp

    HAVE_EMERGING_OPTIMIZERS = True
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    OrthogonalizedOptimizer = object


logger = logging.getLogger(__name__)


def _mirror_muons_metadata_to_param_data(param: torch.Tensor) -> None:
    """Copy Muon attrs onto param.data; some optimizer paths pass raw tensors to hooks."""
    if not hasattr(param, "data"):
        return
    data = param.data
    for key in (
        "muons_optimizer_param_name",
        "muons_name",
        "muons_disable_projection",
        "muons_radius_mult",
        "muons_normalization_dim",
    ):
        if hasattr(param, key):
            setattr(data, key, getattr(param, key))


def _muons_param_debug_name(p: torch.Tensor) -> str:
    for obj in (p, getattr(p, "data", None)):
        if obj is None:
            continue
        n = getattr(obj, "muons_optimizer_param_name", None)
        if n:
            return str(n)
        n = getattr(obj, "muons_name", None)
        if n:
            return str(n)
    return "<unnamed>"


def _get_muons_normalization_dim(p: torch.Tensor) -> Optional[int]:
    """If set (e.g. by grouped MuonS linears), ``norm(dim=...)`` for post-update projection."""
    for obj in (p, getattr(p, "data", None)):
        if obj is None:
            continue
        v = getattr(obj, "muons_normalization_dim", None)
        if v is not None:
            return int(v)
    return None


class TensorParallelMuon(OrthogonalizedOptimizer):
    """Tensor Parallel Muon optimizer."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum_beta: float = 0.95,
        use_nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: tuple[int, int, int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
    ) -> None:
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")

        self.scale_mode = scale_mode
        self.extra_scale_factor = extra_scale_factor

        def scaled_orthogonalize_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
            param: torch.Tensor | None = None,
        ) -> torch.Tensor:
            log_single_rank(
                logger,
                logging.DEBUG,
                f'Orthogonalizing grad with {num_ns_steps} steps, {coefficient_type} coefficient, '
                f'{scale_mode} scale mode, extra_scale_factor={extra_scale_factor}',
            )
            size = [grad.size(-2), grad.size(-1)]
            if partition_dim is not None:
                size[partition_dim] *= get_pg_size(tp_group)
            orth_grad = newton_schulz_tp(
                grad,
                steps=num_ns_steps,
                coefficient_type=coefficient_type,
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode="duplicated" if mode == "blockwise" else mode,
            )
            scale_factor = self._orthogonal_update_scale(size[0], size[1], param)
            return orth_grad * scale_factor

        self.pg_collection = pg_collection
        self.mode = mode
        self.split_qkv = split_qkv
        self.is_qkv_fn = is_qkv_fn
        self.qkv_split_shapes = qkv_split_shapes

        weight_decay_method = "decoupled" if use_decoupled_weight_decay else "l2"
        super().__init__(
            params,
            lr,
            momentum_beta,
            nesterov=use_nesterov,
            weight_decay=weight_decay,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
            scaled_orthogonalize_fn=scaled_orthogonalize_fn,
        )

    def _orthogonal_update_scale(
        self, size_out: int, size_in: int, param: torch.Tensor | None
    ) -> float:
        """Learning-rate-style scale applied after Newton–Schulz (includes ``extra_scale_factor``)."""
        _ = param
        return get_muon_scale_factor(size_out, size_in, mode=self.scale_mode) * self.extra_scale_factor

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Orthogonalize the momentum.

        Args:
            p: The parameter tensor. i is necessary to pass param tensor in addition to momentum
                because a lot of information is only available in the param tensor,
                attributes for example.
            grad: The momentum tensor.

        Returns:
            The orthogonalized gradient tensor.
        """
        # TODO(deyuf): switch to group
        if self.pg_collection:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, 'expert_tp', False)
                else self.pg_collection.tp
            )
        else:
            tp_group = None
        partition_dim = None if self.mode == "blockwise" else getattr(p, "partition_dim", None)
        if partition_dim == -1:
            # emerging-optimizers use None instead of -1 to indicate no tensor parallel
            partition_dim = None

        if self.split_qkv and self.is_qkv_fn(p):  # type: ignore[misc]
            # split grouped attention parameters (e.g., QKV, GQA, etc.)
            grad_shape = grad.shape
            log_single_rank(
                logger,
                logging.DEBUG,
                f'qkv split grad shape {grad_shape}, split shapes {self.qkv_split_shapes}',
            )
            num_query_groups = grad_shape[0] // sum(self.qkv_split_shapes)
            qkv_grads = torch.split(
                grad.view(num_query_groups, sum(self.qkv_split_shapes), -1),
                self.qkv_split_shapes,
                dim=1,
            )
            qkv_grads = [g.reshape(-1, grad_shape[-1]) for g in qkv_grads]

            # Apply Newton-Schulz and scales to each component, concat back
            qkv_grads = [
                self.scaled_orthogonalize_fn(g, tp_group, partition_dim, p).view(
                    num_query_groups, -1, grad_shape[-1]
                )
                for g in qkv_grads
            ]
            grad = torch.cat(qkv_grads, dim=1).view(grad_shape)
        else:
            grad = self.scaled_orthogonalize_fn(grad, tp_group, partition_dim, p)
        return grad


class TensorParallelMuonS(TensorParallelMuon):
    """Tensor Parallel MuonS (projected constraint) optimizer."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum_beta: float = 0.95,
        use_nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: tuple[int, int, int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
        muons_projection_mode: Literal["tp_local", "row_wise"] = "tp_local",
        overwrite_scale_factor: Optional[float] = None,
    ) -> None:
        self.muons_projection_mode = muons_projection_mode
        # Pre-compute fixed scale override: overwrite_value / max_lr.
        # Stored as a ratio so the LR scheduler still scales updates normally.
        self._overwrite_scale: Optional[float] = (
            overwrite_scale_factor / lr if overwrite_scale_factor is not None else None
        )
        super().__init__(
            params,
            lr=lr,
            momentum_beta=momentum_beta,
            use_nesterov=use_nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            is_qkv_fn=is_qkv_fn,
            qkv_split_shapes=qkv_split_shapes,
            fp32_matmul_prec=fp32_matmul_prec,
            coefficient_type=coefficient_type,
            num_ns_steps=num_ns_steps,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
            pg_collection=pg_collection,
            mode=mode,
        )

    def _get_projection_dim(self, p: torch.Tensor) -> int:
        """Choose ``dim`` for ``p.norm(dim=...)`` in the MuonS radius projection."""
        explicit = _get_muons_normalization_dim(p)
        if explicit is not None:
            return explicit

        if self.muons_projection_mode == "row_wise":
            return -1

        if self.muons_projection_mode != "tp_local":
            raise ValueError(f"Unknown MuonS projection mode: {self.muons_projection_mode}")

        partition_dim = getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None

        # Megatron/TE convention (non-grouped linears set ``partition_dim`` on weights):
        # - ColumnParallelLinear: shard along dim=0 => row-wise norm (dim=-1) is local.
        # - RowParallelLinear: shard along dim=1 => column-wise norm (dim=0) is local.
        if partition_dim == 1:
            return 0  # column-wise
        return -1  # row-wise

    def _muons_norm_dimension_size(self, p: torch.Tensor) -> int:
        """Size along the axis used for ``p.norm(dim=...)`` in MuonS projection (local to this shard)."""
        proj_dim = self._get_projection_dim(p)
        return int(p.shape[proj_dim])

    def _orthogonal_update_scale(
        self, size_out: int, size_in: int, param: torch.Tensor | None
    ) -> float:
        # When overwrite_scale_factor is set, return overwrite_value / max_lr so the effective
        # peak step magnitude equals overwrite_value while the LR scheduler operates normally.
        if self._overwrite_scale is not None:
            # log_single_rank(
            #     logger,
            #     logging.INFO,
            #     f"[MuonS] overwrite_scale active: returning fixed scale {self._overwrite_scale}",
            # )
            return self._overwrite_scale
        # MuonS: match post-projection geometry — scale by sqrt(d_norm) instead of Muon spectral sqrt(max(A,B)).
        # if param is not None and param.ndim == 2:
        #     d_norm = self._muons_norm_dimension_size(param)
        #     return self.extra_scale_factor * math.sqrt(float(d_norm))
        return super()._orthogonal_update_scale(size_out, size_in, param)

    @torch.no_grad()
    def post_weight_update_fn_inplace(self, p: torch.Tensor) -> None:
        pname = _muons_param_debug_name(p)
        disable_proj = bool(getattr(p, "muons_disable_projection", False))
        proj_dim: int | None = None
        if p.ndim == 2:
            proj_dim = getattr(p, "_muons_projection_dim_cached", None)
            if proj_dim is None:
                proj_dim = self._get_projection_dim(p)
                setattr(p, "_muons_projection_dim_cached", int(proj_dim))
            else:
                proj_dim = int(proj_dim)

        if not getattr(p, "_muons_post_weight_update_logged", False):
            setattr(p, "_muons_post_weight_update_logged", True)
            log_single_rank(
                logger,
                logging.INFO,
                "[MuonS post_weight_update] "
                f"name={pname} muons_disable_projection={disable_proj} "
                f"projection_dim={proj_dim} shape={tuple(p.shape)} ndim={p.ndim}",
            )

        if disable_proj:
            return

        if p.ndim != 2:
            raise ValueError("MuonS only supports 2D parameters.")

        target_radius = float(getattr(p, "muons_radius_mult", 1.0))
        if target_radius <= 0.0:
            raise ValueError(f"MuonS target radius must be positive, got {target_radius}.")

        # debug only
        # if target_radius != 1.0 and not getattr(p, "_muons_radius_logged", False):
        #     param_name = getattr(p, "muons_name", "<unnamed>")
        #     log_single_rank(
        #         logger,
        #         logging.INFO,
        #         f"[MUONS_RADIUS_APPLY] {param_name} target_radius={target_radius:.6f}",
        #     )
        #     setattr(p, "_muons_radius_logged", True)

        assert proj_dim is not None
        norm = p.norm(dim=proj_dim, keepdim=True).clamp_min(1e-8)
        # Equivalent to `where(norm > r, r / norm, 1)` with fewer temporaries.
        scale = (target_radius / norm).clamp(max=1.0)
        p.mul_(scale)


def get_megatron_muon_optimizer(
    config: OptimizerConfig,
    model_chunks: List[MegatronModule],
    config_overrides: Optional[Dict[ParamKey, ParamGroupOverride]] = None,
    use_gloo_process_groups: bool = True,
    layer_wise_distributed_optimizer: bool = False,
    pg_collection: Optional[ProcessGroupCollection] = None,
) -> MegatronOptimizer:
    """This function is used to get the muon optimizer for the model chunks.
    It is used to get the muon optimizer for the model chunks.

    Args:
        config (OptimizerConfig): optimizer configuration object.
        model_chunks (List[MegatronModule]): model chunks to get optimizer for.
        use_gloo_process_groups (bool): if false, disable use of Gloo process groups
            in underlying Megatron optimizers.
        layer_wise_distributed_optimizer (bool): if true, use layer-wise distributed optimizer.
            Defaults to False.
    """
    requested_optimizer = getattr(config, "optimizer", "muon")
    if requested_optimizer not in ("muon", "muons", "dist_muon", "dist_muons"):
        raise ValueError(f"Unsupported muon optimizer variant: {requested_optimizer}")

    # Muon/MuonS currently use adam config. setting str here to call regular get for adam creation
    # side effect is muon optimizer will have wrong name, i.e. config.optimizer == 'adam'
    config.optimizer = 'adam'

    assert HAVE_EMERGING_OPTIMIZERS, "Emerging Optimizers is not installed."

    # Dist-opt is not supported due to strong coupling with how DDP init grad buffer
    # In theory we can change DDP to enable use muon and dist-opt-adam together
    if config.use_distributed_optimizer:
        raise Exception('muon with dist optimizer is not supported.')
    # only support bf16 w/o loss scale now
    if config.fp16:
        raise Exception('muon with fp16 is not supported.')

    # before this function receive properly created collection
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    log_single_rank(logger, logging.INFO, f'Setting up emerging optimizer with config {config}')

    # Needed for torch_dist ckpt_format, unlike torch ckpt_format
    # For other emerging optimizers, need to implement init_state_fn as well
    # TODO(boxiangw): Improve usability after optimizer refactor
    # TODO(boxiangw): support precision aware optimizer
    def muon_init_state_fn(opt, config=None):
        for group in opt.param_groups:
            for p in group['params']:
                if len(opt.state[p]) == 0:
                    opt.state[p]['momentum_buffer'] = torch.zeros_like(p.data)

    def adam_init_state_fn(opt, config=None):
        for group in opt.param_groups:
            for p in group['params']:
                if len(opt.state[p]) == 0:
                    if config is None or not config.use_precision_aware_optimizer:
                        opt.state[p]['exp_avg'] = torch.zeros_like(p.data)
                        opt.state[p]['exp_avg_sq'] = torch.zeros_like(p.data)
                    else:
                        opt.initialize_state(p)

    optimizers = []
    # record list of non/linear params
    linear_params = []
    nonlinear_params = []
    muon_param_details = []
    adam_param_details = []
    exclude_mla_for_muon = bool(getattr(config, "muons_exclude_mla_params", False))
    exclude_router_for_muon = not bool(getattr(config, "muons_include_router_params", False))
    include_output_head_for_muon = bool(getattr(config, "muons_include_output_head_params", False))
    disable_projection_for_dense_ffn = bool(
        getattr(config, "muons_disable_projection_for_dense_ffn", False)
    )
    disable_projection_for_mla = bool(
        getattr(config, "muons_disable_projection_for_mla", False)
    )
    mla_markers = (
        "multi_latent_attention",
        "linear_q_down_proj",
        "linear_q_up_proj",
        "linear_kv_down_proj",
        "linear_kv_up_proj",
        "linear_qkv_down_proj",
        "linear_k_up_proj",
        "linear_v_up_proj",
    )
    for model_chunk in model_chunks:
        # use config to determine qkv split shapes.
        # no need to check tp since tp splits by head and this is per head(group) dimension
        num_attention_heads = model_chunk.config.num_attention_heads
        num_query_groups = model_chunk.config.num_query_groups
        kv_channels = model_chunk.config.kv_channels
        qkv_split_shapes = [
            num_attention_heads // num_query_groups * kv_channels,
            kv_channels,
            kv_channels,
        ]
        for name, param in model_chunk.named_parameters():
            if not param.requires_grad:
                continue
            # add flag for expert weight so optimizer can figure which tp group it uses
            # alternatively, create new param group and save tp_group. this require more
            # change in optimizer
            if 'experts' in name and 'shared' not in name:
                param.expert_tp = True
            # add flag for qkv parameter
            # TODO(deyuf): support MLA
            if 'linear_qkv.weight' in name and len(param.shape) == 2:
                param.is_qkv = True
            is_2d = len(param.shape) == 2
            is_embedding_or_output = bool(getattr(param, 'is_embedding_or_output_parameter', False))
            # Keep embeddings in Adam even when including output head.
            is_embedding_like = (
                "embedding" in name
                or "word_embeddings" in name
                or "position_embeddings" in name
                or "tok_embeddings" in name
            )
            is_output_head_param = is_2d and is_embedding_or_output and not is_embedding_like
            is_2d_non_embedding = (
                (not is_embedding_or_output or (include_output_head_for_muon and is_output_head_param))
                and is_2d
            )
            is_mla_param = any(marker in name for marker in mla_markers)
            is_router_param = "mlp.router.weight" in name
            is_routed_expert_fc = (
                "mlp.experts.linear_fc1.weight" in name
                or "mlp.experts.linear_fc2.weight" in name
                or "mlp.experts.local_experts" in name
                and (".linear_fc1.weight" in name or ".linear_fc2.weight" in name)
            )
            # TODO(deyuf): currently only allow 2D non-embedding weight to avoid breaking
            if is_2d_non_embedding and not (exclude_mla_for_muon and is_mla_param) and not (exclude_router_for_muon and is_router_param):
                # Optional debug path: keep dense FFN weights in Muon/MuonS group, but disable
                # only the MuonS projection step so these weights behave like Muon.
                is_dense_ffn_linear = (
                    "mlp.linear_fc1.weight" in name or "mlp.linear_fc2.weight" in name
                )
                if disable_projection_for_dense_ffn and is_dense_ffn_linear:
                    setattr(param, "muons_disable_projection", True)
                if disable_projection_for_mla and is_mla_param:
                    setattr(param, "muons_disable_projection", True)

                if is_routed_expert_fc:
                    shared_dim = getattr(model_chunk.config, "moe_shared_expert_intermediate_size", None)
                    routed_dim = getattr(model_chunk.config, "moe_ffn_hidden_size", None)
                    if shared_dim is not None and routed_dim is not None:
                        radius_mult = math.sqrt(float(shared_dim) / float(routed_dim))
                        setattr(param, "muons_radius_mult", radius_mult)
                        setattr(param, "muons_name", name)
                        log_single_rank(
                            logger,
                            logging.INFO,
                            f"[MUONS_RADIUS] {name} shape={tuple(param.shape)} target_radius={radius_mult:.6f} shared_dim={shared_dim} routed_dim={routed_dim}",
                        )

                setattr(param, "muons_optimizer_param_name", name)
                _mirror_muons_metadata_to_param_data(param)
                linear_params.append(param)
                reason = "default_2d_non_embedding"
                if include_output_head_for_muon and is_output_head_param:
                    reason = "included_output_head_param"
                if disable_projection_for_mla and is_mla_param:
                    reason = "mla_muon_no_projection"
                elif disable_projection_for_dense_ffn and is_dense_ffn_linear:
                    reason = "dense_ffn_muon_no_projection"
                muon_param_details.append(
                    (name, tuple(param.shape), getattr(param, "expert_tp", False), reason)
                )
            else:
                nonlinear_params.append(param)
                reason = "non_2d_or_embedding"
                if exclude_mla_for_muon and is_2d_non_embedding and is_mla_param:
                    reason = "excluded_mla_param"
                elif exclude_router_for_muon and is_2d_non_embedding and is_router_param:
                    reason = "excluded_router_param"
                elif include_output_head_for_muon and is_embedding_or_output and is_embedding_like:
                    reason = "embedding_kept_in_adam"
                adam_param_details.append((name, tuple(param.shape), reason))

    log_single_rank(
        logger,
        logging.INFO,
        (
            "Muon/Adam parameter assignment summary: "
            f"muon_params={len(muon_param_details)}, adam_params={len(adam_param_details)}, "
            f"exclude_mla_for_muon={exclude_mla_for_muon}, "
            f"exclude_router_for_muon={exclude_router_for_muon}, "
            f"include_output_head_for_muon={include_output_head_for_muon}, "
            f"disable_projection_for_dense_ffn={disable_projection_for_dense_ffn}, "
            f"disable_projection_for_mla={disable_projection_for_mla}"
        ),
    )
    for n, s, expert_tp, reason in muon_param_details:
        log_single_rank(
            logger,
            logging.INFO,
            f"[MUON] {n} shape={s} expert_tp={expert_tp} reason={reason}",
        )
    for n, s, reason in adam_param_details:
        log_single_rank(
            logger,
            logging.INFO,
            f"[ADAM] {n} shape={s} reason={reason}",
        )

    muon_weight_decay = 0.0 if "muons" in requested_optimizer else config.weight_decay
    # muon_weight_decay = config.weight_decay
    muon_kwargs = {
        "lr": config.lr,
        "momentum_beta": config.muon_momentum,
        "use_nesterov": config.muon_use_nesterov,
        "weight_decay": muon_weight_decay,
        "use_decoupled_weight_decay": config.decoupled_weight_decay,
        "fp32_matmul_prec": config.muon_fp32_matmul_prec,
        "num_ns_steps": config.muon_num_ns_steps,
        "scale_mode": config.muon_scale_mode,
        "split_qkv": config.muon_split_qkv,
        "is_qkv_fn": lambda p: getattr(p, "is_qkv", False),
        "qkv_split_shapes": qkv_split_shapes,
        "extra_scale_factor": config.muon_extra_scale_factor,
        "pg_collection": pg_collection,
        "mode": config.muon_tp_mode,
        "coefficient_type": "polar_express",
    }

    # freezing nonlinear params and get param groups for muon
    for param in nonlinear_params:
        param.requires_grad = False

    linear_param_groups = _get_param_groups(model_chunks, config, config_overrides)
    # if layerwise distributed optimizer is not used, need to handle ep params separately
    expert_param_groups = []
    if not layer_wise_distributed_optimizer:
        for group in linear_param_groups:
            if group['is_expert_parallel']:
                expert_param_groups.append(group)
                linear_param_groups.remove(group)

    MuonCls = TensorParallelMuonS if "muons" in requested_optimizer else TensorParallelMuon
    if "muons" in requested_optimizer:
        optimizer = MuonCls(
            linear_param_groups,
            muons_projection_mode=getattr(config, "muons_projection_mode", "tp_local"),
            overwrite_scale_factor=config.muons_overwrite_scale_factor,
            **muon_kwargs,
        )
    else:
        optimizer = MuonCls(linear_param_groups, **muon_kwargs)

    reset_config_bf16 = False
    if config.bf16:
        if layer_wise_distributed_optimizer:
            # creating master weight before layerwise sharding will lead to unnecessary master
            # weight so here we delay master weight creation into layer_wise unset config.bf16
            # will also result in all optimizers below(adam) to also not be wrapped
            config.bf16 = False
            reset_config_bf16 = True
        else:
            # if not using layer_wise wrapper, just create master weight here is fine
            optimizer = Float16OptimizerWithFloat16Params(
                optimizer, config, None, muon_init_state_fn
            )
    else:
        optimizer = FP32Optimizer(optimizer, config, muon_init_state_fn)

    optimizers.append(optimizer)

    # expert optimizer exists meaning layerwise distributed optimizer is not used
    if len(expert_param_groups) > 0:
        if "muons" in requested_optimizer:
            expert_optimizer = MuonCls(
                expert_param_groups,
                muons_projection_mode=getattr(config, "muons_projection_mode", "tp_local"),
                overwrite_scale_factor=config.muons_overwrite_scale_factor,
                **muon_kwargs,
            )
        else:
            expert_optimizer = MuonCls(expert_param_groups, **muon_kwargs)
        if config.bf16:
            expert_optimizer = Float16OptimizerWithFloat16Params(
                expert_optimizer, config, None, muon_init_state_fn
            )
        else:
            expert_optimizer = FP32Optimizer(expert_optimizer, config, muon_init_state_fn)
        setattr(expert_optimizer, 'grad_stats_parallel_group', pg_collection.tp_ep_pp)
        optimizers.append(expert_optimizer)

    # done with muon, unfreeze nonlinear and freeze linear
    for param in nonlinear_params:
        param.requires_grad = True
    for param in linear_params:
        param.requires_grad = False

    # call original get. linear params will be skipped since they're freezed
    chained_adam = get_megatron_optimizer(
        config,
        model_chunks,
        config_overrides=config_overrides,
        use_gloo_process_groups=use_gloo_process_groups,
    )

    # unfreeze everything
    for param in linear_params:
        param.requires_grad = True

    # chain everything together
    init_fns = [muon_init_state_fn] + len(chained_adam.chained_optimizers) * [adam_init_state_fn]
    optimizers += chained_adam.chained_optimizers

    if layer_wise_distributed_optimizer:
        log_single_rank(logger, logging.INFO, 'Using LayerWiseDistributedOptimizer for Muon')
        if reset_config_bf16:
            config.bf16 = True
        return LayerWiseDistributedOptimizer(
            optimizers,
            config,
            pg_collection,
            init_state_fn_list=init_fns,
            model_chunks=model_chunks,
            async_allgather=config.overlap_param_gather,
        )
    return ChainedOptimizer(optimizers)
