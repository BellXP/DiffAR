"""Per-request state, 7 startup guards, 5L scratch-block KV setup, and attention metadata builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import vllm.envs as envs
from vllm.config import CompilationMode
from vllm.logger import init_logger
from vllm.v1.attention.backend import CommonAttentionMetadata

from .config import DiffARServeConfig

logger = init_logger(__name__)


@dataclass
class DiffARReqState:
    """Per-request DiffAR v1.2 generation state tracked on the model runner."""

    req_slot: int
    block_start: int = 0
    prompt_rem: int = 0
    offset: int = 0
    revealed_ids: list[int] = field(default_factory=list)
    prev_tok_hist: list[int] = field(default_factory=list)
    prev_null_hist: list[bool] = field(default_factory=list)
    last_clean_tok: int = -1
    is_prefilled: bool = False
    # Adaptive mid-block refresh state (unused when adaptive_mode == "off")
    age: int = 0
    blk_ref: int = 0
    blk_started_full: bool = False
    blk_gen_count: int = 0
    blk_stats_flushed: bool = False
    # P0-5 bounded-delay refresh coalescing state
    pending_refresh: bool = False
    pending_hold_age: int = 0

    def reset_for_recompute(self) -> None:
        self.block_start = 0
        self.prompt_rem = 0
        self.offset = 0
        self.revealed_ids.clear()
        self.prev_tok_hist.clear()
        self.prev_null_hist.clear()
        self.last_clean_tok = -1
        self.is_prefilled = False
        self.age = 0
        self.blk_ref = 0
        self.blk_started_full = False
        self.blk_gen_count = 0
        self.blk_stats_flushed = False
        self.pending_refresh = False
        self.pending_hold_age = 0


def compute_fa3_num_splits(phase: str, b_pad: int) -> int:
    """Split-KV cap for FA3 CUDAGraphs (keeps shared workspace <= 64 MB while saturating SMs)."""
    if phase == "p4":
        if b_pad <= 16:
            return 32
        if b_pad <= 32:
            return 16
        return 8
    # p1_commit, p12, p2, and p3_rebuild (Q in {8, 16})
    if b_pad <= 8:
        return 16
    if b_pad <= 16:
        return 8
    return 4


def fa3_sched_meta_size(b_pad: int) -> int:
    """Exact FA3 scheduler_metadata int32 buffer length: ``1 + round_up(b_pad, 4) * 4``."""
    return 1 + ((b_pad + 3) // 4) * 16


def validate_diffar_startup_guards(runner: Any, cfg: DiffARServeConfig) -> int:
    """Enforce all 7 mandatory DiffAR v1.2 vLLM startup guards and return dec_bt_cols."""
    vcfg = runner.vllm_config
    cc = vcfg.cache_config
    sc = vcfg.scheduler_config
    pc = vcfg.parallel_config
    comp = vcfg.compilation_config

    if int(cc.block_size) != cfg.block_size:
        raise ValueError(
            f"[DiffAR Guard 1] cache_config.block_size must be {cfg.block_size}, got {cc.block_size}."
        )
    if bool(cc.enable_prefix_caching):
        raise ValueError("[DiffAR Guard 2] enable_prefix_caching must be False for DiffAR v1.2.")
    if bool(sc.enable_chunked_prefill):
        raise ValueError("[DiffAR Guard 3] enable_chunked_prefill must be False for DiffAR v1.2.")
    min_batched = max(int(runner.max_model_len), int(runner.max_num_reqs) * cfg.block_size)
    if int(sc.max_num_batched_tokens) < min_batched:
        raise ValueError(
            f"[DiffAR Guard 3] max_num_batched_tokens ({sc.max_num_batched_tokens}) "
            f"must be >= max(max_model_len={runner.max_model_len}, max_num_reqs*16={runner.max_num_reqs * 16})."
        )
    if comp.mode != CompilationMode.NONE:
        raise ValueError(
            f"[DiffAR Guard 4] compilation_config.mode must be CompilationMode.NONE "
            f"(use enforce_eager=True), got {comp.mode}."
        )
    if bool(getattr(runner, "use_async_scheduling", False)) or bool(
        getattr(sc, "async_scheduling", False)
    ):
        raise ValueError("[DiffAR Guard 5] async_scheduling must be False for DiffAR v1.2.")
    if vcfg.speculative_config is not None:
        raise ValueError("[DiffAR Guard 6] speculative_config must be None.")
    if int(pc.tensor_parallel_size) != 1 or int(pc.pipeline_parallel_size) != 1:
        raise ValueError(
            f"[DiffAR Guard 6] TP=1, PP=1 required, got TP={pc.tensor_parallel_size}, "
            f"PP={pc.pipeline_parallel_size}."
        )
    if bool(getattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)):
        raise ValueError("[DiffAR Guard 6] VLLM_USE_V2_MODEL_RUNNER must be 0.")
    if bool(getattr(runner, "cascade_attn_enabled", False)):
        raise ValueError("[DiffAR Guard 6] disable_cascade_attn must be True.")

    base_cols = (int(runner.max_model_len) + cfg.block_size - 1) // cfg.block_size
    if len(runner.input_batch.block_table.block_tables) > 0:
        base_cols = max(base_cols, int(runner.input_batch.block_table[0].max_num_blocks_per_req))
    return base_cols + 1


def setup_diffar_kv_cache_scratch_blocks(
    runner: Any,
    cfg: DiffARServeConfig,
    kv_caches: dict[str, torch.Tensor],
    kernel_block_sizes: list[int],
) -> tuple[int, int, list[str], list[str], Any]:
    """Append ``max_num_reqs`` private scratch blocks to decoder layers 31..35."""
    if kernel_block_sizes and any(int(b) != cfg.block_size for b in kernel_block_sizes):
        raise ValueError(
            f"[DiffAR Guard 1] kernel_block_sizes must be [{cfg.block_size}], got {kernel_block_sizes}."
        )
    dec_bt_cols = validate_diffar_startup_guards(runner, cfg)

    attn_group = runner.attn_groups[0][0]
    attn_builder = attn_group.get_metadata_builder(0)
    layer_names_all = list(attn_group.layer_names)
    if len(layer_names_all) != cfg.num_total_layers:
        raise RuntimeError(
            f"Expected {cfg.num_total_layers} attention layers, got {len(layer_names_all)}."
        )
    layer_names_dec = layer_names_all[cfg.num_encoder_layers :]

    sample_kv = kv_caches[layer_names_all[0]]
    block_dim = 1 if sample_kv.shape[0] == 2 else 0
    num_gpu_blocks = int(sample_kv.shape[block_dim])
    total_dec_blocks = num_gpu_blocks + int(runner.max_num_reqs)

    static_fc = runner.compilation_config.static_forward_context
    for li in range(cfg.num_encoder_layers, cfg.num_total_layers):
        lname = layer_names_all[li]
        old_t = kv_caches[lname]
        new_shape = list(old_t.shape)
        new_shape[block_dim] = total_dec_blocks
        if old_t.is_contiguous():
            new_t = torch.zeros(new_shape, dtype=old_t.dtype, device=old_t.device)
        else:
            order = sorted(range(old_t.ndim), key=lambda d: old_t.stride(d), reverse=True)
            phys_shape = tuple(new_shape[d] for d in order)
            inv = [order.index(d) for d in range(old_t.ndim)]
            new_t = torch.zeros(phys_shape, dtype=old_t.dtype, device=old_t.device).permute(*inv)
        kv_caches[lname] = new_t
        static_fc[lname].kv_cache = new_t
        runner.kv_caches[li] = new_t

    logger.info(
        "[diffar_vllm] KV cache ready: num_gpu_blocks=%d, dec_priv_blocks=%d, "
        "dec_bt_cols=%d, dec_kv_shape=%s",
        num_gpu_blocks,
        int(runner.max_num_reqs),
        dec_bt_cols,
        tuple(kv_caches[layer_names_dec[0]].shape),
    )
    return num_gpu_blocks, dec_bt_cols, layer_names_all, layer_names_dec, attn_builder


def build_phase_attn_metadata(
    attn_builder: Any,
    layer_names: list[str],
    device: torch.device,
    *,
    query_start_loc_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    block_table_gpu: torch.Tensor,
    slot_mapping_gpu: torch.Tensor,
    positions_gpu: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    is_prefilling: torch.Tensor,
    for_cudagraph: bool = False,
    query_start_loc_gpu: torch.Tensor | None = None,
    seq_lens_gpu: torch.Tensor | None = None,
    cg_sched_meta: torch.Tensor | None = None,
    cg_num_splits: int = 1,
) -> dict[str, Any]:
    """Build per-layer vLLM attention metadata for a DiffAR execution phase."""
    qsl_gpu = (
        query_start_loc_gpu
        if query_start_loc_gpu is not None
        else query_start_loc_cpu.to(device, non_blocking=True)
    )
    sl_gpu = (
        seq_lens_gpu
        if seq_lens_gpu is not None
        else seq_lens_cpu.to(device, non_blocking=True)
    )
    num_reqs = int(seq_lens_cpu.shape[0])
    num_tokens = int(positions_gpu.shape[0])
    num_computed_cpu = seq_lens_cpu - (query_start_loc_cpu[1:] - query_start_loc_cpu[:-1])

    cm = CommonAttentionMetadata(
        query_start_loc=qsl_gpu,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=sl_gpu,
        _seq_lens_cpu=seq_lens_cpu,
        _num_computed_tokens_cpu=num_computed_cpu,
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        block_table_tensor=block_table_gpu,
        slot_mapping=slot_mapping_gpu,
        causal=True,
        is_prefilling=is_prefilling,
        positions=positions_gpu,
    )

    if for_cudagraph:
        try:
            meta = attn_builder.build(
                common_prefix_len=0, common_attn_metadata=cm, fast_build=True
            )
        except TypeError:
            meta = attn_builder.build_for_cudagraph_capture(cm)
        if hasattr(meta, "scheduler_metadata"):
            meta.scheduler_metadata = cg_sched_meta
        if hasattr(meta, "max_num_splits"):
            meta.max_num_splits = cg_num_splits if cg_sched_meta is not None else 1
    else:
        meta = attn_builder.build(common_prefix_len=0, common_attn_metadata=cm)

    return {lname: meta for lname in layer_names}
