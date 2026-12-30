"""DiffAR v1.2 (Qwen3-4B 31/5, S=16, fuse+cs+ar, r=128 Gated-LoRA) model for vLLM 0.21.0."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import (
    unified_attention_with_output,
    unified_kv_cache_update,
)
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from vllm.sequence import IntermediateTensors

from .config import DiffARServeConfig
from .refresh_head import DiffARRefreshHeadTV, load_refresh_head
from .kernels import (
    can_use_fa3_noisy_enc,
    compute_fa3_noisy_enc_scheduler_metadata,
    diffar_noisy_enc_attn_fa3,
    diffar_noisy_enc_attn_triton,
    fused_gated_bottleneck,
    fused_gated_lora_apply,
    fused_prev_emb_rmsnorm,
)

logger = init_logger(__name__)


def deinterleave_megatron_qkv_lora_b(
    src: torch.Tensor,
    *,
    num_kv_heads: int = 8,
    gqa_group: int = 4,
    head_dim: int = 128,
) -> torch.Tensor:
    """De-interleave Megatron ``linear_qkv.lora_B`` to vLLM contiguous ``[Q | K | V]``."""
    expected_rows = num_kv_heads * (gqa_group + 2) * head_dim
    if src.ndim != 2 or src.shape[0] != expected_rows:
        raise ValueError(
            f"Expected linear_qkv.lora_B shape ({expected_rows}, r), got {tuple(src.shape)}"
        )
    rank = src.shape[1]
    b = src.view(num_kv_heads, gqa_group + 2, head_dim, rank)
    q_part = b[:, :gqa_group].reshape(num_kv_heads * gqa_group * head_dim, rank)
    k_part = b[:, gqa_group : gqa_group + 1].reshape(num_kv_heads * head_dim, rank)
    v_part = b[:, gqa_group + 1 : gqa_group + 2].reshape(num_kv_heads * head_dim, rank)
    return torch.cat([q_part, k_part, v_part], dim=0).contiguous()


def _resolve_layer_kv_cache(layer: Qwen3DecoderLayer) -> torch.Tensor:
    kv = layer.self_attn.attn.kv_cache
    if isinstance(kv, (list, tuple)):
        return kv[0]
    return kv


class DiffARQwen3ForCausalLM(Qwen3ForCausalLM):
    """Zero-Megatron vLLM Qwen3-4B model augmented with DiffAR v1.2 31/5 Gated-LoRA & Fuse."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        add_cfg = getattr(vllm_config, "additional_config", None)
        self.diffar_config = DiffARServeConfig.from_adapter_dir(
            additional_config=add_cfg if isinstance(add_cfg, dict) else None,
            hf_config=self.config,
        )
        self._validate_hf_config()
        self._init_adapter_buffers()
        self._diffar_adapter_loaded = False
        self._diffar_adapter_tensor_count = 0
        self.refresh_head: DiffARRefreshHeadTV | None = None
        self.refresh_head_meta: dict[str, object] = {}

    def _validate_hf_config(self) -> None:
        cfg = self.diffar_config
        hf = self.config
        if hf.num_hidden_layers != cfg.num_total_layers:
            raise ValueError(
                f"HF num_hidden_layers={hf.num_hidden_layers} != DiffAR total layers {cfg.num_total_layers}."
            )
        if hf.hidden_size != cfg.hidden_size:
            raise ValueError(f"HF hidden_size={hf.hidden_size} != DiffAR {cfg.hidden_size}.")
        if hf.intermediate_size != cfg.ffn_hidden_size:
            raise ValueError(f"HF intermediate_size={hf.intermediate_size} != DiffAR {cfg.ffn_hidden_size}.")
        if hf.num_attention_heads != cfg.num_attention_heads:
            raise ValueError(f"HF num_attention_heads={hf.num_attention_heads} != DiffAR {cfg.num_attention_heads}.")
        if hf.num_key_value_heads != cfg.num_kv_heads:
            raise ValueError(f"HF num_key_value_heads={hf.num_key_value_heads} != DiffAR {cfg.num_kv_heads}.")
        head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
        if head_dim != cfg.head_dim:
            raise ValueError(f"HF head_dim={head_dim} != DiffAR head_dim={cfg.head_dim}.")
        if hf.vocab_size != cfg.padded_vocab_size:
            raise ValueError(f"HF vocab_size={hf.vocab_size} != DiffAR {cfg.padded_vocab_size}.")

    def _init_adapter_buffers(self) -> None:
        cfg = self.diffar_config
        ref_w = self.model.embed_tokens.weight
        dtype, device = ref_w.dtype, ref_w.device
        h, r = cfg.hidden_size, cfg.lora_rank
        q_size = cfg.num_attention_heads * cfg.head_dim
        kv_size = cfg.num_kv_heads * cfg.head_dim
        qkv_size = q_size + 2 * kv_size
        ffn = cfg.ffn_hidden_size

        self.register_buffer("mask_embedding", torch.zeros((h,), dtype=dtype, device=device), persistent=False)
        self.register_buffer("fuse_null_emb", torch.zeros((h,), dtype=dtype, device=device), persistent=False)
        self.register_buffer("fuse_norm_weight", torch.ones((h,), dtype=dtype, device=device), persistent=False)
        self.register_buffer("fuse_proj_weight", torch.zeros((h, h), dtype=dtype, device=device), persistent=False)

        for layer in self.model.layers:
            if not isinstance(layer, Qwen3DecoderLayer):
                continue
            layer.self_attn.qkv_proj.register_buffer(
                "lora_AG", torch.zeros((2 * r, h), dtype=dtype, device=device), persistent=False
            )
            layer.self_attn.qkv_proj.register_buffer(
                "lora_B", torch.zeros((qkv_size, r), dtype=dtype, device=device), persistent=False
            )
            layer.self_attn.o_proj.register_buffer(
                "lora_AG", torch.zeros((2 * r, q_size), dtype=dtype, device=device), persistent=False
            )
            layer.self_attn.o_proj.register_buffer(
                "lora_B", torch.zeros((h, r), dtype=dtype, device=device), persistent=False
            )
            layer.mlp.gate_up_proj.register_buffer(
                "lora_AG", torch.zeros((2 * r, h), dtype=dtype, device=device), persistent=False
            )
            layer.mlp.gate_up_proj.register_buffer(
                "lora_B", torch.zeros((2 * ffn, r), dtype=dtype, device=device), persistent=False
            )
            layer.mlp.down_proj.register_buffer(
                "lora_AG", torch.zeros((2 * r, ffn), dtype=dtype, device=device), persistent=False
            )
            layer.mlp.down_proj.register_buffer(
                "lora_B", torch.zeros((h, r), dtype=dtype, device=device), persistent=False
            )

    def load_diffar_adapter(self, adapter_path: str | Path | None = None) -> int:
        """Load all 292 DiffAR v1.2 adapter tensors with mandatory QKV lora_B de-interleave."""
        cfg = self.diffar_config
        weights_file = (
            Path(adapter_path) / "adapter_model.safetensors"
            if adapter_path is not None and Path(adapter_path).is_dir()
            else (Path(adapter_path) if adapter_path is not None else cfg.adapter_weights_file)
        )
        if not weights_file.is_file():
            raise FileNotFoundError(f"DiffAR adapter weights file not found: {weights_file}")

        ref_w = self.model.embed_tokens.weight
        target_dtype, target_device = ref_w.dtype, ref_w.device
        gqa_group = cfg.num_attention_heads // cfg.num_kv_heads

        key_map: dict[str, tuple[torch.Tensor, bool]] = {
            "mask_embedding": (self.mask_embedding, False),
            "fuse_null_emb": (self.fuse_null_emb, False),
            "fuse_norm.weight": (self.fuse_norm_weight, False),
            "fuse_proj.weight": (self.fuse_proj_weight, False),
        }
        proj_specs = (
            ("self_attention.linear_qkv", lambda lyr: lyr.self_attn.qkv_proj, True),
            ("self_attention.linear_proj", lambda lyr: lyr.self_attn.o_proj, False),
            ("mlp.linear_fc1", lambda lyr: lyr.mlp.gate_up_proj, False),
            ("mlp.linear_fc2", lambda lyr: lyr.mlp.down_proj, False),
        )
        for idx in range(cfg.num_total_layers):
            layer = self.model.layers[idx]
            meg_prefix = (
                f"encoder.layers.{idx}"
                if idx < cfg.num_encoder_layers
                else f"decoder.layers.{idx - cfg.num_encoder_layers}"
            )
            for meg_sub, mod_getter, is_qkv in proj_specs:
                mod = mod_getter(layer)
                key_map[f"{meg_prefix}.{meg_sub}.lora_AG"] = (mod.lora_AG, False)
                key_map[f"{meg_prefix}.{meg_sub}.lora_B"] = (mod.lora_B, is_qkv)

        consumed: set[str] = set()
        with safe_open(str(weights_file), framework="pt", device="cpu") as f:
            file_keys = set(f.keys())
            missing = set(key_map.keys()) - file_keys
            unexpected = file_keys - set(key_map.keys())
            if missing or unexpected:
                raise RuntimeError(
                    f"DiffAR adapter key mismatch in {weights_file}: "
                    f"missing={sorted(missing)[:8]} ({len(missing)}), "
                    f"unexpected={sorted(unexpected)[:8]} ({len(unexpected)})"
                )
            for key, (dst_buf, needs_deinterleave) in key_map.items():
                tensor = f.get_tensor(key)
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Non-finite values in DiffAR adapter tensor: {key}")
                if needs_deinterleave:
                    tensor = deinterleave_megatron_qkv_lora_b(
                        tensor,
                        num_kv_heads=cfg.num_kv_heads,
                        gqa_group=gqa_group,
                        head_dim=cfg.head_dim,
                    )
                if tuple(tensor.shape) != tuple(dst_buf.shape):
                    raise ValueError(
                        f"Shape mismatch for {key}: got {tuple(tensor.shape)}, expected {tuple(dst_buf.shape)}"
                    )
                dst_buf.copy_(tensor.to(device=target_device, dtype=target_dtype))
                consumed.add(key)

        if len(consumed) != cfg.expected_tensor_count:
            raise RuntimeError(
                f"Expected {cfg.expected_tensor_count} DiffAR adapter tensors, loaded {len(consumed)}"
            )
        self._diffar_adapter_loaded = True
        self._diffar_adapter_tensor_count = len(consumed)
        if cfg.adaptive_mode == "refresh_head":
            self.refresh_head, self.refresh_head_meta = load_refresh_head(
                cfg.refresh_head_path, device=target_device, dtype=target_dtype
            )
            logger.info(
                "Loaded DiffAR v1.2 refresh head (%d params) from %s (policy=%s, tau=%.6f, r_max=%d)",
                self.refresh_head.n_params(),
                cfg.refresh_head_path,
                cfg.refresh_policy,
                cfg.adaptive_tau,
                cfg.adaptive_r_max,
            )
        logger.info(
            "Loaded %d/%d DiffAR v1.2 adapter tensors from %s (stride_k=%d, r=%d, scale2=%.1f)",
            len(consumed),
            cfg.expected_tensor_count,
            weights_file,
            cfg.stride_k,
            cfg.lora_rank,
            cfg.lora_scale2,
        )
        return len(consumed)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        self.load_diffar_adapter()
        if self.refresh_head is not None:
            for pname, _ in self.refresh_head.named_parameters():
                loaded.add(f"refresh_head.{pname}")
        return loaded

    def embed_with_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.model.embed_tokens(input_ids)
        is_mask = (input_ids == self.diffar_config.mask_token_id).unsqueeze(-1)
        return torch.where(is_mask, self.mask_embedding, emb)

    def prev_token_embedding(
        self,
        prev_tok: torch.Tensor,
        prev_is_null: torch.Tensor,
    ) -> torch.Tensor:
        """Exact previous-token embedding matching fuse_hidden and DiffARRefreshHeadTV."""
        prev_emb = self.embed_with_mask(prev_tok)
        return torch.where(prev_is_null.unsqueeze(-1), self.fuse_null_emb, prev_emb)

    def fuse_hidden_with_emb(
        self,
        h_n: torch.Tensor,
        prev_tok: torch.Tensor,
        prev_is_null: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact fused ``(u_fused, prev_emb)`` (Opt-E1: Triton emb+RMSNorm + cuBLAS addmm epilogue)."""
        cfg = self.diffar_config
        normed, prev_emb = fused_prev_emb_rmsnorm(
            prev_tok,
            prev_is_null,
            self.model.embed_tokens.weight,
            self.mask_embedding,
            self.fuse_null_emb,
            self.fuse_norm_weight,
            eps=cfg.rms_norm_eps,
            mask_token_id=cfg.mask_token_id,
            return_prev_emb=True,
        )
        assert prev_emb is not None
        h_n_2d = h_n.reshape(-1, cfg.hidden_size)
        normed_2d = normed.reshape(-1, cfg.hidden_size)
        u_fused = torch.addmm(h_n_2d, normed_2d, self.fuse_proj_weight.t()).view_as(h_n)
        return u_fused, prev_emb

    def fuse_hidden(
        self,
        h_n: torch.Tensor,
        prev_tok: torch.Tensor,
        prev_is_null: torch.Tensor,
    ) -> torch.Tensor:
        """Exact fused residual fusion: ``H_n + fuse_proj(RMSNorm(prev_emb))`` (Opt-E1, zero prev_emb write)."""
        cfg = self.diffar_config
        normed, _ = fused_prev_emb_rmsnorm(
            prev_tok,
            prev_is_null,
            self.model.embed_tokens.weight,
            self.mask_embedding,
            self.fuse_null_emb,
            self.fuse_norm_weight,
            eps=cfg.rms_norm_eps,
            mask_token_id=cfg.mask_token_id,
            return_prev_emb=False,
        )
        h_n_2d = h_n.reshape(-1, cfg.hidden_size)
        normed_2d = normed.reshape(-1, cfg.hidden_size)
        return torch.addmm(h_n_2d, normed_2d, self.fuse_proj_weight.t()).view_as(h_n)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is not None:
            logits[..., self.diffar_config.valid_vocab_size :] = float("-inf")
        return logits

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        """Clean 36L causal forward (used by vLLM profiling / dummy runs and Clean-AR)."""
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def forward_clean_36l(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Phase 1: Clean Prefill / Clean Block Commit (36L causal, lora=off, writes kv_caches[0..35]).

        Short-circuits layer 35 right after KV cache write (skips L35 o_proj, post_attn_norm,
        MLP, and final_norm) since Phase 1 only populates clean KV caches.
        """
        hidden_states = self.embed_with_mask(input_ids)
        residual: torch.Tensor | None = None
        last_idx = self.diffar_config.num_total_layers - 1

        for i in range(last_idx):
            hidden_states, residual = self.model.layers[i](positions, hidden_states, residual)

        # Last layer (layer 35): populate kv_caches[35] then stop immediately
        last_layer = self.model.layers[last_idx]
        if residual is None:
            hidden_states = last_layer.input_layernorm(hidden_states)
        else:
            hidden_states, _ = last_layer.input_layernorm(hidden_states, residual)
        attn = last_layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(positions, q, k)
        _ = attn.attn(q, k, v)

    def _run_layer_noisy_encoder(
        self,
        layer: Qwen3DecoderLayer,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions_1d: torch.Tensor,
        b_enc: int,
        block_size: int,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        scale2: float,
        *,
        use_fa3: bool,
        fa3_cu_seqlens_q: torch.Tensor | None,
        fa3_max_seqlen_k: int,
        fa3_sched_meta: torch.Tensor | None,
        fa3_num_splits: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        qkv = fused_gated_lora_apply(
            hidden_states, qkv, attn.qkv_proj.lora_AG, attn.qkv_proj.lora_B, scale2
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(positions_1d, q, k)

        q_4d = q.view(b_enc, block_size, attn.num_heads, attn.head_dim)
        k_4d = k.view(b_enc, block_size, attn.num_kv_heads, attn.head_dim)
        v_4d = v.view(b_enc, block_size, attn.num_kv_heads, attn.head_dim)

        if use_fa3 and fa3_cu_seqlens_q is not None:
            attn_out = diffar_noisy_enc_attn_fa3(
                q_4d,
                k_4d,
                v_4d,
                kv_cache,
                block_table,
                prefix_lens,
                cu_seqlens_q=fa3_cu_seqlens_q,
                max_seqlen_k=fa3_max_seqlen_k,
                sm_scale=attn.scaling,
                scheduler_metadata=fa3_sched_meta,
                num_splits=fa3_num_splits,
            ).reshape(b_enc * block_size, attn.q_size)
        else:
            attn_out = diffar_noisy_enc_attn_triton(
                q_4d, k_4d, v_4d, kv_cache, block_table, prefix_lens, sm_scale=attn.scaling
            ).reshape(b_enc * block_size, attn.q_size)

        hidden_states, _ = attn.o_proj(attn_out)
        hidden_states = fused_gated_lora_apply(
            attn_out, hidden_states, attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
        )

        hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)

        mlp = layer.mlp
        gate_up, _ = mlp.gate_up_proj(hidden_states)
        gate_up = fused_gated_lora_apply(
            hidden_states, gate_up, mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        mlp_out = fused_gated_lora_apply(
            act_out, mlp_out, mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
        )
        return mlp_out, residual

    def forward_noisy_encoder_31l(
        self,
        noisy_ids: torch.Tensor,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        *,
        kv_caches: list[torch.Tensor] | None = None,
        fa3_cu_seqlens_q: torch.Tensor | None = None,
        fa3_max_seqlen_k: int | None = None,
        fa3_sched_meta: torch.Tensor | None = None,
        fa3_num_splits: int = 0,
        force_triton: bool = False,
    ) -> torch.Tensor:
        """Phase 2: 31L Noisy Block Encoder (lora=on, reads kv_caches[0..30], zero KV writes)."""
        cfg = self.diffar_config
        b_enc, block_size = noisy_ids.shape
        assert block_size == cfg.block_size
        if b_enc == 0:
            return torch.empty(
                (0, block_size, cfg.hidden_size),
                dtype=self.mask_embedding.dtype,
                device=noisy_ids.device,
            )

        kv0 = kv_caches[0] if kv_caches is not None else _resolve_layer_kv_cache(self.model.layers[0])
        use_fa3 = (not force_triton) and can_use_fa3_noisy_enc(
            kv0, block_size=block_size, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim
        )
        max_k = 0
        if use_fa3:
            if fa3_max_seqlen_k is None:
                # Eager path: compute max prefix_len once; if 0, Triton self-block runs in 1 kernel
                max_k = int(prefix_lens.max().item())
                if max_k == 0:
                    use_fa3 = False
                else:
                    if fa3_cu_seqlens_q is None:
                        fa3_cu_seqlens_q = torch.arange(
                            0, (b_enc + 1) * block_size, block_size, dtype=torch.int32, device=noisy_ids.device
                        )
                    if fa3_sched_meta is None:
                        fa3_sched_meta = compute_fa3_noisy_enc_scheduler_metadata(
                            batch_size=b_enc,
                            block_size=block_size,
                            max_seqlen_k=max_k,
                            num_heads_q=cfg.num_attention_heads,
                            num_heads_kv=cfg.num_kv_heads,
                            head_dim=cfg.head_dim,
                            prefix_lens=prefix_lens,
                            qkv_dtype=kv0.dtype,
                            cu_seqlens_q=fa3_cu_seqlens_q,
                            num_splits=fa3_num_splits,
                        )
            else:
                # CUDAGraph path: caller passes static fa3_cu_seqlens_q, max_k=max_model_len, fa3_sched_meta
                max_k = int(fa3_max_seqlen_k)

        positions_1d = positions.reshape(-1)
        hidden_states = self.embed_with_mask(noisy_ids.reshape(-1))
        residual: torch.Tensor | None = None
        scale2 = cfg.lora_scale2

        for i in range(cfg.num_encoder_layers):
            layer = self.model.layers[i]
            kv_cache_i = kv_caches[i] if kv_caches is not None else _resolve_layer_kv_cache(layer)
            hidden_states, residual = self._run_layer_noisy_encoder(
                layer,
                hidden_states,
                residual,
                positions_1d,
                b_enc,
                block_size,
                kv_cache_i,
                block_table,
                prefix_lens,
                scale2,
                use_fa3=use_fa3,
                fa3_cu_seqlens_q=fa3_cu_seqlens_q,
                fa3_max_seqlen_k=max_k,
                fa3_sched_meta=fa3_sched_meta,
                fa3_num_splits=fa3_num_splits,
            )

        h_n = hidden_states + residual
        return h_n.view(b_enc, block_size, cfg.hidden_size)

    def _run_layer_dual_stream_encoder(
        self,
        layer: Qwen3DecoderLayer,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions_both: torch.Tensor,
        b_com: int,
        block_size: int,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        scale2: float,
        *,
        use_fa3: bool,
        fa3_cu_seqlens_q: torch.Tensor | None,
        fa3_max_seqlen_k: int,
        fa3_sched_meta: torch.Tensor | None,
        fa3_num_splits: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single fused layer in [clean[:N]; noisy[N:]] sharing all 4 base weight reads."""
        n = b_com * block_size
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        fused_gated_lora_apply(
            hidden_states[n:], qkv[n:], attn.qkv_proj.lora_AG, attn.qkv_proj.lora_B, scale2
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(positions_both, q, k)

        # Zero-copy pre-allocated output buffer for [clean[:n]; noisy[n:]] (eliminates 31x torch.cat)
        attn_out = torch.empty((2 * n, attn.q_size), dtype=q.dtype, device=q.device)

        # 1) Clean attention FIRST: writes block m clean K/V to kv_cache before noisy reads it
        a_mod = attn.attn
        if (
            getattr(a_mod, "use_direct_call", False)
            and getattr(a_mod, "query_quant", None) is None
            and not getattr(a_mod, "calculate_kv_scales", False)
        ):
            q_c = q[:n].view(-1, a_mod.num_heads, a_mod.head_size)
            k_c = k[:n].view(-1, a_mod.num_kv_heads, a_mod.head_size)
            v_c = v[:n].view(-1, a_mod.num_kv_heads, a_mod.head_size_v)
            o_c = attn_out[:n].view(-1, a_mod.num_heads, a_mod.head_size_v)
            kv_dep = None
            if (
                not a_mod.attn_backend.forward_includes_kv_cache_update
                and a_mod.kv_sharing_target_layer_name is None
            ):
                kv_dep = unified_kv_cache_update(k_c, v_c, a_mod.layer_name)
            unified_attention_with_output(
                q_c, k_c, v_c, o_c, a_mod.layer_name, kv_cache_dummy_dep=kv_dep
            )
        else:
            attn_out[:n].copy_(a_mod(q[:n], k[:n], v[:n]))

        # 2) Noisy attention SECOND: reads kv_cache (including just-written block m) without writes
        q_n = q[n:].view(b_com, block_size, attn.num_heads, attn.head_dim)
        k_n = k[n:].view(b_com, block_size, attn.num_kv_heads, attn.head_dim)
        v_n = v[n:].reshape(b_com, block_size, attn.num_kv_heads, attn.head_dim)
        out_n = attn_out[n:].view(b_com, block_size, attn.num_heads, attn.head_dim)
        if use_fa3 and fa3_cu_seqlens_q is not None:
            diffar_noisy_enc_attn_fa3(
                q_n,
                k_n,
                v_n,
                kv_cache,
                block_table,
                prefix_lens,
                cu_seqlens_q=fa3_cu_seqlens_q,
                max_seqlen_k=fa3_max_seqlen_k,
                sm_scale=attn.scaling,
                scheduler_metadata=fa3_sched_meta,
                num_splits=fa3_num_splits,
                out=out_n,
            )
        else:
            diffar_noisy_enc_attn_triton(
                q_n, k_n, v_n, kv_cache, block_table, prefix_lens, sm_scale=attn.scaling, out=out_n
            )
        hidden_states, _ = attn.o_proj(attn_out)
        fused_gated_lora_apply(
            attn_out[n:], hidden_states[n:], attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
        )

        hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)

        mlp = layer.mlp
        gate_up, _ = mlp.gate_up_proj(hidden_states)
        fused_gated_lora_apply(
            hidden_states[n:], gate_up[n:], mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        fused_gated_lora_apply(
            act_out[n:], mlp_out[n:], mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
        )
        return mlp_out, residual

    def forward_clean_commit_and_noisy_enc_35l(
        self,
        clean_ids: torch.Tensor,
        clean_positions: torch.Tensor,
        noisy_ids: torch.Tensor,
        noisy_positions: torch.Tensor,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        *,
        kv_caches: list[torch.Tensor] | None = None,
        fa3_cu_seqlens_q: torch.Tensor | None = None,
        fa3_max_seqlen_k: int | None = None,
        fa3_sched_meta: torch.Tensor | None = None,
        fa3_num_splits: int = 0,
        force_triton: bool = False,
    ) -> torch.Tensor:
        """Fused Dual-Stream P1+P2 Block-Transition Pass (35L total base weight reads vs 66L).

        Active vLLM ForwardContext must cover clean stream [:N] across all 36 layers.
        Layers 0..30 run [clean[:N]; noisy[N:]] sharing base GEMM weights (LoRA strictly on [N:]),
        executing clean KV write before noisy read at every layer. Layers 31..35 run ONLY clean [:N]
        (short-circuiting L35 right after KV cache write). Returns noisy H_n [B_com, 16, 2560].
        """
        cfg = self.diffar_config
        b_com, block_size = noisy_ids.shape
        assert block_size == cfg.block_size
        n = b_com * block_size
        if b_com == 0:
            return torch.empty(
                (0, block_size, cfg.hidden_size),
                dtype=self.mask_embedding.dtype,
                device=noisy_ids.device,
            )

        kv0 = kv_caches[0] if kv_caches is not None else _resolve_layer_kv_cache(self.model.layers[0])
        use_fa3 = (not force_triton) and can_use_fa3_noisy_enc(
            kv0, block_size=block_size, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim
        )
        max_k = 0
        if use_fa3:
            if fa3_max_seqlen_k is None:
                max_k = int(prefix_lens.max().item())
                if max_k == 0:
                    use_fa3 = False
                else:
                    if fa3_cu_seqlens_q is None:
                        fa3_cu_seqlens_q = torch.arange(
                            0, (b_com + 1) * block_size, block_size, dtype=torch.int32, device=noisy_ids.device
                        )
                    if fa3_sched_meta is None:
                        fa3_sched_meta = compute_fa3_noisy_enc_scheduler_metadata(
                            batch_size=b_com,
                            block_size=block_size,
                            max_seqlen_k=max_k,
                            num_heads_q=cfg.num_attention_heads,
                            num_heads_kv=cfg.num_kv_heads,
                            head_dim=cfg.head_dim,
                            prefix_lens=prefix_lens,
                            qkv_dtype=kv0.dtype,
                            cu_seqlens_q=fa3_cu_seqlens_q,
                            num_splits=fa3_num_splits,
                        )
            else:
                max_k = int(fa3_max_seqlen_k)

        both_ids = torch.cat([clean_ids, noisy_ids.reshape(-1)], dim=0)
        hidden_states = self.embed_with_mask(both_ids)
        positions_both = torch.cat([clean_positions, noisy_positions.reshape(-1)], dim=0)
        residual: torch.Tensor | None = None
        scale2 = cfg.lora_scale2

        for i in range(cfg.num_encoder_layers):
            layer = self.model.layers[i]
            kv_cache_i = kv_caches[i] if kv_caches is not None else _resolve_layer_kv_cache(layer)
            hidden_states, residual = self._run_layer_dual_stream_encoder(
                layer,
                hidden_states,
                residual,
                positions_both,
                b_com,
                block_size,
                kv_cache_i,
                block_table,
                prefix_lens,
                scale2,
                use_fa3=use_fa3,
                fa3_cu_seqlens_q=fa3_cu_seqlens_q,
                fa3_max_seqlen_k=max_k,
                fa3_sched_meta=fa3_sched_meta,
                fa3_num_splits=fa3_num_splits,
            )

        assert residual is not None
        h_n = (hidden_states[n:] + residual[n:]).view(b_com, block_size, cfg.hidden_size)

        # Continue ONLY clean [:N] through layers 31..34 + L35 KV-write short-circuit
        c_hidden = hidden_states[:n].contiguous()
        c_residual = residual[:n].contiguous()
        last_idx = cfg.num_total_layers - 1
        for i in range(cfg.num_encoder_layers, last_idx):
            c_hidden, c_residual = self.model.layers[i](clean_positions, c_hidden, c_residual)

        last_layer = self.model.layers[last_idx]
        c_hidden, _ = last_layer.input_layernorm(c_hidden, c_residual)
        attn = last_layer.self_attn
        qkv, _ = attn.qkv_proj(c_hidden)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(clean_positions, q, k)
        _ = attn.attn(q, k, v)
        return h_n

    def forward_clean_commit_and_noisy_enc_31l_split(
        self,
        clean_ids: torch.Tensor,
        clean_positions: torch.Tensor,
        noisy_ids: torch.Tensor,
        noisy_positions: torch.Tensor,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        *,
        both_ids: torch.Tensor | None = None,
        positions_both: torch.Tensor | None = None,
        kv_caches: list[torch.Tensor] | None = None,
        fa3_cu_seqlens_q: torch.Tensor | None = None,
        fa3_max_seqlen_k: int | None = None,
        fa3_sched_meta: torch.Tensor | None = None,
        fa3_num_splits: int = 0,
        force_triton: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Opt-D Split Part 1: L0..L30 dual-stream encoder + clean L31.input_layernorm.

        Returns ``(h_n [B_com, S, H], c_norm31 [B_com, S, H], c_res31 [B_com, S, H])``.
        """
        cfg = self.diffar_config
        b_com, block_size = noisy_ids.shape
        assert block_size == cfg.block_size
        n = b_com * block_size
        hdim = cfg.hidden_size
        if b_com == 0:
            dtype, dev = self.mask_embedding.dtype, noisy_ids.device
            z = torch.empty((0, block_size, hdim), dtype=dtype, device=dev)
            return z, z, z

        kv0 = kv_caches[0] if kv_caches is not None else _resolve_layer_kv_cache(self.model.layers[0])
        use_fa3 = (not force_triton) and can_use_fa3_noisy_enc(
            kv0, block_size=block_size, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim
        )
        max_k = 0
        if use_fa3:
            if fa3_max_seqlen_k is None:
                max_k = int(prefix_lens.max().item())
                if max_k == 0:
                    use_fa3 = False
                else:
                    if fa3_cu_seqlens_q is None:
                        fa3_cu_seqlens_q = torch.arange(
                            0, (b_com + 1) * block_size, block_size, dtype=torch.int32, device=noisy_ids.device
                        )
                    if fa3_sched_meta is None:
                        fa3_sched_meta = compute_fa3_noisy_enc_scheduler_metadata(
                            batch_size=b_com,
                            block_size=block_size,
                            max_seqlen_k=max_k,
                            num_heads_q=cfg.num_attention_heads,
                            num_heads_kv=cfg.num_kv_heads,
                            head_dim=cfg.head_dim,
                            prefix_lens=prefix_lens,
                            qkv_dtype=kv0.dtype,
                            cu_seqlens_q=fa3_cu_seqlens_q,
                            num_splits=fa3_num_splits,
                        )
            else:
                max_k = int(fa3_max_seqlen_k)

        if both_ids is None:
            both_ids = torch.cat([clean_ids, noisy_ids.reshape(-1)], dim=0)
        if positions_both is None:
            positions_both = torch.cat([clean_positions, noisy_positions.reshape(-1)], dim=0)
        hidden_states = self.embed_with_mask(both_ids)
        residual: torch.Tensor | None = None
        scale2 = cfg.lora_scale2

        for i in range(cfg.num_encoder_layers):
            layer = self.model.layers[i]
            kv_cache_i = kv_caches[i] if kv_caches is not None else _resolve_layer_kv_cache(layer)
            hidden_states, residual = self._run_layer_dual_stream_encoder(
                layer,
                hidden_states,
                residual,
                positions_both,
                b_com,
                block_size,
                kv_cache_i,
                block_table,
                prefix_lens,
                scale2,
                use_fa3=use_fa3,
                fa3_cu_seqlens_q=fa3_cu_seqlens_q,
                fa3_max_seqlen_k=max_k,
                fa3_sched_meta=fa3_sched_meta,
                fa3_num_splits=fa3_num_splits,
            )

        assert residual is not None
        h_n = (hidden_states[n:] + residual[n:]).view(b_com, block_size, hdim)
        layer31 = self.model.layers[cfg.num_encoder_layers]
        c_norm31, c_res31 = layer31.input_layernorm(hidden_states[:n], residual[:n])
        return h_n, c_norm31.view(b_com, block_size, hdim), c_res31.view(b_com, block_size, hdim)

    def _apply_indexed_lora_inplace(
        self,
        x: torch.Tensor,
        base_out: torch.Tensor,
        noisy_idx: torch.Tensor,
        lora_ag: torch.Tensor,
        lora_b: torch.Tensor,
        scale2: float,
    ) -> None:
        """Apply Gated-LoRA strictly onto rows indexed by ``noisy_idx`` via ``index_add_``."""
        x_n = x.index_select(0, noisy_idx)
        ag = F.linear(x_n, lora_ag)
        gated_h = fused_gated_bottleneck(ag, scale2=scale2)
        delta = F.linear(gated_h, lora_b)
        base_out.index_add_(0, noisy_idx, delta)

    def _run_layer_mix_decoder_5l(
        self,
        layer: Qwen3DecoderLayer,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        positions_all: torch.Tensor,
        noisy_idx: torch.Tensor,
        scale2: float,
        *,
        skip_input_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single mixed-batch decoder layer (L31..L34) on ``[17*B_c; 1*B_o]``."""
        if not skip_input_norm:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        self._apply_indexed_lora_inplace(
            hidden_states, qkv, noisy_idx, attn.qkv_proj.lora_AG, attn.qkv_proj.lora_B, scale2
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(positions_all, q, k)

        attn_out = attn.attn(q, k, v)
        hidden_states, _ = attn.o_proj(attn_out)
        self._apply_indexed_lora_inplace(
            attn_out, hidden_states, noisy_idx, attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
        )

        hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)

        mlp = layer.mlp
        gate_up, _ = mlp.gate_up_proj(hidden_states)
        self._apply_indexed_lora_inplace(
            hidden_states, gate_up, noisy_idx, mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        self._apply_indexed_lora_inplace(
            act_out, mlp_out, noisy_idx, mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
        )
        return mlp_out, residual

    def forward_mix_5l(
        self,
        c_norm31: torch.Tensor,
        c_res31: torch.Tensor,
        h_in_all: torch.Tensor,
        prev_tok_all: torch.Tensor,
        prev_null_all: torch.Tensor,
        positions_all: torch.Tensor,
        noisy_idx: torch.Tensor,
        b_com: int,
        b_other: int,
        *,
        return_prev_emb: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Opt-D Split Part 2: Unified 5L decoder on ``[17*B_c; 1*B_o]`` (L35 early-exit on noisy_idx).

        Returns ``(h_dec_all [B_tot, H], logits_all [B_tot, V], prev_emb_all_or_None)``.
        """
        cfg = self.diffar_config
        block_size = cfg.block_size
        s1 = block_size + 1
        hdim = cfg.hidden_size
        n_com = b_com * s1
        n_tot = n_com + b_other
        scale2 = cfg.lora_scale2

        if return_prev_emb:
            u_all, prev_emb_all = self.fuse_hidden_with_emb(h_in_all, prev_tok_all, prev_null_all)
        else:
            u_all = self.fuse_hidden(h_in_all, prev_tok_all, prev_null_all)
            prev_emb_all = None

        layer31 = self.model.layers[cfg.num_encoder_layers]
        n_norm31 = layer31.input_layernorm(u_all)

        hidden_dec = torch.empty((n_tot, hdim), dtype=c_norm31.dtype, device=c_norm31.device)
        res_dec = torch.empty((n_tot, hdim), dtype=c_res31.dtype, device=c_res31.device)

        seg0_h = hidden_dec[:n_com].view(b_com, s1, hdim)
        seg0_h[:, :block_size, :] = c_norm31
        seg0_h[:, block_size, :] = n_norm31[:b_com]
        hidden_dec[n_com:] = n_norm31[b_com:]

        seg0_r = res_dec[:n_com].view(b_com, s1, hdim)
        seg0_r[:, :block_size, :] = c_res31
        seg0_r[:, block_size, :] = u_all[:b_com]
        res_dec[n_com:] = u_all[b_com:]

        last_idx = cfg.num_total_layers - 1
        for i in range(cfg.num_encoder_layers, last_idx):
            hidden_dec, res_dec = self._run_layer_mix_decoder_5l(
                self.model.layers[i],
                hidden_dec,
                res_dec,
                positions_all,
                noisy_idx,
                scale2,
                skip_input_norm=(i == cfg.num_encoder_layers),
            )

        last_layer = self.model.layers[last_idx]
        hidden_dec, res_dec = last_layer.input_layernorm(hidden_dec, res_dec)
        attn = last_layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_dec)
        self._apply_indexed_lora_inplace(
            hidden_dec, qkv, noisy_idx, attn.qkv_proj.lora_AG, attn.qkv_proj.lora_B, scale2
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(positions_all, q, k)
        attn_out = attn.attn(q, k, v)

        n_attn = attn_out.index_select(0, noisy_idx)
        n_res = res_dec.index_select(0, noisy_idx)
        n_hidden, _ = attn.o_proj(n_attn)
        n_hidden = fused_gated_lora_apply(
            n_attn, n_hidden, attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
        )
        n_hidden, n_res = last_layer.post_attention_layernorm(n_hidden, n_res)
        mlp = last_layer.mlp
        gate_up, _ = mlp.gate_up_proj(n_hidden)
        gate_up = fused_gated_lora_apply(
            n_hidden, gate_up, mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        mlp_out = fused_gated_lora_apply(
            act_out, mlp_out, mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
        )
        h_dec_all, _ = self.model.norm(mlp_out, n_res)
        logits_all = self.compute_logits(h_dec_all)
        assert logits_all is not None
        return h_dec_all, logits_all, prev_emb_all

    def _run_layer_dual_stream_decoder_17(
        self,
        layer: Qwen3DecoderLayer,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        dec_positions: torch.Tensor,
        b_com: int,
        block_size: int,
        scale2: float,
        *,
        skip_input_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single fused decoder layer (L31..L34) on [B_com, S+1, H] (S clean + 1 noisy[0]).

        Base GEMMs/norms/FA3 run once across all (S+1)*B_com tokens; Gated-LoRA mutates ONLY
        the strided noisy rows [:, S, :] zero-copy in-place.
        """
        s1 = block_size + 1
        if not skip_input_norm:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        fused_gated_lora_apply(
            hidden_states.view(b_com, s1, -1)[:, block_size, :],
            qkv.view(b_com, s1, -1)[:, block_size, :],
            attn.qkv_proj.lora_AG,
            attn.qkv_proj.lora_B,
            scale2,
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(dec_positions, q, k)

        attn_out = attn.attn(q, k, v)
        hidden_states, _ = attn.o_proj(attn_out)
        fused_gated_lora_apply(
            attn_out.view(b_com, s1, -1)[:, block_size, :],
            hidden_states.view(b_com, s1, -1)[:, block_size, :],
            attn.o_proj.lora_AG,
            attn.o_proj.lora_B,
            scale2,
        )

        hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)

        mlp = layer.mlp
        gate_up, _ = mlp.gate_up_proj(hidden_states)
        fused_gated_lora_apply(
            hidden_states.view(b_com, s1, -1)[:, block_size, :],
            gate_up.view(b_com, s1, -1)[:, block_size, :],
            mlp.gate_up_proj.lora_AG,
            mlp.gate_up_proj.lora_B,
            scale2,
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        fused_gated_lora_apply(
            act_out.view(b_com, s1, -1)[:, block_size, :],
            mlp_out.view(b_com, s1, -1)[:, block_size, :],
            mlp.down_proj.lora_AG,
            mlp.down_proj.lora_B,
            scale2,
        )
        return mlp_out, residual

    def forward_clean_commit_noisy_enc_and_p4_36l(
        self,
        clean_ids: torch.Tensor,
        clean_positions: torch.Tensor,
        noisy_ids: torch.Tensor,
        noisy_positions: torch.Tensor,
        dec_positions: torch.Tensor,
        prev_tok: torch.Tensor,
        prev_null: torch.Tensor,
        block_table: torch.Tensor,
        prefix_lens: torch.Tensor,
        *,
        both_ids: torch.Tensor | None = None,
        positions_both: torch.Tensor | None = None,
        kv_caches: list[torch.Tensor] | None = None,
        fa3_cu_seqlens_q: torch.Tensor | None = None,
        fa3_max_seqlen_k: int | None = None,
        fa3_sched_meta: torch.Tensor | None = None,
        fa3_num_splits: int = 0,
        force_triton: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused 36L Block-Transition Pass: P1 (clean commit) + P2 (noisy enc) + P4[0] (offset=0).

        Active vLLM ForwardContext must bind:
        - L0..L30: Q=S clean metadata (clean_slots, p1_seq_lens, bt[:, :base_bt_cols])
        - L31..L35: Q=S+1 interleaved [c_0..c_{S-1}, n_0] metadata (dec_slots, p1_seq_lens+1, bt_dec)

        Returns ``(h_n [B_com, S, H], h_dec_0 [B_com, H], logits_0 [B_com, V])``.
        """
        cfg = self.diffar_config
        b_com, block_size = noisy_ids.shape
        assert block_size == cfg.block_size
        n = b_com * block_size
        if b_com == 0:
            dtype = self.mask_embedding.dtype
            dev = noisy_ids.device
            return (
                torch.empty((0, block_size, cfg.hidden_size), dtype=dtype, device=dev),
                torch.empty((0, cfg.hidden_size), dtype=dtype, device=dev),
                torch.empty((0, cfg.padded_vocab_size), dtype=dtype, device=dev),
            )

        kv0 = kv_caches[0] if kv_caches is not None else _resolve_layer_kv_cache(self.model.layers[0])
        use_fa3 = (not force_triton) and can_use_fa3_noisy_enc(
            kv0, block_size=block_size, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim
        )
        max_k = 0
        if use_fa3:
            if fa3_max_seqlen_k is None:
                max_k = int(prefix_lens.max().item())
                if max_k == 0:
                    use_fa3 = False
                else:
                    if fa3_cu_seqlens_q is None:
                        fa3_cu_seqlens_q = torch.arange(
                            0, (b_com + 1) * block_size, block_size, dtype=torch.int32, device=noisy_ids.device
                        )
                    if fa3_sched_meta is None:
                        fa3_sched_meta = compute_fa3_noisy_enc_scheduler_metadata(
                            batch_size=b_com,
                            block_size=block_size,
                            max_seqlen_k=max_k,
                            num_heads_q=cfg.num_attention_heads,
                            num_heads_kv=cfg.num_kv_heads,
                            head_dim=cfg.head_dim,
                            prefix_lens=prefix_lens,
                            qkv_dtype=kv0.dtype,
                            cu_seqlens_q=fa3_cu_seqlens_q,
                            num_splits=fa3_num_splits,
                        )
            else:
                max_k = int(fa3_max_seqlen_k)

        if both_ids is None:
            both_ids = torch.cat([clean_ids, noisy_ids.reshape(-1)], dim=0)
        if positions_both is None:
            positions_both = torch.cat([clean_positions, noisy_positions.reshape(-1)], dim=0)
        hidden_states = self.embed_with_mask(both_ids)
        residual: torch.Tensor | None = None
        scale2 = cfg.lora_scale2

        # Layers 0..30: Dual-stream encoder [clean[:n]; noisy[n:]]
        for i in range(cfg.num_encoder_layers):
            layer = self.model.layers[i]
            kv_cache_i = kv_caches[i] if kv_caches is not None else _resolve_layer_kv_cache(layer)
            hidden_states, residual = self._run_layer_dual_stream_encoder(
                layer,
                hidden_states,
                residual,
                positions_both,
                b_com,
                block_size,
                kv_cache_i,
                block_table,
                prefix_lens,
                scale2,
                use_fa3=use_fa3,
                fa3_cu_seqlens_q=fa3_cu_seqlens_q,
                fa3_max_seqlen_k=max_k,
                fa3_sched_meta=fa3_sched_meta,
                fa3_num_splits=fa3_num_splits,
            )

        assert residual is not None
        h_n = (hidden_states[n:] + residual[n:]).view(b_com, block_size, cfg.hidden_size)
        c_hidden_30 = hidden_states[:n]
        c_residual_30 = residual[:n]

        # Fuse first noisy token (offset = 0) and run L31 input_layernorm SEPARATELY for 0-ULP parity
        u_fused_0 = self.fuse_hidden(h_n[:, 0, :], prev_tok, prev_null)
        layer31 = self.model.layers[cfg.num_encoder_layers]
        c_norm31, c_res31 = layer31.input_layernorm(c_hidden_30, c_residual_30)
        n_norm31 = layer31.input_layernorm(u_fused_0)

        s1 = block_size + 1
        hdim = cfg.hidden_size
        dec_hidden = torch.empty((b_com, s1, hdim), dtype=c_norm31.dtype, device=c_norm31.device)
        dec_hidden[:, :block_size, :] = c_norm31.view(b_com, block_size, hdim)
        dec_hidden[:, block_size, :] = n_norm31
        dec_residual = torch.empty((b_com, s1, hdim), dtype=c_res31.dtype, device=c_res31.device)
        dec_residual[:, :block_size, :] = c_res31.view(b_com, block_size, hdim)
        dec_residual[:, block_size, :] = u_fused_0

        hidden_dec = dec_hidden.view(b_com * s1, hdim)
        res_dec = dec_residual.view(b_com * s1, hdim)

        # Layers 31..34: Fused Q=17 causal decoder (clean KV write + noisy[0] decode sharing weights & prefix KV)
        last_idx = cfg.num_total_layers - 1
        for i in range(cfg.num_encoder_layers, last_idx):
            hidden_dec, res_dec = self._run_layer_dual_stream_decoder_17(
                self.model.layers[i],
                hidden_dec,
                res_dec,
                dec_positions,
                b_com,
                block_size,
                scale2,
                skip_input_norm=(i == cfg.num_encoder_layers),
            )

        # Layer 35: Clean KV-only early-exit (slice [:, S, :] right after attn.attn!)
        last_layer = self.model.layers[last_idx]
        hidden_dec, res_dec = last_layer.input_layernorm(hidden_dec, res_dec)
        attn = last_layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_dec)
        fused_gated_lora_apply(
            hidden_dec.view(b_com, s1, -1)[:, block_size, :],
            qkv.view(b_com, s1, -1)[:, block_size, :],
            attn.qkv_proj.lora_AG,
            attn.qkv_proj.lora_B,
            scale2,
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(dec_positions, q, k)
        attn_out = attn.attn(q, k, v)

        n_attn = attn_out.view(b_com, s1, attn.q_size)[:, block_size, :].contiguous()
        n_res = res_dec.view(b_com, s1, hdim)[:, block_size, :].contiguous()
        n_hidden, _ = attn.o_proj(n_attn)
        n_hidden = fused_gated_lora_apply(
            n_attn, n_hidden, attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
        )
        n_hidden, n_res = last_layer.post_attention_layernorm(n_hidden, n_res)
        mlp = last_layer.mlp
        gate_up, _ = mlp.gate_up_proj(n_hidden)
        gate_up = fused_gated_lora_apply(
            n_hidden, gate_up, mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        mlp_out = fused_gated_lora_apply(
            act_out, mlp_out, mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
        )
        h_dec_0, _ = self.model.norm(mlp_out, n_res)
        logits_0 = self.compute_logits(h_dec_0)
        assert logits_0 is not None
        return h_n, h_dec_0, logits_0

    def _run_layer_decoder_lora(
        self,
        layer: Qwen3DecoderLayer,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        scale2: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)

        attn = layer.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        qkv = fused_gated_lora_apply(
            hidden_states, qkv, attn.qkv_proj.lora_AG, attn.qkv_proj.lora_B, scale2
        )
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
        q, k = attn.rotary_emb(positions, q, k)

        attn_out = attn.attn(q, k, v)
        hidden_states, _ = attn.o_proj(attn_out)
        hidden_states = fused_gated_lora_apply(
            attn_out, hidden_states, attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
        )

        hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)

        mlp = layer.mlp
        gate_up, _ = mlp.gate_up_proj(hidden_states)
        gate_up = fused_gated_lora_apply(
            hidden_states, gate_up, mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
        )
        act_out = mlp.act_fn(gate_up)
        mlp_out, _ = mlp.down_proj(act_out)
        mlp_out = fused_gated_lora_apply(
            act_out, mlp_out, mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
        )
        return mlp_out, residual

    def forward_decoder_5l(
        self,
        fused_hidden: torch.Tensor,
        positions: torch.Tensor,
        *,
        return_logits: bool = True,
        kv_only: bool = False,
        target_tok_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Phase 3 & 4: 5L Causal Decoder (layers 31..35, lora=on, active vLLM ForwardContext).

        - When ``kv_only=True``, short-circuits layer 35 right after KV cache write.
        - When ``target_tok_indices`` is provided (and not ``kv_only``), slices ONLY those rows
          right after L35 ``attn.attn(q, k, v)`` before o_proj + MLP + final_norm (0-ULP parity).
        """
        cfg = self.diffar_config
        hidden_states = fused_hidden
        residual: torch.Tensor | None = None
        scale2 = cfg.lora_scale2

        if kv_only or target_tok_indices is not None:
            last_idx = cfg.num_total_layers - 1
            for i in range(cfg.num_encoder_layers, last_idx):
                layer = self.model.layers[i]
                hidden_states, residual = self._run_layer_decoder_lora(
                    layer, hidden_states, residual, positions, scale2
                )
            last_layer = self.model.layers[last_idx]
            if residual is None:
                residual = hidden_states
                hidden_states = last_layer.input_layernorm(hidden_states)
            else:
                hidden_states, residual = last_layer.input_layernorm(hidden_states, residual)
            attn = last_layer.self_attn
            qkv, _ = attn.qkv_proj(hidden_states)
            qkv = fused_gated_lora_apply(
                hidden_states, qkv, attn.qkv_proj.lora_AG, attn.qkv_proj.lora_B, scale2
            )
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim)).view(q.shape)
            k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(k.shape)
            q, k = attn.rotary_emb(positions, q, k)
            attn_out = attn.attn(q, k, v)
            if kv_only:
                return None
            assert target_tok_indices is not None
            t_attn = attn_out[target_tok_indices]
            t_res = residual[target_tok_indices]
            t_hidden, _ = attn.o_proj(t_attn)
            t_hidden = fused_gated_lora_apply(
                t_attn, t_hidden, attn.o_proj.lora_AG, attn.o_proj.lora_B, scale2
            )
            t_hidden, t_res = last_layer.post_attention_layernorm(t_hidden, t_res)
            mlp = last_layer.mlp
            gate_up, _ = mlp.gate_up_proj(t_hidden)
            gate_up = fused_gated_lora_apply(
                t_hidden, gate_up, mlp.gate_up_proj.lora_AG, mlp.gate_up_proj.lora_B, scale2
            )
            act_out = mlp.act_fn(gate_up)
            mlp_out, _ = mlp.down_proj(act_out)
            mlp_out = fused_gated_lora_apply(
                act_out, mlp_out, mlp.down_proj.lora_AG, mlp.down_proj.lora_B, scale2
            )
            t_hidden, _ = self.model.norm(mlp_out, t_res)
            if return_logits:
                logits = self.compute_logits(t_hidden)
                assert logits is not None
                return logits
            return t_hidden

        for i in range(cfg.num_encoder_layers, cfg.num_total_layers):
            layer = self.model.layers[i]
            hidden_states, residual = self._run_layer_decoder_lora(
                layer, hidden_states, residual, positions, scale2
            )

        hidden_states, _ = self.model.norm(hidden_states, residual)
        if return_logits:
            logits = self.compute_logits(hidden_states)
            assert logits is not None
            return logits
        return hidden_states

    def forward_decoder_5l_with_hidden(
        self,
        fused_hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """5L Causal Decoder returning ``(post_norm_hidden, logits)`` for refresh head scoring."""
        cfg = self.diffar_config
        hidden_states = fused_hidden
        residual: torch.Tensor | None = None
        scale2 = cfg.lora_scale2
        for i in range(cfg.num_encoder_layers, cfg.num_total_layers):
            layer = self.model.layers[i]
            hidden_states, residual = self._run_layer_decoder_lora(
                layer, hidden_states, residual, positions, scale2
            )
        hidden_states, _ = self.model.norm(hidden_states, residual)
        logits = self.compute_logits(hidden_states)
        assert logits is not None
        return hidden_states, logits
