"""DiffAR v1.2 shared-pool CUDAGraphs (Wave 2: P4, Opt-B2 36L P234, P2, 36L P124, Opt-D Mix5L)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger

from .config import ENV_CUDAGRAPH_SIZES, DiffARServeConfig
from .kernels import (
    _TRITON_LORA_B_MAX_M,
    _TRITON_LORA_B_SUPPORTED_DOUTS,
    can_use_fa3_noisy_enc,
    diffar_noisy_enc_attn_triton,
    diffar_self16_merge_lse_triton,
    fused_gated_bottleneck,
    fused_gated_lora_b_add_triton,
    fused_logit_entropy_top2_triton,
    fused_prev_emb_rmsnorm,
)
from .model import DiffARQwen3ForCausalLM
from .state import build_phase_attn_metadata, compute_fa3_num_splits

logger = init_logger(__name__)

try:
    from vllm.v1.attention.backends.fa_utils import (
        get_flash_attn_version as _get_fa_version,
        get_scheduler_metadata as _fa_get_sched_meta,
        is_flash_attn_varlen_func_available as _fa_varlen_available,
    )
except Exception:  # pragma: no cover
    _get_fa_version = None
    _fa_get_sched_meta = None
    _fa_varlen_available = None


def _has_fa3_aot() -> bool:
    return (
        _fa_get_sched_meta is not None
        and _get_fa_version is not None
        and _fa_varlen_available is not None
        and _fa_varlen_available()
        and _get_fa_version() == 3
    )


def _align16(n: int) -> int:
    return (n + 15) & ~15


def p4_pack_layout(
    max_num_reqs: int,
    *,
    adaptive_enabled: bool,
    use_refresh_head: bool,
) -> tuple[dict[str, tuple[int, int, torch.dtype]], int]:
    """Compute 16B-aligned byte layout for single-copy packed P4 H2D metadata."""
    m = int(max_num_reqs)
    fields: list[tuple[str, torch.dtype, int]] = [
        ("req_slots", torch.int64, 8),
        ("offsets", torch.int64, 8),
        ("prev_tok", torch.int64, 8),
        ("positions", torch.int64, 8),
        ("slot_mapping", torch.int64, 8),
    ]
    if adaptive_enabled:
        fields.append(("ages", torch.int64, 8))
    if use_refresh_head:
        fields.append(("blk_refs", torch.int64, 8))
    fields.append(("seq_lens", torch.int32, 4))
    fields.append(("prev_null", torch.bool, 1))
    if adaptive_enabled:
        fields.append(("eligible", torch.bool, 1))
    layout: dict[str, tuple[int, int, torch.dtype]] = {}
    off = 0
    for name, dt, itemsize in fields:
        nbytes = m * itemsize
        layout[name] = (off, off + nbytes, dt)
        off += _align16(nbytes)
    return layout, off


def make_p4_pack_views(
    raw_buf: torch.Tensor,
    layout: dict[str, tuple[int, int, torch.dtype]],
    *,
    length: int | None = None,
) -> dict[str, torch.Tensor]:
    views: dict[str, torch.Tensor] = {}
    for name, (start, end, dt) in layout.items():
        t = raw_buf[start:end].view(dt)
        views[name] = t if length is None else t[:length]
    return views


@dataclass
class Decode5LCUDAGraph:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    req_slots: torch.Tensor
    offsets: torch.Tensor
    prev_tok: torch.Tensor
    prev_null: torch.Tensor
    positions: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    sched_meta: torch.Tensor | None
    num_splits: int
    attn_meta: dict[str, Any]
    logits_out: torch.Tensor
    meta_raw: torch.Tensor | None = None
    # P0-1: In-graph adaptive scoring inputs/output (None when adaptive_mode == "off")
    ages: torch.Tensor | None = None
    blk_refs: torch.Tensor | None = None
    eligible: torch.Tensor | None = None
    trig_mask_out: torch.Tensor | None = None


@dataclass
class Rebuild5LCUDAGraph:
    q_reb: int
    batch_size: int
    graph: torch.cuda.CUDAGraph
    req_slots: torch.Tensor
    prev_tok: torch.Tensor
    prev_null: torch.Tensor
    positions: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    sched_meta: torch.Tensor | None
    num_splits: int
    attn_meta: dict[str, Any]
    # P0-2 + Opt-A: Fused P3r+P4r fields with L35 post-attn target-only early-exit
    fused_decode: bool = False
    target_offs: torch.Tensor | None = None
    arange_b: torch.Tensor | None = None
    arange_b_q: torch.Tensor | None = None
    target_tok_indices: torch.Tensor | None = None
    logits_out: torch.Tensor | None = None


@dataclass
class NoisyEnc31LCUDAGraph:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    noisy_ids: torch.Tensor
    positions: torch.Tensor
    req_slots: torch.Tensor
    prefix_lens: torch.Tensor
    block_table: torch.Tensor
    cu_seqlens_q: torch.Tensor
    sched_meta: torch.Tensor | None
    num_splits: int


@dataclass
class CleanCommitNoisyEnc35LCUDAGraph:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    clean_ids: torch.Tensor
    clean_positions: torch.Tensor
    clean_slots: torch.Tensor
    noisy_ids: torch.Tensor
    noisy_positions: torch.Tensor
    req_slots: torch.Tensor
    p1_seq_lens: torch.Tensor
    p2_prefix_lens: torch.Tensor
    block_table: torch.Tensor
    p1_qsl: torch.Tensor
    p2_cu_seqlens_q: torch.Tensor
    p1_sched_meta: torch.Tensor | None
    p2_sched_meta: torch.Tensor | None
    p1_num_splits: int
    p2_num_splits: int
    attn_meta: dict[str, Any]
    # Wave 1: Fused 36L P1+P2+P4[0] fields
    both_ids: torch.Tensor | None = None
    positions_both: torch.Tensor | None = None
    dec_positions: torch.Tensor | None = None
    dec_slots: torch.Tensor | None = None
    prev_tok: torch.Tensor | None = None
    prev_null: torch.Tensor | None = None
    bt_dec: torch.Tensor | None = None
    dec_seq_lens: torch.Tensor | None = None
    dec_qsl: torch.Tensor | None = None
    dec_sched_meta: torch.Tensor | None = None
    dec_num_splits: int = 1
    logits_out: torch.Tensor | None = None


@dataclass
class MidBlockRefresh36LCUDAGraph:
    """Opt-B2: Fused 36L P2 + P3r + P4r mid-block refresh CUDAGraph."""

    q_reb: int
    batch_size: int
    graph: torch.cuda.CUDAGraph
    req_slots: torch.Tensor
    noisy_ids: torch.Tensor
    positions_16: torch.Tensor
    p2_prefix_lens: torch.Tensor
    prev_tok: torch.Tensor
    prev_null: torch.Tensor
    slot_mapping: torch.Tensor
    p3_seq_lens: torch.Tensor
    target_offs: torch.Tensor
    bt_full: torch.Tensor
    p2_cu_q: torch.Tensor
    p3_qsl: torch.Tensor
    p2_sched_meta: torch.Tensor | None
    p3_sched_meta: torch.Tensor | None
    p2_num_splits: int
    p3_num_splits: int
    attn_meta_dec: dict[str, Any]
    logits_out: torch.Tensor
    # Keep static in-graph buffers alive (prevent GC/caching-allocator reuse!)
    pos_q_buf: torch.Tensor | None = None
    base_q: torch.Tensor | None = None
    target_tok_indices: torch.Tensor | None = None


@dataclass
class CleanCommitEnc31LCUDAGraph:
    """Opt-D Split Part 1: L0..L30 dual-stream encoder + clean L31.input_layernorm."""

    batch_size: int
    graph: torch.cuda.CUDAGraph
    clean_ids: torch.Tensor
    clean_positions: torch.Tensor
    clean_slots: torch.Tensor
    noisy_ids: torch.Tensor
    noisy_positions: torch.Tensor
    both_ids: torch.Tensor
    positions_both: torch.Tensor
    req_slots: torch.Tensor
    p1_seq_lens: torch.Tensor
    p2_prefix_lens: torch.Tensor
    block_table: torch.Tensor
    p1_qsl: torch.Tensor
    p2_cu_seqlens_q: torch.Tensor
    p1_sched_meta: torch.Tensor | None
    p2_sched_meta: torch.Tensor | None
    p1_num_splits: int
    p2_num_splits: int
    attn_meta: dict[str, Any]


@dataclass
class Mix5LCUDAGraph:
    """Opt-D Split Part 2: Unified 5L decoder on [17*B_c; 1*B_o]."""

    b_com_pad: int
    b_other_pad: int
    graph: torch.cuda.CUDAGraph
    req_slots_all: torch.Tensor
    offsets_all: torch.Tensor
    prev_tok_all: torch.Tensor
    prev_null_all: torch.Tensor
    positions_all: torch.Tensor
    slot_mapping_all: torch.Tensor
    seq_lens_all: torch.Tensor
    qsl_all: torch.Tensor
    block_table: torch.Tensor
    sched_meta: torch.Tensor | None
    num_splits: int
    attn_meta: dict[str, Any]
    logits_all_out: torch.Tensor
    # Keep static noisy_idx alive (prevent GC/caching-allocator reuse!)
    noisy_idx: torch.Tensor | None = None
    ages_oth: torch.Tensor | None = None
    blk_refs_oth: torch.Tensor | None = None
    eligible_oth: torch.Tensor | None = None
    trig_oth_out: torch.Tensor | None = None


class DiffARCUDAGraphManager:
    """Manages Triton kernel pre-warming and shared-pool P4/P234/P2/P124/Mix5L CUDAGraphs."""

    def __init__(self, runner: Any, model: DiffARQwen3ForCausalLM) -> None:
        self.runner = runner
        self.model = model
        self.cfg: DiffARServeConfig = model.diffar_config
        self.device: torch.device = runner.device
        self.dtype: torch.dtype = model.mask_embedding.dtype
        self.max_num_reqs: int = int(runner.max_num_reqs)
        self.max_model_len: int = int(runner.max_model_len)
        S = self.cfg.block_size
        self.aligned_max_seq_len: int = ((self.max_model_len + S - 1) // S) * S
        self.use_fa3_aot: bool = False
        self.kv_dtype: torch.dtype = self.dtype

        self.graphs: dict[int, Decode5LCUDAGraph] = {}
        self.sizes: list[int] = []
        self.p2_graphs: dict[int, NoisyEnc31LCUDAGraph] = {}
        self.p2_sizes: list[int] = []
        self.p12_graphs: dict[int, CleanCommitNoisyEnc35LCUDAGraph] = {}
        self.p12_sizes: list[int] = []
        self.p1_graphs = self.p12_graphs
        # Opt-B2: Fused 36L mid-block refresh graphs (replaces p3_graphs)
        self.p234_graphs: dict[tuple[int, int], MidBlockRefresh36LCUDAGraph] = {}
        self.p234_sizes: list[int] = []
        adaptive_enabled = self.cfg.adaptive_mode != "off"
        if adaptive_enabled or self.cfg.stride_k < 8:
            self.p234_q_buckets: tuple[int, ...] = (5, 9, 13, 16)
        elif self.cfg.stride_k < S:
            self.p234_q_buckets = (9, 16)
        else:
            self.p234_q_buckets = ()
        # Opt-D: Cross-request mixed-batch L31..L35 piggybacking graphs
        self.p12_enc31_graphs: dict[int, CleanCommitEnc31LCUDAGraph] = {}
        self.p14_mix5l_graphs: dict[tuple[int, int], Mix5LCUDAGraph] = {}
        self.mix5l_b_com_sizes: list[int] = []
        self.mix5l_b_other_sizes: list[int] = []
        self.mix5l_max_total: int = min(self.max_num_reqs, 64)
        self._p4_layout, self._p4_raw_bytes = p4_pack_layout(
            self.max_num_reqs,
            adaptive_enabled=adaptive_enabled,
            use_refresh_head=(self.cfg.adaptive_mode == "refresh_head"),
        )
        self._pool: Any = None
        self.warmed_up: bool = False

    def clear(self) -> None:
        self.graphs.clear()
        self.sizes.clear()
        self.p2_graphs.clear()
        self.p2_sizes.clear()
        self.p12_graphs.clear()
        self.p12_sizes.clear()
        self.p234_graphs.clear()
        self.p234_sizes.clear()
        self.p12_enc31_graphs.clear()
        self.p14_mix5l_graphs.clear()
        self.mix5l_b_com_sizes.clear()
        self.mix5l_b_other_sizes.clear()
        self.warmed_up = False

    def _compute_fa3_sched(
        self,
        batch_size: int,
        max_seqlen_q: int,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        causal: bool,
        num_splits: int,
        *,
        max_seqlen_k: int | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        return _fa_get_sched_meta(
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=self.max_model_len if max_seqlen_k is None else max_seqlen_k,
            num_heads_q=cfg.num_attention_heads,
            num_heads_kv=cfg.num_kv_heads,
            headdim=cfg.head_dim,
            cache_seqlens=cache_seqlens,
            qkv_dtype=self.kv_dtype,
            cu_seqlens_q=cu_seqlens_q,
            page_size=cfg.block_size,
            causal=causal,
            window_size=(-1, -1),
            num_splits=num_splits,
        )

    def _refresh_fa3_sched(
        self,
        dst: torch.Tensor,
        batch_size: int,
        max_seqlen_q: int,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        causal: bool,
        num_splits: int,
        *,
        max_seqlen_k: int | None = None,
    ) -> None:
        meta = self._compute_fa3_sched(
            batch_size,
            max_seqlen_q,
            cache_seqlens,
            cu_seqlens_q,
            causal,
            num_splits,
            max_seqlen_k=max_seqlen_k,
        )
        n = int(meta.shape[0])
        dst[:n].copy_(meta)
        if n < dst.shape[0]:
            dst[n:].zero_()

    def _warmup_triton_kernels(self, q_partial_buf: torch.Tensor | None = None) -> None:
        """Pre-warm all Triton kernels & stride specializations before vLLM jit_monitor activates."""
        if q_partial_buf is None:
            q_partial_buf = getattr(self, "_q_partial_buf_warm", None)
        cfg = self.cfg
        with torch.inference_mode():
            # Opt-E1: Warm both STORE_PREV_EMB in {False, True} once at n_rows=2 (0 JIT warnings!)
            pt_w = torch.zeros((2,), dtype=torch.long, device=self.device)
            pn_w = torch.ones((2,), dtype=torch.bool, device=self.device)
            for ret_emb in (False, True):
                _ = fused_prev_emb_rmsnorm(
                    pt_w,
                    pn_w,
                    self.model.model.embed_tokens.weight,
                    self.model.mask_embedding,
                    self.model.fuse_null_emb,
                    self.model.fuse_norm_weight,
                    eps=cfg.rms_norm_eps,
                    mask_token_id=cfg.mask_token_id,
                    return_prev_emb=ret_emb,
                )

            # Opt-E2: Warm all m_rows specialization classes x D_OUT (contiguous + stride17)
            if _TRITON_LORA_B_MAX_M > 0:
                warm_ms = tuple(m for m in (1, 5, 16, 17, 32) if m <= _TRITON_LORA_B_MAX_M)
                for d_out in _TRITON_LORA_B_SUPPORTED_DOUTS:
                    w_b = torch.zeros((d_out, cfg.lora_rank), dtype=self.dtype, device=self.device)
                    for m_w in warm_ms:
                        ag_w = torch.zeros((m_w, 2 * cfg.lora_rank), dtype=self.dtype, device=self.device)
                        base_c = torch.zeros((m_w, d_out), dtype=self.dtype, device=self.device)
                        fused_gated_lora_b_add_triton(ag_w, w_b, base_c, scale2=cfg.lora_scale2)

            for n_rows in (1, 2, 4, 5, 8, 9, 13, 16, 17, 32, 64, 128):
                ag = torch.zeros((n_rows, 2 * cfg.lora_rank), dtype=self.dtype, device=self.device)
                _ = fused_gated_bottleneck(ag, scale2=cfg.lora_scale2)

            q1 = torch.zeros(
                (1, cfg.block_size, cfg.num_attention_heads, cfg.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            kv1 = torch.zeros(
                (1, cfg.block_size, cfg.num_kv_heads, cfg.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            pl1 = torch.zeros((1,), dtype=torch.int32, device=self.device)
            for bt_cols in (1, 2):
                bt = torch.zeros((1, bt_cols), dtype=torch.int32, device=self.device)
                _ = diffar_noisy_enc_attn_triton(
                    q1, kv1, kv1, self.runner.kv_caches[0], bt, pl1, sm_scale=cfg.head_dim**-0.5
                )

            for b_w in (1, 8):
                qw = torch.zeros(
                    (b_w, cfg.block_size, cfg.num_attention_heads, cfg.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                kvw = torch.zeros(
                    (b_w, cfg.block_size, cfg.num_kv_heads, cfg.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                po = torch.zeros(
                    (b_w * cfg.block_size, cfg.num_attention_heads, cfg.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                plse = torch.full(
                    (cfg.num_attention_heads, b_w * cfg.block_size),
                    float("-inf"),
                    dtype=torch.float32,
                    device=self.device,
                )
                _ = diffar_self16_merge_lse_triton(
                    qw, kvw, kvw, po, plse, sm_scale=cfg.head_dim**-0.5
                )

            # Pre-warm fused entropy+top2 Triton kernels across all bucket sizes & strides
            warm_cap = max(64, self.max_num_reqs)
            warm_partial = (
                q_partial_buf
                if q_partial_buf is not None and q_partial_buf.shape[0] >= 16
                else torch.empty((warm_cap, 16, 5), dtype=torch.float32, device=self.device)
            )
            warm_batches = (1, 8, 16, 64, 128) if warm_partial.shape[0] >= 128 else ((1, 8, 16, 64) if warm_partial.shape[0] >= 64 else (1, 8, 16))
            for b_e in warm_batches:
                if b_e > warm_partial.shape[0]:
                    continue
                dummy_logits = torch.zeros(
                    (b_e, cfg.padded_vocab_size), dtype=self.dtype, device=self.device
                )
                _ = fused_logit_entropy_top2_triton(
                    dummy_logits, valid_vocab_size=cfg.valid_vocab_size, _partial_buf=warm_partial
                )
            for b_e in (1, 16):
                dummy_logits = torch.zeros(
                    (b_e, cfg.padded_vocab_size), dtype=self.dtype, device=self.device
                )
                _ = fused_logit_entropy_top2_triton(
                    dummy_logits, valid_vocab_size=cfg.valid_vocab_size
                )
            torch.cuda.synchronize()

    def warmup_and_capture(
        self,
        *,
        num_gpu_blocks: int,
        dec_bt_cols: int,
        layer_names_all: list[str],
        layer_names_dec: list[str],
        attn_builder: Any,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
        last_h_dec_buf: torch.Tensor | None = None,
        last_q_stats_buf: torch.Tensor | None = None,
        q_partial_buf: torch.Tensor | None = None,
        c_norm31_buf: torch.Tensor | None = None,
        c_res31_buf: torch.Tensor | None = None,
    ) -> int:
        """Warm up Triton kernels and capture shared-pool P4, P234, P2, P124, and Mix5L CUDAGraphs."""
        if num_gpu_blocks <= 0 or self.warmed_up:
            return 0

        ir_priority = self.runner.vllm_config.kernel_config.ir_op_priority
        self._q_partial_buf_warm = q_partial_buf
        with ir_priority.set_priority():
            self._warmup_triton_kernels()

        self.warmed_up = True
        if not self.cfg.enable_cudagraph:
            logger.info("[diffar_vllm] CUDAGraphs disabled by config (Triton warmed).")
            return 0

        kv0 = self.runner.kv_caches[0]
        self.kv_dtype = kv0.dtype
        self.use_fa3_aot = _has_fa3_aot() and can_use_fa3_noisy_enc(
            kv0,
            block_size=self.cfg.block_size,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim,
        )

        all_sizes = sorted({b for b in self.cfg.cudagraph_sizes if 1 <= b <= self.max_num_reqs}) or [1]
        if self.max_num_reqs > max(all_sizes):
            logger.warning(
                "[diffar_vllm] max_num_reqs (%d) exceeds max(cudagraph_sizes) (%d); "
                "batches with B > %d will fall back to eager execution. "
                "Set %s to include larger buckets if desired.",
                self.max_num_reqs,
                max(all_sizes),
                max(all_sizes),
                ENV_CUDAGRAPH_SIZES,
            )

        adaptive_mode = self.cfg.adaptive_mode
        adaptive_enabled = adaptive_mode != "off"
        capture_p234 = bool(self.p234_q_buckets)
        capture_mix = (
            self.max_num_reqs >= 2
            and c_norm31_buf is not None
            and c_res31_buf is not None
        )
        mix_max = min(self.max_num_reqs, 64)
        mix_candidates = [b for b in (1, 2, 4, 8, 16, 32) if b < mix_max]
        mix_pairs: list[tuple[int, int]] = []
        if capture_mix:
            for bc in reversed(mix_candidates):
                for bo in reversed(mix_candidates):
                    if bc + bo <= mix_max:
                        mix_pairs.append((bc, bo))
        mix_bc_sizes = sorted({bc for bc, _ in mix_pairs})
        mix_bo_sizes = sorted({bo for _, bo in mix_pairs})

        self.graphs.clear()
        self.sizes = all_sizes
        self.p2_graphs.clear()
        self.p2_sizes = all_sizes
        self.p12_graphs.clear()
        self.p12_sizes = all_sizes
        self.p234_graphs.clear()
        self.p234_sizes = all_sizes if capture_p234 else []
        self.p12_enc31_graphs.clear()
        self.p14_mix5l_graphs.clear()
        self.mix5l_b_com_sizes = mix_bc_sizes
        self.mix5l_b_other_sizes = mix_bo_sizes
        self.mix5l_max_total = mix_max
        self._pool = torch.cuda.graph_pool_handle()
        base_bt_cols = dec_bt_cols - 1

        if adaptive_mode == "refresh_head" and self.model.refresh_head is not None:
            self.model.refresh_head.prepare_fused_weights()

        torch.cuda.synchronize()
        mem_before = torch.cuda.mem_get_info()[0]

        p234_q_desc = tuple(sorted(self.p234_q_buckets, reverse=True))
        with ir_priority.set_priority():
            for b_pad in reversed(all_sizes):
                self._capture_p12_fused_bucket(
                    b_pad,
                    base_bt_cols,
                    dec_bt_cols,
                    layer_names_all,
                    layer_names_dec,
                    attn_builder,
                    h_n_buf,
                    slot_dec_bt_gpu,
                    last_h_dec_buf=last_h_dec_buf,
                    last_q_stats_buf=last_q_stats_buf,
                    q_partial_buf=q_partial_buf,
                )
            if capture_mix:
                assert c_norm31_buf is not None and c_res31_buf is not None
                for b_com_pad in reversed(mix_bc_sizes):
                    self._capture_p12_enc31_bucket(
                        b_com_pad,
                        base_bt_cols,
                        layer_names_all,
                        attn_builder,
                        h_n_buf,
                        slot_dec_bt_gpu,
                        c_norm31_buf,
                        c_res31_buf,
                    )
            if capture_p234:
                for q_reb in p234_q_desc:
                    for b_pad in reversed(all_sizes):
                        self._capture_p234_refresh_bucket(
                            q_reb,
                            b_pad,
                            dec_bt_cols,
                            layer_names_dec,
                            attn_builder,
                            h_n_buf,
                            slot_dec_bt_gpu,
                            last_h_dec_buf=last_h_dec_buf,
                            last_q_stats_buf=last_q_stats_buf,
                            q_partial_buf=q_partial_buf,
                        )
            for b_pad in reversed(all_sizes):
                self._capture_p2_noisy_bucket(b_pad, base_bt_cols, h_n_buf, slot_dec_bt_gpu)
            if capture_mix:
                assert c_norm31_buf is not None and c_res31_buf is not None
                for bc, bo in mix_pairs:
                    self._capture_p14_mix5l_bucket(
                        bc,
                        bo,
                        dec_bt_cols,
                        layer_names_dec,
                        attn_builder,
                        h_n_buf,
                        slot_dec_bt_gpu,
                        c_norm31_buf,
                        c_res31_buf,
                        last_h_dec_buf=last_h_dec_buf,
                        last_q_stats_buf=last_q_stats_buf,
                        q_partial_buf=q_partial_buf,
                    )
            for b_pad in reversed(all_sizes):
                self._capture_p4_decode_bucket(
                    b_pad,
                    dec_bt_cols,
                    layer_names_dec,
                    attn_builder,
                    h_n_buf,
                    slot_dec_bt_gpu,
                    last_h_dec_buf=last_h_dec_buf,
                    last_q_stats_buf=last_q_stats_buf,
                    q_partial_buf=q_partial_buf,
                )

        mem_after = torch.cuda.mem_get_info()[0]
        used_bytes = max(0, mem_before - mem_after)
        logger.info(
            "[diffar_vllm] Captured shared-pool CUDAGraphs (fa3_aot=%s, adaptive=%s): "
            "P4=%s, P234(Q%s)=%s, P2=%s, P124=%s, Enc31=%s, Mix5L=%d graphs (%.2f MiB)",
            self.use_fa3_aot,
            adaptive_mode,
            all_sizes,
            self.p234_q_buckets,
            self.p234_sizes,
            all_sizes,
            all_sizes,
            mix_bc_sizes,
            len(self.p14_mix5l_graphs),
            used_bytes / (1024 * 1024),
        )
        return used_bytes

    def _capture_p4_decode_bucket(
        self,
        b_pad: int,
        dec_bt_cols: int,
        layer_names_dec: list[str],
        attn_builder: Any,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
        *,
        last_h_dec_buf: torch.Tensor | None = None,
        last_q_stats_buf: torch.Tensor | None = None,
        q_partial_buf: torch.Tensor | None = None,
    ) -> None:
        cfg = self.cfg
        S = cfg.block_size
        adaptive_mode = cfg.adaptive_mode
        use_head = adaptive_mode == "refresh_head"
        use_age_ent = adaptive_mode == "age_entropy"
        tau = float(cfg.adaptive_tau)

        meta_raw = torch.zeros((self._p4_raw_bytes,), dtype=torch.uint8, device=self.device)
        pv = make_p4_pack_views(meta_raw, self._p4_layout, length=b_pad)
        req_slots = pv["req_slots"]
        req_slots.fill_(self.max_num_reqs)
        offsets = pv["offsets"]
        prev_tok = pv["prev_tok"]
        prev_null = pv["prev_null"]
        prev_null.fill_(True)
        positions = pv["positions"]
        bt = torch.zeros((b_pad, dec_bt_cols), dtype=torch.int32, device=self.device)
        slot_mapping = pv["slot_mapping"]
        slot_mapping.fill_(-1)
        seq_lens_cpu = torch.ones((b_pad,), dtype=torch.int32)
        seq_lens_gpu = pv["seq_lens"]
        seq_lens_gpu.fill_(1)
        qsl_cpu = torch.arange(0, b_pad + 1, dtype=torch.int32)
        qsl_gpu = qsl_cpu.to(self.device)

        ages: torch.Tensor | None = pv.get("ages")
        blk_refs: torch.Tensor | None = pv.get("blk_refs")
        eligible: torch.Tensor | None = pv.get("eligible")
        trig_mask_out: torch.Tensor | None = None
        if use_head or use_age_ent:
            trig_mask_out = torch.zeros((b_pad,), dtype=torch.uint8, device=self.device)

        sched_meta: torch.Tensor | None = None
        num_splits = 1
        if self.use_fa3_aot:
            num_splits = compute_fa3_num_splits("p4", b_pad)
            sched_meta = self._compute_fa3_sched(b_pad, 1, seq_lens_gpu, qsl_gpu, True, num_splits).clone()

        attn_meta = build_phase_attn_metadata(
            attn_builder,
            layer_names_dec,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=seq_lens_cpu,
            block_table_gpu=bt,
            slot_mapping_gpu=slot_mapping,
            positions_gpu=positions,
            max_query_len=1,
            max_seq_len=self.max_model_len,
            is_prefilling=torch.zeros((b_pad,), dtype=torch.bool),
            for_cudagraph=True,
            query_start_loc_gpu=qsl_gpu,
            seq_lens_gpu=seq_lens_gpu,
            cg_sched_meta=sched_meta,
            cg_num_splits=num_splits,
        )

        # adaptive_mode == "off": 100% untouched baseline path (0.0 drift vs release/v1.2)
        def _run_off() -> torch.Tensor:
            h_in = h_n_buf[req_slots, offsets]
            torch.index_select(slot_dec_bt_gpu, 0, req_slots, out=bt)
            with set_forward_context(
                attn_meta,
                self.runner.vllm_config,
                num_tokens=b_pad,
                slot_mapping={ln: slot_mapping for ln in layer_names_dec},
            ):
                u_fused = self.model.fuse_hidden(h_in, prev_tok, prev_null)
                logits = self.model.forward_decoder_5l(u_fused, positions, return_logits=True)
                assert logits is not None
                return logits

        # P0-1: In-graph entropy + age_entropy + trig_mask
        def _run_age_entropy() -> torch.Tensor:
            assert ages is not None and eligible is not None and trig_mask_out is not None
            h_in = h_n_buf[req_slots, offsets]
            torch.index_select(slot_dec_bt_gpu, 0, req_slots, out=bt)
            with set_forward_context(
                attn_meta,
                self.runner.vllm_config,
                num_tokens=b_pad,
                slot_mapping={ln: slot_mapping for ln in layer_names_dec},
            ):
                u_fused = self.model.fuse_hidden(h_in, prev_tok, prev_null)
                logits = self.model.forward_decoder_5l(u_fused, positions, return_logits=True)
                assert logits is not None
            q_stats = fused_logit_entropy_top2_triton(
                logits,
                valid_vocab_size=cfg.valid_vocab_size,
                _partial_buf=q_partial_buf,
            )
            scores = (ages.float() / float(S)) * q_stats[:, 0]
            trig_mask_out.copy_((eligible & (scores > tau)).to(torch.uint8))
            return logits

        # P0-1: In-graph prev_emb reuse + entropy + vectorized DiffARRefreshHeadTV + history update + trig_mask
        def _run_refresh_head() -> torch.Tensor:
            assert ages is not None and blk_refs is not None
            assert eligible is not None and trig_mask_out is not None
            assert last_h_dec_buf is not None and last_q_stats_buf is not None
            assert self.model.refresh_head is not None
            h_in = h_n_buf[req_slots, offsets]
            torch.index_select(slot_dec_bt_gpu, 0, req_slots, out=bt)
            with set_forward_context(
                attn_meta,
                self.runner.vllm_config,
                num_tokens=b_pad,
                slot_mapping={ln: slot_mapping for ln in layer_names_dec},
            ):
                u_fused, prev_emb = self.model.fuse_hidden_with_emb(h_in, prev_tok, prev_null)
                h_dec, logits = self.model.forward_decoder_5l_with_hidden(u_fused, positions)
            q_p4 = fused_logit_entropy_top2_triton(
                logits,
                valid_vocab_size=cfg.valid_vocab_size,
                _partial_buf=q_partial_buf,
            )
            scores = self.model.refresh_head.score_policy_fast(
                h_in,
                h_dec,
                last_h_dec_buf[req_slots],
                prev_emb,
                ages,
                offsets,
                blk_refs,
                q_p4,
                last_q_stats_buf[req_slots],
                policy=cfg.refresh_policy,
            )
            trig_mask_out.copy_((eligible & (scores > tau)).to(torch.uint8))
            last_h_dec_buf.index_copy_(0, req_slots, h_dec)
            last_q_stats_buf.index_copy_(0, req_slots, q_p4)
            return logits

        run_fn = _run_refresh_head if use_head else (_run_age_entropy if use_age_ent else _run_off)

        with torch.inference_mode():
            for _ in range(2):
                _ = run_fn()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._pool):
            logits_out = run_fn()
        torch.cuda.synchronize()

        self.graphs[b_pad] = Decode5LCUDAGraph(
            batch_size=b_pad,
            graph=graph,
            req_slots=req_slots,
            offsets=offsets,
            prev_tok=prev_tok,
            prev_null=prev_null,
            positions=positions,
            block_table=bt,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens_gpu,
            query_start_loc=qsl_gpu,
            sched_meta=sched_meta,
            num_splits=num_splits,
            attn_meta=attn_meta,
            logits_out=logits_out,
            meta_raw=meta_raw,
            ages=ages,
            blk_refs=blk_refs,
            eligible=eligible,
            trig_mask_out=trig_mask_out,
        )

    def _capture_p234_refresh_bucket(
        self,
        q_reb: int,
        b_pad: int,
        dec_bt_cols: int,
        layer_names_dec: list[str],
        attn_builder: Any,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
        *,
        last_h_dec_buf: torch.Tensor | None = None,
        last_q_stats_buf: torch.Tensor | None = None,
        q_partial_buf: torch.Tensor | None = None,
    ) -> None:
        """Opt-B2: Capture fused 36L P2 + P3r + P4r mid-block refresh CUDAGraph."""
        cfg = self.cfg
        S = cfg.block_size
        hidden_dim = cfg.hidden_size
        n_toks = b_pad * q_reb
        use_head = cfg.adaptive_mode == "refresh_head"

        # Shared static inputs across P2 (31L) and P3r+P4r (5L)
        req_slots = torch.full((b_pad,), self.max_num_reqs, dtype=torch.long, device=self.device)
        positions_16 = torch.zeros((b_pad, S), dtype=torch.long, device=self.device)
        p2_prefix_lens = torch.full((b_pad,), S, dtype=torch.int32, device=self.device)
        p3_seq_lens_cpu = torch.full((b_pad,), q_reb, dtype=torch.int32)
        p3_seq_lens = p3_seq_lens_cpu.to(self.device)
        bt_full = torch.zeros((b_pad, dec_bt_cols), dtype=torch.int32, device=self.device)

        noisy_ids = torch.zeros((b_pad, S), dtype=torch.long, device=self.device)
        prev_tok = torch.zeros((b_pad, q_reb), dtype=torch.long, device=self.device)
        prev_null = torch.ones((b_pad, q_reb), dtype=torch.bool, device=self.device)
        slot_mapping = torch.full((b_pad, q_reb), -1, dtype=torch.int64, device=self.device)
        target_offs = torch.zeros((b_pad,), dtype=torch.long, device=self.device)
        base_q = torch.arange(b_pad, dtype=torch.long, device=self.device) * q_reb
        target_tok_indices = torch.zeros((b_pad,), dtype=torch.long, device=self.device)

        pos_q_buf = positions_16 if q_reb == S else torch.zeros((b_pad, q_reb), dtype=torch.long, device=self.device)
        pos_q_1d = pos_q_buf.view(-1)
        slots_1d = slot_mapping.view(-1)

        p2_cu_q = torch.arange(0, (b_pad + 1) * S, S, dtype=torch.int32, device=self.device)
        p3_qsl_cpu = torch.arange(0, n_toks + 1, q_reb, dtype=torch.int32)
        p3_qsl_gpu = p3_qsl_cpu.to(self.device)

        p2_sched_meta: torch.Tensor | None = None
        p3_sched_meta: torch.Tensor | None = None
        p2_num_splits = 0
        p3_num_splits = 1
        if self.use_fa3_aot:
            p2_num_splits = compute_fa3_num_splits("p2", b_pad)
            p3_num_splits = compute_fa3_num_splits("p3", b_pad)
            p2_sched_meta = self._compute_fa3_sched(
                b_pad, S, p2_prefix_lens, p2_cu_q, False, p2_num_splits
            ).clone()
            p3_sched_meta = self._compute_fa3_sched(
                b_pad,
                q_reb,
                p3_seq_lens,
                p3_qsl_gpu,
                True,
                p3_num_splits,
                max_seqlen_k=self.aligned_max_seq_len,
            ).clone()

        attn_meta_dec = build_phase_attn_metadata(
            attn_builder,
            layer_names_dec,
            self.device,
            query_start_loc_cpu=p3_qsl_cpu,
            seq_lens_cpu=p3_seq_lens_cpu,
            block_table_gpu=bt_full,
            slot_mapping_gpu=slots_1d,
            positions_gpu=pos_q_1d,
            max_query_len=q_reb,
            max_seq_len=self.aligned_max_seq_len,
            is_prefilling=torch.zeros((b_pad,), dtype=torch.bool),
            for_cudagraph=True,
            query_start_loc_gpu=p3_qsl_gpu,
            seq_lens_gpu=p3_seq_lens,
            cg_sched_meta=p3_sched_meta,
            cg_num_splits=p3_num_splits,
        )

        def _run() -> torch.Tensor:
            torch.index_select(slot_dec_bt_gpu, 0, req_slots, out=bt_full)
            h_n = self.model.forward_noisy_encoder_31l(
                noisy_ids,
                positions_16,
                bt_full,
                p2_prefix_lens,
                fa3_cu_seqlens_q=p2_cu_q,
                fa3_max_seqlen_k=self.max_model_len,
                fa3_sched_meta=p2_sched_meta,
                fa3_num_splits=p2_num_splits,
            )
            h_n_buf.index_copy_(0, req_slots, h_n)
            # Direct L2-hot slice from just-computed h_n (zero round-trip gather from h_n_buf!)
            h_in = (h_n if q_reb == S else h_n[:, :q_reb, :].contiguous()).view(n_toks, hidden_dim)
            if q_reb < S:
                pos_q_buf.copy_(positions_16[:, :q_reb])
            torch.add(base_q, target_offs, out=target_tok_indices)
            with set_forward_context(
                attn_meta_dec,
                self.runner.vllm_config,
                num_tokens=n_toks,
                slot_mapping={ln: slots_1d for ln in layer_names_dec},
            ):
                u_fused = self.model.fuse_hidden(h_in, prev_tok.view(-1), prev_null.view(-1))
                h_last = self.model.forward_decoder_5l(
                    u_fused,
                    pos_q_1d,
                    return_logits=False,
                    kv_only=False,
                    target_tok_indices=target_tok_indices,
                )
                assert h_last is not None
                logits = self.model.compute_logits(h_last)
                assert logits is not None
            if use_head:
                assert last_h_dec_buf is not None and last_q_stats_buf is not None
                q_r = fused_logit_entropy_top2_triton(
                    logits,
                    valid_vocab_size=cfg.valid_vocab_size,
                    _partial_buf=q_partial_buf,
                )
                last_h_dec_buf.index_copy_(0, req_slots, h_last)
                last_q_stats_buf.index_copy_(0, req_slots, q_r)
            return logits

        with torch.inference_mode():
            for _ in range(2):
                _ = _run()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._pool):
            logits_out = _run()
        torch.cuda.synchronize()

        self.p234_graphs[(q_reb, b_pad)] = MidBlockRefresh36LCUDAGraph(
            q_reb=q_reb,
            batch_size=b_pad,
            graph=graph,
            req_slots=req_slots,
            noisy_ids=noisy_ids,
            positions_16=positions_16,
            p2_prefix_lens=p2_prefix_lens,
            prev_tok=prev_tok,
            prev_null=prev_null,
            slot_mapping=slot_mapping,
            p3_seq_lens=p3_seq_lens,
            target_offs=target_offs,
            bt_full=bt_full,
            p2_cu_q=p2_cu_q,
            p3_qsl=p3_qsl_gpu,
            p2_sched_meta=p2_sched_meta,
            p3_sched_meta=p3_sched_meta,
            p2_num_splits=p2_num_splits,
            p3_num_splits=p3_num_splits,
            attn_meta_dec=attn_meta_dec,
            logits_out=logits_out,
            pos_q_buf=pos_q_buf,
            base_q=base_q,
            target_tok_indices=target_tok_indices,
        )

    def _capture_p12_enc31_bucket(
        self,
        b_com_pad: int,
        base_bt_cols: int,
        layer_names_all: list[str],
        attn_builder: Any,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
        c_norm31_buf: torch.Tensor,
        c_res31_buf: torch.Tensor,
    ) -> None:
        """Opt-D Split Part 1: Capture L0..L30 dual-stream encoder + clean L31.input_layernorm."""
        cfg = self.cfg
        S = cfg.block_size
        n_toks = b_com_pad * S
        layer_names_enc = layer_names_all[: cfg.num_encoder_layers]

        both_ids = torch.zeros((2 * n_toks,), dtype=torch.long, device=self.device)
        clean_ids = both_ids[:n_toks]
        noisy_ids = both_ids[n_toks:].view(b_com_pad, S)
        positions_both = torch.zeros((2 * n_toks,), dtype=torch.long, device=self.device)
        clean_positions = positions_both[:n_toks]
        noisy_positions = positions_both[n_toks:].view(b_com_pad, S)
        clean_slots = torch.full((n_toks,), -1, dtype=torch.int64, device=self.device)
        req_slots = torch.full((b_com_pad,), self.max_num_reqs, dtype=torch.long, device=self.device)
        p1_seq_lens_cpu = torch.full((b_com_pad,), S, dtype=torch.int32)
        p1_seq_lens_gpu = p1_seq_lens_cpu.to(self.device)
        p2_prefix_lens_gpu = torch.full((b_com_pad,), S, dtype=torch.int32, device=self.device)
        bt_enc = torch.zeros((b_com_pad, base_bt_cols), dtype=torch.int32, device=self.device)
        slot_clean_bt = slot_dec_bt_gpu[:, :base_bt_cols]

        p1_qsl_cpu = torch.arange(0, n_toks + 1, S, dtype=torch.int32)
        p1_qsl_gpu = p1_qsl_cpu.to(self.device)
        p2_cu_seqlens_q = p1_qsl_gpu.clone()

        p1_sched_meta: torch.Tensor | None = None
        p2_sched_meta: torch.Tensor | None = None
        p1_num_splits = 1
        p2_num_splits = 0
        if self.use_fa3_aot:
            p1_num_splits = compute_fa3_num_splits("p1", b_com_pad)
            p2_num_splits = compute_fa3_num_splits("p2", b_com_pad)
            p1_sched_meta = self._compute_fa3_sched(
                b_com_pad, S, p1_seq_lens_gpu, p1_qsl_gpu, True, p1_num_splits
            ).clone()
            p2_sched_meta = self._compute_fa3_sched(
                b_com_pad, S, p2_prefix_lens_gpu, p2_cu_seqlens_q, False, p2_num_splits
            ).clone()

        attn_meta_enc = build_phase_attn_metadata(
            attn_builder,
            layer_names_enc,
            self.device,
            query_start_loc_cpu=p1_qsl_cpu,
            seq_lens_cpu=p1_seq_lens_cpu,
            block_table_gpu=bt_enc,
            slot_mapping_gpu=clean_slots,
            positions_gpu=clean_positions,
            max_query_len=S,
            max_seq_len=self.max_model_len,
            is_prefilling=torch.zeros((b_com_pad,), dtype=torch.bool),
            for_cudagraph=True,
            query_start_loc_gpu=p1_qsl_gpu,
            seq_lens_gpu=p1_seq_lens_gpu,
            cg_sched_meta=p1_sched_meta,
            cg_num_splits=p1_num_splits,
        )
        slot_map_enc = {ln: clean_slots for ln in layer_names_enc}

        def _run() -> None:
            torch.index_select(slot_clean_bt, 0, req_slots, out=bt_enc)
            with set_forward_context(
                attn_meta_enc,
                self.runner.vllm_config,
                num_tokens=n_toks,
                slot_mapping=slot_map_enc,
            ):
                h_n, c_norm31, c_res31 = self.model.forward_clean_commit_and_noisy_enc_31l_split(
                    clean_ids,
                    clean_positions,
                    noisy_ids,
                    noisy_positions,
                    bt_enc,
                    p2_prefix_lens_gpu,
                    both_ids=both_ids,
                    positions_both=positions_both,
                    fa3_cu_seqlens_q=p2_cu_seqlens_q,
                    fa3_max_seqlen_k=self.max_model_len,
                    fa3_sched_meta=p2_sched_meta,
                    fa3_num_splits=p2_num_splits,
                )
            h_n_buf.index_copy_(0, req_slots, h_n)
            c_norm31_buf.index_copy_(0, req_slots, c_norm31)
            c_res31_buf.index_copy_(0, req_slots, c_res31)

        with torch.inference_mode():
            for _ in range(2):
                _run()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._pool):
            _run()
        torch.cuda.synchronize()

        self.p12_enc31_graphs[b_com_pad] = CleanCommitEnc31LCUDAGraph(
            batch_size=b_com_pad,
            graph=graph,
            clean_ids=clean_ids,
            clean_positions=clean_positions,
            clean_slots=clean_slots,
            noisy_ids=noisy_ids,
            noisy_positions=noisy_positions,
            both_ids=both_ids,
            positions_both=positions_both,
            req_slots=req_slots,
            p1_seq_lens=p1_seq_lens_gpu,
            p2_prefix_lens=p2_prefix_lens_gpu,
            block_table=bt_enc,
            p1_qsl=p1_qsl_gpu,
            p2_cu_seqlens_q=p2_cu_seqlens_q,
            p1_sched_meta=p1_sched_meta,
            p2_sched_meta=p2_sched_meta,
            p1_num_splits=p1_num_splits,
            p2_num_splits=p2_num_splits,
            attn_meta=attn_meta_enc,
        )

    def _capture_p14_mix5l_bucket(
        self,
        b_com_pad: int,
        b_other_pad: int,
        dec_bt_cols: int,
        layer_names_dec: list[str],
        attn_builder: Any,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
        c_norm31_buf: torch.Tensor,
        c_res31_buf: torch.Tensor,
        *,
        last_h_dec_buf: torch.Tensor | None = None,
        last_q_stats_buf: torch.Tensor | None = None,
        q_partial_buf: torch.Tensor | None = None,
    ) -> None:
        """Opt-D Split Part 2: Capture unified 5L decoder on [17*B_c; 1*B_o]."""
        cfg = self.cfg
        S = cfg.block_size
        S1 = S + 1
        b_tot = b_com_pad + b_other_pad
        n_com = b_com_pad * S1
        n_tot = n_com + b_other_pad
        adaptive_mode = cfg.adaptive_mode
        use_head = adaptive_mode == "refresh_head"
        use_age_ent = adaptive_mode == "age_entropy"
        tau = float(cfg.adaptive_tau)

        req_slots_all = torch.full((b_tot,), self.max_num_reqs, dtype=torch.long, device=self.device)
        offsets_all = torch.zeros((b_tot,), dtype=torch.long, device=self.device)
        prev_tok_all = torch.zeros((b_tot,), dtype=torch.long, device=self.device)
        prev_null_all = torch.ones((b_tot,), dtype=torch.bool, device=self.device)
        positions_all = torch.zeros((n_tot,), dtype=torch.long, device=self.device)
        slot_mapping_all = torch.full((n_tot,), -1, dtype=torch.int64, device=self.device)
        seq_lens_cpu = torch.cat(
            [
                torch.full((b_com_pad,), S1, dtype=torch.int32),
                torch.ones((b_other_pad,), dtype=torch.int32),
            ],
            dim=0,
        )
        seq_lens_all = seq_lens_cpu.to(self.device)
        bt = torch.zeros((b_tot, dec_bt_cols), dtype=torch.int32, device=self.device)

        qsl_list = [i * S1 for i in range(b_com_pad + 1)] + [
            n_com + j for j in range(1, b_other_pad + 1)
        ]
        qsl_cpu = torch.tensor(qsl_list, dtype=torch.int32)
        qsl_all = qsl_cpu.to(self.device)

        noisy_idx = torch.cat(
            [
                torch.arange(b_com_pad, dtype=torch.long, device=self.device) * S1 + S,
                torch.arange(b_other_pad, dtype=torch.long, device=self.device) + n_com,
            ],
            dim=0,
        )

        ages_oth: torch.Tensor | None = None
        blk_refs_oth: torch.Tensor | None = None
        eligible_oth: torch.Tensor | None = None
        trig_oth_out: torch.Tensor | None = None
        if use_head or use_age_ent:
            ages_oth = torch.zeros((b_other_pad,), dtype=torch.long, device=self.device)
            eligible_oth = torch.zeros((b_other_pad,), dtype=torch.bool, device=self.device)
            trig_oth_out = torch.zeros((b_other_pad,), dtype=torch.uint8, device=self.device)
        if use_head:
            blk_refs_oth = torch.zeros((b_other_pad,), dtype=torch.long, device=self.device)

        sched_meta: torch.Tensor | None = None
        num_splits = 1
        if self.use_fa3_aot:
            num_splits = compute_fa3_num_splits("p3", b_tot)
            sched_meta = self._compute_fa3_sched(
                b_tot,
                S1,
                seq_lens_all,
                qsl_all,
                True,
                num_splits,
                max_seqlen_k=self.aligned_max_seq_len,
            ).clone()

        attn_meta = build_phase_attn_metadata(
            attn_builder,
            layer_names_dec,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=seq_lens_cpu,
            block_table_gpu=bt,
            slot_mapping_gpu=slot_mapping_all,
            positions_gpu=positions_all,
            max_query_len=S1,
            max_seq_len=self.aligned_max_seq_len,
            is_prefilling=torch.zeros((b_tot,), dtype=torch.bool),
            for_cudagraph=True,
            query_start_loc_gpu=qsl_all,
            seq_lens_gpu=seq_lens_all,
            cg_sched_meta=sched_meta,
            cg_num_splits=num_splits,
        )
        slot_map_dec = {ln: slot_mapping_all for ln in layer_names_dec}

        def _run() -> torch.Tensor:
            torch.index_select(slot_dec_bt_gpu, 0, req_slots_all, out=bt)
            rs_com = req_slots_all[:b_com_pad]
            h_in_all = h_n_buf[req_slots_all, offsets_all]
            c_n31 = c_norm31_buf[rs_com]
            c_r31 = c_res31_buf[rs_com]
            with set_forward_context(
                attn_meta,
                self.runner.vllm_config,
                num_tokens=n_tot,
                slot_mapping=slot_map_dec,
            ):
                h_dec_all, logits_all, prev_emb_all = self.model.forward_mix_5l(
                    c_n31,
                    c_r31,
                    h_in_all,
                    prev_tok_all,
                    prev_null_all,
                    positions_all,
                    noisy_idx,
                    b_com_pad,
                    b_other_pad,
                    return_prev_emb=use_head,
                )
            if use_age_ent:
                assert ages_oth is not None and eligible_oth is not None and trig_oth_out is not None
                q_oth = fused_logit_entropy_top2_triton(
                    logits_all[b_com_pad:],
                    valid_vocab_size=cfg.valid_vocab_size,
                    _partial_buf=q_partial_buf,
                )
                scores_oth = (ages_oth.float() / float(S)) * q_oth[:, 0]
                trig_oth_out.copy_((eligible_oth & (scores_oth > tau)).to(torch.uint8))
            elif use_head:
                assert ages_oth is not None and blk_refs_oth is not None
                assert eligible_oth is not None and trig_oth_out is not None
                assert last_h_dec_buf is not None and last_q_stats_buf is not None
                assert prev_emb_all is not None and self.model.refresh_head is not None
                q_all = fused_logit_entropy_top2_triton(
                    logits_all,
                    valid_vocab_size=cfg.valid_vocab_size,
                    _partial_buf=q_partial_buf,
                )
                rs_oth = req_slots_all[b_com_pad:]
                scores_oth = self.model.refresh_head.score_policy_fast(
                    h_in_all[b_com_pad:],
                    h_dec_all[b_com_pad:],
                    last_h_dec_buf[rs_oth],
                    prev_emb_all[b_com_pad:],
                    ages_oth,
                    offsets_all[b_com_pad:],
                    blk_refs_oth,
                    q_all[b_com_pad:],
                    last_q_stats_buf[rs_oth],
                    policy=cfg.refresh_policy,
                )
                trig_oth_out.copy_((eligible_oth & (scores_oth > tau)).to(torch.uint8))
                last_h_dec_buf.index_copy_(0, req_slots_all, h_dec_all)
                last_q_stats_buf.index_copy_(0, req_slots_all, q_all)
            return logits_all

        with torch.inference_mode():
            for _ in range(2):
                _ = _run()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._pool):
            logits_all_out = _run()
        torch.cuda.synchronize()

        self.p14_mix5l_graphs[(b_com_pad, b_other_pad)] = Mix5LCUDAGraph(
            b_com_pad=b_com_pad,
            b_other_pad=b_other_pad,
            graph=graph,
            req_slots_all=req_slots_all,
            offsets_all=offsets_all,
            prev_tok_all=prev_tok_all,
            prev_null_all=prev_null_all,
            positions_all=positions_all,
            slot_mapping_all=slot_mapping_all,
            seq_lens_all=seq_lens_all,
            qsl_all=qsl_all,
            block_table=bt,
            sched_meta=sched_meta,
            num_splits=num_splits,
            attn_meta=attn_meta,
            logits_all_out=logits_all_out,
            noisy_idx=noisy_idx,
            ages_oth=ages_oth,
            blk_refs_oth=blk_refs_oth,
            eligible_oth=eligible_oth,
            trig_oth_out=trig_oth_out,
        )

    def _capture_p2_noisy_bucket(
        self,
        b_pad: int,
        base_bt_cols: int,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
    ) -> None:
        S = self.cfg.block_size
        noisy_ids = torch.zeros((b_pad, S), dtype=torch.long, device=self.device)
        positions = torch.zeros((b_pad, S), dtype=torch.long, device=self.device)
        req_slots = torch.full((b_pad,), self.max_num_reqs, dtype=torch.long, device=self.device)
        prefix_lens = torch.full((b_pad,), S, dtype=torch.int32, device=self.device)
        bt = torch.zeros((b_pad, base_bt_cols), dtype=torch.int32, device=self.device)
        cu_seqlens_q = torch.arange(0, (b_pad + 1) * S, S, dtype=torch.int32, device=self.device)
        slot_clean_bt = slot_dec_bt_gpu[:, :base_bt_cols]

        sched_meta: torch.Tensor | None = None
        num_splits = 0
        if self.use_fa3_aot:
            num_splits = compute_fa3_num_splits("p2", b_pad)
            sched_meta = self._compute_fa3_sched(
                b_pad, S, prefix_lens, cu_seqlens_q, False, num_splits
            ).clone()

        def _run() -> None:
            torch.index_select(slot_clean_bt, 0, req_slots, out=bt)
            h_n = self.model.forward_noisy_encoder_31l(
                noisy_ids,
                positions,
                bt,
                prefix_lens,
                fa3_cu_seqlens_q=cu_seqlens_q,
                fa3_max_seqlen_k=self.max_model_len,
                fa3_sched_meta=sched_meta,
                fa3_num_splits=num_splits,
            )
            h_n_buf.index_copy_(0, req_slots, h_n)

        with torch.inference_mode():
            for _ in range(2):
                _run()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._pool):
            _run()
        torch.cuda.synchronize()

        self.p2_graphs[b_pad] = NoisyEnc31LCUDAGraph(
            batch_size=b_pad,
            graph=graph,
            noisy_ids=noisy_ids,
            positions=positions,
            req_slots=req_slots,
            prefix_lens=prefix_lens,
            block_table=bt,
            cu_seqlens_q=cu_seqlens_q,
            sched_meta=sched_meta,
            num_splits=num_splits,
        )

    def _capture_p12_fused_bucket(
        self,
        b_pad: int,
        base_bt_cols: int,
        dec_bt_cols: int,
        layer_names_all: list[str],
        layer_names_dec: list[str],
        attn_builder: Any,
        h_n_buf: torch.Tensor,
        slot_dec_bt_gpu: torch.Tensor,
        *,
        last_h_dec_buf: torch.Tensor | None = None,
        last_q_stats_buf: torch.Tensor | None = None,
        q_partial_buf: torch.Tensor | None = None,
    ) -> None:
        cfg = self.cfg
        S = cfg.block_size
        S1 = S + 1
        n_toks = b_pad * S
        n_dec_toks = b_pad * S1
        layer_names_enc = layer_names_all[: cfg.num_encoder_layers]
        use_head = cfg.adaptive_mode == "refresh_head"

        # Pre-packed [clean[:n]; noisy[n:]] views (Opt-B: zero torch.cat in embed_with_mask)
        both_ids = torch.zeros((2 * n_toks,), dtype=torch.long, device=self.device)
        clean_ids = both_ids[:n_toks]
        noisy_ids = both_ids[n_toks:].view(b_pad, S)
        positions_both = torch.zeros((2 * n_toks,), dtype=torch.long, device=self.device)
        clean_positions = positions_both[:n_toks]
        noisy_positions = positions_both[n_toks:].view(b_pad, S)
        clean_slots = torch.full((n_toks,), -1, dtype=torch.int64, device=self.device)

        # Decoder Q=S+1 interleaved [c_0..c_{S-1}, n_0] inputs
        dec_positions = torch.zeros((n_dec_toks,), dtype=torch.long, device=self.device)
        dec_slots = torch.full((n_dec_toks,), -1, dtype=torch.int64, device=self.device)
        prev_tok = torch.zeros((b_pad,), dtype=torch.long, device=self.device)
        prev_null = torch.ones((b_pad,), dtype=torch.bool, device=self.device)

        req_slots = torch.full((b_pad,), self.max_num_reqs, dtype=torch.long, device=self.device)
        p1_seq_lens_cpu = torch.full((b_pad,), S, dtype=torch.int32)
        p1_seq_lens_gpu = p1_seq_lens_cpu.to(self.device)
        dec_seq_lens_cpu = torch.full((b_pad,), S1, dtype=torch.int32)
        dec_seq_lens_gpu = dec_seq_lens_cpu.to(self.device)
        p2_prefix_lens_gpu = torch.full((b_pad,), S, dtype=torch.int32, device=self.device)

        bt_dec = torch.zeros((b_pad, dec_bt_cols), dtype=torch.int32, device=self.device)
        bt_enc = torch.zeros((b_pad, base_bt_cols), dtype=torch.int32, device=self.device)

        p1_qsl_cpu = torch.arange(0, n_toks + 1, S, dtype=torch.int32)
        p1_qsl_gpu = p1_qsl_cpu.to(self.device)
        dec_qsl_cpu = torch.arange(0, n_dec_toks + 1, S1, dtype=torch.int32)
        dec_qsl_gpu = dec_qsl_cpu.to(self.device)
        p2_cu_seqlens_q = p1_qsl_gpu.clone()

        p1_sched_meta: torch.Tensor | None = None
        p2_sched_meta: torch.Tensor | None = None
        dec_sched_meta: torch.Tensor | None = None
        p1_num_splits = 1
        p2_num_splits = 0
        dec_num_splits = 1
        if self.use_fa3_aot:
            p1_num_splits = compute_fa3_num_splits("p1", b_pad)
            p2_num_splits = compute_fa3_num_splits("p2", b_pad)
            dec_num_splits = compute_fa3_num_splits("p3", b_pad)
            p1_sched_meta = self._compute_fa3_sched(
                b_pad, S, p1_seq_lens_gpu, p1_qsl_gpu, True, p1_num_splits
            ).clone()
            p2_sched_meta = self._compute_fa3_sched(
                b_pad, S, p2_prefix_lens_gpu, p2_cu_seqlens_q, False, p2_num_splits
            ).clone()
            dec_sched_meta = self._compute_fa3_sched(
                b_pad,
                S1,
                dec_seq_lens_gpu,
                dec_qsl_gpu,
                True,
                dec_num_splits,
                max_seqlen_k=self.aligned_max_seq_len,
            ).clone()

        attn_meta_enc = build_phase_attn_metadata(
            attn_builder,
            layer_names_enc,
            self.device,
            query_start_loc_cpu=p1_qsl_cpu,
            seq_lens_cpu=p1_seq_lens_cpu,
            block_table_gpu=bt_enc,
            slot_mapping_gpu=clean_slots,
            positions_gpu=clean_positions,
            max_query_len=S,
            max_seq_len=self.max_model_len,
            is_prefilling=torch.zeros((b_pad,), dtype=torch.bool),
            for_cudagraph=True,
            query_start_loc_gpu=p1_qsl_gpu,
            seq_lens_gpu=p1_seq_lens_gpu,
            cg_sched_meta=p1_sched_meta,
            cg_num_splits=p1_num_splits,
        )
        attn_meta_dec = build_phase_attn_metadata(
            attn_builder,
            layer_names_dec,
            self.device,
            query_start_loc_cpu=dec_qsl_cpu,
            seq_lens_cpu=dec_seq_lens_cpu,
            block_table_gpu=bt_dec,
            slot_mapping_gpu=dec_slots,
            positions_gpu=dec_positions,
            max_query_len=S1,
            max_seq_len=self.aligned_max_seq_len,
            is_prefilling=torch.zeros((b_pad,), dtype=torch.bool),
            for_cudagraph=True,
            query_start_loc_gpu=dec_qsl_gpu,
            seq_lens_gpu=dec_seq_lens_gpu,
            cg_sched_meta=dec_sched_meta,
            cg_num_splits=dec_num_splits,
        )
        attn_meta_all = {**attn_meta_enc, **attn_meta_dec}
        slot_map_all = {
            **{ln: clean_slots for ln in layer_names_enc},
            **{ln: dec_slots for ln in layer_names_dec},
        }

        def _run() -> torch.Tensor:
            torch.index_select(slot_dec_bt_gpu, 0, req_slots, out=bt_dec)
            bt_enc.copy_(bt_dec[:, :base_bt_cols])
            with set_forward_context(
                attn_meta_all,
                self.runner.vllm_config,
                num_tokens=n_dec_toks,
                slot_mapping=slot_map_all,
            ):
                h_n, h_dec_0, logits_0 = self.model.forward_clean_commit_noisy_enc_and_p4_36l(
                    clean_ids,
                    clean_positions,
                    noisy_ids,
                    noisy_positions,
                    dec_positions,
                    prev_tok,
                    prev_null,
                    bt_enc,
                    p2_prefix_lens_gpu,
                    both_ids=both_ids,
                    positions_both=positions_both,
                    fa3_cu_seqlens_q=p2_cu_seqlens_q,
                    fa3_max_seqlen_k=self.max_model_len,
                    fa3_sched_meta=p2_sched_meta,
                    fa3_num_splits=p2_num_splits,
                )
            h_n_buf.index_copy_(0, req_slots, h_n)
            if use_head:
                assert last_h_dec_buf is not None and last_q_stats_buf is not None
                q_0 = fused_logit_entropy_top2_triton(
                    logits_0,
                    valid_vocab_size=cfg.valid_vocab_size,
                    _partial_buf=q_partial_buf,
                )
                last_h_dec_buf.index_copy_(0, req_slots, h_dec_0)
                last_q_stats_buf.index_copy_(0, req_slots, q_0)
            return logits_0

        with torch.inference_mode():
            for _ in range(2):
                _ = _run()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._pool):
            logits_out = _run()
        torch.cuda.synchronize()

        self.p12_graphs[b_pad] = CleanCommitNoisyEnc35LCUDAGraph(
            batch_size=b_pad,
            graph=graph,
            clean_ids=clean_ids,
            clean_positions=clean_positions,
            clean_slots=clean_slots,
            noisy_ids=noisy_ids,
            noisy_positions=noisy_positions,
            req_slots=req_slots,
            p1_seq_lens=p1_seq_lens_gpu,
            p2_prefix_lens=p2_prefix_lens_gpu,
            block_table=bt_enc,
            p1_qsl=p1_qsl_gpu,
            p2_cu_seqlens_q=p2_cu_seqlens_q,
            p1_sched_meta=p1_sched_meta,
            p2_sched_meta=p2_sched_meta,
            p1_num_splits=p1_num_splits,
            p2_num_splits=p2_num_splits,
            attn_meta=attn_meta_all,
            both_ids=both_ids,
            positions_both=positions_both,
            dec_positions=dec_positions,
            dec_slots=dec_slots,
            prev_tok=prev_tok,
            prev_null=prev_null,
            bt_dec=bt_dec,
            dec_seq_lens=dec_seq_lens_gpu,
            dec_qsl=dec_qsl_gpu,
            dec_sched_meta=dec_sched_meta,
            dec_num_splits=dec_num_splits,
            logits_out=logits_out,
        )

    @staticmethod
    def _find_in(sizes: list[int], n: int) -> int | None:
        for sz in sizes:
            if sz >= n:
                return sz
        return None

    def find_bucket(self, b_dec: int) -> int | None:
        return self._find_in(self.sizes, b_dec)

    def find_p2_bucket(self, b_enc: int) -> int | None:
        return self._find_in(self.p2_sizes, b_enc)

    def find_p12_bucket(self, b_com: int) -> int | None:
        return self._find_in(self.p12_sizes, b_com)

    def find_p234_bucket(self, q_reb: int, b_reb: int) -> int | None:
        b = self._find_in(self.p234_sizes, b_reb)
        return b if (b is not None and (q_reb, b) in self.p234_graphs) else None

    def find_mix5l_bucket(self, b_com: int, b_other: int) -> tuple[int, int] | None:
        if b_com <= 0 or b_other <= 0:
            return None
        bc = self._find_in(self.mix5l_b_com_sizes, b_com)
        bo = self._find_in(self.mix5l_b_other_sizes, b_other)
        if bc is None or bo is None:
            return None
        if bc in self.p12_enc31_graphs and (bc, bo) in self.p14_mix5l_graphs:
            return (bc, bo)
        return None

    def replay_p4(
        self,
        bucket: int,
        b_dec: int,
        *,
        pin_req_slots: torch.Tensor,
        pin_offsets: torch.Tensor,
        pin_prev_tok: torch.Tensor,
        pin_prev_null: torch.Tensor,
        pin_positions: torch.Tensor,
        pin_slots: torch.Tensor,
        pin_seq_lens: torch.Tensor,
        pin_meta_raw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cg = self.graphs[bucket]
        if b_dec < bucket:
            pin_req_slots.numpy()[b_dec:bucket] = self.max_num_reqs
            pin_offsets.numpy()[b_dec:bucket] = 0
            pin_prev_tok.numpy()[b_dec:bucket] = 0
            pin_prev_null.numpy()[b_dec:bucket] = True
            pin_positions.numpy()[b_dec:bucket] = 0
            pin_slots.numpy()[b_dec:bucket] = -1
            pin_seq_lens.numpy()[b_dec:bucket] = 1

        if pin_meta_raw is not None and cg.meta_raw is not None:
            cg.meta_raw.copy_(pin_meta_raw, non_blocking=True)
        else:
            cg.req_slots[:bucket].copy_(pin_req_slots[:bucket], non_blocking=True)
            cg.offsets[:bucket].copy_(pin_offsets[:bucket], non_blocking=True)
            cg.prev_tok[:bucket].copy_(pin_prev_tok[:bucket], non_blocking=True)
            cg.prev_null[:bucket].copy_(pin_prev_null[:bucket], non_blocking=True)
            cg.positions[:bucket].copy_(pin_positions[:bucket], non_blocking=True)
            cg.slot_mapping[:bucket].copy_(pin_slots[:bucket], non_blocking=True)
            cg.seq_lens[:bucket].copy_(pin_seq_lens[:bucket], non_blocking=True)

        if cg.sched_meta is not None:
            self._refresh_fa3_sched(
                cg.sched_meta, bucket, 1, cg.seq_lens, cg.query_start_loc, True, cg.num_splits
            )

        cg.graph.replay()
        return cg.logits_out[:b_dec]

    def replay_p4_adaptive(
        self,
        bucket: int,
        b_dec: int,
        *,
        pin_req_slots: torch.Tensor,
        pin_offsets: torch.Tensor,
        pin_prev_tok: torch.Tensor,
        pin_prev_null: torch.Tensor,
        pin_positions: torch.Tensor,
        pin_slots: torch.Tensor,
        pin_seq_lens: torch.Tensor,
        pin_ages: torch.Tensor,
        pin_blk_refs: torch.Tensor | None,
        pin_eligible: torch.Tensor,
        pin_meta_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cg = self.graphs[bucket]
        assert cg.ages is not None and cg.eligible is not None and cg.trig_mask_out is not None
        if b_dec < bucket:
            pin_req_slots.numpy()[b_dec:bucket] = self.max_num_reqs
            pin_offsets.numpy()[b_dec:bucket] = 0
            pin_prev_tok.numpy()[b_dec:bucket] = 0
            pin_prev_null.numpy()[b_dec:bucket] = True
            pin_positions.numpy()[b_dec:bucket] = 0
            pin_slots.numpy()[b_dec:bucket] = -1
            pin_seq_lens.numpy()[b_dec:bucket] = 1
            pin_ages.numpy()[b_dec:bucket] = 0
            pin_eligible.numpy()[b_dec:bucket] = False
            if pin_blk_refs is not None:
                pin_blk_refs.numpy()[b_dec:bucket] = 0

        if pin_meta_raw is not None and cg.meta_raw is not None:
            cg.meta_raw.copy_(pin_meta_raw, non_blocking=True)
        else:
            cg.req_slots[:bucket].copy_(pin_req_slots[:bucket], non_blocking=True)
            cg.offsets[:bucket].copy_(pin_offsets[:bucket], non_blocking=True)
            cg.prev_tok[:bucket].copy_(pin_prev_tok[:bucket], non_blocking=True)
            cg.prev_null[:bucket].copy_(pin_prev_null[:bucket], non_blocking=True)
            cg.positions[:bucket].copy_(pin_positions[:bucket], non_blocking=True)
            cg.slot_mapping[:bucket].copy_(pin_slots[:bucket], non_blocking=True)
            cg.seq_lens[:bucket].copy_(pin_seq_lens[:bucket], non_blocking=True)
            cg.ages[:bucket].copy_(pin_ages[:bucket], non_blocking=True)
            cg.eligible[:bucket].copy_(pin_eligible[:bucket], non_blocking=True)
            if cg.blk_refs is not None and pin_blk_refs is not None:
                cg.blk_refs[:bucket].copy_(pin_blk_refs[:bucket], non_blocking=True)

        if cg.sched_meta is not None:
            self._refresh_fa3_sched(
                cg.sched_meta, bucket, 1, cg.seq_lens, cg.query_start_loc, True, cg.num_splits
            )

        cg.graph.replay()
        return cg.logits_out[:b_dec], cg.trig_mask_out[:b_dec]

    def replay_p234_refresh(
        self,
        q_reb: int,
        bucket: int,
        b_reb: int,
        *,
        pin_req_slots: torch.Tensor,
        pin_noisy_ids: torch.Tensor,
        pin_positions_16: torch.Tensor,
        pin_p2_prefix_lens: torch.Tensor,
        pin_prev_tok: torch.Tensor,
        pin_prev_null: torch.Tensor,
        pin_slots: torch.Tensor,
        pin_p3_seq_lens: torch.Tensor,
        pin_target_offs: torch.Tensor,
    ) -> torch.Tensor:
        """Opt-B2: Replay 1 fused 36L P2 + P3r + P4r mid-block refresh CUDAGraph."""
        cg = self.p234_graphs[(q_reb, bucket)]
        if b_reb < bucket:
            pin_req_slots.numpy()[b_reb:bucket] = self.max_num_reqs
            pin_noisy_ids.numpy()[b_reb:bucket] = 0
            pin_positions_16.numpy()[b_reb:bucket] = 0
            pin_p2_prefix_lens.numpy()[b_reb:bucket] = 0
            pin_prev_tok.numpy()[b_reb:bucket] = 0
            pin_prev_null.numpy()[b_reb:bucket] = True
            pin_slots.numpy()[b_reb:bucket] = -1
            pin_p3_seq_lens.numpy()[b_reb:bucket] = q_reb
            pin_target_offs.numpy()[b_reb:bucket] = 0

        cg.req_slots[:bucket].copy_(pin_req_slots[:bucket], non_blocking=True)
        cg.noisy_ids[:bucket].copy_(pin_noisy_ids[:bucket], non_blocking=True)
        cg.positions_16[:bucket].copy_(pin_positions_16[:bucket], non_blocking=True)
        cg.p2_prefix_lens[:bucket].copy_(pin_p2_prefix_lens[:bucket], non_blocking=True)
        cg.prev_tok[:bucket].copy_(pin_prev_tok[:bucket], non_blocking=True)
        cg.prev_null[:bucket].copy_(pin_prev_null[:bucket], non_blocking=True)
        cg.slot_mapping[:bucket].copy_(pin_slots[:bucket], non_blocking=True)
        cg.p3_seq_lens[:bucket].copy_(pin_p3_seq_lens[:bucket], non_blocking=True)
        cg.target_offs[:bucket].copy_(pin_target_offs[:bucket], non_blocking=True)

        if cg.p2_sched_meta is not None:
            self._refresh_fa3_sched(
                cg.p2_sched_meta,
                bucket,
                self.cfg.block_size,
                cg.p2_prefix_lens,
                cg.p2_cu_q,
                False,
                cg.p2_num_splits,
                max_seqlen_k=self.max_model_len,
            )
        if cg.p3_sched_meta is not None:
            self._refresh_fa3_sched(
                cg.p3_sched_meta,
                bucket,
                q_reb,
                cg.p3_seq_lens,
                cg.p3_qsl,
                True,
                cg.p3_num_splits,
                max_seqlen_k=self.aligned_max_seq_len,
            )

        cg.graph.replay()
        return cg.logits_out[:b_reb]

    def replay_mix5l(
        self,
        bc: int,
        bo: int,
        b_com: int,
        b_other: int,
        *,
        # Segment 0 (committing P12)
        pin_clean_ids: torch.Tensor,
        pin_clean_pos: torch.Tensor,
        pin_clean_slots: torch.Tensor,
        pin_noisy_ids: torch.Tensor,
        pin_noisy_pos: torch.Tensor,
        pin_com_req_slots: torch.Tensor,
        pin_com_seq_lens: torch.Tensor,
        pin_com_p2_plens: torch.Tensor,
        pin_com_dec_pos: torch.Tensor,
        pin_com_dec_slots: torch.Tensor,
        pin_com_prev_tok: torch.Tensor,
        pin_com_prev_null: torch.Tensor,
        pin_com_dec_seq_lens: torch.Tensor,
        # Segment 1 (normal P4)
        pin_oth_req_slots: torch.Tensor,
        pin_oth_offsets: torch.Tensor,
        pin_oth_prev_tok: torch.Tensor,
        pin_oth_prev_null: torch.Tensor,
        pin_oth_pos: torch.Tensor,
        pin_oth_slots: torch.Tensor,
        pin_oth_seq_lens: torch.Tensor,
        pin_oth_ages: torch.Tensor | None = None,
        pin_oth_blk_refs: torch.Tensor | None = None,
        pin_oth_eligible: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Opt-D: Replay L0..L30 split encoder (bc) + unified 5L mixed decoder (bc, bo)."""
        S = self.cfg.block_size
        S1 = S + 1
        n_toks_c = b_com * S
        n_pad_toks_c = bc * S
        n_dec_c = b_com * S1
        n_pad_dec_c = bc * S1

        enc = self.p12_enc31_graphs[bc]
        mix = self.p14_mix5l_graphs[(bc, bo)]

        if b_com < bc:
            pin_clean_ids.numpy()[n_toks_c:n_pad_toks_c] = 0
            pin_clean_pos.numpy()[n_toks_c:n_pad_toks_c] = 0
            pin_clean_slots.numpy()[n_toks_c:n_pad_toks_c] = -1
            pin_noisy_ids.numpy()[b_com:bc] = 0
            pin_noisy_pos.numpy()[b_com:bc] = 0
            pin_com_req_slots.numpy()[b_com:bc] = self.max_num_reqs
            pin_com_seq_lens.numpy()[b_com:bc] = S
            pin_com_p2_plens.numpy()[b_com:bc] = 0
            pin_com_dec_pos.numpy()[n_dec_c:n_pad_dec_c] = 0
            pin_com_dec_slots.numpy()[n_dec_c:n_pad_dec_c] = -1
            pin_com_prev_tok.numpy()[b_com:bc] = 0
            pin_com_prev_null.numpy()[b_com:bc] = True
            pin_com_dec_seq_lens.numpy()[b_com:bc] = S1

        if b_other < bo:
            pin_oth_req_slots.numpy()[b_other:bo] = self.max_num_reqs
            pin_oth_offsets.numpy()[b_other:bo] = 0
            pin_oth_prev_tok.numpy()[b_other:bo] = 0
            pin_oth_prev_null.numpy()[b_other:bo] = True
            pin_oth_pos.numpy()[b_other:bo] = 0
            pin_oth_slots.numpy()[b_other:bo] = -1
            pin_oth_seq_lens.numpy()[b_other:bo] = 1
            if pin_oth_ages is not None:
                pin_oth_ages.numpy()[b_other:bo] = 0
            if pin_oth_eligible is not None:
                pin_oth_eligible.numpy()[b_other:bo] = False
            if pin_oth_blk_refs is not None:
                pin_oth_blk_refs.numpy()[b_other:bo] = 0

        # Part 1: L0..L30 dual-stream encoder + clean L31.input_layernorm
        enc.clean_ids[:n_pad_toks_c].copy_(pin_clean_ids[:n_pad_toks_c], non_blocking=True)
        enc.clean_positions[:n_pad_toks_c].copy_(pin_clean_pos[:n_pad_toks_c], non_blocking=True)
        enc.clean_slots[:n_pad_toks_c].copy_(pin_clean_slots[:n_pad_toks_c], non_blocking=True)
        enc.noisy_ids[:bc].copy_(pin_noisy_ids[:bc], non_blocking=True)
        enc.noisy_positions[:bc].copy_(pin_noisy_pos[:bc], non_blocking=True)
        enc.req_slots[:bc].copy_(pin_com_req_slots[:bc], non_blocking=True)
        enc.p1_seq_lens[:bc].copy_(pin_com_seq_lens[:bc], non_blocking=True)
        enc.p2_prefix_lens[:bc].copy_(pin_com_p2_plens[:bc], non_blocking=True)

        if enc.p1_sched_meta is not None:
            self._refresh_fa3_sched(
                enc.p1_sched_meta, bc, S, enc.p1_seq_lens, enc.p1_qsl, True, enc.p1_num_splits
            )
        if enc.p2_sched_meta is not None:
            self._refresh_fa3_sched(
                enc.p2_sched_meta,
                bc,
                S,
                enc.p2_prefix_lens,
                enc.p2_cu_seqlens_q,
                False,
                enc.p2_num_splits,
            )

        # Part 2: Unified 5L decoder inputs
        mix.req_slots_all[:bc].copy_(pin_com_req_slots[:bc], non_blocking=True)
        mix.req_slots_all[bc:].copy_(pin_oth_req_slots[:bo], non_blocking=True)
        mix.offsets_all[bc:].copy_(pin_oth_offsets[:bo], non_blocking=True)
        mix.prev_tok_all[:bc].copy_(pin_com_prev_tok[:bc], non_blocking=True)
        mix.prev_tok_all[bc:].copy_(pin_oth_prev_tok[:bo], non_blocking=True)
        mix.prev_null_all[:bc].copy_(pin_com_prev_null[:bc], non_blocking=True)
        mix.prev_null_all[bc:].copy_(pin_oth_prev_null[:bo], non_blocking=True)
        mix.positions_all[:n_pad_dec_c].copy_(pin_com_dec_pos[:n_pad_dec_c], non_blocking=True)
        mix.positions_all[n_pad_dec_c:].copy_(pin_oth_pos[:bo], non_blocking=True)
        mix.slot_mapping_all[:n_pad_dec_c].copy_(pin_com_dec_slots[:n_pad_dec_c], non_blocking=True)
        mix.slot_mapping_all[n_pad_dec_c:].copy_(pin_oth_slots[:bo], non_blocking=True)
        mix.seq_lens_all[:bc].copy_(pin_com_dec_seq_lens[:bc], non_blocking=True)
        mix.seq_lens_all[bc:].copy_(pin_oth_seq_lens[:bo], non_blocking=True)
        if mix.ages_oth is not None and pin_oth_ages is not None:
            mix.ages_oth[:bo].copy_(pin_oth_ages[:bo], non_blocking=True)
        if mix.eligible_oth is not None and pin_oth_eligible is not None:
            mix.eligible_oth[:bo].copy_(pin_oth_eligible[:bo], non_blocking=True)
        if mix.blk_refs_oth is not None and pin_oth_blk_refs is not None:
            mix.blk_refs_oth[:bo].copy_(pin_oth_blk_refs[:bo], non_blocking=True)

        if mix.sched_meta is not None:
            self._refresh_fa3_sched(
                mix.sched_meta,
                bc + bo,
                S1,
                mix.seq_lens_all,
                mix.qsl_all,
                True,
                mix.num_splits,
                max_seqlen_k=self.aligned_max_seq_len,
            )

        enc.graph.replay()
        mix.graph.replay()
        logits_com = mix.logits_all_out[:b_com]
        logits_oth = mix.logits_all_out[bc : bc + b_other]
        trig_oth = mix.trig_oth_out[:b_other] if mix.trig_oth_out is not None else None
        return logits_com, logits_oth, trig_oth

    def replay_p2(
        self,
        bucket: int,
        b_enc: int,
        *,
        pin_noisy_ids: torch.Tensor,
        pin_positions: torch.Tensor,
        pin_req_slots: torch.Tensor,
        pin_prefix_lens: torch.Tensor,
    ) -> None:
        cg = self.p2_graphs[bucket]
        if b_enc < bucket:
            pin_noisy_ids.numpy()[b_enc:bucket] = 0
            pin_positions.numpy()[b_enc:bucket] = 0
            pin_req_slots.numpy()[b_enc:bucket] = self.max_num_reqs
            pin_prefix_lens.numpy()[b_enc:bucket] = 0

        cg.noisy_ids[:bucket].copy_(pin_noisy_ids[:bucket], non_blocking=True)
        cg.positions[:bucket].copy_(pin_positions[:bucket], non_blocking=True)
        cg.req_slots[:bucket].copy_(pin_req_slots[:bucket], non_blocking=True)
        cg.prefix_lens[:bucket].copy_(pin_prefix_lens[:bucket], non_blocking=True)

        if cg.sched_meta is not None:
            self._refresh_fa3_sched(
                cg.sched_meta,
                bucket,
                self.cfg.block_size,
                cg.prefix_lens,
                cg.cu_seqlens_q,
                False,
                cg.num_splits,
            )

        cg.graph.replay()

    def replay_p12_fused(
        self,
        bucket: int,
        b_com: int,
        *,
        pin_clean_ids: torch.Tensor,
        pin_clean_pos: torch.Tensor,
        pin_clean_slots: torch.Tensor,
        pin_noisy_ids: torch.Tensor,
        pin_noisy_pos: torch.Tensor,
        pin_req_slots: torch.Tensor,
        pin_seq_lens: torch.Tensor,
        pin_dec_pos: torch.Tensor,
        pin_dec_slots: torch.Tensor,
        pin_prev_tok: torch.Tensor,
        pin_prev_null: torch.Tensor,
        pin_dec_seq_lens: torch.Tensor,
        pin_p2_prefix_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        S = self.cfg.block_size
        S1 = S + 1
        n_toks = b_com * S
        n_pad_toks = bucket * S
        n_dec_toks = b_com * S1
        n_pad_dec_toks = bucket * S1
        cg = self.p12_graphs[bucket]
        assert (
            cg.dec_positions is not None
            and cg.dec_slots is not None
            and cg.prev_tok is not None
            and cg.prev_null is not None
            and cg.dec_seq_lens is not None
            and cg.dec_qsl is not None
            and cg.logits_out is not None
        )
        if b_com < bucket:
            pin_clean_ids.numpy()[n_toks:n_pad_toks] = 0
            pin_clean_pos.numpy()[n_toks:n_pad_toks] = 0
            pin_clean_slots.numpy()[n_toks:n_pad_toks] = -1
            pin_noisy_ids.numpy()[b_com:bucket] = 0
            pin_noisy_pos.numpy()[b_com:bucket] = 0
            pin_req_slots.numpy()[b_com:bucket] = self.max_num_reqs
            pin_seq_lens.numpy()[b_com:bucket] = S
            pin_dec_pos.numpy()[n_dec_toks:n_pad_dec_toks] = 0
            pin_dec_slots.numpy()[n_dec_toks:n_pad_dec_toks] = -1
            pin_prev_tok.numpy()[b_com:bucket] = 0
            pin_prev_null.numpy()[b_com:bucket] = True
            pin_dec_seq_lens.numpy()[b_com:bucket] = S1
            if pin_p2_prefix_lens is not None:
                pin_p2_prefix_lens.numpy()[b_com:bucket] = 0

        cg.clean_ids[:n_pad_toks].copy_(pin_clean_ids[:n_pad_toks], non_blocking=True)
        cg.clean_positions[:n_pad_toks].copy_(pin_clean_pos[:n_pad_toks], non_blocking=True)
        cg.clean_slots[:n_pad_toks].copy_(pin_clean_slots[:n_pad_toks], non_blocking=True)
        cg.noisy_ids[:bucket].copy_(pin_noisy_ids[:bucket], non_blocking=True)
        cg.noisy_positions[:bucket].copy_(pin_noisy_pos[:bucket], non_blocking=True)
        cg.req_slots[:bucket].copy_(pin_req_slots[:bucket], non_blocking=True)
        cg.p1_seq_lens[:bucket].copy_(pin_seq_lens[:bucket], non_blocking=True)
        cg.dec_positions[:n_pad_dec_toks].copy_(pin_dec_pos[:n_pad_dec_toks], non_blocking=True)
        cg.dec_slots[:n_pad_dec_toks].copy_(pin_dec_slots[:n_pad_dec_toks], non_blocking=True)
        cg.prev_tok[:bucket].copy_(pin_prev_tok[:bucket], non_blocking=True)
        cg.prev_null[:bucket].copy_(pin_prev_null[:bucket], non_blocking=True)
        cg.dec_seq_lens[:bucket].copy_(pin_dec_seq_lens[:bucket], non_blocking=True)
        if pin_p2_prefix_lens is not None:
            cg.p2_prefix_lens[:bucket].copy_(pin_p2_prefix_lens[:bucket], non_blocking=True)
        elif b_com < bucket:
            cg.p2_prefix_lens[:b_com].copy_(pin_seq_lens[:b_com], non_blocking=True)
            cg.p2_prefix_lens[b_com:bucket].zero_()
        else:
            cg.p2_prefix_lens[:bucket].copy_(pin_seq_lens[:bucket], non_blocking=True)

        if cg.p1_sched_meta is not None:
            self._refresh_fa3_sched(
                cg.p1_sched_meta, bucket, S, cg.p1_seq_lens, cg.p1_qsl, True, cg.p1_num_splits
            )
        if cg.p2_sched_meta is not None:
            self._refresh_fa3_sched(
                cg.p2_sched_meta, bucket, S, cg.p2_prefix_lens, cg.p2_cu_seqlens_q, False, cg.p2_num_splits
            )
        if cg.dec_sched_meta is not None:
            self._refresh_fa3_sched(
                cg.dec_sched_meta,
                bucket,
                S1,
                cg.dec_seq_lens,
                cg.dec_qsl,
                True,
                cg.dec_num_splits,
                max_seqlen_k=self.aligned_max_seq_len,
            )

        cg.graph.replay()
        return cg.logits_out[:b_com]
