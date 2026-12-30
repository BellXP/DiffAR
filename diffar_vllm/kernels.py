"""Custom Triton & Hopper FA3 kernels for DiffAR v1.2 vLLM serving.

Provides:
1. ``diffar_noisy_enc_attn_triton``: Layout-agnostic paged-prefix + ephemeral
   16x16 bidirectional noisy-block attention (fallback for non-FA3 backends).
2. ``diffar_self16_merge_lse_triton`` & ``diffar_noisy_enc_attn_fa3``:
   Hopper FA3 paged-prefix attention (``causal=False, return_softmax_lse=True``)
   merged with a single fused 16x16 bidirectional self-block + exact natural-log
   fp32 LSE merge Triton kernel. Zero KV writes, zero materialized masks.
3. ``fused_gated_lora_apply``: Fast saddle-free bottleneck-gated LoRA with
   fused Triton fp32 sigmoid gate, optional fused Triton Gate+LoRA_B+Add
   for small M on SM90 (``Opt-E2``), and cuBLAS ``addmm_`` residual merge.
4. ``fused_prev_emb_rmsnorm``: Fused previous-token embedding (with exact
   ``prev_is_null > mask_token_id`` priority) + FP32 RMSNorm (``Opt-E1``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_LOG2_E = 1.4426950408889634

try:
    from vllm.v1.attention.backends.fa_utils import (
        flash_attn_varlen_func as _fa_varlen_func,
        get_flash_attn_version as _get_fa_version,
        get_scheduler_metadata as _fa_get_sched_meta,
        is_flash_attn_varlen_func_available as _fa_varlen_available,
    )
except Exception:  # pragma: no cover - non-vLLM standalone import fallback
    _fa_varlen_func = None
    _get_fa_version = None
    _fa_get_sched_meta = None
    _fa_varlen_available = None


def can_use_fa3_noisy_enc(
    kv_cache: torch.Tensor,
    *,
    block_size: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
) -> bool:
    """Return True iff Hopper FA3 prefix + LSE-merge path is supported for ``kv_cache``."""
    if _fa_varlen_func is None or _get_fa_version is None or _fa_varlen_available is None:
        return False
    if not _fa_varlen_available():
        return False
    if _get_fa_version() != 3:
        return False
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 5:
        return False
    # Expect FA NHD layout: (2, num_blocks, block_size, num_kv_heads, head_dim)
    if (
        kv_cache.shape[0] != 2
        or kv_cache.shape[2] != block_size
        or kv_cache.shape[3] != num_kv_heads
        or kv_cache.shape[4] != head_dim
    ):
        return False
    return kv_cache.dtype in (torch.bfloat16, torch.float16)


def compute_fa3_noisy_enc_scheduler_metadata(
    *,
    batch_size: int,
    block_size: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    prefix_lens: torch.Tensor,
    qkv_dtype: torch.dtype,
    cu_seqlens_q: torch.Tensor,
    num_splits: int = 0,
) -> torch.Tensor | None:
    """Compute Hopper FA3 scheduler_metadata once for all 31 encoder layers."""
    if _fa_get_sched_meta is None:
        return None
    return _fa_get_sched_meta(
        batch_size=batch_size,
        max_seqlen_q=block_size,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        headdim=head_dim,
        cache_seqlens=prefix_lens,
        qkv_dtype=qkv_dtype,
        cu_seqlens_q=cu_seqlens_q,
        page_size=block_size,
        causal=False,
        window_size=(-1, -1),
        num_splits=num_splits,
    )


@triton.jit
def _diffar_noisy_enc_attn_kernel(
    Q_ptr,
    K_blk_ptr,
    V_blk_ptr,
    K_cache_ptr,
    V_cache_ptr,
    block_table_ptr,
    prefix_lens_ptr,
    Out_ptr,
    qk_scale,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_q_d,
    stride_kb_b,
    stride_kb_s,
    stride_kb_h,
    stride_kb_d,
    stride_vb_b,
    stride_vb_s,
    stride_vb_h,
    stride_vb_d,
    stride_kc_blk,
    stride_kc_tok,
    stride_kc_h,
    stride_kc_d,
    stride_vc_blk,
    stride_vc_tok,
    stride_vc_h,
    stride_vc_d,
    stride_bt_b,
    stride_o_b,
    stride_o_s,
    stride_o_h,
    stride_o_d,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    M_PACKED: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h_kv = tl.program_id(1).to(tl.int64)

    offs_m = tl.arange(0, M_PACKED)
    offs_g = (offs_m // BLOCK_SIZE).to(tl.int64)
    offs_s = (offs_m % BLOCK_SIZE).to(tl.int64)
    offs_qh = pid_h_kv * GQA_GROUP + offs_g
    offs_n = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

    q_ptrs = (
        Q_ptr
        + pid_b * stride_q_b
        + offs_s[:, None] * stride_q_s
        + offs_qh[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d
    )
    q = tl.load(q_ptrs)

    m_i = tl.full([M_PACKED], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_PACKED], dtype=tl.float32)
    acc = tl.zeros([M_PACKED, HEAD_DIM], dtype=tl.float32)

    prefix_len = tl.load(prefix_lens_ptr + pid_b)
    num_prefix_blocks = prefix_len // BLOCK_SIZE
    bt_row_ptr = block_table_ptr + pid_b * stride_bt_b

    k_base_h = K_cache_ptr + pid_h_kv * stride_kc_h
    v_base_h = V_cache_ptr + pid_h_kv * stride_vc_h

    for bi in range(0, num_prefix_blocks):
        phys = tl.load(bt_row_ptr + bi).to(tl.int64)
        k_ptrs = (
            k_base_h
            + phys * stride_kc_blk
            + offs_n[:, None] * stride_kc_tok
            + offs_d[None, :] * stride_kc_d
        )
        v_ptrs = (
            v_base_h
            + phys * stride_vc_blk
            + offs_n[:, None] * stride_vc_tok
            + offs_d[None, :] * stride_vc_d
        )
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m_i = m_ij

    kb_ptrs = (
        K_blk_ptr
        + pid_b * stride_kb_b
        + offs_n[:, None] * stride_kb_s
        + pid_h_kv * stride_kb_h
        + offs_d[None, :] * stride_kb_d
    )
    vb_ptrs = (
        V_blk_ptr
        + pid_b * stride_vb_b
        + offs_n[:, None] * stride_vb_s
        + pid_h_kv * stride_vb_h
        + offs_d[None, :] * stride_vb_d
    )
    k_blk = tl.load(kb_ptrs)
    v_blk = tl.load(vb_ptrs)

    qk = tl.dot(q, tl.trans(k_blk), out_dtype=tl.float32) * qk_scale
    m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
    p = tl.math.exp2(qk - m_ij[:, None])
    alpha = tl.math.exp2(m_i - m_ij)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk, out_dtype=tl.float32)

    out = (acc / l_i[:, None]).to(Out_ptr.dtype.element_ty)
    o_ptrs = (
        Out_ptr
        + pid_b * stride_o_b
        + offs_s[:, None] * stride_o_s
        + offs_qh[:, None] * stride_o_h
        + offs_d[None, :] * stride_o_d
    )
    tl.store(o_ptrs, out)


@triton.jit
def _diffar_self16_merge_lse_kernel(
    Q_ptr,
    K_blk_ptr,
    V_blk_ptr,
    PrefixOut_ptr,
    PrefixLSE_ptr,
    Out_ptr,
    sm_scale,
    # Q strides: [B_enc, S, H_q, D]
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_q_d,
    # K_blk / V_blk strides: [B_enc, S, H_kv, D]
    stride_kb_b,
    stride_kb_s,
    stride_kb_h,
    stride_kb_d,
    stride_vb_b,
    stride_vb_s,
    stride_vb_h,
    stride_vb_d,
    # PrefixOut strides: [B_enc * S, H_q, D]
    stride_po_tok,
    stride_po_h,
    stride_po_d,
    # PrefixLSE strides: [H_q, B_enc * S] (natural log, base e, fp32)
    stride_pl_h,
    stride_pl_tok,
    # Out strides: [B_enc, S, H_q, D]
    stride_o_b,
    stride_o_s,
    stride_o_h,
    stride_o_d,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    M_PACKED: tl.constexpr,
):
    """Fused 16x16 bidirectional self-block attention + natural-log fp32 LSE merge with FA3 prefix."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h_kv = tl.program_id(1).to(tl.int64)

    offs_m = tl.arange(0, M_PACKED)
    offs_g = (offs_m // BLOCK_SIZE).to(tl.int64)
    offs_s = (offs_m % BLOCK_SIZE).to(tl.int64)
    offs_qh = pid_h_kv * GQA_GROUP + offs_g
    offs_tok = pid_b * BLOCK_SIZE + offs_s
    offs_n = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

    # 1. Load Q [64, 128] and ephemeral K_blk, V_blk [16, 128]
    q = tl.load(
        Q_ptr
        + pid_b * stride_q_b
        + offs_s[:, None] * stride_q_s
        + offs_qh[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d
    )
    k_blk = tl.load(
        K_blk_ptr
        + pid_b * stride_kb_b
        + offs_n[:, None] * stride_kb_s
        + pid_h_kv * stride_kb_h
        + offs_d[None, :] * stride_kb_d
    )
    v_blk = tl.load(
        V_blk_ptr
        + pid_b * stride_vb_b
        + offs_n[:, None] * stride_vb_s
        + pid_h_kv * stride_vb_h
        + offs_d[None, :] * stride_vb_d
    )

    # 2. Unmasked 16x16 bidirectional self-block in natural log (base e, fp32)
    scores = tl.dot(q, tl.trans(k_blk), out_dtype=tl.float32) * sm_scale
    m_s = tl.max(scores, axis=1)
    p_s = tl.exp(scores - m_s[:, None])
    l_s = tl.sum(p_s, axis=1)
    lse_s = m_s + tl.log(l_s)
    acc_s = tl.dot(p_s.to(v_blk.dtype), v_blk, out_dtype=tl.float32)

    # 3. Load FA3 prefix_lse (base e, fp32) and prefix_out (cast fp32)
    lse_p = tl.load(PrefixLSE_ptr + offs_qh * stride_pl_h + offs_tok * stride_pl_tok).to(tl.float32)
    o_p = tl.load(
        PrefixOut_ptr
        + offs_tok[:, None] * stride_po_tok
        + offs_qh[:, None] * stride_po_h
        + offs_d[None, :] * stride_po_d
    ).to(tl.float32)

    # 4. Exact fp32 LSE merge with prefix_len == 0 / 0 * NaN guard
    lse_p = tl.where(lse_p == float("inf"), float("-inf"), lse_p)
    has_prefix = lse_p > -1e30
    o_p = tl.where(has_prefix[:, None], o_p, 0.0)
    max_lse = tl.maximum(lse_p, lse_s)
    w_p = tl.exp(lse_p - max_lse)
    w_s = tl.exp(lse_s - max_lse)
    out_fp32 = (w_p[:, None] * o_p + (w_s / l_s)[:, None] * acc_s) / (w_p + w_s)[:, None]

    tl.store(
        Out_ptr
        + pid_b * stride_o_b
        + offs_s[:, None] * stride_o_s
        + offs_qh[:, None] * stride_o_h
        + offs_d[None, :] * stride_o_d,
        out_fp32.to(Out_ptr.dtype.element_ty),
    )


def diffar_self16_merge_lse_triton(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    prefix_out: torch.Tensor,
    prefix_lse: torch.Tensor,
    *,
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel 16x16 self-block attention + fp32 LSE merge with FA3 prefix output."""
    b_enc, block_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_blk.shape[2]
    gqa_group = num_q_heads // num_kv_heads
    if out is None:
        out = torch.empty_like(q)
    if b_enc == 0:
        return out
    if sm_scale is None:
        sm_scale = head_dim**-0.5

    # FA3 returns prefix_lse as (H_q, B_enc*S) or (B_enc*S, H_q) depending on layout;
    # normalize strides dynamically by inspecting shape.
    total_toks = b_enc * block_size
    if prefix_lse.shape == (num_q_heads, total_toks):
        stride_pl_h, stride_pl_tok = prefix_lse.stride(0), prefix_lse.stride(1)
    elif prefix_lse.shape == (total_toks, num_q_heads):
        stride_pl_tok, stride_pl_h = prefix_lse.stride(0), prefix_lse.stride(1)
    else:
        raise ValueError(
            f"Unexpected prefix_lse shape {tuple(prefix_lse.shape)} for H_q={num_q_heads}, toks={total_toks}"
        )

    grid = (b_enc, num_kv_heads)
    _diffar_self16_merge_lse_kernel[grid](
        q,
        k_blk,
        v_blk,
        prefix_out,
        prefix_lse,
        out,
        float(sm_scale),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k_blk.stride(0),
        k_blk.stride(1),
        k_blk.stride(2),
        k_blk.stride(3),
        v_blk.stride(0),
        v_blk.stride(1),
        v_blk.stride(2),
        v_blk.stride(3),
        prefix_out.stride(0),
        prefix_out.stride(1),
        prefix_out.stride(2),
        stride_pl_h,
        stride_pl_tok,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        GQA_GROUP=gqa_group,
        M_PACKED=gqa_group * block_size,
        num_warps=4,
        num_stages=2,
    )
    return out


def diffar_noisy_enc_attn_fa3(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_k: int,
    sm_scale: float | None = None,
    scheduler_metadata: torch.Tensor | None = None,
    num_splits: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hopper FA3 paged-prefix attention + fused 16x16 self-block LSE merge."""
    b_enc, block_size, num_q_heads, head_dim = q.shape
    if out is None:
        out = torch.empty_like(q)
    if b_enc == 0:
        return out
    if sm_scale is None:
        sm_scale = head_dim**-0.5

    q_flat = q.reshape(b_enc * block_size, num_q_heads, head_dim)
    k_cache, v_cache = kv_cache.unbind(0)

    prefix_out, prefix_lse = _fa_varlen_func(
        q=q_flat,
        k=k_cache,
        v=v_cache,
        max_seqlen_q=block_size,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=prefix_lens,
        softmax_scale=float(sm_scale),
        causal=False,
        block_table=block_table,
        return_softmax_lse=True,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
        fa_version=3,
    )
    return diffar_self16_merge_lse_triton(
        q, k_blk, v_blk, prefix_out, prefix_lse, sm_scale=sm_scale, out=out
    )


def extract_kv_cache_views_and_strides(
    kv_cache: torch.Tensor,
    *,
    block_size: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Extract (k_cache, v_cache, k_strides_bthd, v_strides_bthd) from a 5D vLLM KV cache tensor."""
    if kv_cache.ndim != 5:
        raise ValueError(f"Expected 5D kv_cache tensor, got shape {tuple(kv_cache.shape)}")
    shape = kv_cache.shape
    if shape[0] == 2:
        k_cache, v_cache = kv_cache[0], kv_cache[1]
    elif shape[1] == 2:
        k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]
    else:
        raise ValueError(f"Unrecognized kv_cache layout {tuple(shape)}.")

    ks = k_cache.shape
    if ks[3] != head_dim:
        raise ValueError(f"Expected head_dim={head_dim} at dim -1, got {tuple(ks)}")
    if ks[1] == block_size and ks[2] == num_kv_heads:
        k_strides = (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3))
        v_strides = (v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3))
    elif ks[1] == num_kv_heads and ks[2] == block_size:
        k_strides = (k_cache.stride(0), k_cache.stride(2), k_cache.stride(1), k_cache.stride(3))
        v_strides = (v_cache.stride(0), v_cache.stride(2), v_cache.stride(1), v_cache.stride(3))
    else:
        raise ValueError(
            f"KV cache inner shape {tuple(ks)} incompatible with "
            f"block_size={block_size}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )
    return k_cache, v_cache, k_strides, v_strides


def diffar_noisy_enc_attn_triton(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    block_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    *,
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
    kv_strides: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None,
) -> torch.Tensor:
    """Layout-agnostic Triton paged-prefix + 16x16 bidirectional noisy-block attention."""
    b_enc, block_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_blk.shape[2]
    assert k_blk.shape == (b_enc, block_size, num_kv_heads, head_dim)
    assert v_blk.shape == (b_enc, block_size, num_kv_heads, head_dim)
    assert num_q_heads % num_kv_heads == 0
    gqa_group = num_q_heads // num_kv_heads

    if out is None:
        out = torch.empty_like(q)
    if b_enc == 0:
        return out

    if isinstance(kv_cache, tuple):
        k_cache, v_cache = kv_cache
        if kv_strides is not None:
            k_strides, v_strides = kv_strides
        else:
            k_strides = (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3))
            v_strides = (v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3))
    else:
        k_cache, v_cache, k_strides, v_strides = extract_kv_cache_views_and_strides(
            kv_cache, block_size=block_size, num_kv_heads=num_kv_heads, head_dim=head_dim
        )

    if sm_scale is None:
        sm_scale = head_dim**-0.5
    qk_scale = float(sm_scale) * _LOG2_E

    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    if prefix_lens.dtype != torch.int32:
        prefix_lens = prefix_lens.to(torch.int32)

    grid = (b_enc, num_kv_heads)
    _diffar_noisy_enc_attn_kernel[grid](
        q,
        k_blk,
        v_blk,
        k_cache,
        v_cache,
        block_table,
        prefix_lens,
        out,
        qk_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k_blk.stride(0),
        k_blk.stride(1),
        k_blk.stride(2),
        k_blk.stride(3),
        v_blk.stride(0),
        v_blk.stride(1),
        v_blk.stride(2),
        v_blk.stride(3),
        k_strides[0],
        k_strides[1],
        k_strides[2],
        k_strides[3],
        v_strides[0],
        v_strides[1],
        v_strides[2],
        v_strides[3],
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        GQA_GROUP=gqa_group,
        M_PACKED=gqa_group * block_size,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _gated_bottleneck_kernel(
    ag_ptr,
    out_ptr,
    n_rows,
    stride_ag_row,
    stride_out_row,
    scale2,
    RANK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = row_offs < n_rows
    col_offs = tl.arange(0, RANK)

    base = ag_ptr + row_offs[:, None] * stride_ag_row
    a = tl.load(base + col_offs[None, :], mask=row_mask[:, None], other=0.0)
    g = tl.load(base + (RANK + col_offs)[None, :], mask=row_mask[:, None], other=0.0)

    g_fp32 = g.to(tl.float32)
    gate_fp32 = scale2 * (1.0 / (1.0 + tl.exp(-g_fp32)))
    gated_h = gate_fp32.to(a.dtype) * a

    out_ptrs = out_ptr + row_offs[:, None] * stride_out_row + col_offs[None, :]
    tl.store(out_ptrs, gated_h, mask=row_mask[:, None])


def fused_gated_bottleneck(ag: torch.Tensor, scale2: float = 4.0) -> torch.Tensor:
    """Single-kernel fp32-sigmoid gated bottleneck: ``[N, 2*r] -> [N, r]``."""
    orig_shape = ag.shape[:-1]
    two_r = ag.shape[-1]
    rank = two_r // 2
    ag_2d = ag.reshape(-1, two_r)
    n_rows = ag_2d.shape[0]
    if n_rows == 0:
        return ag.new_empty((*orig_shape, rank))

    if ag_2d.is_cuda and (rank & (rank - 1)) == 0 and rank <= 1024:
        out_2d = torch.empty((n_rows, rank), dtype=ag_2d.dtype, device=ag_2d.device)
        rows_per_cta = 4 if n_rows >= 4 else 1
        grid = (triton.cdiv(n_rows, rows_per_cta),)
        _gated_bottleneck_kernel[grid](
            ag_2d,
            out_2d,
            n_rows,
            ag_2d.stride(0),
            out_2d.stride(0),
            float(scale2),
            RANK=rank,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        return out_2d.reshape(*orig_shape, rank)

    a, g = ag.chunk(2, dim=-1)
    return (float(scale2) * torch.sigmoid(g.float())).to(a.dtype) * a


# Opt-E2: highest M dispatched to fused Triton Gate+LoRA_B+Add (tuned by SM90 microbenchmark gate)
_TRITON_LORA_B_MAX_M: int = 32
_TRITON_LORA_B_SUPPORTED_DOUTS: tuple[int, ...] = (2560, 6144, 19456)


@triton.jit
def _fused_gated_lora_b_add_kernel(
    AG_ptr,           # [M, 256] bf16 contiguous, stride (256, 1)
    B_ptr,            # [D_OUT, 128] bf16 contiguous, stride (128, 1)
    Base_ptr,         # [M, D_OUT] bf16, stride (stride_base_row, 1)
    m_rows,           # int32 (1 <= m_rows <= 32)
    stride_base_row,  # int64 (D_OUT or 17 * D_OUT — always % 16 == 0!)
    scale2,           # float32 (4.0)
    D_OUT: tl.constexpr,    # 2560, 6144, or 19456 (all % 64 == 0!)
    RANK: tl.constexpr,     # 128
    BLOCK_M: tl.constexpr,  # 16 (for m_rows <= 16) or 32 (for 17 <= m_rows <= 32)
    BLOCK_N: tl.constexpr,  # 64 (for D_OUT <= 6144 -> 40/96 CTAs) or 128 (for 19456 -> 152 CTAs)
):
    pid_n = tl.program_id(0).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, RANK)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < m_rows

    # 1. Load [M, 256] from L2 cache & compute exact fp32-sigmoid gated_h [BLOCK_M, 128] in registers
    ag_row = AG_ptr + offs_m[:, None] * (2 * RANK)
    a = tl.load(ag_row + offs_r[None, :], mask=m_mask[:, None], other=0.0)
    g = tl.load(ag_row + (RANK + offs_r)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    gate = (scale2 * (1.0 / (1.0 + tl.exp(-g)))).to(a.dtype)
    gated_h = gate * a  # [BLOCK_M, 128] bf16 (padded rows = 0.0)

    # 2. Single coalesced load of lora_B[offs_n, 0:128] + 1-step FP32 Tensor-Core MMA (ZERO K-loop!)
    b_tile = tl.load(B_ptr + offs_n[:, None] * RANK + offs_r[None, :])  # [BLOCK_N, 128] (D_OUT % BLOCK_N == 0!)
    delta = tl.dot(gated_h, tl.trans(b_tile), out_dtype=tl.float32)     # [BLOCK_M, BLOCK_N] fp32

    # 3. Strided in-place residual add onto Base_ptr
    base_ptrs = Base_ptr + offs_m.to(tl.int64)[:, None] * stride_base_row + offs_n[None, :]
    base_val = tl.load(base_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
    tl.store(base_ptrs, (base_val + delta).to(a.dtype), mask=m_mask[:, None])


def fused_gated_lora_b_add_triton(
    ag: torch.Tensor,
    lora_b: torch.Tensor,
    base_2d: torch.Tensor,
    scale2: float = 4.0,
) -> None:
    """Fused fp32-sigmoid gate + zero-K-loop LoRA_B MMA + strided in-place add (Opt-E2)."""
    m_rows = int(ag.shape[0])
    rank = int(lora_b.shape[1])
    d_out = int(lora_b.shape[0])
    block_m = 16 if m_rows <= 16 else 32
    block_n = 128 if d_out >= 19456 else 64
    if not ag.is_contiguous():
        ag = ag.contiguous()
    if not lora_b.is_contiguous():
        lora_b = lora_b.contiguous()
    grid = (d_out // block_n,)
    _fused_gated_lora_b_add_kernel[grid](
        ag,
        lora_b,
        base_2d,
        m_rows,
        int(base_2d.stride(0)),
        float(scale2),
        D_OUT=d_out,
        RANK=rank,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=1,
    )


def fused_gated_lora_apply(
    x: torch.Tensor,
    base_out: torch.Tensor,
    lora_ag: torch.Tensor,
    lora_b: torch.Tensor,
    scale2: float = 4.0,
    *,
    inplace: bool = True,
) -> torch.Tensor:
    """Apply DiffAR saddle-free Gated-LoRA delta onto ``base_out``."""
    if x.numel() == 0:
        return base_out

    orig_shape = base_out.shape
    x_2d = x.reshape(-1, x.shape[-1])
    base_2d = base_out.reshape(-1, base_out.shape[-1])
    m_rows = x_2d.shape[0]
    d_out = base_2d.shape[1]
    rank = lora_b.shape[1]

    ag = F.linear(x_2d, lora_ag)

    can_inplace = (
        inplace
        and base_2d.stride(-1) == 1
        and (m_rows <= 1 or base_2d.stride(0) >= d_out)
    )
    if (
        can_inplace
        and x_2d.is_cuda
        and rank == 128
        and d_out in _TRITON_LORA_B_SUPPORTED_DOUTS
        and 1 <= m_rows <= _TRITON_LORA_B_MAX_M
        and ag.dtype == lora_b.dtype == base_2d.dtype
        and (m_rows <= 1 or base_2d.stride(0) % 16 == 0)
    ):
        fused_gated_lora_b_add_triton(ag, lora_b, base_2d, scale2=scale2)
        return base_out

    gated_h = fused_gated_bottleneck(ag, scale2=scale2)

    if can_inplace:
        base_2d.addmm_(gated_h, lora_b.t())
        return base_out

    out_2d = torch.addmm(base_2d, gated_h, lora_b.t())
    return out_2d.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Opt-E1: Fused Triton prev_token_embedding + FP32 RMSNorm (no n_rows arg!)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_prev_emb_rmsnorm_kernel(
    PrevTok_ptr,      # [N] int64
    PrevNull_ptr,     # [N] bool / uint8
    EmbedW_ptr,       # [V_pad, H] bf16, stride (H, 1)
    MaskEmb_ptr,      # [H] bf16
    NullEmb_ptr,      # [H] bf16
    NormW_ptr,        # [H] bf16
    NormedOut_ptr,    # [N, H] bf16, stride (H, 1)
    PrevEmbOut_ptr,   # [N, H] bf16 or dummy ptr when STORE_PREV_EMB=False
    eps,              # float32 (1e-6)
    inv_h,            # float32 (1.0 / 2560.0)
    mask_token_id,    # int64 (151669)
    vocab_size,       # int64 (151936)
    HIDDEN_SIZE: tl.constexpr,     # 2560
    BLOCK_H: tl.constexpr,         # 4096
    STORE_PREV_EMB: tl.constexpr,  # False or True
):
    pid = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < HIDDEN_SIZE
    is_null = tl.load(PrevNull_ptr + pid).to(tl.int1)
    tok = tl.load(PrevTok_ptr + pid).to(tl.int64)
    is_mask = tok == mask_token_id
    tok_safe = tl.maximum(0, tl.minimum(tok, vocab_size - 1))
    src_ptr = tl.where(
        is_null,
        NullEmb_ptr + offs_h,
        tl.where(is_mask, MaskEmb_ptr + offs_h, EmbedW_ptr + tok_safe * HIDDEN_SIZE + offs_h),
    )
    emb_bf16 = tl.load(src_ptr, mask=h_mask, other=0.0)
    if STORE_PREV_EMB:
        tl.store(PrevEmbOut_ptr + pid * HIDDEN_SIZE + offs_h, emb_bf16, mask=h_mask)
    xf = emb_bf16.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(xf * xf, axis=0) * inv_h + eps)
    nw = tl.load(NormW_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    normed = (xf * rstd * nw).to(NormedOut_ptr.dtype.element_ty)
    tl.store(NormedOut_ptr + pid * HIDDEN_SIZE + offs_h, normed, mask=h_mask)


def fused_prev_emb_rmsnorm(
    prev_tok: torch.Tensor,
    prev_is_null: torch.Tensor,
    embed_weight: torch.Tensor,
    mask_embedding: torch.Tensor,
    null_emb: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    mask_token_id: int = 151669,
    return_prev_emb: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused prev_token_embedding (``prev_is_null > mask_token_id``) + FP32 RMSNorm."""
    orig_shape = prev_tok.shape
    pt_1d = prev_tok.reshape(-1)
    pn_1d = prev_is_null.reshape(-1)
    n_rows = int(pt_1d.shape[0])
    hidden_size = int(embed_weight.shape[1])
    vocab_size = int(embed_weight.shape[0])

    if n_rows == 0:
        normed_empty = torch.empty((*orig_shape, hidden_size), dtype=embed_weight.dtype, device=embed_weight.device)
        emb_empty = (
            torch.empty((*orig_shape, hidden_size), dtype=embed_weight.dtype, device=embed_weight.device)
            if return_prev_emb
            else None
        )
        return normed_empty, emb_empty

    if not pt_1d.is_cuda:
        tok_safe = pt_1d.clamp(0, vocab_size - 1)
        emb = F.embedding(tok_safe, embed_weight)
        emb = torch.where((pt_1d == mask_token_id).unsqueeze(-1), mask_embedding, emb)
        emb = torch.where(pn_1d.unsqueeze(-1), null_emb, emb)
        normed = F.rms_norm(emb, (hidden_size,), norm_weight, eps)
        normed_out = normed.view(*orig_shape, hidden_size)
        return normed_out, (emb.view(*orig_shape, hidden_size) if return_prev_emb else None)

    if not pt_1d.is_contiguous():
        pt_1d = pt_1d.contiguous()
    if not pn_1d.is_contiguous():
        pn_1d = pn_1d.contiguous()

    normed_out = torch.empty((n_rows, hidden_size), dtype=embed_weight.dtype, device=embed_weight.device)
    prev_emb_out = (
        torch.empty((n_rows, hidden_size), dtype=embed_weight.dtype, device=embed_weight.device)
        if return_prev_emb
        else normed_out
    )
    block_h = triton.next_power_of_2(hidden_size)
    # Note: deliberately omit n_rows from kernel args so Triton compiles 1 generic kernel per STORE_PREV_EMB!
    _fused_prev_emb_rmsnorm_kernel[(n_rows,)](
        pt_1d,
        pn_1d,
        embed_weight,
        mask_embedding,
        null_emb,
        norm_weight,
        normed_out,
        prev_emb_out,
        float(eps),
        float(1.0 / hidden_size),
        int(mask_token_id),
        int(vocab_size),
        HIDDEN_SIZE=hidden_size,
        BLOCK_H=block_h,
        STORE_PREV_EMB=bool(return_prev_emb),
        num_warps=8,
    )
    normed_view = normed_out.view(*orig_shape, hidden_size)
    return normed_view, (prev_emb_out.view(*orig_shape, hidden_size) if return_prev_emb else None)


# ---------------------------------------------------------------------------
# DiffAR v1.2: Single-pass Triton fused entropy + top-2 margin kernel
# ---------------------------------------------------------------------------


@triton.jit
def _logit_entropy_top2_single_pass_kernel(
    Logits_ptr,
    Out_ptr,
    valid_vocab_size,
    stride_l_b,
    stride_o_b,
    BLOCK_V: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    row_ptr = Logits_ptr + pid_b * stride_l_b

    m = -float("inf")
    l = 0.0
    s = 0.0
    top1 = -float("inf")
    top2 = -float("inf")

    for start in range(0, valid_vocab_size, BLOCK_V):
        offs_v = start + tl.arange(0, BLOCK_V)
        v_mask = offs_v < valid_vocab_size
        x = tl.load(row_ptr + offs_v, mask=v_mask, other=-float("inf")).to(tl.float32)
        fin_mask = v_mask & (x > -1e30)
        x_safe = tl.where(fin_mask, x, -float("inf"))

        t_max = tl.max(x_safe, axis=0)
        is_max = (x_safe == t_max) & fin_mask
        t_max_cnt = tl.sum(is_max.to(tl.int32), axis=0)
        x_no_max = tl.where(is_max, -float("inf"), x_safe)
        t_second = tl.where(t_max_cnt >= 2, t_max, tl.max(x_no_max, axis=0))

        new_top1 = tl.maximum(top1, t_max)
        new_top2 = tl.where(
            top1 >= t_max, tl.maximum(top2, t_max), tl.maximum(top1, t_second)
        )
        top1 = new_top1
        top2 = new_top2

        m_new = tl.maximum(m, t_max)
        has_prev = l > 0.0
        m_diff = tl.where(has_prev, m - m_new, 0.0)
        alpha = tl.where(has_prev, tl.math.exp2(m_diff * 1.4426950408889634), 0.0)
        t_dx = tl.where(fin_mask, x_safe - m_new, 0.0)
        t_w = tl.where(fin_mask, tl.math.exp2(t_dx * 1.4426950408889634), 0.0)
        l_prev = l
        l = alpha * l_prev + tl.sum(t_w, axis=0)
        s = tl.where(has_prev, alpha * (s + m_diff * l_prev), 0.0) + tl.sum(t_dx * t_w, axis=0)
        m = m_new

    out_row = Out_ptr + pid_b * stride_o_b
    if l > 0.0:
        inv_l = 1.0 / l
        ent = tl.maximum(tl.log(l) - s * inv_l, 0.0)
        p1 = tl.math.exp2((top1 - m) * 1.4426950408889634) * inv_l
        p2 = tl.where(top2 > -1e30, tl.math.exp2((top2 - m) * 1.4426950408889634) * inv_l, 0.0)
        margin = tl.maximum(p1 - p2, 0.0)
        tl.store(out_row + 0, ent)
        tl.store(out_row + 1, p1)
        tl.store(out_row + 2, margin)
    else:
        tl.store(out_row + 0, 0.0)
        tl.store(out_row + 1, 0.0)
        tl.store(out_row + 2, 0.0)


@triton.jit
def _logit_entropy_top2_split_kernel(
    Logits_ptr,
    Partial_ptr,
    valid_vocab_size,
    stride_l_b,
    stride_p_b,
    stride_p_s,
    chunk_size,
    BLOCK_V: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    row_ptr = Logits_ptr + pid_b * stride_l_b

    seg_start = pid_s * chunk_size
    seg_end = tl.minimum(seg_start + chunk_size, valid_vocab_size)

    m = -float("inf")
    l = 0.0
    s = 0.0
    top1 = -float("inf")
    top2 = -float("inf")

    for start in range(seg_start, seg_end, BLOCK_V):
        offs_v = start + tl.arange(0, BLOCK_V)
        v_mask = offs_v < seg_end
        x = tl.load(row_ptr + offs_v, mask=v_mask, other=-float("inf")).to(tl.float32)
        fin_mask = v_mask & (x > -1e30)
        x_safe = tl.where(fin_mask, x, -float("inf"))

        t_max = tl.max(x_safe, axis=0)
        is_max = (x_safe == t_max) & fin_mask
        t_max_cnt = tl.sum(is_max.to(tl.int32), axis=0)
        x_no_max = tl.where(is_max, -float("inf"), x_safe)
        t_second = tl.where(t_max_cnt >= 2, t_max, tl.max(x_no_max, axis=0))

        new_top1 = tl.maximum(top1, t_max)
        new_top2 = tl.where(
            top1 >= t_max, tl.maximum(top2, t_max), tl.maximum(top1, t_second)
        )
        top1 = new_top1
        top2 = new_top2

        m_new = tl.maximum(m, t_max)
        has_prev = l > 0.0
        m_diff = tl.where(has_prev, m - m_new, 0.0)
        alpha = tl.where(has_prev, tl.math.exp2(m_diff * 1.4426950408889634), 0.0)
        t_dx = tl.where(fin_mask, x_safe - m_new, 0.0)
        t_w = tl.where(fin_mask, tl.math.exp2(t_dx * 1.4426950408889634), 0.0)
        l_prev = l
        l = alpha * l_prev + tl.sum(t_w, axis=0)
        s = tl.where(has_prev, alpha * (s + m_diff * l_prev), 0.0) + tl.sum(t_dx * t_w, axis=0)
        m = m_new

    p_out = Partial_ptr + pid_b * stride_p_b + pid_s * stride_p_s
    tl.store(p_out + 0, m)
    tl.store(p_out + 1, l)
    tl.store(p_out + 2, s)
    tl.store(p_out + 3, top1)
    tl.store(p_out + 4, top2)


@triton.jit
def _logit_entropy_top2_reduce_kernel(
    Partial_ptr,
    Out_ptr,
    stride_p_b,
    stride_p_s,
    stride_o_b,
    N_SPLITS: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    base = Partial_ptr + pid_b * stride_p_b

    m = -float("inf")
    l = 0.0
    s = 0.0
    top1 = -float("inf")
    top2 = -float("inf")

    for si in tl.static_range(N_SPLITS):
        p_in = base + si * stride_p_s
        ms = tl.load(p_in + 0)
        ls = tl.load(p_in + 1)
        ss = tl.load(p_in + 2)
        t1 = tl.load(p_in + 3)
        t2 = tl.load(p_in + 4)

        new_top1 = tl.maximum(top1, t1)
        new_top2 = tl.where(top1 >= t1, tl.maximum(top2, t1), tl.maximum(top1, t2))
        top1 = new_top1
        top2 = new_top2

        has_cur = ls > 0.0
        has_prev = l > 0.0
        m_new = tl.maximum(m, ms)
        d_prev = tl.where(has_prev, m - m_new, 0.0)
        d_cur = tl.where(has_cur, ms - m_new, 0.0)
        a_prev = tl.where(has_prev, tl.math.exp2(d_prev * 1.4426950408889634), 0.0)
        a_cur = tl.where(has_cur, tl.math.exp2(d_cur * 1.4426950408889634), 0.0)
        l_prev = l
        l = a_prev * l_prev + a_cur * ls
        s = (
            tl.where(has_prev, a_prev * (s + d_prev * l_prev), 0.0)
            + tl.where(has_cur, a_cur * (ss + d_cur * ls), 0.0)
        )
        m = m_new

    out_row = Out_ptr + pid_b * stride_o_b
    if l > 0.0:
        inv_l = 1.0 / l
        ent = tl.maximum(tl.log(l) - s * inv_l, 0.0)
        p1 = tl.math.exp2((top1 - m) * 1.4426950408889634) * inv_l
        p2 = tl.where(top2 > -1e30, tl.math.exp2((top2 - m) * 1.4426950408889634) * inv_l, 0.0)
        margin = tl.maximum(p1 - p2, 0.0)
        tl.store(out_row + 0, ent)
        tl.store(out_row + 1, p1)
        tl.store(out_row + 2, margin)
    else:
        tl.store(out_row + 0, 0.0)
        tl.store(out_row + 1, 0.0)
        tl.store(out_row + 2, 0.0)


def fused_logit_entropy_top2_triton(
    logits: torch.Tensor,
    valid_vocab_size: int = 151669,
    *,
    out: torch.Tensor | None = None,
    _partial_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass Triton fused ``[H(q), p_max, p_top1 - p_top2]`` in fp32 (zero [B, V] fp32 alloc)."""
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, V], got shape {tuple(logits.shape)}")
    bsz, vocab_w = logits.shape
    vv = min(int(valid_vocab_size), int(vocab_w))
    if out is None:
        out = torch.empty((bsz, 3), dtype=torch.float32, device=logits.device)
    if bsz == 0:
        return out
    if vv <= 0:
        out.zero_()
        return out

    if not logits.is_cuda:
        lfp = logits[:, :vv].float()
        logp = F.log_softmax(lfp, dim=-1)
        p = logp.exp()
        ent = (-(p * logp).sum(dim=-1)).clamp(min=0.0)
        top2 = p.topk(2, dim=-1).values if vv >= 2 else torch.cat([p, torch.zeros_like(p)], dim=-1)
        out[:, 0] = ent
        out[:, 1] = top2[:, 0]
        out[:, 2] = (top2[:, 0] - top2[:, 1]).clamp(min=0.0)
        return out

    if logits.stride(-1) != 1:
        logits = logits.contiguous()

    if vv >= 16384:
        if bsz <= 8:
            n_splits, block_v, num_warps = 16, 2048, 8
        else:
            n_splits, block_v, num_warps = 8, 2048, 4
        chunk_size = ((vv + n_splits - 1) // n_splits + block_v - 1) // block_v * block_v
        partial = (
            _partial_buf
            if (_partial_buf is not None and _partial_buf.shape[0] >= bsz and _partial_buf.shape[1] >= n_splits)
            else torch.empty((bsz, n_splits, 5), dtype=torch.float32, device=logits.device)
        )
        _logit_entropy_top2_split_kernel[(bsz, n_splits)](
            logits,
            partial,
            vv,
            logits.stride(0),
            partial.stride(0),
            partial.stride(1),
            chunk_size,
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
        _logit_entropy_top2_reduce_kernel[(bsz,)](
            partial,
            out,
            partial.stride(0),
            partial.stride(1),
            out.stride(0),
            N_SPLITS=n_splits,
            num_warps=1,
        )
        return out

    _logit_entropy_top2_single_pass_kernel[(bsz,)](
        logits,
        out,
        vv,
        logits.stride(0),
        out.stride(0),
        BLOCK_V=4096,
        num_warps=8,
    )
    return out
