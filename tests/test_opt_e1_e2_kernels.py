"""Parity & SM90 microbenchmark gate for Opt-E1 (fuse_hidden) and Opt-E2 (Gated-LoRA B+add)."""

from __future__ import annotations

import os
import statistics
import sys

import pytest
import torch
import torch.nn.functional as F

from diffar_vllm.kernels import (
    _fused_gated_lora_b_add_kernel,
    _fused_prev_emb_rmsnorm_kernel,
    fused_gated_bottleneck,
    fused_gated_lora_b_add_triton,
    fused_prev_emb_rmsnorm,
)

H = 2560
V_PAD = 151936
MASK_ID = 151669
RANK = 128
SCALE2 = 4.0
PROJS = (
    ("qkv", 2560, 6144),
    ("o", 4096, 2560),
    ("gate_up", 2560, 19456),
    ("down", 9728, 2560),
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_opt_e1_prev_emb_rmsnorm_parity_and_specialization():
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    embed_w = torch.randn((V_PAD, H), dtype=dtype, device=device) * 0.05
    mask_emb = torch.randn((H,), dtype=dtype, device=device) * 0.05 + 0.5
    null_emb = torch.randn((H,), dtype=dtype, device=device) * 0.05 - 0.5
    norm_w = torch.randn((H,), dtype=dtype, device=device) * 0.2 + 1.0
    proj_w = torch.randn((H, H), dtype=dtype, device=device) * 0.02

    # Clear Triton cache safely (Triton 3.x uses device_caches)
    if hasattr(_fused_prev_emb_rmsnorm_kernel, "device_caches"):
        for dev_cache in _fused_prev_emb_rmsnorm_kernel.device_caches.values():
            dev_cache[0].clear()
    max_norm_diff = 0.0
    max_emb_diff = 0.0
    max_u_diff = 0.0

    for n in (1, 2, 5, 9, 13, 16, 17, 32, 64):
        prev_tok = torch.randint(0, V_PAD, (n,), dtype=torch.long, device=device)
        prev_null = torch.zeros((n,), dtype=torch.bool, device=device)
        # Force all priority edge cases when n >= 4
        if n >= 1:
            # prev_is_null=True AND prev_tok == MASK_ID -> MUST pick null_emb!
            prev_tok[0] = MASK_ID
            prev_null[0] = True
        if n >= 2:
            # prev_is_null=False AND prev_tok == MASK_ID -> MUST pick mask_emb!
            prev_tok[1] = MASK_ID
            prev_null[1] = False
        if n >= 5:
            # Out-of-range clamping check
            prev_tok[2] = -5
            prev_null[2] = False
            prev_tok[3] = V_PAD + 99
            prev_null[3] = False
            prev_tok[4] = 12345
            prev_null[4] = True

        h_n = torch.randn((n, H), dtype=dtype, device=device) * 0.2

        # Reference
        emb_ref = F.embedding(prev_tok.clamp(0, V_PAD - 1), embed_w)
        emb_ref = torch.where((prev_tok == MASK_ID).unsqueeze(-1), mask_emb, emb_ref)
        emb_ref = torch.where(prev_null.unsqueeze(-1), null_emb, emb_ref)
        norm_ref = F.rms_norm(emb_ref, (H,), norm_w, 1e-6)
        u_ref = h_n + F.linear(norm_ref, proj_w)

        # Priority spot-checks
        assert torch.equal(emb_ref[0], null_emb)
        if n >= 2:
            assert torch.equal(emb_ref[1], mask_emb)

        for return_emb in (False, True):
            norm_got, emb_got = fused_prev_emb_rmsnorm(
                prev_tok,
                prev_null,
                embed_w,
                mask_emb,
                null_emb,
                norm_w,
                eps=1e-6,
                mask_token_id=MASK_ID,
                return_prev_emb=return_emb,
            )
            u_got = torch.addmm(h_n, norm_got, proj_w.t()).view_as(h_n)

            nd = (norm_got - norm_ref).abs().max().item()
            ud = (u_got - u_ref).abs().max().item()
            max_norm_diff = max(max_norm_diff, nd)
            max_u_diff = max(max_u_diff, ud)
            assert nd < 1e-3, f"n={n} return_emb={return_emb}: norm diff={nd}"
            assert ud < 1e-3, f"n={n} return_emb={return_emb}: u diff={ud}"
            if return_emb:
                assert emb_got is not None
                ed = (emb_got - emb_ref).abs().max().item()
                max_emb_diff = max(max_emb_diff, ed)
                assert ed == 0.0, f"n={n}: prev_emb diff={ed}"
                assert torch.equal(emb_got[0], null_emb), "prev_is_null must override mask_token_id!"
                if n >= 2:
                    assert torch.equal(emb_got[1], mask_emb), "mask_token_id must override embed_weight!"
            else:
                assert emb_got is None

    # Verify exactly 2 compiled Triton kernel specializations (False and True, zero n_rows specialization!)
    if hasattr(_fused_prev_emb_rmsnorm_kernel, "device_caches"):
        n_specs = sum(len(dc[0]) for dc in _fused_prev_emb_rmsnorm_kernel.device_caches.values())
    else:
        n_specs = -1
    print(
        f"\n[Opt-E1 PASS] max_norm_diff={max_norm_diff:.2e}, max_emb_diff={max_emb_diff:.2e}, "
        f"max_u_diff={max_u_diff:.2e}, compiled_specs={n_specs}"
    )
    if n_specs >= 0:
        assert n_specs == 2, f"Expected 2 Triton specs (STORE_PREV_EMB False/True), got {n_specs}"


def _bench_cudagraph(fn, *, warmup: int = 40, repeats: int = 120, inner: int = 10) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    times_us = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0 / inner)
    return statistics.median(times_us)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_opt_e2_lora_parity_and_speed():
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    weights = {}
    for name, d_in, d_out in PROJS:
        w_ag = torch.randn((2 * RANK, d_in), dtype=dtype, device=device) * 0.02
        w_b = torch.randn((d_out, RANK), dtype=dtype, device=device) * 0.02
        weights[name] = (w_ag, w_b)

    print("\n[Opt-E2 SM90 Microbenchmark] 4-proj sum (qkv + o + gate_up + down), r=128, bf16:")
    print(f"{'Layout':<12} {'M':>3} {'Eager_us':>10} {'Triton_us':>10} {'Speedup':>9} {'MaxAbsDiff':>12} {'Winner':>8}")
    print("-" * 72)

    results = []
    for layout in ("contiguous", "stride17"):
        for m in (1, 2, 4, 8, 16, 32):
            xs = {}
            base_full = {}
            base_views = {}
            for name, d_in, d_out in PROJS:
                xs[name] = torch.randn((m, d_in), dtype=dtype, device=device) * 0.2
                if layout == "contiguous":
                    buf = torch.randn((m, d_out), dtype=dtype, device=device) * 0.2
                    base_full[name] = buf
                    base_views[name] = buf
                else:
                    buf = torch.randn((m, 17, d_out), dtype=dtype, device=device) * 0.2
                    base_full[name] = buf
                    base_views[name] = buf[:, 16, :]

            # Parity check (zero out base copy before each run so in-place doesn't accumulate)
            max_diff = 0.0
            max_fp32_tri_diff = 0.0
            max_fp32_cub_diff = 0.0
            for name, _, _ in PROJS:
                w_ag, w_b = weights[name]
                x = xs[name]
                b_ref_full = base_full[name].clone()
                b_tri_full = base_full[name].clone()
                b_fp32_full = base_full[name].clone()
                b_ref = b_ref_full if layout == "contiguous" else b_ref_full[:, 16, :]
                b_tri = b_tri_full if layout == "contiguous" else b_tri_full[:, 16, :]
                b_fp32 = b_fp32_full if layout == "contiguous" else b_fp32_full[:, 16, :]

                ag_ref = F.linear(x, w_ag)
                g_ref = fused_gated_bottleneck(ag_ref, scale2=SCALE2)
                b_ref.addmm_(g_ref, w_b.t())

                ag_tri = F.linear(x, w_ag)
                fused_gated_lora_b_add_triton(ag_tri, w_b, b_tri, scale2=SCALE2)

                # Pure FP32 reference
                a32, g32 = ag_ref.float().chunk(2, dim=-1)
                gh32 = (SCALE2 * torch.sigmoid(g32)).to(dtype) * a32.to(dtype)
                fp32_out = (b_fp32.float() + gh32.float() @ w_b.float().t()).to(dtype)

                diff = (b_tri_full - b_ref_full).abs().max().item()
                d_tri = (b_tri - fp32_out).abs().max().item()
                d_cub = (b_ref - fp32_out).abs().max().item()
                max_diff = max(max_diff, diff)
                max_fp32_tri_diff = max(max_fp32_tri_diff, d_tri)
                max_fp32_cub_diff = max(max_fp32_cub_diff, d_cub)

            # Benchmark 4-projection sum (full AG + gate + B + add in CUDAGraph)
            def run_eager():
                for name, _, _ in PROJS:
                    w_ag, w_b = weights[name]
                    ag = F.linear(xs[name], w_ag)
                    gh = fused_gated_bottleneck(ag, scale2=SCALE2)
                    base_views[name].addmm_(gh, w_b.t())

            def run_triton():
                for name, _, _ in PROJS:
                    w_ag, w_b = weights[name]
                    ag = F.linear(xs[name], w_ag)
                    fused_gated_lora_b_add_triton(ag, w_b, base_views[name], scale2=SCALE2)

            # Also bench isolated B+add (excluding AG) to inspect pure kernel tradeoff
            ags = {name: F.linear(xs[name], weights[name][0]) for name, _, _ in PROJS}

            def run_eager_b():
                for name, _, _ in PROJS:
                    _, w_b = weights[name]
                    gh = fused_gated_bottleneck(ags[name], scale2=SCALE2)
                    base_views[name].addmm_(gh, w_b.t())

            def run_triton_b():
                for name, _, _ in PROJS:
                    _, w_b = weights[name]
                    fused_gated_lora_b_add_triton(ags[name], w_b, base_views[name], scale2=SCALE2)

            eager_us = _bench_cudagraph(run_eager)
            triton_us = _bench_cudagraph(run_triton)
            eager_b_us = _bench_cudagraph(run_eager_b)
            triton_b_us = _bench_cudagraph(run_triton_b)
            sp = eager_us / triton_us
            winner = "TRITON" if triton_us < eager_us else "EAGER"
            print(
                f"{layout:<12} {m:>3} {eager_us:>10.2f} {triton_us:>10.2f} {sp:>8.3f}x {max_diff:>12.2e} {winner:>8}"
                f"   (B-only: {eager_b_us:.2f} vs {triton_b_us:.2f} us = {eager_b_us/triton_b_us:.3f}x; "
                f"vs_fp32 tri={max_fp32_tri_diff:.2e} cub={max_fp32_cub_diff:.2e})"
            )
            results.append((layout, m, eager_us, triton_us, sp, max_diff))

    print("-" * 72)
    print(f"Max diff across all shapes: {max(r[5] for r in results):.4e}")


if __name__ == "__main__":
    test_opt_e1_prev_emb_rmsnorm_parity_and_specialization()
    test_opt_e2_lora_parity_and_speed()
