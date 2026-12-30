#!/usr/bin/env python3
"""Standalone Residual Unit-RMS Ridge Lens (HF-transformers-only, zero Megatron dependency).

Evaluates per-layer linear decodability and alignment of a Pre-RMSNorm causal LM against its
final-layer distribution using closed-form residual ridge regression in Unit-RMS space,
producing 4 diagnostic curves:
  1. Layer-0 Bigram baseline (horizontal reference = Ridge Lens test KL at layer 0)
  2. Raw Unit-RMS Logit Lens (A_i = 0, b_i = 0, linear decode through gamma and W_U[:V_valid])
  3. Residual Unit-RMS Ridge Lens (A_i(lambda_i^*), b_i(lambda_i^*), tau_i = 1)
  4. Temperature-Calibrated Ridge Lens (tau_i^* * Z_hat_i via safeguarded Newton-bisection)

Mandatory numerical/correctness gates implemented:
  - Slices W_U = lm_head.weight[:valid_vocab_size] (default len(tokenizer), e.g. 151669 on Qwen3-4B)
  - Uses eps = config.rms_norm_eps; NEVER applies RMSNorm twice to predicted h_hat_L
  - Captures true pre-norm h_L via forward hook on layers[L - 1] and asserts parity with norm(h_L)
  - Runs use_cache=False with built-in zero-future-leakage check (max_future_leak == 0.0)
  - Filters tokens by position_id >= skip_first_k (NOT bos_token_id), pad, and EOD boundary IDs
  - Maintains float64 streaming accumulators (auto->GPU when VRAM >= 40 GiB) with torch.addmm_,
    explicit C_xx symmetrization, eigenvalue clamping, and 15-20 log-spaced lambda grid
  - Optimizes tau_i^* directly in [tau_min, tau_max] via safeguarded Newton-bisection on g(tau)
  - Built-in --run-sanity-checks: (1) i==L exact zero, (2) lambda=1e15, b=0 matches Raw Logit Lens,
    (3) shuffled-target leakage negative control (KL_shuf(i) >= KL_bigram - 0.02 for all i < L)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_EOD_TOKEN_IDS = (151643, 151645)


# ----------------------------------------------------------------------------- architecture helpers


def get_backbone_layers_and_norm(model):
    """Locate (layers_module_list, final_norm_module, lm_head_module) for Qwen3/Llama-style models."""
    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "layers") and hasattr(backbone, "norm"):
        layers = backbone.layers
        norm = backbone.norm
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h") and hasattr(model.transformer, "ln_f"):
        layers = model.transformer.h
        norm = model.transformer.ln_f
    else:
        raise ValueError(f"Unsupported model architecture for Ridge Lens: {type(model).__name__}")
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model has no output embedding / lm_head module")
    return layers, norm, lm_head


def get_rms_norm_eps(config) -> float:
    for key in ("rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon"):
        val = getattr(config, key, None)
        if val is not None:
            return float(val)
    return 1e-6


def estimate_accumulator_bytes(num_layers: int, hidden_size: int) -> int:
    """Exact byte footprint for (L + 1) float64 accumulators (S_xx, S_xr, s_x, s_r)."""
    d = int(hidden_size)
    per_layer = (2 * d * d + 2 * d) * 8
    return (int(num_layers) + 1) * per_layer


def resolve_accum_device(choice: str, compute_device: torch.device) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--accum-device cuda requested but CUDA is not available")
        return compute_device if compute_device.type == "cuda" else torch.device("cuda:0")
    if choice != "auto":
        raise ValueError(f"Invalid accum_device={choice!r}; expected auto|cuda|cpu")
    if compute_device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(compute_device)
        vram_gib = props.total_memory / float(1024 ** 3)
        if vram_gib >= 40.0:
            return compute_device
    return torch.device("cpu")


def unit_rms_norm(h: torch.Tensor, eps: float, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Parameter-free Unit-RMS normalization (no gamma scaling) onto the sqrt(d)-sphere."""
    work = h.to(torch.float64) if out_dtype == torch.float64 else h.to(torch.float32)
    rms = torch.sqrt(work.square().mean(dim=-1, keepdim=True) + float(eps))
    out = work / rms
    return out.to(out_dtype) if out_dtype is not None else out


def build_valid_token_mask(
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    skip_first_k: int = 1,
    pad_token_id: int | None = None,
    eod_token_ids: Sequence[int] = DEFAULT_EOD_TOKEN_IDS,
) -> torch.Tensor:
    """Return boolean mask [B, S] excluding position_id < skip_first_k, pad, and EOD tokens.

    NOTE: Intentionally filters by position_id (NOT bos_token_id) because Qwen3 has bos_token_id=None.
    """
    bsz, seqlen = input_ids.shape
    mask = torch.ones((bsz, seqlen), dtype=torch.bool, device=input_ids.device)
    if skip_first_k > 0:
        pos = torch.arange(seqlen, device=input_ids.device)
        mask &= (pos >= int(skip_first_k)).unsqueeze(0)
    if attention_mask is not None:
        mask &= attention_mask.bool()
    if pad_token_id is not None:
        mask &= input_ids != int(pad_token_id)
    for eod in eod_token_ids:
        mask &= input_ids != int(eod)
    return mask


# ----------------------------------------------------------------------------- forward hooks & checks


@torch.no_grad()
def forward_with_prenorm_states(
    model,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    verify_hook_tol: float | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Run use_cache=False forward and return (list of L+1 pre-norm states [B,S,d], h_L_pre_norm).

    In transformers 5.2.0 (Qwen3Model), outputs.hidden_states[L] is POST-model.model.norm.
    We capture the true pre-norm h_L via a forward hook on layers[L - 1] and verify parity.
    """
    layers, norm, _ = get_backbone_layers_and_norm(model)
    num_layers = len(layers)
    captured: dict[str, torch.Tensor] = {}

    def _make_hook(name: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach()

        return _hook

    handles = [layers[num_layers - 1].register_forward_hook(_make_hook("h_L"))]
    if verify_hook_tol is not None and num_layers >= 2:
        handles.append(layers[num_layers - 2].register_forward_hook(_make_hook("h_Lm1")))
    try:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
        )
    finally:
        for h in handles:
            h.remove()

    if "h_L" not in captured:
        raise RuntimeError("Forward hook on final decoder layer did not fire")
    h_L_hook = captured["h_L"]
    hs = list(outputs.hidden_states)
    if len(hs) != num_layers + 1:
        raise RuntimeError(f"Expected {num_layers + 1} hidden states, got {len(hs)}")

    if verify_hook_tol is not None:
        normed_hook = norm(h_L_hook)
        diff_post = float((normed_hook.float() - hs[num_layers].float()).abs().max().item())
        if diff_post > verify_hook_tol:
            raise AssertionError(
                f"Pre-norm hook parity failed: max |norm(h_L_hook) - hidden_states[L]| = {diff_post} > {verify_hook_tol}"
            )
        if num_layers >= 2 and "h_Lm1" in captured:
            diff_m1 = float((captured["h_Lm1"].float() - hs[num_layers - 1].float()).abs().max().item())
            if diff_m1 > verify_hook_tol:
                raise AssertionError(
                    f"Intermediate hook parity failed: max |h_Lm1_hook - hidden_states[L-1]| = {diff_m1} > {verify_hook_tol}"
                )

    hs[num_layers] = h_L_hook
    return hs, h_L_hook


@torch.no_grad()
def verify_no_future_leakage(
    model,
    input_ids: torch.Tensor,
    valid_vocab_size: int,
) -> float:
    """Mutate the final token and assert zero change across all layers on positions [:, :-1]."""
    if input_ids.size(1) < 2:
        raise ValueError("Need seq_len >= 2 for future-leakage check")
    base_hs, _ = forward_with_prenorm_states(model, input_ids, verify_hook_tol=None)
    mut = input_ids.clone()
    mut[:, -1] = (mut[:, -1] + 1) % int(valid_vocab_size)
    mut_hs, _ = forward_with_prenorm_states(model, mut, verify_hook_tol=None)
    max_leak = 0.0
    for a, b in zip(base_hs, mut_hs):
        d = float((a[:, :-1].float() - b[:, :-1].float()).abs().max().item())
        if d > max_leak:
            max_leak = d
    return max_leak


# ----------------------------------------------------------------------------- streaming ridge stats


class RidgeAccumulators:
    """Streaming float64 sufficient statistics (S_xx, S_xr, s_x, s_r) for layers 0..L."""

    def __init__(self, num_layers: int, hidden_size: int, device: torch.device) -> None:
        self.num_layers = int(num_layers)
        self.n_states = self.num_layers + 1
        self.d = int(hidden_size)
        self.device = device
        self.n_tokens = 0
        self.S_xx = [torch.zeros((self.d, self.d), dtype=torch.float64, device=device) for _ in range(self.n_states)]
        self.S_xr = [torch.zeros((self.d, self.d), dtype=torch.float64, device=device) for _ in range(self.n_states)]
        self.s_x = [torch.zeros((self.d,), dtype=torch.float64, device=device) for _ in range(self.n_states)]
        self.s_r = [torch.zeros((self.d,), dtype=torch.float64, device=device) for _ in range(self.n_states)]

    @torch.no_grad()
    def update(self, x_tilde_list: Sequence[torch.Tensor], target_h_tilde_L: torch.Tensor) -> None:
        """Update accumulators using valid flattened token matrices [M, d]."""
        m = int(target_h_tilde_L.size(0))
        if m == 0:
            return
        y64 = target_h_tilde_L.to(self.device, dtype=torch.float64)
        self.n_tokens += m
        for i in range(self.n_states):
            x64 = x_tilde_list[i].to(self.device, dtype=torch.float64)
            r64 = y64 - x64
            self.s_x[i].add_(x64.sum(dim=0))
            self.s_r[i].add_(r64.sum(dim=0))
            self.S_xx[i].addmm_(x64.T, x64)
            self.S_xr[i].addmm_(x64.T, r64)

    def fit_eigensystem(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Compute (mu_x, mu_r, Q, eigvals_clamped, M=Q^T C_xr, mean_eig) in float64."""
        if self.n_tokens <= 0:
            raise ValueError("Cannot fit ridge regression with 0 tokens")
        n = float(self.n_tokens)
        mu_x = self.s_x[layer_idx] / n
        mu_r = self.s_r[layer_idx] / n
        C_xx = self.S_xx[layer_idx] - n * torch.outer(mu_x, mu_x)
        C_xx = 0.5 * (C_xx + C_xx.T)
        C_xr = self.S_xr[layer_idx] - n * torch.outer(mu_x, mu_r)
        eigvals, Q = torch.linalg.eigh(C_xx)
        eigvals = eigvals.clamp_min(0.0)
        mean_eig = max(0.0, float(torch.trace(C_xx).item()) / float(self.d))
        M = Q.T @ C_xr
        return mu_x, mu_r, Q, eigvals, M, mean_eig


def make_lambda_grid(mean_eig: float, n_lambdas: int = 18) -> list[float]:
    if n_lambdas < 1:
        raise ValueError("n_lambdas must be >= 1")
    scale = max(float(mean_eig), 1e-12)
    return [float(v) for v in np.geomspace(1e-3 * scale, 1e4 * scale, num=n_lambdas)]


def solve_ridge_from_eigen(
    mu_x: torch.Tensor,
    mu_r: torch.Tensor,
    Q: torch.Tensor,
    eigvals: torch.Tensor,
    M: torch.Tensor,
    lam: float,
    *,
    zero_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form A_i(lam), b_i(lam) in float64 from precomputed eigensystem."""
    inv = 1.0 / (eigvals + float(lam))
    A = Q @ (inv.unsqueeze(1) * M)
    if zero_bias:
        b = torch.zeros_like(mu_r)
    else:
        b = mu_r - A.T @ mu_x
    return A, b


# ----------------------------------------------------------------------------- decoding, KL & tau Newton-bisection


def linear_decode_logits(
    h_hat: torch.Tensor,
    gamma: torch.Tensor,
    w_u: torch.Tensor,
    b_u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linearly decode predicted Unit-RMS states WITHOUT re-applying RMSNorm."""
    return F.linear(h_hat * gamma, w_u, b_u)


@torch.no_grad()
def compute_kl_and_top1(
    h_tilde: torch.Tensor,
    target_h_tilde_L: torch.Tensor,
    gamma: torch.Tensor,
    w_u: torch.Tensor,
    *,
    b_u: torch.Tensor | None = None,
    A: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    tau: float = 1.0,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Compute mean forward KL(P_L || softmax(tau * Z_hat)) in nats and Top-1 agreement."""
    n = int(h_tilde.size(0))
    if n == 0:
        return 0.0, 0.0
    g_f = gamma.float()
    wu_f = w_u.float()
    bu_f = b_u.float() if b_u is not None else None
    A_f = A.to(device=h_tilde.device, dtype=torch.float32) if A is not None else None
    b_f = b.to(device=h_tilde.device, dtype=torch.float32) if b is not None else None
    tau_f = float(tau)

    kl_sum = 0.0
    top1_hits = 0
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        x = h_tilde[s:e].float()
        y = target_h_tilde_L[s:e].float()
        if A_f is not None:
            h_hat = x + x @ A_f
            if b_f is not None:
                h_hat = h_hat + b_f
        else:
            h_hat = x
            if b_f is not None:
                h_hat = h_hat + b_f
        z_L = linear_decode_logits(y, g_f, wu_f, bu_f)
        z_hat = linear_decode_logits(h_hat, g_f, wu_f, bu_f)

        log_p = F.log_softmax(z_L, dim=-1)
        p = log_p.exp()
        z_scaled = (z_hat - z_hat.max(dim=-1, keepdim=True).values) * tau_f
        log_q = F.log_softmax(z_scaled, dim=-1)
        kl_sum += float((p * (log_p - log_q)).sum().item())
        top1_hits += int((z_hat.argmax(dim=-1) == z_L.argmax(dim=-1)).sum().item())
    return kl_sum / float(n), top1_hits / float(n)


@torch.no_grad()
def _tau_kl_grad_hess_from_states(
    h_hat: torch.Tensor,
    target_h_tilde_L: torch.Tensor,
    gamma: torch.Tensor,
    w_u: torch.Tensor,
    tau: float,
    *,
    b_u: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float, float]:
    """Exact (KL, dKL/dtau, d2KL/dtau2) directly in tau space (monotone derivative g(tau))."""
    n = int(h_hat.size(0))
    g_f = gamma.float()
    wu_f = w_u.float()
    bu_f = b_u.float() if b_u is not None else None
    tau_f = float(tau)

    kl_sum = 0.0
    grad_sum = 0.0
    hess_sum = 0.0
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        z_L = linear_decode_logits(target_h_tilde_L[s:e].float(), g_f, wu_f, bu_f)
        z_hat = linear_decode_logits(h_hat[s:e].float(), g_f, wu_f, bu_f)
        z_shift = (z_hat - z_hat.max(dim=-1, keepdim=True).values).to(torch.float64)

        log_p = F.log_softmax(z_L.to(torch.float64), dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(tau_f * z_shift, dim=-1)
        q = log_q.exp()

        ez_p = (p * z_shift).sum(dim=-1)
        ez_q = (q * z_shift).sum(dim=-1)
        var_q = (q * (z_shift - ez_q.unsqueeze(-1)).square()).sum(dim=-1).clamp_min(0.0)

        kl_sum += float((p * (log_p - log_q)).sum().item())
        grad_sum += float((ez_q - ez_p).sum().item())
        hess_sum += float(var_q.sum().item())
    inv_n = 1.0 / float(n)
    return kl_sum * inv_n, grad_sum * inv_n, hess_sum * inv_n


@torch.no_grad()
def fit_temperature_safeguarded_newton(
    eval_fn,
    *,
    tau_min: float = 0.05,
    tau_max: float = 20.0,
    tau_init: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> tuple[float, float, int]:
    """Optimize tau* in [tau_min, tau_max] via safeguarded Newton-bisection directly in tau.

    Solves g(tau) = dKL/dtau = 0 directly (NO tau=exp(eta) Newton, which is non-convex when g < 0).
    Returns (tau_star, kl_at_tau_star, num_iters).
    """
    lo = float(tau_min)
    hi = float(tau_max)
    if lo <= 0.0 or hi <= lo:
        raise ValueError(f"Invalid tau bounds [{lo}, {hi}]")

    kl_lo, g_lo, _ = eval_fn(lo)
    if g_lo >= 0.0:
        return lo, kl_lo, 0
    kl_hi, g_hi, _ = eval_fn(hi)
    if g_hi <= 0.0:
        return hi, kl_hi, 0

    tau = min(max(float(tau_init), lo + 1e-6 * (hi - lo)), hi - 1e-6 * (hi - lo))
    kl_tau = kl_lo
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        kl_tau, g_tau, h_tau = eval_fn(tau)
        if not math.isfinite(g_tau) or not math.isfinite(h_tau):
            tau = 0.5 * (lo + hi)
            continue
        if abs(g_tau) <= tol:
            return tau, kl_tau, iters
        if g_tau < 0.0:
            lo = tau
        else:
            hi = tau
        if hi - lo <= tol * max(1.0, tau):
            tau_mid = 0.5 * (lo + hi)
            kl_mid, _, _ = eval_fn(tau_mid)
            return tau_mid, kl_mid, iters
        cand = tau - g_tau / max(h_tau, 1e-12)
        if not (math.isfinite(cand) and lo < cand < hi):
            cand = 0.5 * (lo + hi)
        tau = cand
    return tau, kl_tau, iters


# ----------------------------------------------------------------------------- core pipeline


@dataclass
class CollectedSplit:
    x_tilde: list[torch.Tensor]
    h_tilde_L: torch.Tensor


@torch.no_grad()
def collect_split_states(
    model,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    num_layers: int,
    eps: float,
    skip_first_k: int,
    pad_token_id: int | None,
    eod_token_ids: Sequence[int],
    device: torch.device,
    verify_first_batch_tol: float | None = 1e-5,
) -> CollectedSplit:
    x_buckets: list[list[torch.Tensor]] = [[] for _ in range(num_layers + 1)]
    y_bucket: list[torch.Tensor] = []
    for bidx, (input_ids, attn_mask) in enumerate(batches):
        inp = input_ids.to(device)
        am = attn_mask.to(device) if attn_mask is not None else None
        hs, h_L = forward_with_prenorm_states(
            model, inp, attention_mask=am, verify_hook_tol=(verify_first_batch_tol if bidx == 0 else None)
        )
        valid = build_valid_token_mask(
            inp, attention_mask=am, skip_first_k=skip_first_k, pad_token_id=pad_token_id, eod_token_ids=eod_token_ids
        )
        if not bool(valid.any().item()):
            continue
        y_flat = unit_rms_norm(h_L[valid], eps, out_dtype=torch.float32).cpu()
        y_bucket.append(y_flat)
        for i in range(num_layers + 1):
            x_flat = unit_rms_norm(hs[i][valid], eps, out_dtype=torch.float32).cpu()
            x_buckets[i].append(x_flat)
    if not y_bucket:
        raise ValueError("No valid tokens remained after filtering")
    return CollectedSplit(
        x_tilde=[torch.cat(b, dim=0) for b in x_buckets],
        h_tilde_L=torch.cat(y_bucket, dim=0),
    )


@torch.no_grad()
def accumulate_fit_stats(
    model,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    num_layers: int,
    hidden_size: int,
    eps: float,
    skip_first_k: int,
    pad_token_id: int | None,
    eod_token_ids: Sequence[int],
    compute_device: torch.device,
    accum_device: torch.device,
    verify_first_batch_tol: float | None = 1e-5,
    collect_targets: bool = False,
):
    """Stream fit split into float64 accumulators (never materializing x_tilde for all layers).

    When ``collect_targets=True``, also collects ONLY the single final-layer target tensor
    ``Y_fit`` ([N_fit, d] float32 on CPU) so the shuffled-target negative control can permute
    targets and stream ``S_xr``/``s_r`` without holding all L+1 layers in memory.
    """
    acc = RidgeAccumulators(num_layers, hidden_size, accum_device)
    y_bucket: list[torch.Tensor] | None = [] if collect_targets else None
    for bidx, (input_ids, attn_mask) in enumerate(batches):
        inp = input_ids.to(compute_device)
        am = attn_mask.to(compute_device) if attn_mask is not None else None
        hs, h_L = forward_with_prenorm_states(
            model, inp, attention_mask=am, verify_hook_tol=(verify_first_batch_tol if bidx == 0 else None)
        )
        valid = build_valid_token_mask(
            inp, attention_mask=am, skip_first_k=skip_first_k, pad_token_id=pad_token_id, eod_token_ids=eod_token_ids
        )
        if not bool(valid.any().item()):
            continue
        y_flat = unit_rms_norm(h_L[valid], eps, out_dtype=torch.float64)
        if y_bucket is not None:
            y_bucket.append(y_flat.to(device="cpu", dtype=torch.float32))
        x_list = [unit_rms_norm(hs[i][valid], eps, out_dtype=torch.float64) for i in range(num_layers + 1)]
        acc.update(x_list, y_flat)
    if y_bucket is not None:
        if not y_bucket:
            raise ValueError("No valid tokens remained after filtering")
        return acc, torch.cat(y_bucket, dim=0)
    return acc


@torch.no_grad()
def accumulate_shuffled_target_stats(
    model,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    base_acc: RidgeAccumulators,
    y_fit: torch.Tensor,
    permute_targets_seed: int,
    num_layers: int,
    hidden_size: int,
    eps: float,
    skip_first_k: int,
    pad_token_id: int | None,
    eod_token_ids: Sequence[int],
    compute_device: torch.device,
) -> RidgeAccumulators:
    """Build shuffled-target float64 accumulators by streaming ONLY S_xr and s_r.

    Under target permutation pi, S_xx, s_x, and n_tokens are identically unchanged, so we copy
    them from ``base_acc`` and never materialize x_tilde[0..L] in CPU RAM.
    """
    n_total = int(y_fit.size(0))
    if n_total != base_acc.n_tokens:
        raise ValueError(f"y_fit has {n_total} tokens, expected base_acc.n_tokens={base_acc.n_tokens}")
    gen = torch.Generator(device="cpu").manual_seed(int(permute_targets_seed))
    perm = torch.randperm(n_total, generator=gen)
    y_perm = y_fit[perm]

    shuf_acc = RidgeAccumulators(num_layers, hidden_size, base_acc.device)
    shuf_acc.n_tokens = base_acc.n_tokens
    for i in range(shuf_acc.n_states):
        shuf_acc.S_xx[i].copy_(base_acc.S_xx[i])
        shuf_acc.s_x[i].copy_(base_acc.s_x[i])

    cursor = 0
    for input_ids, attn_mask in batches:
        inp = input_ids.to(compute_device)
        am = attn_mask.to(compute_device) if attn_mask is not None else None
        hs, _ = forward_with_prenorm_states(model, inp, attention_mask=am, verify_hook_tol=None)
        valid = build_valid_token_mask(
            inp, attention_mask=am, skip_first_k=skip_first_k, pad_token_id=pad_token_id, eod_token_ids=eod_token_ids
        )
        m = int(valid.sum().item())
        if m == 0:
            continue
        y64 = y_perm[cursor : cursor + m].to(shuf_acc.device, dtype=torch.float64)
        cursor += m
        for i in range(shuf_acc.n_states):
            x64 = unit_rms_norm(hs[i][valid], eps, out_dtype=torch.float64).to(shuf_acc.device)
            r64 = y64 - x64
            shuf_acc.s_r[i].add_(r64.sum(dim=0))
            shuf_acc.S_xr[i].addmm_(x64.T, r64)

    if cursor != n_total:
        raise RuntimeError(f"Streaming shuffled-target pass consumed {cursor} tokens, expected {n_total}")
    return shuf_acc


def run_ridge_lens(
    model,
    fit_batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    test_batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    valid_vocab_size: int,
    skip_first_k: int = 1,
    pad_token_id: int | None = None,
    eod_token_ids: Sequence[int] = DEFAULT_EOD_TOKEN_IDS,
    n_lambdas: int = 18,
    accum_device_choice: str = "auto",
    tau_min: float = 0.05,
    tau_max: float = 20.0,
    eval_chunk_size: int = 256,
    run_sanity_checks: bool = False,
    verify_hook_tol: float = 1e-4,
    shuffled_seed: int = 202612,
) -> dict:
    """Execute the full 5-step Residual Unit-RMS Ridge Lens pipeline."""
    t0 = time.time()
    model.eval()
    layers, norm, lm_head = get_backbone_layers_and_norm(model)
    num_layers = len(layers)
    hidden_size = int(model.config.hidden_size)
    eps = get_rms_norm_eps(model.config)
    compute_device = next(model.parameters()).device
    accum_device = resolve_accum_device(accum_device_choice, compute_device)

    full_vocab = int(lm_head.weight.size(0))
    v_valid = int(valid_vocab_size)
    if v_valid <= 0 or v_valid > full_vocab:
        raise ValueError(f"valid_vocab_size={v_valid} out of range (1..{full_vocab})")
    w_u = lm_head.weight[:v_valid].detach().to(device=compute_device, dtype=torch.float32)
    b_u = (
        lm_head.bias[:v_valid].detach().to(device=compute_device, dtype=torch.float32)
        if getattr(lm_head, "bias", None) is not None
        else None
    )
    gamma = norm.weight.detach().to(device=compute_device, dtype=torch.float32)

    sample_ids = fit_batches[0][0][:1, : min(fit_batches[0][0].size(1), 64)].to(compute_device)
    max_future_leak = verify_no_future_leakage(model, sample_ids, v_valid)
    if max_future_leak != 0.0:
        raise AssertionError(f"Future-token leakage detected: max_future_leak={max_future_leak}")

    val_split = collect_split_states(
        model, val_batches, num_layers=num_layers, eps=eps, skip_first_k=skip_first_k,
        pad_token_id=pad_token_id, eod_token_ids=eod_token_ids, device=compute_device,
        verify_first_batch_tol=verify_hook_tol,
    )
    test_split = collect_split_states(
        model, test_batches, num_layers=num_layers, eps=eps, skip_first_k=skip_first_k,
        pad_token_id=pad_token_id, eod_token_ids=eod_token_ids, device=compute_device,
        verify_first_batch_tol=None,
    )

    y_fit_cpu: torch.Tensor | None = None
    if run_sanity_checks:
        acc, y_fit_cpu = accumulate_fit_stats(
            model, fit_batches, num_layers=num_layers, hidden_size=hidden_size, eps=eps,
            skip_first_k=skip_first_k, pad_token_id=pad_token_id, eod_token_ids=eod_token_ids,
            compute_device=compute_device, accum_device=accum_device, verify_first_batch_tol=verify_hook_tol,
            collect_targets=True,
        )
    else:
        acc = accumulate_fit_stats(
            model, fit_batches, num_layers=num_layers, hidden_size=hidden_size, eps=eps,
            skip_first_k=skip_first_k, pad_token_id=pad_token_id, eod_token_ids=eod_token_ids,
            compute_device=compute_device, accum_device=accum_device, verify_first_batch_tol=verify_hook_tol,
            collect_targets=False,
        )

    def _fit_and_eval_all(accum: RidgeAccumulators) -> list[dict]:
        rows: list[dict] = []
        val_y = val_split.h_tilde_L.to(compute_device)
        test_y = test_split.h_tilde_L.to(compute_device)
        for i in range(num_layers + 1):
            val_x = val_split.x_tilde[i].to(compute_device)
            test_x = test_split.x_tilde[i].to(compute_device)

            raw_kl, raw_top1 = compute_kl_and_top1(
                test_x, test_y, gamma, w_u, b_u=b_u, A=None, b=None, tau=1.0, chunk_size=eval_chunk_size
            )

            mu_x, mu_r, Q, eigvals, M, mean_eig = accum.fit_eigensystem(i)
            lambdas = make_lambda_grid(mean_eig, n_lambdas=n_lambdas)

            best_lam = lambdas[-1]
            best_val_kl = float("inf")
            best_A = None
            best_b = None
            if i == num_layers and float(M.abs().max().item()) < 1e-12 and float(mu_r.abs().max().item()) < 1e-12:
                best_lam = 0.0
                best_A = torch.zeros((hidden_size, hidden_size), dtype=torch.float64, device=accum.device)
                best_b = torch.zeros((hidden_size,), dtype=torch.float64, device=accum.device)
            else:
                for lam in lambdas:
                    A_c, b_c = solve_ridge_from_eigen(mu_x, mu_r, Q, eigvals, M, lam, zero_bias=False)
                    v_kl, _ = compute_kl_and_top1(
                        val_x, val_y, gamma, w_u, b_u=b_u, A=A_c, b=b_c, tau=1.0, chunk_size=eval_chunk_size
                    )
                    if v_kl < best_val_kl:
                        best_val_kl = v_kl
                        best_lam = lam
                        best_A = A_c
                        best_b = b_c

            assert best_A is not None and best_b is not None
            a_f32 = best_A.to(device=compute_device, dtype=torch.float32)
            b_f32 = best_b.to(device=compute_device, dtype=torch.float32)
            ridge_kl, ridge_top1 = compute_kl_and_top1(
                test_x, test_y, gamma, w_u, b_u=b_u, A=a_f32, b=b_f32, tau=1.0, chunk_size=eval_chunk_size
            )

            if i == num_layers and float(best_A.norm().item()) < 1e-12 and float(best_b.norm().item()) < 1e-12:
                tau_star, tau_iters = 1.0, 0
                cal_kl, cal_top1 = ridge_kl, ridge_top1
            else:
                val_h_hat = val_x + val_x @ a_f32 + b_f32
                tau_star, _, tau_iters = fit_temperature_safeguarded_newton(
                    lambda t: _tau_kl_grad_hess_from_states(
                        val_h_hat, val_y, gamma, w_u, t, b_u=b_u, chunk_size=eval_chunk_size
                    ),
                    tau_min=tau_min,
                    tau_max=tau_max,
                    tau_init=1.0,
                )
                cal_kl, cal_top1 = compute_kl_and_top1(
                    test_x, test_y, gamma, w_u, b_u=b_u, A=a_f32, b=b_f32, tau=tau_star, chunk_size=eval_chunk_size
                )

            rows.append(
                {
                    "layer": i,
                    "lambda_star": float(best_lam),
                    "tau_star": float(tau_star),
                    "tau_iters": int(tau_iters),
                    "A_fro": float(torch.linalg.matrix_norm(best_A, ord="fro").item()),
                    "b_norm": float(torch.linalg.vector_norm(best_b, ord=2).item()),
                    "raw_logit_lens_kl": float(raw_kl),
                    "raw_logit_lens_top1": float(raw_top1),
                    "ridge_kl": float(ridge_kl),
                    "ridge_kl_bits": float(ridge_kl / math.log(2.0)),
                    "ridge_top1": float(ridge_top1),
                    "cal_ridge_kl": float(cal_kl),
                    "cal_ridge_kl_bits": float(cal_kl / math.log(2.0)),
                    "cal_ridge_top1": float(cal_top1),
                    "mean_eig": float(mean_eig),
                }
            )
        return rows

    layer_rows = _fit_and_eval_all(acc)
    bigram_kl = float(layer_rows[0]["ridge_kl"])
    bigram_top1 = float(layer_rows[0]["ridge_top1"])
    for r in layer_rows:
        r["bigram_kl"] = bigram_kl
        r["bigram_top1"] = bigram_top1

    result: dict = {
        "metadata": {
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "valid_vocab_size": v_valid,
            "full_vocab_size": full_vocab,
            "rms_norm_eps": eps,
            "skip_first_k": int(skip_first_k),
            "eod_token_ids": [int(x) for x in eod_token_ids],
            "n_lambdas": int(n_lambdas),
            "fit_tokens": int(acc.n_tokens),
            "val_tokens": int(val_split.h_tilde_L.size(0)),
            "test_tokens": int(test_split.h_tilde_L.size(0)),
            "accum_device": str(accum_device),
            "accum_bytes_fp64": estimate_accumulator_bytes(num_layers, hidden_size),
            "max_future_leak": float(max_future_leak),
            "bigram_kl": bigram_kl,
            "bigram_top1": bigram_top1,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "layers": layer_rows,
    }

    if run_sanity_checks:
        checks: dict = {}
        top = layer_rows[num_layers]
        c1_ok = top["A_fro"] < 1e-12 and top["b_norm"] < 1e-12 and top["ridge_kl"] < 1e-6
        checks["layer_L_exact_zero"] = {
            "passed": bool(c1_ok),
            "A_fro": top["A_fro"],
            "b_norm": top["b_norm"],
            "ridge_kl": top["ridge_kl"],
        }

        test_y = test_split.h_tilde_L.to(compute_device)
        max_inf_diff = 0.0
        for i in range(num_layers + 1):
            mu_x, mu_r, Q, eigvals, M, _ = acc.fit_eigensystem(i)
            A_inf, b_zero = solve_ridge_from_eigen(mu_x, mu_r, Q, eigvals, M, 1e15, zero_bias=True)
            kl_inf, _ = compute_kl_and_top1(
                test_split.x_tilde[i].to(compute_device),
                test_y,
                gamma,
                w_u,
                b_u=b_u,
                A=A_inf,
                b=b_zero,
                tau=1.0,
                chunk_size=eval_chunk_size,
            )
            diff = abs(kl_inf - layer_rows[i]["raw_logit_lens_kl"])
            if diff > max_inf_diff:
                max_inf_diff = diff
        checks["inf_lambda_matches_raw_logit_lens"] = {
            "passed": bool(max_inf_diff < 1e-6),
            "max_abs_diff": float(max_inf_diff),
        }

        assert y_fit_cpu is not None
        shuf_acc = accumulate_shuffled_target_stats(
            model, fit_batches, base_acc=acc, y_fit=y_fit_cpu, permute_targets_seed=shuffled_seed,
            num_layers=num_layers, hidden_size=hidden_size, eps=eps,
            skip_first_k=skip_first_k, pad_token_id=pad_token_id, eod_token_ids=eod_token_ids,
            compute_device=compute_device,
        )
        shuf_rows = _fit_and_eval_all(shuf_acc)
        shuf_kls = [float(r["ridge_kl"]) for r in shuf_rows[:num_layers]]
        min_shuf_kl = min(shuf_kls) if shuf_kls else float("inf")
        c3_ok = all(kl >= bigram_kl - 0.02 for kl in shuf_kls)
        checks["shuffled_target_negative_control"] = {
            "passed": bool(c3_ok),
            "bigram_kl": bigram_kl,
            "min_shuffled_kl_lt_L": float(min_shuf_kl),
            "shuffled_kls": shuf_kls,
        }
        result["sanity_checks"] = checks

    return result


# ----------------------------------------------------------------------------- formatting & plotting


def format_markdown_table(result: dict) -> str:
    lines = [
        "| Layer | lambda* | tau* | Bigram KL | Raw LL KL | Ridge KL | Cal Ridge KL | Raw Top-1 | Ridge Top-1 | Cal Top-1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["layers"]:
        lines.append(
            f"| {r['layer']} | {r['lambda_star']:.3e} | {r['tau_star']:.3f} | "
            f"{r['bigram_kl']:.4f} | {r['raw_logit_lens_kl']:.4f} | {r['ridge_kl']:.4f} | "
            f"{r['cal_ridge_kl']:.4f} | {r['raw_logit_lens_top1']:.3f} | "
            f"{r['ridge_top1']:.3f} | {r['cal_ridge_top1']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def plot_ridge_lens(
    result: dict,
    plot_path: str | Path,
    *,
    knee_layer: int | None = None,
    split_layer: int | None = None,
    kl_ymax: float | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    rows = result["layers"]
    xs = [r["layer"] for r in rows]
    bigram = [r["bigram_kl"] for r in rows]
    raw_kl = [r["raw_logit_lens_kl"] for r in rows]
    ridge_kl = [r["ridge_kl"] for r in rows]
    cal_kl = [r["cal_ridge_kl"] for r in rows]
    raw_t1 = [r["raw_logit_lens_top1"] for r in rows]
    ridge_t1 = [r["ridge_top1"] for r in rows]
    cal_t1 = [r["cal_ridge_top1"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(xs, bigram, linestyle="--", color="#7f7f7f", linewidth=1.6, label="Curve 1: Layer-0 Bigram")
    ax1.plot(xs, raw_kl, marker="o", markersize=3.5, linewidth=1.6, color="#d62728", label="Curve 2: Raw Logit Lens")
    ax1.plot(xs, ridge_kl, marker="s", markersize=3.5, linewidth=1.8, color="#1f77b4", label="Curve 3: Residual Ridge Lens")
    ax1.plot(xs, cal_kl, marker="^", markersize=3.5, linewidth=1.8, color="#2ca02c", label="Curve 4: Temp-Cal Ridge Lens")
    if "sanity_checks" in result and "shuffled_target_negative_control" in result["sanity_checks"]:
        shuf_kls = result["sanity_checks"]["shuffled_target_negative_control"]["shuffled_kls"]
        ax1.plot(xs[: len(shuf_kls)], shuf_kls, linestyle=":", color="#9467bd", linewidth=1.5, label="Control: Shuffled Target")

    # Cap KL y-axis so an extreme L00 Raw Logit Lens value never squashes the diagnostic curves.
    if kl_ymax is not None:
        y_cap = float(kl_ymax)
    elif raw_kl and raw_kl[0] > 20.0:
        rest_max = max(raw_kl[1:]) if len(raw_kl) > 1 else 15.0
        y_cap = max(15.0, rest_max * 1.08)
    else:
        y_cap = None
    if y_cap is not None:
        ax1.set_ylim(0.0, y_cap)
        if raw_kl and raw_kl[0] > y_cap:
            ax1.text(
                0.02, 0.96,
                f"L0 Raw LL = {raw_kl[0]:.1f} (off-scale)",
                transform=ax1.transAxes,
                va="top", ha="left", fontsize=8, color="#d62728",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d62728", "alpha": 0.85, "linewidth": 0.7},
            )

    for ax in (ax1, ax2):
        if knee_layer is not None:
            ax.axvline(
                knee_layer, color="#ff7f0e", linestyle="--", linewidth=1.1, alpha=0.85,
                label=(f"Knee onset (L{knee_layer})" if ax is ax1 else None),
            )
        if split_layer is not None:
            ax.axvline(
                split_layer, color="#2c3e50", linestyle="-.", linewidth=1.2, alpha=0.85,
                label=(f"v1.2 split (L{split_layer})" if ax is ax1 else None),
            )

    ax1.set_xlabel("Layer Index $i$")
    ax1.set_ylabel("Forward KL to Final Layer (nats)")
    ax1.set_title("Residual Unit-RMS Ridge Lens (KL)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8, loc="upper right")

    ax2.plot(xs, raw_t1, marker="o", markersize=3.5, linewidth=1.6, color="#d62728", label="Raw Logit Lens")
    ax2.plot(xs, ridge_t1, marker="s", markersize=3.5, linewidth=1.8, color="#1f77b4", label="Residual Ridge Lens")
    ax2.plot(xs, cal_t1, marker="^", markersize=3.5, linewidth=1.8, color="#2ca02c", label="Temp-Cal Ridge Lens")
    ax2.set_xlabel("Layer Index $i$")
    ax2.set_ylabel("Top-1 Agreement with Final Layer")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_title("Top-1 Prediction Agreement")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ridge_lens_2x2(
    panels: Sequence[tuple[str, dict]],
    plot_path: str | Path,
    *,
    knee_layer: int = 22,
    split_layer: int = 31,
) -> Path:
    """Publication 2x2 summary grid comparing 4 model/domain Residual Unit-RMS Ridge Lens runs."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharex=True, sharey=True)
    y_cap = 16.5
    handles, labels = None, None

    for ax, (title, result) in zip(axes.flat, panels):
        rows = result["layers"]
        xs = [r["layer"] for r in rows]
        bigram = [r["bigram_kl"] for r in rows]
        raw_kl = [r["raw_logit_lens_kl"] for r in rows]
        ridge_kl = [r["ridge_kl"] for r in rows]
        cal_kl = [r["cal_ridge_kl"] for r in rows]
        l_split = next((r for r in rows if r["layer"] == split_layer), None)

        l1, = ax.plot(xs, bigram, linestyle="--", color="#7f7f7f", linewidth=1.4, label="Curve 1: Layer-0 Bigram")
        l2, = ax.plot(xs, raw_kl, marker="o", markersize=2.6, linewidth=1.4, color="#d62728", label="Curve 2: Raw Unit-RMS Logit Lens")
        l3, = ax.plot(xs, ridge_kl, marker="s", markersize=2.6, linewidth=1.6, color="#1f77b4", label="Curve 3: Residual Ridge Lens")
        l4, = ax.plot(xs, cal_kl, marker="^", markersize=2.6, linewidth=1.6, color="#2ca02c", label="Curve 4: Temp-Cal Ridge Lens")
        extra_h, extra_l = [l1, l2, l3, l4], [l1.get_label(), l2.get_label(), l3.get_label(), l4.get_label()]

        if "sanity_checks" in result and "shuffled_target_negative_control" in result["sanity_checks"]:
            shuf_kls = result["sanity_checks"]["shuffled_target_negative_control"]["shuffled_kls"]
            l5, = ax.plot(xs[: len(shuf_kls)], shuf_kls, linestyle=":", color="#9467bd", linewidth=1.35, label="Control: Shuffled Target")
            extra_h.append(l5)
            extra_l.append(l5.get_label())

        vk = ax.axvline(knee_layer, color="#ff7f0e", linestyle="--", linewidth=1.2, alpha=0.85, label=f"Knee onset (L{knee_layer})")
        vs = ax.axvline(split_layer, color="#2c3e50", linestyle="-.", linewidth=1.3, alpha=0.9, label=f"v1.2 split (L{split_layer}, 31/5)")
        if handles is None:
            handles = extra_h + [vk, vs]
            labels = extra_l + [vk.get_label(), vs.get_label()]

        ax.set_ylim(0.0, y_cap)
        ax.set_xlim(-0.5, max(xs) + 0.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)

        if raw_kl and raw_kl[0] > y_cap:
            ax.text(
                0.025, 0.94,
                f"L0 Raw LL = {raw_kl[0]:.1f} (off-scale)",
                transform=ax.transAxes,
                va="top", ha="left", fontsize=7.6, color="#d62728",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d62728", "alpha": 0.9, "linewidth": 0.7},
            )
        if l_split is not None:
            ax.text(
                split_layer - 0.5, y_cap * 0.52,
                f"L{split_layer}\n{l_split['cal_ridge_kl']:.2f} nats\nT1={l_split['cal_ridge_top1']:.2f}",
                va="center", ha="right", fontsize=7.2, color="#2c3e50",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#2c3e50", "alpha": 0.85, "linewidth": 0.6},
            )

    for ax in axes[1, :]:
        ax.set_xlabel("Layer Index $i$", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Forward KL to Final Layer (nats)", fontsize=10)

    fig.suptitle("Qwen3-4B Residual Unit-RMS Ridge Lens: Unanimous L22 Knee & L31 Convergence", fontsize=12.5, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0.0, 0.085, 1.0, 0.955))
    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- data loading & CLI


def _make_batches_from_uint32_bin(
    bin_path: str | Path,
    *,
    seq_length: int,
    batch_size: int,
    fit_tokens: int,
    val_tokens: int,
    test_tokens: int,
    offset_tokens: int = 0,
) -> tuple[list[tuple[torch.Tensor, None]], list[tuple[torch.Tensor, None]], list[tuple[torch.Tensor, None]]]:
    """Slice disjoint contiguous sequence splits from a packed uint32 token memmap."""
    arr = np.memmap(str(bin_path), dtype=np.uint32, mode="r")
    n_fit = max(1, (fit_tokens + seq_length - 1) // seq_length)
    n_val = max(1, (val_tokens + seq_length - 1) // seq_length)
    n_test = max(1, (test_tokens + seq_length - 1) // seq_length)
    need = offset_tokens + (n_fit + n_val + n_test) * seq_length
    if need > arr.size:
        raise ValueError(f"{bin_path} has {arr.size} tokens, need {need} for requested splits")

    def _chunk(start_seq: int, n_seq: int) -> list[tuple[torch.Tensor, None]]:
        batches = []
        base = offset_tokens + start_seq * seq_length
        for s in range(0, n_seq, batch_size):
            cnt = min(batch_size, n_seq - s)
            lo = base + s * seq_length
            hi = lo + cnt * seq_length
            tok = torch.from_numpy(np.asarray(arr[lo:hi], dtype=np.int64).copy()).view(cnt, seq_length)
            batches.append((tok, None))
        return batches

    return (
        _chunk(0, n_fit),
        _chunk(n_fit, n_val),
        _chunk(n_fit + n_val, n_test),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True, help="HF CausalLM directory or repo id.")
    p.add_argument("--tokenizer-path", default=None, help="HF tokenizer path (defaults to --model-path).")
    p.add_argument("--data-bin", default=None, help="Packed uint32 token binary for disjoint sequence splits.")
    p.add_argument("--offset-tokens", type=int, default=0)
    p.add_argument("--seq-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--fit-tokens", type=int, default=200_000)
    p.add_argument("--val-tokens", type=int, default=20_000)
    p.add_argument("--test-tokens", type=int, default=20_000)
    p.add_argument("--valid-vocab-size", type=int, default=None, help="Defaults to len(tokenizer).")
    p.add_argument("--skip-first-k", type=int, default=1, help="Mask position_id < k (1 masks pos 0; 4 for sink check).")
    p.add_argument("--eod-token-ids", default="151643,151645", help="Comma-separated document-boundary token IDs.")
    p.add_argument("--n-lambdas", type=int, default=18)
    p.add_argument("--accum-device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--tau-min", type=float, default=0.05)
    p.add_argument("--tau-max", type=float, default=20.0)
    p.add_argument("--eval-chunk-size", type=int, default=256)
    p.add_argument("--device", default="auto", help="Compute device (auto|cuda|cpu).")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    p.add_argument("--run-sanity-checks", action="store_true")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.add_argument("--plot-path", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    a = build_parser().parse_args(argv)
    if not a.data_bin:
        raise SystemExit("--data-bin is required")
    device = torch.device(
        "cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device)
    )
    if a.dtype == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32

    tok = AutoTokenizer.from_pretrained(a.tokenizer_path or a.model_path)
    valid_vocab = int(a.valid_vocab_size) if a.valid_vocab_size is not None else len(tok)
    eod_ids = tuple(int(x) for x in str(a.eod_token_ids).split(",") if x.strip())

    model = AutoModelForCausalLM.from_pretrained(a.model_path, torch_dtype=dtype).to(device).eval()
    fit_b, val_b, test_b = _make_batches_from_uint32_bin(
        a.data_bin,
        seq_length=a.seq_length,
        batch_size=a.batch_size,
        fit_tokens=a.fit_tokens,
        val_tokens=a.val_tokens,
        test_tokens=a.test_tokens,
        offset_tokens=a.offset_tokens,
    )
    res = run_ridge_lens(
        model,
        fit_b,
        val_b,
        test_b,
        valid_vocab_size=valid_vocab,
        skip_first_k=a.skip_first_k,
        pad_token_id=tok.pad_token_id,
        eod_token_ids=eod_ids,
        n_lambdas=a.n_lambdas,
        accum_device_choice=a.accum_device,
        tau_min=a.tau_min,
        tau_max=a.tau_max,
        eval_chunk_size=a.eval_chunk_size,
        run_sanity_checks=a.run_sanity_checks,
        verify_hook_tol=(1e-3 if dtype == torch.bfloat16 else 1e-5),
    )

    md = format_markdown_table(res)
    print(md, flush=True)
    if a.out_json:
        out_j = Path(a.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if a.out_md:
        out_m = Path(a.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    if a.plot_path:
        plot_ridge_lens(res, a.plot_path)
    if a.run_sanity_checks:
        failed = [k for k, v in res["sanity_checks"].items() if not v["passed"]]
        if failed:
            print(f"SANITY CHECK FAILED: {failed}", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
