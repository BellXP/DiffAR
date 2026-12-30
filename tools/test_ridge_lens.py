"""CPU unit tests for standalone tools/ridge_lens.py (zero Megatron dependency)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


def _load_ridge_lens():
    mod_path = Path(__file__).resolve().parent / "ridge_lens.py"
    spec = importlib.util.spec_from_file_location("diffar_ridge_lens", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rl = _load_ridge_lens()


def _tiny_qwen3(seed: int = 123, vocab_size: int = 64, num_layers: int = 4, hidden_size: int = 32):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(cfg).float().eval()


def test_ridge_lens_sanity_checks_and_outputs(tmp_path: Path) -> None:
    model = _tiny_qwen3(seed=17, vocab_size=80, num_layers=4, hidden_size=32)
    valid_vocab = 64  # last 16 rows simulate dead padded vocabulary
    torch.manual_seed(99)
    fit_b = [(torch.randint(0, valid_vocab - 2, (4, 24), dtype=torch.long), None) for _ in range(4)]
    val_b = [(torch.randint(0, valid_vocab - 2, (4, 24), dtype=torch.long), None) for _ in range(2)]
    test_b = [(torch.randint(0, valid_vocab - 2, (4, 24), dtype=torch.long), None) for _ in range(2)]

    # Exact float64 accumulator RAM budgets
    assert rl.estimate_accumulator_bytes(36, 2560) == 3_881_246_720
    assert rl.estimate_accumulator_bytes(32, 4096) == 8_860_532_736

    res = rl.run_ridge_lens(
        model,
        fit_b,
        val_b,
        test_b,
        valid_vocab_size=valid_vocab,
        skip_first_k=1,
        eod_token_ids=(valid_vocab - 1,),
        n_lambdas=16,
        accum_device_choice="cpu",
        run_sanity_checks=True,
        verify_hook_tol=1e-5,
    )

    assert res["metadata"]["max_future_leak"] == 0.0
    assert res["metadata"]["valid_vocab_size"] == valid_vocab
    assert res["metadata"]["full_vocab_size"] == 80
    assert len(res["layers"]) == 5

    checks = res["sanity_checks"]
    assert checks["layer_L_exact_zero"]["passed"], checks["layer_L_exact_zero"]
    assert checks["inf_lambda_matches_raw_logit_lens"]["passed"], checks["inf_lambda_matches_raw_logit_lens"]
    assert checks["shuffled_target_negative_control"]["passed"], checks["shuffled_target_negative_control"]

    for r in res["layers"]:
        assert 0.05 <= r["tau_star"] <= 20.0

    md = rl.format_markdown_table(res)
    assert "| Layer |" in md and "| 4 |" in md
    pdf_p = rl.plot_ridge_lens(res, tmp_path / "ridge_lens.pdf")
    png_p = rl.plot_ridge_lens(res, tmp_path / "ridge_lens.png")
    assert pdf_p.is_file() and pdf_p.stat().st_size > 0
    assert png_p.is_file() and png_p.stat().st_size > 0


def test_section4_logit_space_equivalence() -> None:
    """Section 4: d-space residual ridge * G == direct V-space ridge on (Z_L - Z_i^raw) (incl. intercept)."""
    torch.manual_seed(7)
    n_fit, n_test, d, v = 120, 25, 16, 20
    X_fit = torch.randn(n_fit, d, dtype=torch.float64)
    Y_fit = torch.randn(n_fit, d, dtype=torch.float64)
    X_test = torch.randn(n_test, d, dtype=torch.float64)
    gamma = torch.rand(d, dtype=torch.float64) + 0.5
    W_U = torch.randn(v, d, dtype=torch.float64) * 0.2
    G = torch.diag(gamma) @ W_U.T
    lam = 3.7

    acc = rl.RidgeAccumulators(num_layers=0, hidden_size=d, device=torch.device("cpu"))
    acc.update([X_fit], Y_fit)
    mu_x, mu_r, Q, eigvals, M, _ = acc.fit_eigensystem(0)
    A_d, b_d = rl.solve_ridge_from_eigen(mu_x, mu_r, Q, eigvals, M, lam, zero_bias=False)
    Z_hat_d = (X_test + X_test @ A_d + b_d) @ G

    Z_L_fit = Y_fit @ G
    Z_raw_fit = X_fit @ G
    R_Z_fit = Z_L_fit - Z_raw_fit
    mu_rz = R_Z_fit.mean(dim=0)
    Xc = X_fit - X_fit.mean(dim=0)
    RZc = R_Z_fit - mu_rz
    A_z = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(d, dtype=torch.float64), Xc.T @ RZc)
    b_z = mu_rz - A_z.T @ X_fit.mean(dim=0)
    Z_hat_v = X_test @ G + X_test @ A_z + b_z

    max_diff = float((Z_hat_d - Z_hat_v).abs().max().item())
    assert max_diff < 1e-10, f"Section 4 equivalence failed: max_diff={max_diff}"


def test_safeguarded_newton_bisection_convergence_and_bounds() -> None:
    """[NEW-M3] Direct tau-space safeguarded Newton-bisection handles shallow tau>1 and boundary cases."""
    torch.manual_seed(11)
    n, d, v = 64, 16, 30
    gamma = torch.ones(d)
    w_u = torch.randn(v, d) * 0.5
    y = torch.randn(n, d)
    h_hat = 0.25 * y + 0.05 * torch.randn(n, d)

    def _eval(t: float):
        return rl._tau_kl_grad_hess_from_states(h_hat, y, gamma, w_u, t, chunk_size=32)

    tau_star, kl_star, iters = rl.fit_temperature_safeguarded_newton(_eval, tau_min=0.05, tau_max=20.0, tau_init=1.0)
    assert tau_star > 1.5, f"Expected tau_star > 1.5 for shrunk logits, got {tau_star}"
    assert iters <= 30
    _, g_star, _ = _eval(tau_star)
    assert abs(g_star) < 1e-5, f"Derivative not zero at tau_star={tau_star}: g={g_star}"
    kl_1, _, _ = _eval(1.0)
    assert kl_star < kl_1

    h_anti = -y
    tau_lo, _, it_lo = rl.fit_temperature_safeguarded_newton(
        lambda t: rl._tau_kl_grad_hess_from_states(h_anti, y, gamma, w_u, t, chunk_size=32),
        tau_min=0.05,
        tau_max=20.0,
    )
    assert tau_lo == pytest.approx(0.05) and it_lo == 0

    h_tiny = 0.001 * y
    tau_hi, _, it_hi = rl.fit_temperature_safeguarded_newton(
        lambda t: rl._tau_kl_grad_hess_from_states(h_tiny, y, gamma, w_u, t, chunk_size=32),
        tau_min=0.05,
        tau_max=20.0,
    )
    assert tau_hi == pytest.approx(20.0) and it_hi == 0


def test_token_masking_position_and_eod() -> None:
    ids = torch.tensor([[10, 11, 151643, 12, 13, 151645, 14, 15]])
    m1 = rl.build_valid_token_mask(ids, skip_first_k=1, pad_token_id=15, eod_token_ids=(151643, 151645))
    assert m1.tolist() == [[False, True, False, True, True, False, True, False]]
    m4 = rl.build_valid_token_mask(ids, skip_first_k=4, pad_token_id=None, eod_token_ids=(151643, 151645))
    assert m4.tolist() == [[False, False, False, False, True, False, True, True]]


def test_streaming_shuffled_target_stats_match_dense_permutation() -> None:
    """[FIX-1] Streaming shuffled-target S_xr/s_r matches dense permutation without materializing x_tilde."""
    model = _tiny_qwen3(seed=29, vocab_size=64, num_layers=3, hidden_size=24)
    torch.manual_seed(31)
    fit_b = [(torch.randint(0, 62, (3, 18), dtype=torch.long), None) for _ in range(3)]
    eps = rl.get_rms_norm_eps(model.config)
    dev = torch.device("cpu")
    seed = 12345

    # Streaming path: never materializes x_tilde[0..L]
    base_acc, y_fit = rl.accumulate_fit_stats(
        model, fit_b, num_layers=3, hidden_size=24, eps=eps, skip_first_k=1,
        pad_token_id=None, eod_token_ids=(63,), compute_device=dev, accum_device=dev,
        verify_first_batch_tol=1e-5, collect_targets=True,
    )
    shuf_stream = rl.accumulate_shuffled_target_stats(
        model, fit_b, base_acc=base_acc, y_fit=y_fit, permute_targets_seed=seed,
        num_layers=3, hidden_size=24, eps=eps, skip_first_k=1,
        pad_token_id=None, eod_token_ids=(63,), compute_device=dev,
    )

    # Dense reference: collect all states in float64, permute float32-rounded y_fit identically
    x_all = [[] for _ in range(4)]
    y_all = []
    for inp, am in fit_b:
        hs, h_L = rl.forward_with_prenorm_states(model, inp, attention_mask=am, verify_hook_tol=None)
        valid = rl.build_valid_token_mask(inp, attention_mask=am, skip_first_k=1, pad_token_id=None, eod_token_ids=(63,))
        y_all.append(rl.unit_rms_norm(h_L[valid], eps, out_dtype=torch.float64).to(torch.float32))
        for i in range(4):
            x_all[i].append(rl.unit_rms_norm(hs[i][valid], eps, out_dtype=torch.float64))
    y_cat = torch.cat(y_all, dim=0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y_perm = y_cat[torch.randperm(y_cat.size(0), generator=gen)].to(torch.float64)
    dense_acc = rl.RidgeAccumulators(num_layers=3, hidden_size=24, device=dev)
    dense_acc.update([torch.cat(b, dim=0) for b in x_all], y_perm)

    assert shuf_stream.n_tokens == dense_acc.n_tokens
    for i in range(4):
        assert (shuf_stream.S_xx[i] - dense_acc.S_xx[i]).abs().max().item() < 1e-10
        assert (shuf_stream.s_x[i] - dense_acc.s_x[i]).abs().max().item() < 1e-10
        assert (shuf_stream.S_xr[i] - dense_acc.S_xr[i]).abs().max().item() < 1e-10
        assert (shuf_stream.s_r[i] - dense_acc.s_r[i]).abs().max().item() < 1e-10
