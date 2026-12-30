# DiffAR v1.2: Qwen3-4B (31/5, S=16) Retrofit, Adaptive Refresh & vLLM Serving

DiffAR v1.2 retrofits frozen 36-layer `Qwen/Qwen3-4B` into a **31/5 block-diffusion language model** (`S=16`) with exact Clean-AR logit parity (0.0 max abs diff), an optional **1.48 MiB Total Variation (TV) adaptive refresh head**, and a zero-patch **vLLM 0.21.0** serving plugin (`diffar_vllm`).

---

## 1. Architecture & Residual Ridge Lens

- **Continuous residual stream**: `--diffar-no-encoder-final-norm` omits any inter-stack norm between encoder layer 30 and decoder layer 31, preserving the pretrained 36-layer residual trajectory at step 0.
- **Stream-Routed Saddle-Free Gated LoRA**: `megatron_diffar/lora.py` wraps attention and MLP linear projections across all 36 layers. With `--diffar-lora-clean-stream off`, clean positions bypass LoRA for zero drift, while noisy positions apply `2 · sigmoid(g) · (x @ A^T @ B^T) · alpha / r` initialized with `W_g = 0` and `B = 0`.
- **Frozen base & compact adapter**: All 4,022,620,032 base parameters stay frozen. The bf16 adapter trains 322,706,944 parameters (615.51 MiB, 8.02% of base, `r=128`, `alpha=256`, `rotary_base=1e6`, `valid_vocab_size=151669`, `mask_token_id=151669`, `eod_token_id=151645`).

![Qwen3-4B Residual Unit-RMS Ridge Lens 2x2 Summary](figures/ridge_lens_qwen3_4b_2x2.png)

Probing the frozen 36-layer residual stream on disjoint FineWeb and GSM8K splits (`fit` ≈ 204k, `val` ≈ 24.5k, `test` ≈ 24.5k tokens) reveals a consistent **layer-22 knee onset** across Instruct and Base on both domains, invariance to masking the first 4 positions (max Δ ≤ 0.0063 nats across layers 1–36; ≤ 0.0042 nats across layers 10–36), and exact Instruct/Base convergence at **layer 31** (1.21 nats Forward KL on FineWeb, 0.58 nats on GSM8K). The top 5 layers remain as the causal `fuse+cs+ar` decoder.

<details>
<summary>Full 5-run Ridge Lens layer summary (calibrated Forward KL in nats and Top-1 agreement)</summary>

| Condition | Layer 0 Bigram | Layer 12 KL | Layer 21 KL | Layer 22 KL | Layer 24 KL | Layer 30 KL | Layer 31 KL | Layer 31 Top-1 | Layer 35 KL | Steepest Drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-4B, FineWeb (`skip_k=1`) | 4.77 | 3.68 | 3.41 | 3.31 | 2.70 | 1.41 | 1.21 | 0.583 | 0.20 | L23→24: −0.340 |
| Qwen3-4B, GSM8K (`skip_k=1`) | 4.04 | 2.64 | 2.44 | 2.37 | 1.75 | 0.68 | 0.58 | 0.804 | 0.09 | L23→24: −0.369 |
| Qwen3-4B-Base, FineWeb (`skip_k=1`) | 4.46 | 3.29 | 2.98 | 2.90 | 2.36 | 1.38 | 1.21 | 0.537 | 0.25 | L23→24: −0.298 |
| Qwen3-4B-Base, GSM8K (`skip_k=1`) | 3.75 | 2.39 | 2.19 | 2.13 | 1.52 | 0.65 | 0.58 | 0.805 | 0.13 | L23→24: −0.372 |
| Qwen3-4B, FineWeb (`skip_k=4`) | 4.78 | 3.69 | 3.41 | 3.31 | 2.70 | 1.41 | 1.21 | 0.583 | 0.20 | L23→24: −0.340 |

</details>

---

## 2. Two-Stage 62.91B-Token Distillation Recipe

Trained with pure Clean-to-Noisy forward KL (`KL=1.0`, `T=1.0`, `CE=0.0`, `TV=0.0`) over all 151,669 valid tokens using exact frozen Clean-AR teacher logits from the same dual-stream pass and the `bc_full50` corruption schedule (50% fully masked `cut=0`, 50% uniform `cut` in 0 to 15):

1. **Stage 1 — Pre-adaptation (30,000 steps, 31.46B tokens)**: 100% FineWeb-Edu, 954-step warmup to `2.5e-4` WSD plateau, `eod_token_id=151643`. Validation KL dropped from 1.0392 to 0.5524 while Clean-AR CE remained flat (2.6548–2.6578).
2. **Stage 2 — Dual-mode on-policy annealing (30,000 steps, 31.46B tokens total)**: 60% (**18.87B tokens**) unpadded dual-mode `Qwen3-4B` rollouts (`BellXP/DiffAR-Qwen3-4B-OnPolicy-DualMode`: 5,631,271 unique conversations, 12.36B unique tokens, `no_thinking` upsampled 3× relative to `thinking` for 46.96% / 53.04% token balance, zero 32/64-gram overlap with validation) plus 40% (**12.58B tokens**) FineWeb-Edu replay, `eod_token_id=151645`, cosine decay `2.5e-4` to `2.0e-5`. Validation KL improved to **0.4967** (`val=0.4984`, `test=0.5002`).

---

## 3. Design Notes: Adaptive Mid-Block Refresh, KL vs. TV, and Speculative Decoding

| Dimension | Speculative Decoding | DiffAR Adaptive Refresh |
|---|---|---|
| Core execution | Separate draft model + target verifier reject/accept loop | Single 31/5 stack; pre-sample encoder refresh inside each 16-token block |
| Extra weights | Full draft model checkpoint | None (`age_entropy`) or 1.48 MiB `refresh_head.safetensors` |
| Distribution fidelity | Exact via stochastic rejection/residual correction | Exact pre-sample switching from stale `q_5L` to refreshed `q_5L` at any `temperature >= 0` |
| Concurrency scaling | Draft/verify mismatch scales with batch variance | Bounded-delay coalescing (`H_ref=3`) batches triggered refreshes across requests |

**Forward KL for adapter distillation vs. Total Variation for refresh gating.** The DiffAR adapter emits tokens directly without external rejection sampling, so adapter training minimizes Forward KL to stay mode-covering and preserve calibration. In contrast, a binary mid-block refresh gate asks a different question: what is the optimal-coupling probability that the stale 5-layer distribution `q_5L` disagrees with a freshly encoded pass `p_36L`? That probability is precisely Total Variation: `TV(p, q) = 0.5 · ||p_36L − q_5L||_1 ∈ [0, 1]`, the dual of speculative decoding's acceptance rate `α = 1 − TV(p, q)`. Empirically, on held-out HumanEval at matched refresh budget (`R̄ ≈ 0.98`), `Oracle TV` (`TV > 0.5`, `R̄=0.98`) achieves **82.93%** (`136/164`), outperforming `Oracle KL` (`KL > 0.75`, `R̄=0.96`) at **78.66%** (`129/164`) by **+4.27 percentage points**.

**Decoupled post-hoc refresh head (`1.48 MiB`, `bf16`).** Training the refresh gate jointly inside full-model distillation entangles gate thresholds with shifting encoder representations and forces retraining whenever the serving budget changes. Instead, `DiffARRefreshHeadTV` (777,378 params, `1.484 MiB` bf16, `d_proj=64`, `d_trunk=192`, 24 bounded OOD-safe fp32 scalars) is trained post-hoc in ~94 seconds (`1.35 GiB` peak VRAM) on 1.89M dual-mode states (`1.70M` train, `186,612` held-out validation states including `339,010` positions at `pos ≥ 2048`) with `BCEWithLogits + SmoothL1(β=0.05)`. On `val_kl_dev` (`186,612` states), the **exported `bf16` `refresh_head.safetensors`** achieves **Spearman 0.9484**, **AUROC 0.9297**, **Brier 0.0149**, and **MAE 0.0591**.

**Zero-magic-number AM-GM horizon score.** Refreshing at intra-block staleness `age` and block offset `off` eliminates `age · (S − off)` cumulative token-steps of encoder staleness before the free block-end commit. By AM-GM, `age · (S − off) ≤ (S/2)²`, giving a scale-free trigger bounded in `[0, 1]` with no tuned decay constants:

```text
S(j) = (sqrt(age * (S - off)) / (S / 2)) * TV_hat(j)   in [0, 1]
```

---

## 4. Full Dual-Mode Quality & Compute Tables

![DiffAR v1.2 Quality vs Compute Across HumanEval, GSM8K, and MATH-500](../assets/quality_vs_compute_3bench.png)

Evaluated with identical prompts, `math_verify` graders, and unclosed `<think>` scored 0 (`thinking @ 4096`). For all policies, `R̄` is mean mid-block refreshes per 16-token block, `k_eff = 16 / (1 + R̄)`, and `L_eff = D + E / k_eff = 5 + 31 · (1 + R̄) / 16 = 6.9375 + 1.9375 · R̄` (`6.94 / 8.88 / 12.75 / 36.00` for fixed `k = 16 / 8 / 4 / 1`, matching `36.00` for Clean-AR). All percentages are rounded directly from exact `n_ok / n` counts.

### Table 1A — Standard Mode (`no_thinking`)

| Policy | HumanEval (%) | HumanEval `L_eff` | GSM8K (%) | GSM8K `L_eff` | MATH-500 (%) | MATH-500 `L_eff` |
|---|---:|---:|---:|---:|---:|---:|
| Clean-AR (Qwen3-4B) | 81.10 | 36.00 | 90.67 | 36.00 | 68.20 | 36.00 |
| Fixed stride `k=1` | 82.32 | 36.00 | 90.07 | 36.00 | 70.00 | 36.00 |
| Fixed stride `k=4` | 72.56 | 12.75 | 89.84 | 12.75 | 66.60 | 12.75 |
| Fixed stride `k=8` | 62.20 | 8.88 | 86.66 | 8.88 | 62.60 | 8.88 |
| Fixed stride `k=16` (`max-speed`) | 42.68 | 6.94 | 79.98 | 6.94 | 49.60 | 6.94 |
| `age_entropy` `τ=0.375` | 67.07 | 8.90 | 87.04 | 8.43 | 64.20 | 8.69 |
| `age_entropy` `τ=0.125` (`zero-head`) | 78.05 | 10.82 | 89.76 | 10.19 | 68.80 | 10.65 |
| TV Head `τ=0.3` (`fast`) | 68.90 | 8.48 | 86.43 | 7.73 | 60.60 | 7.64 |
| TV Head `τ=0.2` (`balanced`) | 68.90 | 9.44 | 88.32 | 8.40 | 65.40 | 8.28 |
| TV Head `τ=0.125` (`quality`) | 75.00 | 10.60 | 89.99 | 9.41 | 69.80 | 9.22 |

Exact counts: HumanEval `n=164`, GSM8K `n=1,319` (`age_entropy` `τ=0.125` = `1184/1319` = 89.76%), MATH-500 `n=500`.

### Table 1B — Reasoning Mode (`thinking @ 4096`)

| Policy | HumanEval (%) | HumanEval `L_eff` | GSM8K (%) | GSM8K `L_eff` | MATH-500 (%) | MATH-500 `L_eff` |
|---|---:|---:|---:|---:|---:|---:|
| Clean-AR (Qwen3-4B) | 70.73 | 36.00 | 87.11 | 36.00 | 54.80 | 36.00 |
| Fixed stride `k=1` | 70.73 | 36.00 | 87.49 | 36.00 | 55.80 | 36.00 |
| Fixed stride `k=4` | 62.20 | 12.75 | 85.82 | 12.75 | 53.20 | 12.75 |
| Fixed stride `k=8` | 50.61 | 8.88 | 83.32 | 8.88 | 46.40 | 8.88 |
| Fixed stride `k=16` (`max-speed`) | 29.88 | 6.94 | 77.33 | 6.94 | 34.20 | 6.94 |
| `age_entropy` `τ=0.375` | 50.00 | 9.55 | 86.35 | 9.39 | 48.40 | 9.40 |
| `age_entropy` `τ=0.125` (`zero-head`) | 65.24 | 12.72 | 87.64 | 12.24 | 54.40 | 12.04 |
| TV Head `τ=0.3` (`fast`) | 54.88 | 8.36 | 84.46 | 8.00 | 47.40 | 8.27 |
| TV Head `τ=0.2` (`balanced`) | 61.59 | 9.61 | 84.38 | 8.97 | 53.20 | 9.28 |
| TV Head `τ=0.125` (`quality`) | 62.20 | 11.32 | 86.20 | 10.51 | 56.00 | 10.76 |

### Table 1C — Held-Out `val.bin` NLL & Long-Context OOD Stability

**Validation Likelihood (`val.bin`, 64 × 2048, 130,048 Scored Tokens)**

| Policy | NLL (nats) | PPL | Δ NLL vs. AR | `R̄` | `k_eff` | `L_eff` |
|---|---:|---:|---:|---:|---:|---:|
| Clean-AR (Qwen3-4B) | 2.5349 | 12.62 | 0.0000 | 0.00 | 1.00 | 36.00 |
| Fixed stride `k=1` | 2.5189 | 12.41 | −0.0160 | 15.00 | 1.00 | 36.00 |
| TV Head `τ=0.125` | 2.5950 | 13.40 | +0.0602 | 6.97 | 2.01 | 20.45 |
| TV Head `τ=0.2` | 2.6157 | 13.68 | +0.0809 | 5.09 | 2.63 | 16.81 |
| TV Head `τ=0.3` | 2.6701 | 14.44 | +0.1352 | 3.11 | 3.90 | 12.96 |
| Fixed stride `k=4` | 2.6899 | 14.73 | +0.1550 | 3.00 | 4.00 | 12.75 |
| Fixed stride `k=8` | 2.7933 | 16.34 | +0.2585 | 1.00 | 8.00 | 8.88 |
| Fixed stride `k=16` | 2.9026 | 18.22 | +0.3677 | 0.00 | 16.00 | 6.94 |

**Long-Context Out-of-Distribution Refresh Stability (`max_new=256`, 16 prompts per cell)**

| Prompt Length `Lp` | Source | `r_max` | `τ=0.2` `R̄` | `τ=0.2` `k_eff` | `τ=0.125` `R̄` | `τ=0.125` `k_eff` |
|---:|---|---:|---:|---:|---:|---:|
| 3584 | `val_kl_dev` | 8 | 1.36 | 6.77 | 1.95 | 5.42 |
| 3584 | `val_kl_dev` | 15 | 1.36 | 6.77 | 1.95 | 5.42 |
| 4096 | `val.bin` | 8 | 2.37 | 4.75 | 3.83 | 3.31 |
| 4096 | `val.bin` | 15 | 2.22 | 4.97 | 3.60 | 3.48 |
| 8192 | `val.bin` | 8 | 2.30 | 4.84 | 3.43 | 3.61 |
| 8192 | `val.bin` | 15 | 2.17 | 5.05 | 3.81 | 3.33 |

No positional runaway occurs from `Lp=4096` to `Lp=8192` at either threshold; at `τ=0.2`, all 6 length/cap combinations stay below `R̄ = 2.5`.

---

## 5. Exclusive `vLLM 0.21.0` Systems Speedup

![DiffAR v1.2 Orthogonal 3-Axis vLLM 0.21.0 Systems Scaling](../assets/vllm_3axis_scaling.png)

All 3-axis sweeps ran on exclusive idle data-center GPUs (0 tenants before and after, stock zero-patch `vLLM 0.21.0`, `bfloat16`) with **strictly matched engine flags** (`enable_chunked_prefill=False`, `enable_prefix_caching=False`, `max_model_len=12288`, `max_num_seqs=128`, `max_num_batched_tokens=131072`). Native AR ran `enforce_eager=False` (full CUDAGraph + compile). The zero-patch `diffar_vllm` plugin combines fused 36-layer block-boundary (`P1+P2+P4[0]`) and mid-block refresh (`P2+P3+P4`) CUDAGraphs, fused Triton `fuse_hidden` and SRAM Gated-LoRA kernels, zero-copy dual-stream encoder execution, and mixed-batch `Mix5L` cross-request 5-layer decoder piggybacking. Each axis ran sequentially on a single physical GPU to eliminate cross-board clock bias. Across the 3-GPU shared central anchor `(B=16, Lp=4096, Lr=2048)`, speedup CV% is **0.11%–0.32%** (`k=16`: 2.40× Decode CV 0.30%, 2.17× E2E CV 0.28%; `k=8`: 1.99× Decode CV 0.12%, 1.85× E2E CV 0.11%; `k=4`: 1.49× Decode CV 0.32%, 1.43× E2E CV 0.26%).

### Table 2A — Orthogonal 3-Axis Systems Sweep

| Sweep Axis & Setting | Native AR Dec (tok/s) | Stride 16 Dec (×) | Stride 16 E2E (×) | Stride 8 Dec (×) | Stride 8 E2E (×) | Stride 4 Dec (×) | Stride 4 E2E (×) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axis 1 — `B=1`, `Lp=4096`, `Lr=2048` | 275.7 | 2.41× | 2.38× | 1.96× | 1.94× | 1.55× | 1.54× |
| Axis 1 — `B=2`, `Lp=4096`, `Lr=2048` | 523.8 | 2.42× | 2.36× | 1.95× | 1.91× | 1.53× | 1.51× |
| Axis 1 — `B=4`, `Lp=4096`, `Lr=2048` | 958.9 | 2.41× | 2.31× | 1.94× | 1.88× | 1.53× | 1.50× |
| Axis 1 — `B=8`, `Lp=4096`, `Lr=2048` | 1638.0 | 2.42× | 2.25× | 1.99× | 1.90× | 1.52× | 1.47× |
| Axis 1 — `B=16`, `Lp=4096`, `Lr=2048` | 2540.6 | 2.39× | 2.16× | 1.99× | 1.85× | 1.49× | 1.43× |
| Axis 1 — `B=32`, `Lp=4096`, `Lr=2048` | 3488.4 | 2.35× | 2.06× | 1.94× | 1.76× | 1.42× | 1.36× |
| Axis 1 — `B=64`, `Lp=4096`, `Lr=2048` | 4236.5 | 2.03× | 1.80× | 1.56× | 1.45× | 1.05× | 1.04× |
| Axis 2 — `Lp=256`, `B=16`, `Lr=2048` | 3783.6 | 1.92× | 1.90× | 1.66× | 1.65× | 1.25× | 1.25× |
| Axis 2 — `Lp=512`, `B=16`, `Lr=2048` | 3660.6 | 1.96× | 1.93× | 1.70× | 1.68× | 1.27× | 1.27× |
| Axis 2 — `Lp=1024`, `B=16`, `Lr=2048` | 3440.7 | 2.03× | 1.98× | 1.75× | 1.72× | 1.31× | 1.30× |
| Axis 2 — `Lp=2048`, `B=16`, `Lr=2048` | 3086.2 | 2.20× | 2.08× | 1.83× | 1.76× | 1.37× | 1.34× |
| Axis 2 — `Lp=4096`, `B=16`, `Lr=2048` | 2539.6 | 2.40× | 2.17× | 1.99× | 1.85× | 1.49× | 1.43× |
| Axis 2 — `Lp=8192`, `B=16`, `Lr=2048` | 1878.0 | 2.71× | 2.25× | 2.24× | 1.95× | 1.67× | 1.54× |
| Axis 3 — `Lr=256`, `B=16`, `Lp=4096` | 2705.6 | 2.38× | 1.50× | 1.99× | 1.39× | 1.47× | 1.21× |
| Axis 3 — `Lr=512`, `B=16`, `Lp=4096` | 2650.8 | 2.42× | 1.77× | 1.99× | 1.58× | 1.48× | 1.31× |
| Axis 3 — `Lr=1024`, `B=16`, `Lp=4096` | 2661.0 | 2.34× | 1.96× | 1.96× | 1.71× | 1.46× | 1.36× |
| Axis 3 — `Lr=2048`, `B=16`, `Lp=4096` | 2537.7 | 2.40× | 2.17× | 1.99× | 1.85× | 1.50× | 1.44× |
| Axis 3 — `Lr=4096`, `B=16`, `Lp=4096` | 2335.8 | 2.47× | 2.35× | 2.04× | 1.97× | 1.54× | 1.51× |

### Table 2B — Reference Slice (`B=1` & Short-Context Honesty Check)

| Setting | Native AR Dec (tok/s) | Stride 16 Dec (×) | Stride 16 E2E (×) | Stride 8 Dec (×) | Stride 8 E2E (×) | Stride 4 Dec (×) | Stride 4 E2E (×) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B=1`, `Lp=256`, `Lr=1024` | 283.3 | 2.39× | 2.37× | 2.02× | 2.00× | 1.53× | 1.52× |
| `B=1`, `Lp=256`, `Lr=2048` | 268.2 | 2.44× | 2.43× | 2.03× | 2.02× | 1.54× | 1.54× |
| `B=1`, `Lp=1024`, `Lr=2048` | 279.1 | 2.38× | 2.37× | 2.01× | 2.01× | 1.47× | 1.47× |
| `B=1`, `Lp=4096`, `Lr=2048` | 270.6 | 2.44× | 2.41× | 2.04× | 2.02× | 1.56× | 1.55× |
| `B=1`, `Lp=8192`, `Lr=2048` | 259.0 | 2.50× | 2.43× | 2.10× | 2.05× | 1.59× | 1.57× |
| `B=16`, `Lp=256`, `Lr=1024` | 3969.5 | 1.96× | 1.92× | 1.64× | 1.62× | 1.23× | 1.22× |
| `B=64`, `Lp=256`, `Lr=1024` | 11192.9 | 1.37× | 1.34× | 1.08× | 1.07× | 0.76× | 0.76× |

At short prompts (`Lp=256`) and high concurrency (`B=64`), serving shifts compute-bound: stride 16 retains **1.37×**, stride 8 stays above parity (**1.08×**), and stride 4 drops below parity (**0.76×**). Fixed stride 1 (36 layers/tok) is omitted from throughput sweeps as a quality ceiling reference.

### Table 2C — Real-Workload Adaptive Serving & Coalescing (`H_ref=3`)

| Policy | `B=1` HumanEval Dec (tok/s) | `B=1` HumanEval Dec (×) | `B=1` GSM8K Dec (tok/s) | `B=1` GSM8K Dec (×) | `B=64` Long `Lp=3584` Dec (tok/s) | `B=64` Long `Lp=3584` Dec (×) |
|---|---:|---:|---:|---:|---:|---:|
| Native AR (36 layers) | 300.9 | 1.00× | 301.7 | 1.00× | 5,303.4 | 1.00× |
| Fixed stride 16 (`max-speed`) | 660.5 | 2.19× | 663.9 | 2.20× | 9,664.4 | 1.82× |
| Fixed stride 8 | 524.3 | 1.74× | 548.7 | 1.82× | 7,146.2 | 1.35× |
| Fixed stride 4 | 409.0 | 1.36× | 412.7 | 1.37× | 5,032.7 | 0.95× |
| `age_entropy` `τ=0.375` | 476.3 | 1.58× | 498.6 | 1.65× | 4,790.6 | 0.90× |
| `age_entropy` `τ=0.125` (`zero-head`) | 422.5 | 1.40× | 446.6 | 1.48× | 3,794.7 | 0.72× |
| TV Head `τ=0.3` (`fast`) | 465.8 | 1.55× | 506.4 | 1.68× | 5,733.1 | 1.08× |
| TV Head `τ=0.2` (`balanced`) | 442.4 | 1.47× | 477.8 | 1.58× | 4,966.4 | 0.94× |
| TV Head `τ=0.125` (`quality`) | 378.7 | 1.26× | 422.6 | 1.40× | 4,137.9 | 0.78× |

- **Coalescing ablation (`H_ref=0 → 3`, TV Head `τ=0.2`)**: Bounded-delay refresh coalescing improves decode throughput by **+24.3%** (E2E **+23.5%**) at `B=64, Lp≈123` (5,456.5 vs. 4,389.6 tok/s, reducing refresh flushes **2.78×**: 433 → 156) and **+12.4%** (E2E **+5.9%**) at `B=64, Lp=3584` (4,966.4 vs. 4,420.0 tok/s, reducing flushes **2.97×**: 261 → 88).

### Serving, Sampling & Figure Reproducibility

- **Quickstart**: `diffar-serve --model Qwen/Qwen3-4B --adapter-path BellXP/DiffAR-Qwen3-4B-Adapter --preset balanced --generation-config vllm --port 8000` (wrapper defaults: `examples/quickstart_vllm_qwen3_4b.sh` sets `MAX_MODEL_LEN=10240` for full 4,096-token thinking headroom).
- **Sampling defaults**: `Qwen/Qwen3-4B`'s `generation_config.json` enables stochastic sampling (`temperature=0.6`, `top_k=20`, `top_p=0.95`) unless `--generation-config vllm` or explicit per-request parameters are passed.
- **Serving scope**: Validated at `TP=1` on zero-patch `vLLM 0.21.0` (Hopper SM90 uses FA3 plus fused Triton self-16 LSE merge; Ampere/Ada falls back automatically to `diffar_vllm/kernels.py`).
- **Standalone figure reproducibility**: Both release figures render directly from `assets/figure_data_v12.json` with zero cluster dependencies:

```bash
python tools/plot_quality_vs_compute_3bench.py --data-json assets/figure_data_v12.json
python tools/plot_vllm_3axis_scaling.py --data-json assets/figure_data_v12.json
```
