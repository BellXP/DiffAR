# 2-Stream Residual-Fused Decoder (`fuse+cs+ar`) for Thin-Decoder DiffAR (`14/5`, 1B)

This technical note documents the **DiffAR v1.1** architectural update: replacing the 3-stream decoder attention of `prefix+cs+ar` with a **2-stream residual-fused decoder (`fuse+cs+ar`)** on the thin-decoder `14/5` 1B split (`E=14` encoder layers, `D=5` decoder layers, block size `S=128`, 100B tokens of FineWeb-Edu, `w_c : w_n = 1 : 1`).

---

## 1. Motivation & Design

In v1.0 DiffAR (`prefix+cs+ar`), each decoder layer runs 3-stream attention with keys/values `KV = [emb(p) ; H_c ; H_n]`, appending both a prefix-token KV entry and a noisy-stream KV entry at every emitted token inside a block. When the decoder is thin (`14/5`, only 5 decoder layers), the per-token KV traffic and extra prefix-stream projection become a primary throughput bottleneck, while the noisy stream and raw prefix embedding compete across separate attention slots.

**`fuse+cs+ar`** eliminates the separate prefix attention stream entirely:
- At the decoder input, each noisy position `j` fuses the encoder's noisy latent with the **right-shifted within-block prefix embedding** — using the mask embedding at block start `j ≡ 1 mod S` and `emb(x_{j-1})` for `j > 1` in the block — via a learned gated residual projection (2-stream decoder `KV = [H_c ; H_n]`).
- **Exact AR & zero leakage**: Because position `j` receives only `emb(x_{j-1})` from the right-shifted prefix plus strictly causal noisy attention (`j ≥ k`) and strictly earlier clean blocks (`b_j > b_k`), `fuse+cs+ar` preserves exact autoregressive likelihood across every encoder refresh stride `k ∈ {1, ..., S}`.
- **Compounded KV-cache synergy**: Built on v1.0's incremental clean-KV cache, zero-copy SDPA buffers, and lossless causal-decoder early exit, `fuse+cs+ar` eliminates per-token prefix K/V projections and shrinks intra-block decoder KV capacity from `clean_len + 2*S` to `clean_len + S`.

---

## 2. Controlled 1B Comparison (`14/5`, 100B FineWeb-Edu, Equal Training Budget)

Both `1B-diffar-14-5-prefix` (`prefix+cs+ar`, 18 tensors, 2.054 GB bf16) and `1B-diffar-14-5-fuse` (`fuse+cs+ar`, 20 tensors, 2.063 GB bf16) share identical `14/5` depth split, `S=128`, `1:1` dual-stream loss weight, and 47,684 training iterations (100B tokens).

### 2.1 Matched-Mode 6-Task 0-Shot Accuracy (`lm-eval`, Exact CTF-`k`)

| Model (14/5, 1B) | Conditioning | Stride `k` | 6-Task Avg (%) | HellaSwag | PIQA | WinoGrande | ARC-E | ARC-C | OBQA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-1B (19L AR) | Causal AR | AR | 51.79 | 51.88 | 71.16 | 53.28 | 62.33 | 34.47 | 37.60 |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 1 | 51.94 | 51.43 | 70.84 | 55.33 | 61.62 | 34.81 | 37.60 |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 128 | 48.44 | 40.80 | 67.85 | 54.85 | 60.14 | 31.57 | 35.40 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **1** | **51.91** | 50.07 | 70.78 | 55.25 | 63.43 | 35.92 | 36.00 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **4** | **50.44** | 48.01 | 69.21 | 54.85 | 62.58 | 32.76 | 35.20 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **8** | **49.83** | 46.34 | 69.26 | 54.62 | 61.66 | 31.91 | 35.20 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **16** | **49.55** | 44.25 | 68.55 | 55.56 | 61.91 | 31.23 | 35.80 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **32** | **49.36** | 42.94 | 68.55 | 55.56 | 61.91 | 31.40 | 35.80 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **64** | **49.24** | 41.80 | 68.93 | 55.56 | 61.91 | 31.40 | 35.80 |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **128** | **49.21** | 41.79 | 68.77 | 55.56 | 61.91 | 31.40 | 35.80 |

### 2.2 Held-Out FineWeb-Edu NLL (64 Docs, 1,920 Scored Tokens/Doc, Exact CTF-`k`)

| Model (`14/5`, 1B) | Conditioning | `k=1` (nats) | `k=4` (nats) | `k=128` (nats) |
|---|---|---:|---:|---:|
| GPT-1B (19L AR) | Causal AR | **2.0031** | **2.0031** | **2.0031** |
| `1B-diffar-14-5-prefix` | `prefix+cs+ar` | 2.0649 | 2.1305 | 2.3285 |
| **`1B-diffar-14-5-fuse`** | **`fuse+cs+ar`** | 2.0921 | **2.1299** | **2.2632** |

Key takeaways:
- **Strictly monotonic Pareto frontier**: `1B-diffar-14-5-fuse` descends smoothly from 51.91% (`k=1`, matching GPT-1B 51.79% and `prefix+cs+ar` 51.94%) down to 49.21% (`k=128`).
- **Stronger block-refresh operating point**: Under fast block refresh (`k=128`), `fuse+cs+ar` improves held-out NLL by **−0.0653 nats/token** (2.2632 vs. 2.3285) and lifts 6-task accuracy by **+0.77 pp** (49.21% vs. 48.44%, with 5/6 tasks higher or tied and HellaSwag +0.99 pp).
- **Self-sampled generation quality (64 FineWeb-Edu docs, 512 prompt + 512 generated tokens)**: Under greedy `k=128`, `fuse+cs+ar` significantly reduces 4-gram repetition relative to `prefix+cs+ar` (`rep_4` paired delta −0.0402 ± 0.0115, `t = -3.48`, better on 41/64 docs); under nucleus sampling (`k ∈ {1, 4, 128}`), cross-scored reference NLL is statistically indistinguishable (`|t| ≤ 0.87`).

---

## 3. Exclusive Idle-GPU Compounded Speed Benchmarks (`B=1`)

All timings below were measured on exclusive zero-tenant data-center GPUs (`tenants_before == []` and `tenants_after == []` verified on every subprocess) using counter-balanced Pass0/Pass1 ordering on **DiffAR v1.1** loading directly from exported safetensors checkpoints.

### 3.1 2,048-Token Greedy Throughput Across Refresh Strides (`L_p = 4`)

| Model | Conditioning | Stride `k` | Throughput (tok/s) | Speedup vs. GPT-1B | fuse vs. prefix |
|---|---|---:|---:|---:|---:|
| GPT-1B (19L AR) | Causal AR | AR | 41.73 | 1.00× | Baseline |
| 1B-diffar (9/10) | prefix+cs+ar | 128 | 97.59 | 2.34× | 9/10 Ref. |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 128 | 177.60 | 4.26× | 1.00× |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **128** | **219.08** | **5.25×** | **1.23× (+23.4%)** |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 16 | 150.53 | 3.61× | 1.00× |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **16** | **183.45** | **4.40×** | **1.22× (+21.9%)** |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 8 *(paired GPU 3)* | 126.57 | 3.02× | 1.00× |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **8** *(paired GPU 3)* | **153.55** | **3.66×** | **1.21× (+21.3%)** |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 4 | 100.53 | 2.41× | 1.00× |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **4** | **116.73** | **2.80×** | **1.16× (+16.1%)** |
| 1B-diffar-14-5-prefix | prefix+cs+ar | 1 | 42.27 | 1.01× | 1.00× |
| **1B-diffar-14-5-fuse** | **fuse+cs+ar** | **1** | **47.32** | **1.13×** | **1.12× (+12.0%)** |

- **Paired GPU 3 check (`B=1`, GPT-1B = 41.94 tok/s)**: `1B-diffar-14-5-fuse` hits 219.16 tok/s (5.23×, 2492.7 MiB VRAM) vs. `prefix` at 177.55 tok/s (4.23×, 2495.1 MiB).
- **At `k=8`**: `fuse` hits 153.55 tok/s (3.66×, 2493.2 MiB VRAM) vs. `prefix` at 126.57 tok/s (3.02×, 2502.6 MiB).

**Strict Pareto Dominance**:
- At `k=128`, `fuse+cs+ar` reaches **219.08 tok/s (5.25× over GPT-1B)** — **+23.4% faster** and **+0.77 pp higher** than `prefix+cs+ar`.
- At `k=16`, `fuse+cs+ar` (183.45 tok/s, 49.55%) is still **faster than `prefix+cs+ar` at `k=128`** (177.60 tok/s, 48.44%) while delivering **+1.11 pp** higher accuracy.
- At `k=4`, `fuse+cs+ar` (116.73 tok/s, 50.44%, HellaSwag 48.01) is **faster than `9/10` DiffAR at `k=128`** (97.59 tok/s).

### 3.2 Long-Context Scaling (`256` Generated Tokens, Block Refresh `k=128`)

| Prompt Length `Lp` | seq_len | GPT-1B (tok/s) | 14/5 prefix (tok/s, ×AR) | **14/5 fuse (tok/s, ×AR)** | fuse / prefix |
|---:|---:|---:|---:|---:|---:|
| 4 | 2048 | 42.00 | 172.02 (4.10×) | **217.66 (5.18×)** | 1.27× |
| 128 | 2048 | 42.42 | 181.92 (4.29×) | **220.23 (5.19×)** | 1.21× |
| 512 | 2048 | 40.84 | 163.53 (4.00×) | **212.83 (5.21×)** | 1.30× |
| 1024 | 2048 | 41.55 | 160.14 (3.85×) | **209.00 (5.03×)** | 1.31× |
| 1792 | 2048 | 41.83 | 144.29 (3.45×) | **187.56 (4.48×)** | 1.30× |
| 2560 | 4096 | 42.21 | 147.29 (3.49×) | **178.32 (4.22×)** | 1.21× |
| 3072 | 4096 | 42.86 | 141.55 (3.30×) | **167.86 (3.92×)** | 1.19× |

### 3.3 Short-Output Lossless Early Exit & Partial-Block Boundary (`L_p = 4`, `k=128`)

| Generated Tokens | GPT-1B (tok/s) | GPT-1B (ms) | 14/5 prefix (tok/s) | 14/5 prefix (ms) | 14/5 fuse (tok/s) | 14/5 fuse (ms) | fuse Speedup vs. GPT-1B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 41.25 | 387.9 | 127.75 | 125.2 | **149.62** | **106.9** | **3.63×** |
| 32 | 42.17 | 758.8 | 152.16 | 210.3 | **180.89** | **176.9** | **4.29×** |
| 64 | 41.21 | 1552.9 | 171.30 | 373.6 | **199.67** | **320.5** | **4.84×** |
| 128 | 42.55 | 3008.5 | 171.11 | 748.1 | **199.79** | **640.7** | **4.70×** |
| 252 | 42.27 | 5961.2 | 179.66 | 1402.7 | **214.27** | **1176.1** | **5.07×** |
| 253 | 42.08 | 6011.7 | 175.81 | 1439.0 | **207.81** | **1217.4** | **4.94×** |

*Moving from 252 to 253 generated tokens triggers a partial trailing block refresh (−3.0% throughput vs. 252 tokens).*

---

## 4. Checkpoints & Usage (`v1.1` Release)

Both matched `14/5` 1B checkpoints are exported in format v2 safetensors (`safetensors_dist` backend, zero pickle dependency) and verified bit-identical to the original `torch_dist` checkpoints (`mean_diff = 0.0`, `seq0_diff = 0.0`, max 64-doc NLL sum diff `9.09e-13`):

- `1B-diffar-14-5-fuse` (`--encoder-num-layers 14 --decoder-num-layers 5 --diffar-decoder-conditioning fuse+cs+ar`)
- `1B-diffar-14-5-prefix` (`--encoder-num-layers 14 --decoder-num-layers 5 --diffar-decoder-conditioning prefix+cs+ar`)

```bash
# Block-refresh greedy generation (5.25x over GPT-1B at 1B)
DIFFAR_ENCODER_LAYERS=14 DIFFAR_DECODER_LAYERS=5 DIFFAR_BLOCK_SIZE=128 \
DIFFAR_DECODER_CONDITIONING=fuse+cs+ar DIFFAR_ATTENTION_BACKEND=flex \
torchrun --nproc_per_node 1 -m megatron_diffar.generate \
  --load <hf_dir>/1B-diffar-14-5-fuse --ckpt-format torch_dist --auto-detect-ckpt-format \
  --no-load-optim --no-load-rng --finetune \
  --encoder-num-layers 14 --decoder-num-layers 5 --diffar-decoder-conditioning fuse+cs+ar \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model huggyllama/llama-7b \
  --diffar-block-size 128 --diffar-mask-token-id 32000 --diffar-eod-token-id 2 \
  --diffar-refresh-mode block \
  --sample-use-kv-cache --sample-use-encoder-kv-cache
```

## 5. Scope & Limitations

- **Scale**: `fuse+cs+ar` is validated at **1B dense (`14/5`, 100B FineWeb-Edu tokens)** with its exact `prefix+cs+ar` control (and subsequently adopted for the `v1.2` Qwen3-4B `31/5` retrofit); 16B MoE+MLA scaling is left to future work.
- **Peak memory**: At `B=1`, `fuse+cs+ar` reduces peak allocated VRAM below `prefix+cs+ar` (2492.7 vs. 2495.1 MiB at `k=128`; 2493.2 vs. 2502.6 MiB at `k=8`); multi-request batched throughput for `fuse+cs+ar` is evaluated in `v1.2` (`Qwen3-4B` CUDAGraph and `vLLM 0.21.0`).
