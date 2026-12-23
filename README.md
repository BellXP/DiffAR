# DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

<p align="center">
  <a href="https://arxiv.org/abs/2612.30417"><img src="https://img.shields.io/badge/arXiv-2612.30417-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/BellXP/DiffAR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-blue.svg" alt="HF Checkpoints"></a>
  <a href="https://huggingface.co/collections/BellXP/diffar-6b28a4a224f388f487232ed1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-yellow.svg" alt="HF Collection"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

<p align="center">
  <img src="assets/fig_paradigm.png" alt="DiffAR Paradigm Overview" width="100%">
</p>

**DiffAR** separates parallel masked-block encoding from exact sequential emission inside an autoregressive (AR) architecture. An `E`-layer bidirectional masked-diffusion **encoder** represents each block in one pass, while a `D`-layer strictly causal **decoder** emits tokens left to right under a dual-stream objective pairing denoising (`L_n`) with clean next-token supervision (`L_c`, `w_c : w_n = 2 : 1`). One checkpoint spans a test-time speed–quality continuum over block size `S` via its encoder refresh stride `k ∈ {1, ..., S}`:

- **1B (9/10 dense, `S=128`, 100B FineWeb-Edu)**: Block refresh (`k=128`) matches parameter- and token-matched GPT-1B on the six-task 0-shot average (**51.74** vs. **51.79**) while decoding **1.97× faster** (`81.78` vs. `41.51` tok/s at batch size `B=1`, sustaining **1.84×–1.97×** at `B ∈ {8, 16}`). Token refresh (`k=1`) on the same weights surpasses GPT-1B across all 6 tasks (**53.48**, **+1.69**).
- **16B (13/14 MLA+MoE, `S=64`, 1.2T Dolma3 + 83.9B Dolmino)**: Leads equal-token AR-16B across all six likelihood tasks (**+1.42** pretraining, **+2.66** midtraining) and GSM8K (**+5.53** / **+5.08**), closes MMLU to parity (**−0.04**), and brings block refresh (`k=64`) to six-task parity with AR-16B (**68.51** vs. **68.52**).

---

## Headline Results (`v1.0`, [arXiv:2612.30417](https://arxiv.org/abs/2612.30417))

### 1B Speed–Quality Continuum (100B FineWeb-Edu, 9/10 split, `S=128`)

| Mode | Six-Task 0-Shot Avg. | `B=1` tok/s | Speedup (`B=1`) | Speedup (`B=8`) | Speedup (`B=16`) |
|---|---:|---:|---:|---:|---:|
| GPT-1B (AR baseline, 19L) | 51.79 | 41.51 | 1.00× | 1.00× | 1.00× |
| DiffAR Block Refresh (`k=128`) | 51.74 | **81.78** | **1.97×** | **1.97×** | **1.84×** |
| DiffAR Stride Refresh (`k=8`) | 52.50 | 71.00* | 1.71×* | 1.72× | 1.62× |
| DiffAR Token Refresh (`k=1`) | **53.48** | 43.31* | 1.05×* | 0.40× | 0.20× |

- Idle-GPU greedy decoding with a 4-token prompt and 2,048 generated tokens; KV-cached except uncached `k=1`.
- Entries marked `*` were measured on the 4-GPU stride suite — GPT-1B at 41.43 tok/s and `k=128` at 84.34 tok/s, 2.04×.

### 16B Equal-Token Comparison (13/14 MLA+MoE, `S=64`)

| Stage (Tokens) | Model / Refresh | Six-Task Avg. | MMLU (0-shot) | GSM8K (8-shot) | MBPP (3-shot) | TriviaQA (5-shot) | MMLU-gen (5-shot) |
|---|---|---:|---:|---:|---:|---:|---:|
| Pretrain (1.2T Dolma3) | AR-16B (27L) | 66.62 | **56.66** | 31.24 | 39.00 | 62.54 | **59.65** |
| Pretrain (1.2T Dolma3) | DiffAR-16B (`k=1`) | **68.04** | 54.82 | **36.77** | **43.00** | **62.81** | 57.08 |
| Midtrain (+83.9B Dolmino) | AR-16B (27L) | 68.52 | **62.18** | 63.76 | 47.80 | **65.50** | **64.34** |
| Midtrain (+83.9B Dolmino) | DiffAR-16B (`k=1`) | **71.18** | 62.14 | **68.84** | **49.40** | 65.03 | 63.65 |
| Midtrain (+83.9B Dolmino) | DiffAR-16B (`k=8`) | 69.19 | 62.14 | 64.29 | 44.20 | 64.65 | 63.67 |
| Midtrain (+83.9B Dolmino) | DiffAR-16B (`k=64`) | 68.51 | 62.14 | 49.20 | 38.60 | 64.65 | 63.67 |

*Likelihood tasks use exact coarse-to-fine stride-`k` (`CTF-k`) scoring (HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA; 95% CI ±1.5 pts). Comparisons match training tokens, not FLOPs (see paper §6.1).*

---

## Architecture & Decoding Protocols

<p align="center">
  <img src="assets/fig_overview.png" alt="DiffAR Dual-Stream Training and Block Masks" width="100%">
</p>

DiffAR generates block by block. Within each block, the encoder processes completed clean blocks alongside the current noisy block, and the causal decoder emits tokens sequentially via its noisy stream:

| Protocol | Flags | Behaviour |
|---|---|---|
| **Block refresh** (default, `k=S`) | `--diffar-refresh-mode block` | One encoder pass per block (`E/S + D` layer passes/token) with clean-block encoder + intra-block decoder KV caches. |
| **Stride refresh** (`1 < k < S`) | `--diffar-refresh-stride k` | Refreshes encoder latents every `k` emitted tokens (`generate_stride` in `megatron_diffar/generate.py`). |
| **Token refresh** (`k=1`) | `--diffar-refresh-mode token` | Re-encodes after every emitted token; exact likelihood via `--diffar-ctf-step 1`. |

---

## Checkpoints

All `v1.0` weights are hosted on Hugging Face at [BellXP/DiffAR](https://huggingface.co/BellXP/DiffAR) (grouped in the [DiffAR Collection](https://huggingface.co/collections/BellXP/diffar-6b28a4a224f388f487232ed1)):

| Directory | Model | Split / Block | Step | Training Tokens | Shards |
|---|---|---|---:|---|---:|
| `1B-diffar/` | DiffAR-1B (Prefix+CS+AR, 2:1) | 9/10, `S=128` | 47,684 | 100B FineWeb-Edu | 1 (2.05 GB) |
| `1B-gpt/` | GPT-1B AR baseline | 19L causal | 47,684 | 100B FineWeb-Edu | 1 (2.05 GB) |
| `16B-diffar-pretrain/` | DiffAR-16B (MLA + MoE, EP=8) | 13/14, `S=64` | 143,052 | 1.2T Dolma3 | 7 (32.16 GB) |
| `16B-diffar-midtrain/` | DiffAR-16B midtrained | 13/14, `S=64` | 10,000 | +83.9B Dolmino | 7 (32.16 GB) |
| `16B-ar-pretrain/` | AR-16B baseline | 27L MLA+MoE | 143,052 | 1.2T Dolma3 | 7 (31.63 GB) |
| `16B-ar-midtrain/` | AR-16B midtrained | 27L MLA+MoE | 10,000 | +83.9B Dolmino | 7 (31.63 GB) |

Download any checkpoint with the Hugging Face CLI:

```bash
huggingface-cli download BellXP/DiffAR --include "1B-diffar/*" --local-dir ./checkpoints
```

Each directory uses a Megatron `torch_dist`-style layout (`latest_checkpointed_iteration.txt` + safetensors shards with raw Megatron FQNs, `metadata.json`, `diffar_metadata.json` format v2, and per-shard SHA-256 `README.md`). Importing `megatron_diffar` registers the `safetensors_dist` checkpoint reader automatically. Export new checkpoints on CPU with `tools/export_safetensors.py`.

---

## Repository Layout

| Path | Content |
|---|---|
| `megatron_diffar/` | DiffAR model, attention masks, dual-stream data pipeline, safetensors checkpoint backend, training entry (`pretrain_diffar.py`), samplers (`generate.py`, `generate_gpt.py`), `lm_eval_adapter.py`, and unit tests (`megatron_diffar/README.md` covers FP8, MagiAttention, and clean-stream compression) |
| `scripts/pretrain/` | 1B (FineWeb-Edu-100B, 64-GPU) and 16B (Dolma3 Muon, multi-node) pretraining recipes plus single-GPU toy example (`train_diffar_example_openwebtext.sh`) and 1B MDLM reference (`train_mdlm_1b.sh`) |
| `scripts/midtraining_dolmino/` | 16B Dolmino data preparation, AR/DiffAR midtraining launchers, and validation scripts |
| `scripts/sample/` | Single-/multi-node sampling wrappers for DiffAR and GPT-1B |
| `scripts/eval/` | In-process `lm-eval` (six likelihood tasks + MMLU) and 16B generation-server evaluation launchers |
| `scripts/bench/` | Cached/uncached throughput benchmarks, stride-`k` sweeps, attention backend parity, FP8 benchmarks, and CTF-`k` corpus NLL (`benchmark_corpus_nll_ctf1.py`) |
| `tools/evaluation_diffar/` | Unified evaluation runner (`run_eval.sh`) and generation-server task registry (GSM8K, MBPP, TriviaQA, MMLU-gen) |
| `tools/parallel_ceiling_probe.py` | Standalone PyTorch/Hugging Face probe (zero Megatron dependency) measuring the Proposition 1 parallel marginal entropy ceiling |
| `examples/` | End-to-end 1B quickstart script (`examples/quickstart_1b.sh`) |
| `third_party/` | Vendored Megatron-LM (`megatron.core` 0.16.0rc0) and Emerging-Optimizers (Muon) with upstream licenses (`third_party/README.md`) |

---

## Installation

Megatron-LM and Emerging-Optimizers are vendored under `third_party/`, so a fresh clone needs no external checkout.

| Component | Verified Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.10.0 (CUDA 12.8) |
| Megatron-LM | `6d3cdc2c` (`megatron.core` 0.16.0rc0), vendored in `third_party/Megatron-LM/` |
| Transformer Engine | 2.12.0 |
| `lm-eval` | 0.4.11 |
| `flash-attn` / `MagiAttention` | Optional (`flash-attn` 2.8.3; MagiAttention lazy-imported for `--diffar-attention-backend magi`) |

Clean `pip` setup (verified for default 1B FlexAttention inference & evaluation):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --prefer-binary torch==2.10.0 wheel ninja pybind11 packaging setuptools einops
NVTE_FRAMEWORK=pytorch pip install --prefer-binary --no-build-isolation "transformer-engine[pytorch]==2.12.0"
pip install --prefer-binary lm-eval==0.4.11 safetensors transformers huggingface_hub sentencepiece pyyaml protobuf
```

```bash
export REPO=$(pwd)
export PYTHONPATH=$REPO/third_party/Megatron-LM:$REPO:$PYTHONPATH
# CPU sanity check
python -c "import megatron_diffar, megatron_diffar.model; print(megatron_diffar.__file__)"
```

`megatron_diffar.generate`, `generate_gpt`, and `lm_eval_adapter` disable gradient accumulation fusion automatically; pass `--no-gradient-accumulation-fusion` when running Megatron training without NVIDIA Apex.

---

## Quickstart

`examples/quickstart_1b.sh` runs block-refresh sampling, token-refresh sampling, and a 20-example HellaSwag check in one command (see `examples/README.md`).

### 1B Inference (`1B-diffar`, Block Refresh)

```bash
export PYTHONPATH=$REPO/third_party/Megatron-LM:$REPO
TOKENIZER=huggyllama/llama-7b        # or local snapshot 4782ad278652c7c71b72204d462d6d01eaaf7549
CKPT=./checkpoints/1B-diffar         # downloaded from BellXP/DiffAR

python -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr 127.0.0.1 --master_port 6127 -m megatron_diffar.generate \
  --encoder-num-layers 9 --decoder-num-layers 10 --hidden-size 2048 --ffn-hidden-size 5504 \
  --num-attention-heads 16 --kv-channels 128 --seq-length 2048 --max-position-embeddings 2048 \
  --position-embedding-type rope --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6 \
  --disable-bias-linear --transformer-impl transformer_engine --attention-backend auto \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --diffar-block-size 128 --diffar-mask-token-id 32000 --diffar-attention-backend flex \
  --diffar-decoder-conditioning prefix+cs+ar \
  --diffar-clean-compression none --diffar-clean-compression-rate 1 --diffar-clean-qformer-num-layers 1 \
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --micro-batch-size 1 --global-batch-size 1 --bf16 --finetune --skip-train --no-load-optim --no-load-rng \
  --load "$CKPT" --ckpt-format torch_dist --auto-detect-ckpt-format --ckpt-step 47684 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER" --trust-remote-code \
  --diffar-refresh-mode block \
  --sample-prompt "Who are you?" --sample-num-samples 2 --sample-max-new-tokens 128 \
  --sample-temperature 1.0 --sample-top-k 10 --sample-top-p 1.0 \
  --distributed-backend nccl
```

`--finetune` is listed in `1B-diffar`'s `diffar_metadata.json` (`load_flags`) because the checkpoint stores the encoder layer count (`9`) in `num_layers` while the full model instantiates `9 + 10` layers; all weights still load strictly. Wrapper launchers pick up `load_flags` automatically.

### Generation KV Cache Paths

| Path | Behaviour |
|---|---|
| GPT baseline (`--sample-use-kv-cache` in `generate_gpt.py`) | Megatron-Core static inference context: prefill once, 1 token/step (`prompt + max_new_tokens <= seq_length`). |
| DiffAR block-local cache (`--sample-use-kv-cache`) | Runs the encoder once per block, projects encoder K/V once per decoder layer, appends per-position decoder K/V, and attends over `[encoder K/V; cached decoder K/V]` with exact RoPE parity. Main `prefix+cs+ar` cached sampler is `generate_block_refresh_cached` (`scripts/bench/benchmark_diffar_generation_speed_cached.py`). |
| DiffAR encoder clean cache (`--sample-use-encoder-kv-cache`) | Incrementally caches completed clean-block encoder K/V (finished clean blocks never attend noisy tokens). |

### Evaluation

```bash
# 1B likelihood benchmarks (six tasks + MMLU, 0-shot). Set PROJECT_ROOT, VENV_ROOT, HF_HOME, CHECKPOINT_PATH.
TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu NUM_FEWSHOT=0 DP_SIZE=1 \
  DIFFAR_ENCODER_LAYERS=9 DIFFAR_DECODER_LAYERS=10 DIFFAR_BLOCK_SIZE=128 \
  DIFFAR_DECODER_CONDITIONING=prefix+cs+ar DIFFAR_ATTENTION_BACKEND=flex \
  bash $REPO/scripts/eval/eval_diffar_1b_fineweb100b_lm_eval.sh

# AR GPT-1B baseline
TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu NUM_FEWSHOT=0 \
  bash $REPO/scripts/eval/eval_gpt_1b_fineweb100b_lm_eval.sh
```

Set `DIFFAR_CTF_STEP` (`1` for token refresh, `128` for 1B block refresh, `64` for 16B block refresh) to evaluate exact CTF-`k` log-likelihoods. Use `LM_EVAL_LIMIT=20 TASKS=hellaswag` for a fast smoke check. For 16B generation benchmarks (GSM8K, MBPP, TriviaQA, MMLU-gen), use `tools/evaluation_diffar/run_eval.sh` or `scripts/eval/eval_16b_gen.sh`.

### Pretraining & Data

All launchers read paths from environment variables (`PROJECT_ROOT`, `DATA_BIN` / `DATA_ROOT`, `CHECKPOINT_PATH`, `TOKENIZER_MODEL`, `HF_HOME`, `VENV_ROOT`) and fail fast if unset:

- **1B**: `FineWeb-Edu` (100B tokens, LLaMA-1 tokenizer `32000 + 1` `[MASK]` slot `--diffar-mask-token-id 32000`, `--padded-vocab-size 32064`) via `scripts/pretrain/train_diffar_1b_fineweb100b.sh` and `train_gpt_1b_fineweb100b.sh`.
- **16B**: `Dolma3` (1.2T tokens, DeepSeek-V3 tokenizer) via `scripts/pretrain/train_diffar_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh`, followed by `Dolmino` (+83.9B tokens) in `scripts/midtraining_dolmino/`.

---

## Tests

With `PYTHONPATH=$REPO/third_party/Megatron-LM:$REPO`:

| Test Command | Hardware | Coverage |
|---|---|---|
| `python megatron_diffar/test_diffar_core.py` | CPU | Encoder/decoder mask semantics, MagiAttention range parity, dual-stream loss, per-block corruption, incremental clean KV cache, early exit |
| `python megatron_diffar/test_hf_checkpoint.py` | CPU | `safetensors_dist` backend, exporter round-trip, byte-determinism |
| `python megatron_diffar/test_flex_attention_parity.py` | 1 GPU | FlexAttention vs. dense mask parity |
| `python megatron_diffar/test_qformer_kv_cache.py` | 1 GPU | Q-Former clean-compression KV cache parity |

---

## Key Identifiers

| Identifier | Meaning |
|---|---|
| `megatron_diffar` | Core package (`model.py`, `masks.py`, `data.py`, `pretrain_diffar.py`, `generate.py`, `lm_eval_adapter.py`) |
| `--diffar-decoder-conditioning` | `{tok, tok+cl, prefix, prefix+cl, prefix+cs, prefix+cs+ar}`; `prefix+cs+ar` with 2:1 clean:noisy loss weights is the main configuration |
| `--diffar-refresh-mode` / `--diffar-ctf-step k` | Encoder refresh protocol (`block` / `token`) and exact CTF-`k` likelihood stride |
| `--diffar-attention-backend` | `{flex, dense, magi}`; `flex` (PyTorch FlexAttention) is the default 1B backend |

---

## Citation

```bibtex
@article{xu2026diffar,
  title={DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models},
  author={Xu, Peng and Zhang, Jingwei and Sun, Jiacheng},
  journal={arXiv preprint arXiv:2612.30417},
  year={2026},
  url={https://arxiv.org/abs/2612.30417}
}
```

## License

MIT License; see [LICENSE](LICENSE) — Copyright © 2026 DiffAR Authors.

- **Vendored third-party code** (`third_party/`, notices in `third_party/README.md`): Megatron-LM (BSD-3-Clause), Emerging-Optimizers (Apache-2.0).
- **Runtime dependencies**: PyTorch / `flash-attn` (BSD-3-Clause), Transformer Engine / MagiAttention / `transformers` / `safetensors` / `huggingface_hub` (Apache-2.0), `lm-eval` (MIT).
