# DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

DiffAR is a diffusion language model that splits the layers of an autoregressive model into two
stacks: a blockwise masked-diffusion **encoder** that represents a block of text in one
bidirectional pass, and a strictly autoregressive **decoder** that emits the block token by token.
Both stacks are trained with a dual-stream objective (a denoising loss plus a clean next-token
loss). Against an autoregressive (AR) GPT baseline matched in data, tokens, parameters and schedule,
the 1B DiffAR model matches GPT-1B on a six-task likelihood average (51.74 vs 51.79) while decoding
1.97× faster under block refresh over 2,048 generated tokens, and surpasses it under token
refresh (53.48 vs 51.79). At 16B under token refresh it leads on all six
likelihood tasks and GSM8K; midtraining increases the lead and brings MMLU to parity.

- Paper: [arXiv:2612.30417](https://arxiv.org/abs/2612.30417)
- Code: <https://github.com/BellXP/DiffAR>
- Checkpoints: <https://huggingface.co/BellXP/DiffAR>

## Repository layout

| Path | Content |
|---|---|
| `megatron_diffar/` | DiffAR model, masks, data pipeline, safetensors checkpoint backend, the Megatron `pretrain()` entry (`pretrain_diffar.py`), the samplers and lm-eval adapter (`generate.py`, `generate_gpt.py`, `lm_eval_adapter.py`, run as `python -m megatron_diffar.<module>`) and unit tests; its `README.md` documents FP8 training, the MagiAttention backend and clean-stream compression |
| `scripts/` | Launchers and benchmarks, grouped by purpose (table below) |
| `tools/evaluation_diffar/` | Unified evaluation entry (`run_eval.sh`): in-process lm-eval tasks plus generation-server tasks (GSM8K, MBPP, TriviaQA, generative MMLU) and result summaries |
| `tools/export_safetensors.py` | CPU export of a `torch_dist` checkpoint to the released safetensors layout |
| `tools/parallel_ceiling_probe.py` | Standalone PyTorch/HuggingFace probe (zero Megatron dependency) measuring the irreducible parallel-decoding total correlation floor (Proposition 1) |
| `third_party/` | Vendored Megatron-LM and Muon optimizer package (`third_party/README.md` lists the commits, local changes and licenses) |

Every launcher reads its paths from environment variables (`PROJECT_ROOT`, data, checkpoint, tokenizer
and Python environment; see Quickstart) and is invoked as `bash scripts/<group>/<name>.sh`.

| `scripts/` | Content |
|---|---|
| `pretrain/` | `train_diffar_1b_fineweb100b.sh`, `train_gpt_1b_fineweb100b.sh`, `train_mdlm_1b.sh` (1B recipes; 64 GPUs), `train_diffar_example_openwebtext.sh` (single-GPU toy example), `train_diffar_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh` (16B, multi-node) |
| `sample/` | `sample_diffar_1b_fineweb100b.sh`, `sample_gpt_1b_fineweb100b.sh` (single-GPU launchers of `megatron_diffar.generate` / `generate_gpt`), `test_mdlm_sampler.py` (MDLM sampler smoke test; needs an MDLM checkpoint) |
| `eval/` | `eval_diffar_1b_fineweb100b_lm_eval.sh`, `eval_gpt_1b_fineweb100b_lm_eval.sh` (six likelihood tasks + MMLU, in process), `eval_diffar_muon_deepseek_v2_lite_alltoall_dolma3.sh` (16B in-process lm-eval), `eval_16b.sh`, `eval_16b_gen.sh`, `eval_diffar_server_pipeline.sh` (generation-server pipeline) |
| `bench/` | `benchmark_diffar_generation_speed.py`, `benchmark_gpt_generation_speed.py`, `benchmark_diffar_generation_speed_cached.py` (block-refresh KV-cached sampler, `--validate-cached`), `benchmark_diffar_stride.py` (stride-k refresh), `run_speed_test_matrix.py`, `run_speed_test_block_refresh.py`, `benchmark_diffar_attention_backends.py`, `benchmark_magi_diffar_attention.py`, `benchmark_qformer_local_attention.py`, `compare_diffar_backend_hidden_states.py`, `compare_diffar_single_attention_layer.py`, `benchmark_corpus_nll_ctf1.py`, `run_fp8_training_benchmarks.sh`, `plot_*.py` |
| `midtraining_dolmino/` | 16B midtraining pipeline: data preparation, AR and DiffAR midtraining launchers, validation entry (see its `README.md`) |

## Installation

The code is a Megatron-LM *frontend*: it imports `megatron.core` as a backend and is launched with
Megatron's argument parser. Megatron-LM and the Muon optimizer package are vendored under
`third_party/`, so a fresh clone needs no external checkout; `MEGATRON_ROOT`/`MEGATRON_PATH` and
`EMERGING_OPTIMIZERS_ROOT` default to those directories and can be overridden.

Environment used for all reported runs:

| Component | Version / pin |
|---|---|
| Python | 3.11 |
| PyTorch | 2.10.0 (CUDA 12.8 build) |
| Megatron-LM | commit `6d3cdc2cf0100a7c8435b78ddec8f147c56d08e8` (`megatron.core` 0.16.0rc0), vendored in `third_party/Megatron-LM/` |
| Transformer Engine | 2.12.0 |
| flash-attn | 2.8.3 (optional for the default 1B inference/evaluation path) |
| lm-eval | 0.4.11 |
| MagiAttention | optional; only for `--diffar-attention-backend magi` (lazy import) |
| Muon optimizer package | optional; only for the 16B Muon recipes; vendored in `third_party/Emerging-Optimizers/` |

Clean `pip` installation (verified for the default 1B inference/evaluation path):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --prefer-binary torch==2.10.0 wheel ninja pybind11 packaging setuptools einops
NVTE_FRAMEWORK=pytorch pip install --prefer-binary --no-build-isolation "transformer-engine[pytorch]==2.12.0"
pip install --prefer-binary lm-eval==0.4.11 safetensors transformers huggingface_hub sentencepiece pyyaml protobuf
```

`flash-attn` (2.8.3), NVIDIA `apex` (`fused_weight_gradient_mlp_cuda`), and `MagiAttention` are
optional for the default 1B inference/evaluation path (`--diffar-attention-backend flex` + TE
`--attention-backend auto`). The inference and evaluation entry points (`megatron_diffar.generate`,
`megatron_diffar.generate_gpt`, `megatron_diffar.lm_eval_adapter`) disable gradient accumulation
fusion automatically; pass `--no-gradient-accumulation-fusion` if running Megatron training or
standalone scripts without Apex.

```bash
export PYTHONPATH=$REPO/third_party/Megatron-LM:$REPO:$PYTHONPATH
# sanity check (CPU is enough)
python -c "import megatron_diffar, megatron_diffar.model; print(megatron_diffar.__file__)"
```

Three attention backends are available through `--diffar-attention-backend`: `dense` (Megatron/TE
dot-product attention with block masks), `flex` (PyTorch FlexAttention; used by the main 1B
configuration), and `magi` (MagiAttention ranges; optional dependency).

## Data

The launchers take the corpora as path arguments.

| Data | Format | Used by |
|---|---|---|
| FineWeb-Edu, 100B tokens (`fineweb_edu_100b_llama`) | LLaMA-tokenized Megatron indexed dataset (`.bin`/`.idx`) | 1B pretraining (DiffAR, GPT baseline, MDLM baseline); block-aligned evaluation |
| dolma3 and a dolma3-dolmino mixture | Megatron indexed datasets | 16B pretraining and midtraining (`scripts/midtraining_dolmino/`) |

Tokenizer: the 1B models use the LLaMA-1 tokenizer (`huggyllama/llama-7b`, snapshot
`4782ad278652c7c71b72204d462d6d01eaaf7549`) with one extra vocabulary slot for the mask token
(`--diffar-mask-token-id 32000`, `--vocab-size 32001`, `--padded-vocab-size 32064`). The 16B recipes
use a DeepSeek-V2-Lite architecture with the DeepSeek-V3 tokenizer; see the 16B launchers.

## Quickstart

All launchers read their paths from environment variables and stop with a `Set VAR …` message when
one is missing. Commands below use `REPO` for this checkout (`PROJECT_ROOT`/`ROOT` in the scripts),
`MEGATRON_ROOT` (or `MEGATRON_PATH`; defaults to `$REPO/third_party/Megatron-LM`), `DATA` for the
tokenized corpora (`DATA_BIN`, the FineWeb-Edu 100B `.bin` prefix, at 1B; `DATA_ROOT`, `RAW_ZST_DIR`,
`RAW_JSONL_DIR`, `DATA_CACHE_PATH` in the 16B pipeline), `CHECKPOINT_PATH` for the directory passed to
`--load`, and `TOKENIZER_MODEL`, `HF_HOME`, `VENV_ROOT`/`PYTHON` for the tokenizer snapshot, Hugging Face
cache and Python environment (`torchrun`). The inline commands below use the shell variable `CKPT`
for the checkpoint directory.

`examples/quickstart_1b.sh` runs the three steps below (sampling in both refresh modes, HellaSwag on
20 examples) with one command; see `examples/README.md`.

### 1B inference

The sampler is `megatron_diffar/generate.py` (entry `torchrun -m megatron_diffar.generate`). The main 1B configuration is
9 encoder layers + 10 decoder layers, block size 128, decoder conditioning
`prefix+cs+ar`, FlexAttention backend, checkpoints in `torch_dist` format:

```bash
export PYTHONPATH=$REPO/third_party/Megatron-LM:$REPO
TOKENIZER=/path/to/huggyllama-llama-7b-snapshot
CKPT=/path/to/1B-diffar        # Hugging Face BellXP/DiffAR, directory 1B-diffar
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

`--finetune` is needed because the released 1B DiffAR checkpoint stores `num_layers = 9` (the
encoder count) in its arguments while the model is built with 9 + 10 layers; it skips only that
argument comparison and the weights still load strictly. Both 1B sidecars list it in the
`load_flags` field of `diffar_metadata.json` (the GPT-1B one does not depend on it), and the wrapper launchers
(`scripts/sample/sample_diffar_1b_fineweb100b.sh`, `scripts/eval/eval_diffar_1b_fineweb100b_lm_eval.sh`)
pick those flags up automatically when `common.pt` is absent; the GPT-1B baseline needs no extra
flag. Pipeline, context and data parallelism must all be 1 (launch only `TP_SIZE` ranks).

Sampler options (grouped as in the argparse):

| Group | Flags |
|---|---|
| Model | `--diffar-block-size`, `--diffar-mask-token-id`, `--diffar-attention-backend {dense,magi,flex}`, `--diffar-decoder-conditioning {tok, tok+cl, prefix, prefix+cl, prefix+cs, prefix+cs+ar}` (`self_condition` only for the MDLM baseline, with `--diffar-mdlm-no-decoder` and `--decoder-num-layers 0`; `--diffar-mdlm-steps` sets its denoising passes), `--diffar-clean-compression {none,linear,qformer}`, `--diffar-clean-compression-rate`, `--diffar-clean-qformer-num-layers`, `--diffar-clean-qformer-use-kv-cache` |
| Decoding | `--diffar-refresh-mode {block,token}` (default `block`) |
| Sampling | `--sample-prompt`, `--sample-prompt-file`, `--sample-num-samples`, `--sample-max-new-tokens`, `--sample-temperature`, `--sample-top-k`, `--sample-top-p`, `--sample-output-path`, `--sample-valid-vocab-size`, `--sample-print-full-text`, `--sample-print-token-ids`, `--sample-block-boundary-annotation`, `--sample-keep-leading-bos` |
| Speed | `--sample-use-kv-cache` (block-local decoder KV cache; `tok`, `prefix`, `prefix+cl` with block refresh), `--sample-use-encoder-kv-cache` |

The model flags must match the checkpoint: copy the flag set from the launcher that trained the run.

**Generation KV cache.**

| Path | Behaviour |
|---|---|
| GPT baseline, `--sample-use-kv-cache` in `megatron_diffar/generate_gpt.py` | Megatron-Core static inference context: prefill once, one token per step, `prompt + max_new_tokens <= seq_length` |
| DiffAR, `--sample-use-kv-cache` | Block-local decoder cache: the encoder runs once per block, encoder-context K/V are projected once per decoder layer, per-position decoder K/V are appended, and attention runs over `[encoder K/V \| cached decoder K/V]` with the same RoPE placement as the uncached path. Requires `tok` / `prefix` / `prefix+cl` conditioning with `block` refresh; `token` refresh is rejected on the cached path. The block-refresh KV-cached sampler of the main configuration (`prefix+cs+ar`) is `generate_block_refresh_cached` in `megatron_diffar/generate.py` (`scripts/bench/benchmark_diffar_generation_speed_cached.py`) |
| DiffAR, `--sample-use-encoder-kv-cache` | Additionally caches clean-stream encoder K/V per block (a finished clean block never attends noisy tokens) |

Speed comparisons use the same prompt, tokenizer, batch, precision and sampling for both models and
never mix cached and uncached runs (`benchmark_*_generation_speed*.py` default to cached;
`--no-benchmark-use-kv-cache` selects the uncached path).

Wrapper scripts:

- `scripts/sample/sample_diffar_1b_fineweb100b.sh`: single-/multi-node launcher (`TP_SIZE`, `NNODES`,
  `MASTER_ADDR`). For the main configuration set `DIFFAR_ENCODER_LAYERS=9 DIFFAR_DECODER_LAYERS=10
  DIFFAR_BLOCK_SIZE=128 DIFFAR_DECODER_CONDITIONING=prefix+cs+ar DIFFAR_ATTENTION_BACKEND=flex`
  (launcher defaults are 14/5 layers, block 64, `tok`, `magi`). Decoding knobs: `DIFFAR_REFRESH_MODE`,
  `PROMPT`, `NUM_SAMPLES`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_K`, `TOP_P`, `SEED`.
- `scripts/sample/sample_gpt_1b_fineweb100b.sh`, `megatron_diffar/generate_gpt.py`: the AR baseline sampler.

### MDLM baseline (1B)

The MDLM recipe is an additional denoising-only baseline (not reported in the paper): 19 encoder
layers and no decoder (`--diffar-mdlm-no-decoder --diffar-decoder-conditioning self_condition`),
parameter-matched to DiffAR-1B and GPT-1B. Train it with `scripts/pretrain/train_mdlm_1b.sh`
(`DATA_PATH`, `TOK`, `SAVE`, `CACHE`; 64-GPU recipe) and sample with the same entry points after
replacing the model flags; `generate_mdlm` in `megatron_diffar/generate.py` is the sampler and
`scripts/sample/test_mdlm_sampler.py` a smoke test that needs a checkpoint trained with
`train_mdlm_1b.sh`. No MDLM checkpoint is released.

### Pretraining

Entry point: `megatron_diffar/pretrain_diffar.py` (Megatron `pretrain()`; run with
`torch.distributed.run`). DiffAR flags (all `--diffar-*`): `block-size`, `mask-token-id`,
`attention-backend`, `decoder-conditioning`, `corruption-mode`, `hybrid-random-mask-prob`,
`masked-loss-only`, `clean-loss-weight` and `noisy-loss-weight` (the dual-stream weights $w_c$ / $w_n$;
parser default 0.5 / 0.5, the main models use 2:1 through the launchers), `clean-compression`,
`clean-compression-rate`, `clean-qformer-num-layers`, `mdlm-no-decoder`, `data-format`
(indexed / JSONL / memmap), `data-path`, `memmap-dtype`, `text-key`, `no-append-eod`.

| Launcher | Recipe |
|---|---|
| `scripts/pretrain/train_diffar_1b_fineweb100b.sh` | DiffAR 1B on FineWeb-Edu-100B; defaults `DIFFAR_ENCODER_LAYERS=9`, `DIFFAR_DECODER_LAYERS=10`, seq 2048, 100B tokens; conditioning via `DIFFAR_DECODER_CONDITIONING`, loss weights via `DIFFAR_CLEAN_LOSS_WEIGHT` / `DIFFAR_NOISY_LOSS_WEIGHT` (2:1 for the main `prefix+cs+ar` configuration); `TRAIN_DTYPE=fp8` enables FP8 |
| `scripts/pretrain/train_gpt_1b_fineweb100b.sh` | matched AR baseline (19 decoder-only layers, Megatron `pretrain_gpt.py`) |
| `scripts/pretrain/train_mdlm_1b.sh` | MDLM baseline (19 encoder layers, no decoder; not reported in the paper); 64-GPU recipe: GBS 1024, micro-batch 16, 47684 iters, LR 3e-4 cosine, wd 0.1 |
| `scripts/pretrain/train_diffar_example_openwebtext.sh` | generic single-node example |
| `scripts/pretrain/train_diffar_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh` | 16B DiffAR pretraining on dolma3 (Muon optimizer, multi-node) |
| `scripts/midtraining_dolmino/` | 16B midtraining data preparation, training and validation (see its `README.md`) |

The 1B models share hidden size 2048, FFN 5504, 16 heads, KV channels 128, RoPE, SwiGLU, RMSNorm,
tied embeddings and padded vocabulary 32064, so DiffAR (9+10 layers), GPT (19 layers) and MDLM
(19+0 layers) are parameter-matched.

### Evaluation

Likelihood benchmarks (lm-eval, in process):

```bash
# DiffAR; six tasks + MMLU, 0-shot unless overridden. One GPU: DP_SIZE=1 (the default is 8 GPUs).
# Set PROJECT_ROOT, VENV_ROOT, HF_HOME, CHECKPOINT_PATH and (if not in the hub cache) TOKENIZER_MODEL first.
TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu NUM_FEWSHOT=0 DP_SIZE=1 \
  DIFFAR_ENCODER_LAYERS=9 DIFFAR_DECODER_LAYERS=10 DIFFAR_BLOCK_SIZE=128 \
  DIFFAR_DECODER_CONDITIONING=prefix+cs+ar DIFFAR_ATTENTION_BACKEND=flex \
  bash $REPO/scripts/eval/eval_diffar_1b_fineweb100b_lm_eval.sh
# AR baseline (single GPU by default)
TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu NUM_FEWSHOT=0 \
  bash $REPO/scripts/eval/eval_gpt_1b_fineweb100b_lm_eval.sh
```

`LM_EVAL_LIMIT=20 TASKS=hellaswag` restricts a run to a quick check.

Both wrap `megatron_diffar/lm_eval_adapter.py` (entry `torchrun -m megatron_diffar.lm_eval_adapter`;
`LM_EVAL_REQUEST_TYPE`, `LM_EVAL_BATCH_SIZE`, `LM_EVAL_LIMIT`, `LM_EVAL_CACHE_REQUESTS`,
`LM_EVAL_BOOTSTRAP_ITERS`, `LM_EVAL_LOG_SAMPLES`, `LM_EVAL_KEEP_LEADING_BOS`); the DiffAR wrapper adds
`DIFFAR_CTF_STEP` (default 1), `DIFFAR_LIKELIHOOD_STREAM` (`noisy` or `clean`) and
`DIFFAR_EVAL_BLOCK_ALIGN_*`. Checkpoint layout and conditioning flags must match the run
(`DIFFAR_ENCODER_LAYERS`, `DIFFAR_DECODER_LAYERS`, `DIFFAR_BLOCK_SIZE`, `DIFFAR_DECODER_CONDITIONING`,
`DIFFAR_CLEAN_*`, `DIFFAR_USE_MLA`); `--finetune` comes from the sidecar's `load_flags`.

Likelihood scores use the stride-k coarse-to-fine protocol: the encoder is refreshed after every `k`
emitted tokens, emitted left to right, so the summed log-probabilities are the exact likelihood of
the stride-k refresh model (`--diffar-ctf-step k`; k = 128 is block refresh, k = 1 is token
refresh at block size 128). Token refresh in the generation launchers is `DIFFAR_REFRESH_MODE=token`.

Generation benchmarks (16B and any server-based task): `tools/evaluation_diffar/run_eval.sh` is the
unified entry (`--exp-path`, `--iters`, `--gpus`, `--tasks` / `--task-subsets`, `--task-registry`,
`--base-port`, `--limit`, `--dry-run`, `--skip-results-update`; run with `--help` for the full
list); it starts `tools/evaluation_diffar/diffar_generation_server.py` instances and runs the task registry in
`tools/evaluation_diffar/tasks/`. `scripts/eval/eval_16b.sh` and `scripts/eval/eval_16b_gen.sh` are concrete
launchers for a 16B checkpoint (`ROOT`, token refresh);
`scripts/eval/eval_diffar_server_pipeline.sh` and
`scripts/eval/eval_diffar_muon_deepseek_v2_lite_alltoall_dolma3.sh` run the same pipeline for other
configurations. Results and server logs go to `RESULTS_ROOT` and `EVAL_LOG_DIR`.

Benchmarks and plots live in `scripts/bench/`: `benchmark_*_generation_speed*.py`, `benchmark_diffar_stride.py`,
`run_speed_test_*.py`, `benchmark_diffar_attention_backends.py`, `benchmark_magi_diffar_attention.py`,
`compare_diffar_*.py`, `benchmark_corpus_nll_ctf1.py`, `plot_*.py`, `run_fp8_training_benchmarks.sh`.

## Decoding protocols

DiffAR generates block by block. Within a block the encoder sees the clean prefix and the current
noisy stream; the decoder emits the block autoregressively. Two refresh protocols are implemented:

| Protocol | Flags | Behaviour |
|---|---|---|
| **block** (default) | `--diffar-refresh-mode block` | One encoder pass per block, then a strictly left-to-right decoder rollout of the block. Matches training; the lm-eval protocol at k = block size |
| **token** | `--diffar-refresh-mode token` | The encoder is re-run after every emitted token; the lm-eval protocol at k = 1 (`--diffar-ctf-step 1`) |

Likelihood scoring covers both with `--diffar-ctf-step k` (`megatron_diffar/lm_eval_adapter.py`); the
stride-k generalisation of the sampler is `generate_stride` (bench flag `--diffar-refresh-stride k`,
`scripts/bench/benchmark_diffar_stride.py`).

## Checkpoints

Weights are on Hugging Face at <https://huggingface.co/BellXP/DiffAR>, one directory per checkpoint:

| Directory | Model | Iteration | Tokens | Shards (`--max-shard-gb 5`) |
|---|---|---|---|---|
| `1B-diffar` | DiffAR 1B, main configuration (9 encoder + 10 decoder layers, block 128) | 47684 | 100B | 1 |
| `1B-gpt` | AR GPT-1B baseline (19 layers) | 47684 | 100B | 1 |
| `16B-diffar-pretrain` | DiffAR 16B (MLA + MoE, EP=8) pretraining | 143052 | 1.2T | 7 |
| `16B-diffar-midtrain` | DiffAR 16B after Dolmino midtraining | 10000 | see `scripts/midtraining_dolmino/README.md` | 7 |
| `16B-ar-pretrain` | AR 16B baseline pretraining | 143052 | 1.2T | 7 |
| `16B-ar-midtrain` | AR 16B baseline after Dolmino midtraining | 10000 | see `scripts/midtraining_dolmino/README.md` | 7 |

Each directory is a Megatron `torch_dist`-style layout (`iter_XXXXXXXX/`,
`latest_checkpointed_iteration.txt`) whose tensors are stored as safetensors shards with the raw
Megatron fully qualified names, plus `metadata.json` (Megatron backend config),
`diffar_metadata.json` (training `args`, iteration, per-tensor sha256, `load_flags`, `env`; sidecar format
`format_version` 2) and a `README.md` with the shard sha256 and the model flags of the training
launcher. Weights only: load with `--no-load-optim --no-load-rng`. The `safetensors_dist` backend is
registered by `import megatron_diffar`, so load through the scripts of this repository:

```bash
--load <hf repo>/1B-diffar --ckpt-format torch_dist --auto-detect-ckpt-format \
  --no-load-optim --no-load-rng --finetune      # --finetune: both 1B sidecars carry it in load_flags
```

`--ckpt-step` is optional once the tracker file is present. To continue training from a released
checkpoint, pass `--finetune` in the training launcher flags. New exports are made with
`tools/export_safetensors.py --src <run>/checkpoints/iter_XXXXXXXX --out <dir> --name <name>`
(CPU only; re-exporting gives byte-identical shards).

## Tests

With `PYTHONPATH=$REPO/third_party/Megatron-LM:$REPO`:

| Test | Hardware | Checks |
|---|---|---|
| `python megatron_diffar/test_diffar_core.py` | CPU | encoder/decoder mask semantics, MagiAttention range parity, dual-stream loss and per-block corruption rules |
| `python megatron_diffar/test_hf_checkpoint.py` | CPU | safetensors checkpoint backend, exporter round-trip, determinism |
| `python megatron_diffar/test_flex_attention_parity.py` | 1 GPU | FlexAttention parity |
| `python megatron_diffar/test_qformer_kv_cache.py` | 1 GPU | Q-Former clean-compression KV cache parity |
| `torchrun --nproc_per_node 1 scripts/sample/test_mdlm_sampler.py <MODEL_ARGS> --load <ckpt_dir> --ckpt-step <step> --sample-temperature 0` | 1 GPU + MDLM checkpoint | invariants of the MDLM sampling path on embedded prompts (prompt preserved, no `[MASK]` committed, length, greedy reproducibility) |

## Naming

The method is called DiffAR; code identifiers, flags and checkpoint names use `diffar`. Pre-release
names (the project's earlier name, the long conditioning ids, the old flag names) are not accepted anywhere; the mapping
is in `megatron_diffar/README.md`.

| Identifier | Meaning |
|---|---|
| package `megatron_diffar` (`model.py`, `masks.py`, `data.py`, `pretrain_diffar.py`, `generate.py`, `lm_eval_adapter.py`) | DiffAR model, masks, data pipeline, training entry and samplers |
| `--diffar-*` flags, `DIFFAR_*` environment variables | DiffAR options (launchers read the environment, entry points take the flags) |
| `--diffar-decoder-conditioning {tok, tok+cl, prefix, prefix+cl, prefix+cs, prefix+cs+ar}` | decoder conditioning of the paper's conditioning ablation; `prefix+cs+ar` is the main configuration (dual-stream objective, `--diffar-clean-loss-weight` / `--diffar-noisy-loss-weight`) |
| `--diffar-refresh-mode {block,token}`, `--diffar-ctf-step k` | encoder refresh protocol and its likelihood-scoring step |
| `--diffar-mask-token-id 32000` | extra vocabulary slot for the `[MASK]` token (LLaMA vocabulary 32000 + 1) |
| run directories `diffar_1b_e9d10_s128_<conditioning>[_w2c1n]`, `diffar_16b_dolma3_muon_1200b[_midtrain]`, `gpt_1b_fineweb100b`, `mdlm_1b_fineweb100b` | run names used by the launchers and the sidecars' `source` field (`e9d10` = 9 encoder / 10 decoder layers, `s128` = block size 128, `w2c1n` = clean:noisy loss weights 2:1) |
| tokenizer `huggyllama/llama-7b` | LLaMA-1 tokenizer snapshot `4782ad278652c7c71b72204d462d6d01eaaf7549` |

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

MIT License; see [LICENSE](LICENSE) (Copyright (c) 2026 DiffAR Authors).

**Vendored third-party components** (under `third_party/`, each with its upstream license file; local modifications are listed in `third_party/README.md`):

- Megatron-LM: BSD-3-Clause with bundled third-party MIT/BSD notices (`third_party/Megatron-LM/LICENSE`).
- Emerging-Optimizers (optional, 16B Muon recipes): Apache-2.0 (`third_party/Emerging-Optimizers/LICENSE`).

**Runtime dependencies** (imported at runtime, not vendored; remain under their own permissive licenses):

- PyTorch (including FlexAttention): BSD-3-Clause.
- Transformer Engine: Apache-2.0.
- flash-attn: BSD-3-Clause.
- MagiAttention (optional): Apache-2.0.
- lm-eval: MIT.
- Hugging Face `transformers`, `safetensors`, and `huggingface_hub`: Apache-2.0.
