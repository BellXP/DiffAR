# DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

DiffAR is a diffusion language model that splits the work of masked diffusion into two stacks.
Masked diffusion parallelizes generation but learns slowly and loses quality as each step emits
more tokens; both costs trace to the objective, since the masked-diffusion loss is the autoregressive
(AR) loss averaged over all decoding orders, and a step that emits several tokens replaces a joint
conditional by a product of marginals. Order-averaged, mask-conditioned computation suits *encoding*,
where no output distribution is assumed; *emission* needs one exact order. DiffAR therefore pairs a
blockwise masked-diffusion **encoder**, which represents each block in one bidirectional pass, with a
strictly autoregressive **decoder** that emits the block token by token. Both stacks are trained with
a dual-stream objective (a denoising loss plus a clean next-token loss). Against an AR baseline
matched in data, tokens, parameters, and schedule, a speed-oriented DiffAR trades accuracy for
$3.87\times$ decode speed at 1B, while the quality configuration beats the baseline on all six
non-MMLU likelihood tasks and decodes $1.6\times$ as fast; at 16B, DiffAR is within $1.1\%$ of AR
loss at equal tokens and leads the six-task average after midtraining.

This repository is the release snapshot of the code needed to reproduce the training and inference
experiments: the Megatron-LM model/training frontend (`megatron_e2d2/`) and the launchers for
pretraining, supervised fine-tuning (SFT), sampling and evaluation (`scripts/`, `tools/`). Code
identifiers keep their historical `e2d2` names for checkpoint compatibility; see
[Naming mapping](#naming-mapping).

## Repository layout

| Path | Content |
|---|---|
| `megatron_e2d2/` | DiffAR model, masks, data pipeline and the Megatron `pretrain()` entry (`pretrain_e2d2_ar.py`); unit tests; package README; figures |
| `scripts/` | Launchers: pretraining (`train_*`), SFT (`run_sft_*`, `prep_probe_sft_data.sh`), sampling (`sample_*`), lm-eval (`eval_*_hellaswag.sh`, `lm_eval_megatron.py`), science probes (`run_probe_1b_*`, `eval_probe_megatron.py`, `probe_*.py`, generators), benchmarks and plots; `scripts/midtraining_dolmino/` holds the 16B midtraining pipeline |
| `tools/evaluation_e2d2/` | Unified evaluation entry (`run_eval.sh`): in-process lm-eval tasks plus generation-server tasks (GSM8K, MBPP, TriviaQA, generative MMLU), result summaries |
| `tools/export_safetensors.py` | CPU export of a `torch_dist` checkpoint to the released safetensors layout ([Checkpoints](#checkpoints)) |

`megatron_e2d2/README.md` is the package-level README of the Megatron frontend. It complements this
file with details that are not repeated here: the FP8 training knobs (`TRAIN_DTYPE=fp8`,
`FP8_*`), the MagiAttention backend setup, and the clean-stream compression modes; its commands show
the original cluster paths with the `<user>` placeholders used in [Path mapping](#path-mapping).

## Not included

- **Toy-scale codebase `e2d2/`** (the small-scale encoder-decoder diffusion experiments that motivate
  the method, arXiv:2510.22852): upstream repository `kuleshov-group/e2d2` on GitHub, commit
  `025bbfc`. It is an independent Composer/PyTorch project and is not imported by this code.
- **`flex/`**: the `flex` attention backend in `megatron_e2d2/model.py` calls
  `torch.nn.attention.flex_attention` directly; no separate FlexAttention package is required.
- **`nanoGPT/` reference implementation**: only `megatron_e2d2/test_compression_masks.py` imports it
  (mask parity check against the original toy implementation). The test is optional; all other
  tests and every launcher run without it.
- **`reports/`**: the generation KV-cache design report is summarized in [1B inference](#1b-inference).
- Checkpoints, pretraining corpora and the legacy `sudoku_ar`/`gsm8k_train` experiment trees.

## Installation

The code is a Megatron-LM *frontend*: it imports `megatron.core` as a backend and is launched with
Megatron's argument parser. Megatron-LM and the Muon optimizer package are vendored under
`third_party/` (see `third_party/README.md` for the exact commits, local changes and licenses), so a
fresh clone needs no external checkout; `MEGATRON_ROOT`/`MEGATRON_PATH` and
`EMERGING_OPTIMIZERS_ROOT` default to those directories and can be overridden.

Environment used for all reported runs:

| Component | Version / pin |
|---|---|
| Python | 3.11 |
| PyTorch | 2.10.0 (CUDA 12.8 build) |
| Megatron-LM | commit `6d3cdc2cf0100a7c8435b78ddec8f147c56d08e8` (`megatron.core` 0.16.0rc0), vendored in `third_party/Megatron-LM/` |
| Transformer Engine | 2.12.0 |
| flash-attn | 2.8.3 |
| lm-eval | 0.4.11 |
| MagiAttention | optional; only for `--e2d2-attention-backend magi` (lazy import) |
| Muon optimizer package | optional; only for the 16B Muon recipes; vendored in `third_party/Emerging-Optimizers/` |

```bash
export PYTHONPATH=$PWD/third_party/Megatron-LM:$PWD:$PYTHONPATH
# sanity check (CPU is enough)
python -c "import megatron_e2d2, megatron_e2d2.model; print(megatron_e2d2.__file__)"
```

Three attention backends are available through `--e2d2-attention-backend`: `dense` (Megatron/TE
dot-product attention with block masks), `flex` (PyTorch FlexAttention; used by the main 1B
configuration), and `magi` (MagiAttention ranges; optional dependency).

## Data

Corpora are not distributed with this repository; the launchers take them as path arguments.

| Data | Format | Used by |
|---|---|---|
| FineWeb-Edu, 100B tokens (`fineweb_edu_100b_llama`) | LLaMA-tokenized Megatron indexed dataset (`.bin`/`.idx`) | 1B pretraining (DiffAR, GPT baseline, MDLM baseline); block-aligned evaluation |
| dolma3 and a dolma3-dolmino mixture | Megatron indexed datasets | 16B pretraining and midtraining (`scripts/midtraining_dolmino/`) |
| Synthetic reasoning SFT corpora (sudoku, zebra puzzles, chemical-equation balancing, DNA design) | JSONL, produced by the generators in `scripts/` and packed with `prep_probe_sft_data.sh` | 1B task-SFT and in-context probes |

Tokenizer: the 1B models use the LLaMA-1 tokenizer (`huggyllama/llama-7b`, snapshot
`4782ad278652c7c71b72204d462d6d01eaaf7549`) with one extra vocabulary slot for the mask token
(`--e2d2-mask-token-id 32000`, `--vocab-size 32001`, `--padded-vocab-size 32064`). The 16B recipes
use a DeepSeek-V2-Lite architecture with the DeepSeek-V3 tokenizer; see the 16B launchers.

The synthetic science corpora are generated from random formulas and constraint sampling; they are
reasoning probes, not chemically or biologically realistic data.

## Quickstart

All launchers take their paths from environment variables with no built-in defaults: set
`PROJECT_ROOT`/`ROOT`/`REPO`, `MEGATRON_ROOT` (or `MEGATRON_PATH`), `PYTHON` or `VENV_ROOT`, `HF_HOME`,
`TOKENIZER_MODEL`, the data variables and the checkpoint/output paths; see [Path mapping](#path-mapping).
A missing required variable stops the script with `Set VAR …`.

### 1B inference

The sampler is `scripts/sample_e2d2_megatron.py`. The main 1B configuration (quality mode) is
9 encoder layers + 10 decoder layers, block size 128, decoder conditioning
`ar_prefix_with_causal_clean_stream`, FlexAttention backend, checkpoints in `torch_dist` format:

```bash
export PYTHONPATH=$PWD/third_party/Megatron-LM:$PWD
TOKENIZER=/path/to/huggyllama-llama-7b-snapshot
CKPT_DIR=/path/to/e2d2_e9d10_bs128_apccs-balance2o1/checkpoints
python -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr 127.0.0.1 --master_port 6127 scripts/sample_e2d2_megatron.py \
  --encoder-num-layers 9 --decoder-num-layers 10 --hidden-size 2048 --ffn-hidden-size 5504 \
  --num-attention-heads 16 --kv-channels 128 --seq-length 2048 --max-position-embeddings 2048 \
  --position-embedding-type rope --rotary-base 10000 --swiglu --normalization RMSNorm --norm-epsilon 1e-6 \
  --disable-bias-linear --transformer-impl transformer_engine --attention-backend auto \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --e2d2-diff-block-size 128 --e2d2-mask-token-id 32000 --e2d2-attention-backend flex \
  --e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream \
  --e2d2-clean-compression none --e2d2-clean-compression-rate 1 --e2d2-clean-qformer-num-layers 1 \
  --vocab-size 32001 --padded-vocab-size 32064 --make-vocab-size-divisible-by 64 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --micro-batch-size 1 --global-batch-size 1 --bf16 --skip-train --no-load-optim --no-load-rng \
  --load "$CKPT_DIR" --ckpt-format torch_dist --auto-detect-ckpt-format --ckpt-step 47684 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER" --trust-remote-code \
  --e2d2-encoder-refresh block --e2d2-confidence-refinement-steps 16 --e2d2-corrector-steps 0 \
  --sample-prompt "Who are you?" --sample-num-samples 2 --sample-max-new-tokens 128 \
  --sample-temperature 1.0 --sample-top-k 10 --sample-top-p 1.0 \
  --distributed-backend nccl
```

Sampler options (grouped as in the argparse):

| Group | Flags |
|---|---|
| Model | `--e2d2-diff-block-size`, `--e2d2-mask-token-id`, `--e2d2-attention-backend {dense,magi,flex}`, `--e2d2-decoder-conditioning {teacher_forcing, teacher_forcing_full_cross, self_condition, ar_prefix, ar_full_causal_prefix, ar_prefix_with_clean_latent, ar_prefix_with_full_latents, ar_prefix_with_clean_stream, ar_prefix_with_causal_clean_stream}`, `--e2d2-mdlm-no-decoder` (MDLM mode, needs `--decoder-num-layers 0`), `--e2d2-clean-compression {none,linear,qformer}`, `--e2d2-clean-compression-rate`, `--e2d2-clean-qformer-num-layers`, `--e2d2-clean-qformer-use-kv-cache`, `--e2d2-corrector-steps`, `--e2d2-corrector-attention {causal,bidirectional}`, `--e2d2-corrector-prefix-source {y_pred,clean_label}`, `--e2d2-corrector-update-mode {parallel,autoregressive}`, `--e2d2-self-correction-loss-weight` / `--e2d2-self-correction-weight-mode` (training-compatibility no-ops) |
| Decoding | `--e2d2-encoder-refresh {block,token,confidence}` (default `block`), `--e2d2-confidence-refinement-steps` (default 16), `--e2d2-parallel-decode` (only with `confidence` refresh; no KV-cache path) |
| Sampling | `--sample-prompt`, `--sample-prompt-file`, `--sample-num-samples`, `--sample-max-new-tokens`, `--sample-temperature`, `--sample-top-k`, `--sample-top-p`, `--sample-output-path`, `--sample-valid-vocab-size`, `--sample-print-full-text`, `--sample-print-token-ids`, `--sample-block-boundary-annotation`, `--sample-keep-leading-bos` |
| Speed | `--sample-use-kv-cache` (block-local decoder KV cache; `teacher_forcing`, `ar_prefix`, `ar_prefix_with_clean_latent` with block refresh), `--sample-use-encoder-kv-cache` |

The model flags must match the checkpoint; mixing an incompatible decoder-conditioning or
attention backend with a checkpoint is rejected at load or silently wrong, so copy the flag set from
the launcher that trained the run.

**Released 1B DiffAR checkpoint and `num_layers`.** The released 1B DiffAR checkpoint
(`e2d2_e9d10_bs128_apccs-balance2o1`, iteration 47684) is a first-generation checkpoint whose
stored args carry `num_layers = 9` (encoder count only), while the scripts build the model with
`--num-layers = encoder + decoder = 19`; Megatron's `check_checkpoint_args()` then aborts with
`num_layers value from the checkpoint (9) is not equal to the input argument value (19)`. The
wrapper launchers therefore take `E2D2_LEGACY_NUM_LAYERS=1`, which adds Megatron's `--finetune`
(it skips only the stored-args comparison; the weights still load strictly). It is required for
the released 1B DiffAR checkpoint in `scripts/eval_e2d2_1b_fineweb100b_hellaswag.sh`,
`scripts/sample_e2d2_1b_fineweb100b.sh`, `scripts/run_probe_1b_e2d2.sh` and
`scripts/run_probe_1b_e2d2_variant.sh`; the GPT-1B baseline does not need it. Direct calls of the
Python entry points pass `--finetune` themselves. Pipeline, context and data parallelism must all be 1 (launch only
`TP_SIZE` ranks).

Generation KV cache (key points of the internal design report):

- GPT baseline (`--sample-use-kv-cache` in `sample_gpt_megatron.py`): Megatron-Core static inference
  context — prefill once, one token per step, `prompt + max_new_tokens <= seq_length`.
- DiffAR (`--sample-use-kv-cache`): block-local decoder cache — encoder refreshed once per block,
  encoder-context K/V projected once per decoder layer, per-position decoder K/V appended, attention
  over `[encoder K/V | cached decoder K/V]`, same RoPE placement as the uncached path.
- Cached DiffAR path supports `teacher_forcing` / `ar_prefix` / `ar_prefix_with_clean_latent` with
  `block` refresh only; `token`/`confidence` refresh change encoder states mid-generation and are
  rejected on the cached path.
- `--sample-use-encoder-kv-cache` additionally caches clean-stream encoder K/V per block (a finished
  clean block never attends noisy tokens); modest gain (2–4% at 256–1024 generated tokens).
- Fair speed comparison: same prompt/tokenizer/batch/precision/sampling for both models, never mix
  cached and uncached runs (`benchmark_*_generation_speed.py` default to cached;
  `--no-benchmark-use-kv-cache` restores the uncached path).

Wrapper scripts:

- `scripts/sample_e2d2_1b_fineweb100b.sh` — single-/multi-node launcher (`TP_SIZE`, `NNODES`,
  `MASTER_ADDR`). Its defaults target an earlier 1B run (14+5 layers, block 64, `teacher_forcing`,
  `magi` backend); override `E2_LAYERS=9 D2_LAYERS=10 E2D2_DIFF_BLOCK_SIZE=128
  E2D2_DECODER_CONDITIONING=ar_prefix_with_causal_clean_stream E2D2_ATTENTION_BACKEND=flex` for the
  main configuration. Decoding knobs: `E2D2_ENCODER_REFRESH`, `E2D2_CONFIDENCE_REFINEMENT_STEPS`,
  `PROMPT`, `NUM_SAMPLES`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_K`, `TOP_P`, `SEED`.
- `scripts/sample_gpt_1b_fineweb100b.sh`, `scripts/sample_gpt_megatron.py` — the AR baseline sampler.

### Supervised fine-tuning (1B)

```bash
# 1) build the Megatron indexed corpus from a JSONL source (eval puzzles are excluded)
bash scripts/prep_probe_sft_data.sh <sudoku|zebra|chem_balance|dna_design> <n_docs>
# 2) SFT from the iter-47684 pretrained checkpoints (gpt or e2d2), identical corpus/budget
bash scripts/run_sft_1b.sh <gpt|e2d2> <task>
# 3) MDLM (no decoder) baseline
bash scripts/run_sft_mdlm.sh <dna_design|chem_balance>
```

`run_sft_1b.sh` loads the original checkpoint read-only and writes to a separate SFT root;
environment knobs: `LOAD`, `CKPT_STEP`, `TRAIN_ITERS`, `LR`, `LR_MIN`, `LR_DECAY`, `MBS`, `GAS`,
`CLEAN_W`/`NOISY_W` (clean/noisy stream loss weights, default 0.66/0.33), `NAME`, `SAVE_DIR`, `GPU`,
`MASTER_PORT`. `orchestrate_science_sft.sh`, `orchestrate_loss_ablation_sft.sh` and
`sequencer_science_sft.sh` are single-machine schedulers that chain these runs over local GPUs;
they are specific to one cluster layout.

### Pretraining

Entry point: `megatron_e2d2/pretrain_e2d2_ar.py` (Megatron `pretrain()`; run with
`torch.distributed.run`). DiffAR-specific flags (all `--e2d2-*`): `diff-block-size`, `mask-token-id`,
`attention-backend`, `decoder-conditioning`, `corruption-mode`, `hybrid-random-mask-prob`,
`masked-loss-only`, `clean-stream-loss-weight`, `noisy-stream-loss-weight`, `clean-compression`,
`clean-compression-rate`, `clean-qformer-num-layers`, `self-correction-loss-weight`,
`self-correction-weight-mode`, `correction-loss-mode`, `correction-prediction-mode`,
`correction-sample-temperature`, `corrector-attention`, `corrector-prefix-source`, `mdlm-no-decoder`,
`data-format` (indexed / JSONL / memmap), `data-path`, `memmap-dtype`, `text-key`, `no-append-eod`.

| Launcher | Recipe |
|---|---|
| `scripts/train_e2d2_1b_fineweb100b.sh` | DiffAR 1B on FineWeb-Edu-100B; defaults `E2_LAYERS=9`, `D2_LAYERS=10`, seq 2048, 100B tokens; loss weights via `E2D2_CLEAN_STREAM_LOSS_WEIGHT` / `E2D2_NOISY_STREAM_LOSS_WEIGHT` (2:1 for the main `balance2o1` configuration); `TRAIN_DTYPE=fp8` enables FP8 |
| `scripts/train_gpt_1b_fineweb100b.sh` | matched AR baseline (19 decoder-only layers, Megatron `pretrain_gpt.py`) |
| `scripts/run_mdlm_1b_cloud.sh` | MDLM baseline (19 encoder layers, no decoder); 64-GPU recipe: GBS 1024, micro-batch 16, 47684 iters, LR 3e-4 cosine, wd 0.1 |
| `scripts/train_megatron_e2d2_ar_fineweb.sh` | generic single-node example |
| `scripts/train_e2d2_muon_deepseek_v2_lite_alltoall_dolma3_multinode.sh` | 16B DiffAR pretraining on dolma3 (Muon optimizer, multi-node) |
| `scripts/midtraining_dolmino/` | 16B midtraining data preparation, training and validation (see its `README.md`) |

The 1B models share hidden size 2048, FFN 5504, 16 heads, KV channels 128, RoPE, SwiGLU, RMSNorm,
tied embeddings and padded vocabulary 32064, so DiffAR (9+10 layers), GPT (19 layers) and MDLM
(19+0 layers) are parameter-matched.

### Evaluation

Likelihood benchmarks (lm-eval, in process):

```bash
# DiffAR; six non-MMLU tasks + MMLU, 0-shot unless overridden (released 1B DiffAR checkpoint: E2D2_LEGACY_NUM_LAYERS=1)
TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu NUM_FEWSHOT=0 E2D2_LEGACY_NUM_LAYERS=1 \
  bash scripts/eval_e2d2_1b_fineweb100b_hellaswag.sh
# AR baseline
TASKS=hellaswag,piqa,winogrande,arc_easy,openbookqa,arc_challenge,mmlu NUM_FEWSHOT=0 \
  bash scripts/eval_gpt_1b_fineweb100b_hellaswag.sh
```

Both wrap `scripts/lm_eval_megatron.py` (`LM_EVAL_REQUEST_TYPE`, `LM_EVAL_BATCH_SIZE`,
`LM_EVAL_LIMIT`, `LM_EVAL_CACHE_REQUESTS`, `LM_EVAL_BOOTSTRAP_ITERS`, `LM_EVAL_LOG_SAMPLES`,
`LM_EVAL_KEEP_LEADING_BOS`); the DiffAR wrapper adds `E2D2_EVAL_CORRUPTION_MODE` (default
`coarse_to_fine`) and `E2D2_EVAL_BLOCK_ALIGN_*`. Checkpoint layout/conditioning flags must match the
run (`E2_LAYERS`, `D2_LAYERS`, `E2D2_DIFF_BLOCK_SIZE`, `E2D2_DECODER_CONDITIONING`,
`E2D2_CLEAN_*`, `E2D2_USE_MLA`).

`scripts/eval_confidence_order.py` is a drop-in stand-in for `scripts/lm_eval_megatron.py` that
scores with a confidence-ordered reveal instead of left to right (`DIFFAR_CTF_ORDER=confidence`;
one token revealed per forward pass, the model's most confident unreleased position first; the
summed log-probabilities are an exact log-likelihood along that order). With
`--e2d2-coarse-to-fine-step k` the stock script scores the stride-`k` refresh model exactly.
`DIFFAR_CTF_SELFTEST=1` checks the wrapper's input construction against the stock CTF-k=1 scores.

Generation benchmarks (16B and any server-based task): `tools/evaluation_e2d2/run_eval.sh` is the
unified entry (`--exp-path`, `--iters`, `--gpus`, `--tasks` / `--task-subsets`, `--task-registry`,
`--base-port`, `--limit`, `--dry-run`, `--skip-results-update`; run with `--help` for the full list);
it starts `e2d2_generation_server.py` instances and runs the task registry in
`tools/evaluation_e2d2/tasks/`. `scripts/eval_16B.sh` and `scripts/eval_16B_gen.sh` are concrete
launchers for a 16B checkpoint (with and without one self-correction step);
`scripts/eval_e2d2_server_pipeline.sh` and
`scripts/eval_e2d2_muon_deepseek_v2_lite_alltoall_dolma3.sh` drive the same pipeline for other
configurations. Results and server logs go to `RESULTS_ROOT` and `EVAL_LOG_DIR`.

Science and puzzle probes (1B, in context, few-shot generation scored by exact task checkers):

```bash
# generators for SFT sources and evaluation sets
python scripts/gen_puzzles_bulk.py --help        # sudoku / zebra / chem / dna bulk SFT sources
python scripts/gen_zebra_puzzles.py --help      # logic-grid puzzles with verified unique solutions
python scripts/pack_probe_corpus.py --help       # JSONL -> {"text": ...} corpus for Megatron preprocess_data
python scripts/gen_science_eval_sets.py         # chem_balance / dna_design eval sets (640 rows each)
python scripts/gen_science_tier_sets.py         # easy / mid / hard tiers (264 rows each)
```

`scripts/probe_chem_balance.py` and `scripts/probe_dna_design.py` are library modules (row
generator `make_row`, prompt formatter `format_doc`, checker `score`) imported by
`eval_probe_megatron.py` and the generators above; the chemistry equations are sampled from random
formulas (not chemically realistic) and the DNA constraints mirror oligo-synthesis rules. Scoring of
both probes takes the model's answer to be the **first line after the `Solution:` cue**; later lines
(e.g. a continued few-shot pattern) never override it. For chemistry the first equation match in
that line is the answer; for DNA the answer is the longest ACGT run in that line, and an unparsed
answer scores `constraint_rate = 0`.

```bash
# DiffAR probe (n targets, 3-shot by default), GPT baseline, conditioning ablations
bash scripts/run_probe_1b_e2d2.sh <sudoku|zebra> [n]
bash scripts/run_probe_1b_gpt.sh   <sudoku|zebra> [n]
bash scripts/run_probe_1b_e2d2_variant.sh <tf|apf|apc|apcs|tff|balance1o2|balanced> <task> [n]
bash scripts/run_probe_1b_all.sh              # the gpt/e2d2 x sudoku/zebra matrix
```

All probes call `scripts/eval_probe_megatron.py` (`--probe-architecture gpt|e2d2`, `--probe-task`,
`--probe-file`, `--probe-max-examples`, `--probe-fewshot`, `--probe-output-path`). Decoding mode is
selected with environment variables in `run_probe_1b_e2d2.sh`: `E2D2_REFRESH=block|token|confidence`
(default `block`) and `E2D2_PARALLEL_DECODE=1` (requires `E2D2_REFRESH=confidence`); other knobs:
`FEWSHOT`, `MAX_NEW_TOKENS`, `CKPT_DIR`, `CKPT_STEP`, `PROBE_FILE`, `TAG`, `GPU`, `MASTER_PORT`.

Benchmarks and plots: `scripts/benchmark_*_generation_speed*.py`, `run_speed_test_matrix.py`,
`run_speed_test_cscar.py`, `benchmark_e2d2_attention_backends.py`, `benchmark_magi_e2d2_attention.py`,
`compare_e2d2_*.py`, `benchmark_corpus_nll_ctf1.py`, `plot_*.py`, `run_fp8_training_benchmarks.sh`.
SQuAD comparisons: `eval_squad_*_megatron.py`, `eval_squad_ar_vs_block_diffusion.py`,
`rescore_squad_samples.py`.

## Decoding protocols

DiffAR generates block by block. Within a block the encoder sees the clean prefix and the current
noisy stream; the decoder emits the block autoregressively. Three protocols are implemented and
kept separate because they trade quality for speed differently:

| Protocol | Flags | Behaviour |
|---|---|---|
| **rollout** (default; the lm-eval protocol) | `--e2d2-encoder-refresh block` | One encoder pass per block, then a strictly left-to-right decoder rollout of the block. Matches training; slowest |
| **confidence** | `--e2d2-encoder-refresh confidence --e2d2-confidence-refinement-steps K` | The encoder is refreshed at each of `K` refinement steps and the decoder commits the highest-confidence subset of the remaining masked positions per step (terminal fill for leftovers) |
| **parallel** | confidence flags + `--e2d2-parallel-decode` | One decoder forward per refinement step with the whole block decoded in parallel. A deliberate train/inference mismatch (training attends within a block causally), kept as a contrast arm; not supported by the KV-cache path |

Inference-time self-correction (`--e2d2-corrector-steps > 0` with `--e2d2-corrector-attention`,
`--e2d2-corrector-prefix-source`, `--e2d2-corrector-update-mode`) adds correction passes over the
decoded block and must match the training configuration. The protocol used for each reported number,
and the final default, are being finalized and will be documented here.

## Naming mapping

The method is called DiffAR; code identifiers were not renamed so that released checkpoints, run
directories and result files stay compatible.

| Identifier | Meaning |
|---|---|
| package `megatron_e2d2` (`model.py`, `masks.py`, `data.py`, `pretrain_e2d2_ar.py`) | DiffAR model, masks, data pipeline and training entry |
| `--e2d2-*` flags, `E2D2_*` environment variables, `e2d2` in log strings and comments | DiffAR options (historical internal name) |
| `E2D2-AR`, `E2D2` in comments and READMEs | DiffAR |
| `--e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream` ("apccs": AR prefix + causal clean stream) | decoder conditioning of the main 1B configuration; the run-directory suffixes `tf`, `apf`, `apc`, `apcs`, `tff`, `apccs-balanced`, `apccs-balance1o2`, `apccs-balance2o1` denote conditioning and clean:noisy loss-weighting ablations |
| `--e2d2-mask-token-id 32000` | extra vocabulary slot reserved for the `[MASK]` token (LLaMA vocabulary 32000 + 1) |
| `out/e2d2_*`, `out/gpt_1b_*`, `out/sft_r12/*` | run-directory names used by the launchers (under `OUTPUT_ROOT`/`ROOT`) |
| tokenizer `huggyllama/llama-7b` | LLaMA-1 tokenizer snapshot `4782ad278652c7c71b72204d462d6d01eaaf7549` |
| evaluation scripts (`lm_eval_megatron.py`, `eval_e2d2_*`, `tools/evaluation_e2d2/`) | keep their names for checkpoint and result-file compatibility |

## Path mapping

Defaults are empty; every path comes from the environment. Paths that lived under the repository or
the venv are derived from `PROJECT_ROOT`/`REPO` and `VENV_ROOT`. The 16B Dolmino training launchers
keep the shared-cluster dataset location as an overridable `DATA_ROOT` default.

| Path | Role | What to set |
|---|---|---|
| repository checkout | repository root | `PROJECT_ROOT`, `ROOT`, `REPO` |
| Megatron-LM | `megatron.core`, `pretrain_gpt.py` (GPT baseline), `tools/preprocess_data.py` (data packing) | `MEGATRON_ROOT` / `MEGATRON_PATH`; defaults to `third_party/Megatron-LM` (vendored); launchers add it to `PYTHONPATH` |
| Python environment | interpreter and `torchrun` | `PYTHON`, `VENV_ROOT` (`VENV_PATH` is accepted wherever `VENV_ROOT` is) |
| MagiAttention checkout (and its `.venv-e2d2`) | optional MagiAttention backend | `MAGI_ROOT`; required only with `E2D2_ATTENTION_BACKEND=magi` |
| Emerging-Optimizers | optional Muon optimizer package (16B Muon recipes) | `EMERGING_OPTIMIZERS_ROOT`; defaults to `third_party/Emerging-Optimizers` (vendored) |
| Hugging Face cache (hub and datasets caches; launchers default to offline mode) | required by every launcher that loads a tokenizer or `datasets` | `HF_HOME` (derived from `HF_HUB_CACHE`/`DEEPSEEK_HF_CACHE` where those are set) |
| LLaMA-1 tokenizer snapshot `4782ad278652c7c71b72204d462d6d01eaaf7549` (`models--huggyllama--llama-7b/snapshots/…`) | 1B tokenizer: passed as `--tokenizer-model`; the 1B eval/sample/train launchers fall back to the Hub id `huggyllama/llama-7b` when it is unset | `TOKENIZER_MODEL` (`TOK` is an accepted alias in the SFT/probe/MDLM launchers; `LLAMA_HF_CACHE` only steers that fallback) |
| DeepSeek-V3 tokenizer snapshot `e815299b0bcbac849fa540c768ef21845365c9eb` under the hub cache | 16B tokenizer | `DEEPSEEK_HF_CACHE` (or `HF_HOME`, `HF_HUB_CACHE`), `TOKENIZER_MODEL`, `LOCAL_DEEPSEEK_TOKENIZER_SNAPSHOT` |
| tokenized FineWeb-Edu 100B data (`fineweb_edu_100b_llama{,.bin}`) | 1B pretraining and block-aligned evaluation data | `DATA_ROOT`, `DATA_BIN`, `DATA_PATH`, `E2D2_EVAL_BLOCK_ALIGN_DATA_PATH` |
| Megatron-indexed Dolma3 mix (`dolma3_dolmino_mix-100B-1125`), its `.jsonl.zst` shards and exported JSONL | 16B/midtraining data: `prepare_dolmino_megatron_data.sh` requires `DATA_ROOT`, `RAW_ZST_DIR`, `RAW_JSONL_DIR`; the training launchers default `DATA_ROOT` to the shared-cluster location | `DATA_ROOT`, `RAW_ZST_DIR`, `RAW_JSONL_DIR` (see `scripts/midtraining_dolmino/README.md`) |
| Dolma3 Megatron dataset cache directory | 16B data cache | `DATA_CACHE_PATH` |
| interpreters used only by `prep_probe_sft_data.sh` | corpus generation and Megatron packing | `PY` and `SFT_PY` |
| scratch files under `/tmp` (`r12_sft_gpu_state.txt`, `sft_*.log`, `e2d2_generation_server_results.json`) | scratch of the single-machine orchestrators and the generation-server launcher | edit `orchestrate_*.sh` / `sequencer_*.sh` / `run_e2d2_generation_server_parallel.sh` if reused |

Python entry points (`scripts/gen_science_*.py`, `run_speed_test_*.py`, `benchmark_corpus_nll_ctf1.py`,
`lm_eval_megatron.py`, `midtraining_dolmino/count_megatron_indexed_tokens.py`,
`midtraining_dolmino/profile_dolmino_lengths.py`, `tools/evaluation_e2d2/e2d2_generation_server.py`) read the
same variables (`PROJECT_ROOT`, `MEGATRON_ROOT`/`MEGATRON_PATH`, `DATA_PATH`, `E2D2_EVAL_BLOCK_ALIGN_DATA_PATH`,
`MAGI_ROOT`, `PYTHON`, `TOKENIZER_MODEL`, `HF_HOME`); `gen_science_*.py` write under `<repo>/out/probe_lm1b`.

## Checkpoints

Released checkpoints are Megatron `torch_dist`-style directories (`iter_XXXXXXXX/`,
`latest_checkpointed_iteration.txt`) whose tensors are stored as safetensors shards with the raw
Megatron fully qualified names (not HF `transformers` names; there is no `modeling_diffar.py`).
They are loaded by the Megatron scripts of this repository, which register the
`safetensors_dist` backend (`megatron_e2d2/hf_checkpoint.py`, installed by `import megatron_e2d2`)
with the stock flags:

```bash
--load <hf repo>/1B-diffar --ckpt-format torch_dist --auto-detect-ckpt-format \
  --no-load-optim --no-load-rng
```

`--no-load-optim --no-load-rng` are mandatory (optimizer state, RNG states and `*_extra_state`
entries are not released); `--ckpt-step` is optional once the tracker file is present. Loading
such a directory without `megatron_e2d2` imported fails with
`Cannot find a default strategy for: ('load_sharded', 'safetensors_dist', 1)`. To resume training
from a released checkpoint, add `--finetune` to the training launcher flags. New exports are made
with `tools/export_safetensors.py --src <run>/checkpoints/iter_XXXXXXXX --out <dir> --name <name>`
(CPU only, deterministic: re-exporting gives byte-identical shards).

## Released weights

Hugging Face repository `diffar` (org: see the project page), one directory per checkpoint:

| Directory | Model | Iteration | Tokens | Shards (`--max-shard-gb 5`) | sha256 |
|---|---|---|---|---|---|
| `1B-diffar` | DiffAR 1B, main configuration (9 encoder + 10 decoder layers, block 128) | 47684 | 100B | 1 | in `1B-diffar/iter_0047684/README.md` |
| `1B-gpt` | AR GPT-1B baseline (19 layers) | 47684 | 100B | 1 | in `1B-gpt/iter_0047684/README.md` |
| `16B-diffar-pretrain` | DiffAR 16B (MLA + MoE, EP=8) pretraining | 143052 | 1.2T | 7 | in `16B-diffar-pretrain/iter_0143052/README.md` |
| `16B-diffar-midtrain` | DiffAR 16B Dolmino midtraining | 10000 | see `scripts/midtraining_dolmino/README.md` | 7 | in `16B-diffar-midtrain/iter_0010000/README.md` |
| `16B-ar-pretrain` | AR 16B baseline pretraining | 143052 | 1.2T | 7 | in `16B-ar-pretrain/iter_0143052/README.md` |
| `16B-ar-midtrain` | AR 16B baseline Dolmino midtraining | 10000 | see `scripts/midtraining_dolmino/README.md` | 7 | in `16B-ar-midtrain/iter_0010000/README.md` |

Each `iter_*/` directory holds `model-0000N-of-0000M.safetensors`, `model.safetensors.index.json`
(HF convention), `metadata.json` (Megatron backend config), `diffar_metadata.json` (training
`args`, iteration, per-tensor sha256) and a `README.md` with the shard sha256 and the model flags
copied from the training launcher (`scripts/train_e2d2_1b_fineweb100b.sh`, `scripts/train_gpt_1b_fineweb100b.sh`,
`scripts/midtraining_dolmino/train_*_midtrain_multinode.sh`). The 1B ablation checkpoints and the
SFT checkpoints are not released; the SFT corpora and the training recipe are. Code is released
on GitHub and weights on Hugging Face.

## Tests

`megatron_e2d2/test_hf_checkpoint.py` is CPU-only (safetensors checkpoint backend and exporter
round-trip, registry, determinism). `megatron_e2d2/test_apccs_self_correction.py`,
`test_flex_attention_parity.py` and `test_qformer_kv_cache.py` are run as scripts on a single GPU with `PYTHONPATH` set to the vendored
Megatron-LM (`third_party/Megatron-LM`) and this repository. `megatron_e2d2/test_compression_masks.py` additionally imports the legacy
`nanoGPT` reference implementation for mask parity (see [Not included](#not-included)); provide it
or skip the test. `scripts/test_probe_chem_balance.py` and `scripts/test_probe_dna_design.py` are
CPU-only regression tests for the two science checkers (`probe_chem_balance.score`,
`probe_dna_design.score`). `scripts/test_mdlm_sampler.py` is a GPU smoke test that loads an MDLM
checkpoint and checks the invariants of the MDLM sampling path on probe prompts.

## License

MIT License; see [LICENSE](LICENSE) (Copyright (c) 2026 DiffAR Authors).

No third-party source code is vendored in this repository: every file under `megatron_e2d2/`,
`scripts/` and `tools/` was checked for copyright or license headers and none carries one. The
following projects are consumed at runtime through imports only and remain under their own
licenses, all of which are permissive and compatible with the MIT license of this repository:
Megatron-LM / Transformer Engine (BSD-3-Clause; Megatron-LM is vendored under `third_party/` with its license file), PyTorch incl. FlexAttention (BSD-3-Clause),
flash-attn (BSD-3-Clause), MagiAttention (Apache-2.0, optional), lm-eval (MIT), Hugging Face
`transformers` (Apache-2.0).
