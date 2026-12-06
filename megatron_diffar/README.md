# DiffAR Megatron-LM Frontend

This directory is the Megatron-LM frontend of DiffAR (`megatron_diffar`; see Naming in the top-level
README). Paths below use `REPO` (the repository checkout),
`MEGATRON_ROOT` (the Megatron-LM checkout, default `$REPO/third_party/Megatron-LM`) and `DATA` (the
directory holding the LLaMA-tokenized `fineweb_edu_100b_llama.{bin,idx}`).

The frontend keeps the DiffAR training semantics:

- encoder input is the fused `[clean | noisy]` stream with DiffAR block attention;
- decoder input is shifted right inside every diffusion block (the `tok` conditioning);
- decoder attention uses one fused key/value context `[encoder_hidden | decoder_hidden]`; the
  conditioning variants `tok`, `tok+cl`, `prefix`, `prefix+cl`, `prefix+cs`, `prefix+cs+ar`
  (`--diffar-decoder-conditioning`) change what the decoder sees of the clean prefix and the clean
  stream; `prefix+cs+ar` trains with the dual-stream objective
  (`--diffar-clean-loss-weight`, `--diffar-noisy-loss-weight`);
- noisy tokens are sampled per block with at least one mask per block;
- loss can be full-token CE or masked-token-only CE via `--diffar-masked-loss-only`.
- optional clean-stream compression can shorten only the clean encoder stream
  before encoder blocks via `--diffar-clean-compression`.

The implementation lives outside `Megatron-LM` and imports Megatron-Core as a backend. It uses Megatron tensor-parallel embeddings, vocab-parallel output loss, `TransformerBlock`, RoPE, SwiGLU through `--swiglu`, and Transformer Engine specs through `--transformer-impl transformer_engine`.

## Files

- `pretrain_diffar.py`: Megatron `pretrain()` entrypoint.
- `model.py`: DiffAR Megatron-Core model and custom fused decoder layer.
- `hf_checkpoint.py`: safetensors checkpoint backend (`safetensors_dist`) for the released weights; `install()` runs on `import megatron_diffar` (see below).
- `masks.py`: DiffAR block masks for dense Megatron attention and MagiAttention ranges.
- `data.py`: JSONL/memmap datasets plus the block shift and noisy-mask transforms.
- `pretrain_diffar.py`: Megatron `pretrain()` entrypoint (training flags `--diffar-*`).
- `generate.py`: sampler (`generate_diffar`, the KV-cached `generate_diffar_cached`, the block-refresh
  `generate_block_refresh_cached` and its stride-k variant `generate_stride`, the MDLM `generate_mdlm`);
  CLI `torchrun -m megatron_diffar.generate`.
- `generate_gpt.py`: AR GPT baseline sampler (`torchrun -m megatron_diffar.generate_gpt`).
- `lm_eval_adapter.py`: in-process lm-eval adapter with the coarse-to-fine likelihood scorer
  (`--diffar-ctf-step`; `torchrun -m megatron_diffar.lm_eval_adapter`).
- `test_hf_checkpoint.py`, `test_flex_attention_parity.py`, `test_qformer_kv_cache.py`: unit tests.
- `$REPO/scripts/pretrain/train_diffar_example_openwebtext.sh`: example launch (data under `$DATA`).
- `$REPO/scripts/bench/benchmark_magi_diffar_attention.py`: dense-vs-Magi attention correctness/timing microbenchmark.

## Example

```bash
bash $REPO/scripts/pretrain/train_diffar_example_openwebtext.sh
```

For the matched 1B / 100B-token FineWeb-Edu experiments:

```bash
bash $REPO/scripts/pretrain/train_diffar_1b_fineweb100b.sh
bash $REPO/scripts/pretrain/train_gpt_1b_fineweb100b.sh
```

Both scripts use the LLaMA-tokenized `$DATA/fineweb_edu_100b_llama.{bin,idx}` (`DATA_BIN`). The DiffAR run uses 9 encoder layers plus 10 decoder layers (the main 1B configuration); the GPT baseline uses 19 decoder-only layers. The remaining model dimensions, tied embedding setup, padded vocab size, optimizer, batch, and token budget are matched.

## FP8 Training

BF16 remains the default. To enable Megatron/Transformer Engine FP8, set
`TRAIN_DTYPE=fp8` on the launch scripts. The scripts keep `--bf16` for the
high-precision training state and append Megatron FP8 flags such as
`--fp8-format hybrid`, `--fp8-amax-history-len 1024`, and
`--fp8-amax-compute-algo max`.

```bash
TRAIN_DTYPE=fp8 DIFFAR_ATTENTION_BACKEND=dense \
bash $REPO/scripts/pretrain/train_diffar_example_openwebtext.sh

TRAIN_DTYPE=fp8 DIFFAR_ATTENTION_BACKEND=flex \
bash $REPO/scripts/pretrain/train_diffar_example_openwebtext.sh
```

For matched 1B experiments:

```bash
TRAIN_DTYPE=fp8 DIFFAR_ATTENTION_BACKEND=flex \
bash $REPO/scripts/pretrain/train_diffar_1b_fineweb100b.sh

TRAIN_DTYPE=fp8 \
bash $REPO/scripts/pretrain/train_gpt_1b_fineweb100b.sh
```

The FP8 knobs are exposed as environment variables:

- `FP8_FORMAT`, default `hybrid`.
- `FP8_RECIPE`, optional Megatron recipe override.
- `FP8_AMAX_HISTORY_LEN`, default `1024`.
- `FP8_AMAX_COMPUTE_ALGO`, default `max`.
- `FP8_PARAM_GATHER=1`, optional `--fp8-param-gather`.
- `FP8_DOT_PRODUCT_ATTENTION=1`, optional `--fp8-dot-product-attention`.

The supported DiffAR FP8 attention backends are `dense` and `flex`. MagiAttention
is intentionally skipped for FP8 so comparisons do not mix precision changes
with a separate attention implementation and Python environment. The Python
entrypoint also rejects `--fp8-format ... --diffar-attention-backend magi`.

For PyTorch FlexAttention, the adapter logs Q/K/V dtype, shape, and stride once
per process group rank 0 by default. Set `DIFFAR_FLEX_LOG_LAYOUT=0` to disable the
message. If FlexAttention receives actual `torch.float8_*` tensors, the frontend keeps
Q/K row-major and creates the column-major V layout that FlexAttention recommends.
If TE returns BF16 tensors around the FP8 GEMMs, the layout adjustment is not
applied.

When benchmarking FP8, compare matched runs in this order:

1. Dense BF16 vs dense FP8.
2. Flex BF16 vs flex FP8.
3. GPT BF16 vs GPT FP8.

Use separate output directories for BF16 and FP8 runs. Real speedup requires FP8-capable hardware, typically Hopper or
newer.

For a repeatable short matrix, use:

```bash
bash $REPO/scripts/bench/run_fp8_training_benchmarks.sh
```

This runs dense DiffAR, flex DiffAR, and GPT BF16/FP8 cases with isolated output
directories under `out/fp8_training_benchmarks`. Increase `TRAIN_ITERS` and
keep `LOG_INTERVAL=1` for more stable throughput comparisons.

For JSONL smoke runs, `--data-cache-path` stores tokenized DiffAR JSONL data
as `diffar_jsonl_tokens_*.npy` plus metadata. Reusing the same
`DATA_CACHE_PATH` avoids repeatedly tokenizing the large sample file.

## MagiAttention Backend

Dense Megatron/TE attention remains the default. To use the optional MagiAttention range backend:

```bash
DIFFAR_ATTENTION_BACKEND=magi \
MAGI_ROOT=/path/to/MagiAttention \
bash $REPO/scripts/pretrain/train_diffar_example_openwebtext.sh
```

This expects MagiAttention to be installed in `$MAGI_ROOT/.venv-diffar` and added to `PYTHONPATH` by the launch script. The Magi path currently requires `--attention-dropout 0.0` and is intended for single-GPU/no-context-parallel experiments.

## Released checkpoints (safetensors)

Importing `megatron_diffar` registers the `safetensors_dist` sharded-load strategy in Megatron-Core
(`hf_checkpoint.install()`), so the released weights (raw Megatron fqns as safetensors shards,
exported by `tools/export_safetensors.py`) load with the stock flags
`--ckpt-format torch_dist --auto-detect-ckpt-format --no-load-optim --no-load-rng`; nothing
changes for `torch_dist` directories. The common state (`args`, `iteration`) is rebuilt from the
sidecar `diffar_metadata.json` when `common.pt` is absent; its `load_flags` (for the 1B sidecars
`--no-load-optim --no-load-rng --finetune`) are the flags the launchers add. The sidecar schema is
`format_version` 2 (arg keys use the current names); a sidecar with `format_version` 1 is refused with
`ValueError: checkpoint metadata predates the DiffAR rename (format_version 1); re-download the
checkpoint`. Scripts that do not otherwise import this package (`megatron_diffar/generate_gpt.py`)
import it for the backend registration. CPU tests: `python megatron_diffar/test_hf_checkpoint.py`.

## Clean Stream Compression

The Megatron frontend supports the following clean-only compression modes:

```bash
--diffar-clean-compression none|linear|qformer
--diffar-clean-compression-rate 4
--diffar-clean-qformer-num-layers 1
```

Only the clean stream is compressed; the noisy stream and decoder stay at token
length, so `prefix` remains compatible.  The compression rate must divide
`--diffar-block-size` and must not exceed it.  The Q-Former cross-attention
is structurally local: query `i` attends only the `d` clean tokens in its own
compression chunk, avoiding a large sparse `(L/d, L)` attention map.

## Legacy names (pre-release)

Older run directories on disk (their `common.pt` args and launcher environments) carry the
pre-release identifiers below; the released sidecars do not (`format_version` 2). They are not
accepted anywhere in this package; map them to the current name before use.

<!-- legacy-names:begin -->
| Pre-release identifier | Current identifier |
|---|---|
| `--e2d2-decoder-conditioning teacher_forcing` | `--diffar-decoder-conditioning tok` |
| `--e2d2-decoder-conditioning teacher_forcing_full_cross` | `--diffar-decoder-conditioning tok+cl` |
| `--e2d2-decoder-conditioning ar_prefix` | `--diffar-decoder-conditioning prefix` |
| `--e2d2-decoder-conditioning ar_prefix_with_clean_latent` | `--diffar-decoder-conditioning prefix+cl` |
| `--e2d2-decoder-conditioning ar_prefix_with_clean_stream` | `--diffar-decoder-conditioning prefix+cs` |
| `--e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream` | `--diffar-decoder-conditioning prefix+cs+ar` |
| `--e2d2-diff-block-size` | `--diffar-block-size` |
| `--e2d2-encoder-refresh` | `--diffar-refresh-mode` |
| `--e2d2-coarse-to-fine-step` | `--diffar-ctf-step` |
| `--e2d2-clean-stream-loss-weight` | `--diffar-clean-loss-weight` |
| `--e2d2-noisy-stream-loss-weight` | `--diffar-noisy-loss-weight` |
| `E2D2_DIFF_BLOCK_SIZE` | `DIFFAR_BLOCK_SIZE` |
| `E2D2_ENCODER_REFRESH` | `DIFFAR_REFRESH_MODE` |
| `E2D2_COARSE_TO_FINE_STEP` | `DIFFAR_CTF_STEP` |
| `E2D2_CLEAN_STREAM_LOSS_WEIGHT` / `E2D2_NOISY_STREAM_LOSS_WEIGHT` | `DIFFAR_CLEAN_LOSS_WEIGHT` / `DIFFAR_NOISY_LOSS_WEIGHT` |
| `E2_LAYERS` / `D2_LAYERS` | `DIFFAR_ENCODER_LAYERS` / `DIFFAR_DECODER_LAYERS` |
| sidecar `E2D2_LEGACY_NUM_LAYERS=1` (env) | `--finetune` in the sidecar's `load_flags` |
| sidecar `format_version` 1 | `format_version` 2 (`args` keys renamed, retired keys dropped) |
| every other `E2D2_*` environment variable | the same name with the `DIFFAR_` prefix |
| every other `--e2d2-*` flag | the same flag with the `--diffar-` prefix |
| run `e2d2_e9d10_bs128_apccs-balance2o1` | `diffar_1b_e9d10_s128_prefix-cs-ar_w2c1n` |
| run `e2d2_16b_dolma3_muon_1200b` / `e2d2_16b_dolma3_muon_1200b_midtrain` | `diffar_16b_dolma3_muon_1200b` / `diffar_16b_dolma3_muon_1200b_midtrain` |
<!-- legacy-names:end -->
