# DiffAR Megatron-LM Frontend

This directory is the Megatron-LM frontend of DiffAR (`megatron_e2d2`; see Naming in the top-level
README). Paths below use `REPO` (the repository checkout),
`MEGATRON_ROOT` (the Megatron-LM checkout, default `$REPO/third_party/Megatron-LM`) and `DATA` (the
directory holding the LLaMA-tokenized `fineweb_edu_100b_llama.{bin,idx}`).

The frontend keeps the DiffAR training semantics:

- encoder input is the fused `[clean | noisy]` stream with DiffAR block attention;
- decoder input is shifted right inside every diffusion block for teacher forcing;
- decoder attention uses one fused key/value context `[encoder_hidden | decoder_hidden]`;
- noisy tokens are sampled per block with at least one mask per block;
- loss can be full-token CE or masked-token-only CE via `--e2d2-masked-loss-only`.
- optional clean-stream compression can shorten only the clean encoder stream
  before encoder blocks via `--e2d2-clean-compression`.

The implementation lives outside `Megatron-LM` and imports Megatron-Core as a backend. It uses Megatron tensor-parallel embeddings, vocab-parallel output loss, `TransformerBlock`, RoPE, SwiGLU through `--swiglu`, and Transformer Engine specs through `--transformer-impl transformer_engine`.

## Files

- `pretrain_e2d2_ar.py`: Megatron `pretrain()` entrypoint.
- `model.py`: DiffAR Megatron-Core model and custom fused decoder layer.
- `hf_checkpoint.py`: safetensors checkpoint backend (`safetensors_dist`) for the released weights; `install()` runs on `import megatron_e2d2` (see below).
- `masks.py`: DiffAR block masks for dense Megatron attention and MagiAttention ranges.
- `data.py`: JSONL/memmap datasets plus teacher-forcing and noisy-mask transforms.
- `$REPO/scripts/train_megatron_e2d2_ar_fineweb.sh`: example launch (data under `$DATA`).
- `$REPO/scripts/benchmark_magi_e2d2_attention.py`: dense-vs-Magi attention correctness/timing microbenchmark.

## Example

```bash
bash $REPO/scripts/train_megatron_e2d2_ar_fineweb.sh
```

For the matched 1B / 100B-token FineWeb-Edu experiments:

```bash
bash $REPO/scripts/train_e2d2_1b_fineweb100b.sh
bash $REPO/scripts/train_gpt_1b_fineweb100b.sh
```

Both scripts use the LLaMA-tokenized `$DATA/fineweb_edu_100b_llama.{bin,idx}` (`DATA_BIN`). The DiffAR run uses 9 encoder layers plus 10 decoder layers (the main 1B configuration); the GPT baseline uses 19 decoder-only layers. The remaining model dimensions, tied embedding setup, padded vocab size, optimizer, batch, and token budget are matched.

## FP8 Training

BF16 remains the default. To enable Megatron/Transformer Engine FP8, set
`TRAIN_DTYPE=fp8` on the launch scripts. The scripts keep `--bf16` for the
high-precision training state and append Megatron FP8 flags such as
`--fp8-format hybrid`, `--fp8-amax-history-len 1024`, and
`--fp8-amax-compute-algo max`.

```bash
TRAIN_DTYPE=fp8 E2D2_ATTENTION_BACKEND=dense \
bash $REPO/scripts/train_megatron_e2d2_ar_fineweb.sh

TRAIN_DTYPE=fp8 E2D2_ATTENTION_BACKEND=flex \
bash $REPO/scripts/train_megatron_e2d2_ar_fineweb.sh
```

For matched 1B experiments:

```bash
TRAIN_DTYPE=fp8 E2D2_ATTENTION_BACKEND=flex \
bash $REPO/scripts/train_e2d2_1b_fineweb100b.sh

TRAIN_DTYPE=fp8 \
bash $REPO/scripts/train_gpt_1b_fineweb100b.sh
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
entrypoint also rejects `--fp8-format ... --e2d2-attention-backend magi`.

For PyTorch FlexAttention, the adapter logs Q/K/V dtype, shape, and stride once
per process group rank 0 by default. Set `E2D2_FLEX_LOG_LAYOUT=0` to disable the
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
bash $REPO/scripts/run_fp8_training_benchmarks.sh
```

This runs dense DiffAR, flex DiffAR, and GPT BF16/FP8 cases with isolated output
directories under `out/fp8_training_benchmarks`. Increase `TRAIN_ITERS` and
keep `LOG_INTERVAL=1` for more stable throughput comparisons.

For JSONL smoke runs, `--data-cache-path` stores tokenized DiffAR JSONL data
as `e2d2_jsonl_tokens_*.npy` plus metadata. Reusing the same
`DATA_CACHE_PATH` avoids repeatedly tokenizing the large sample file.

## MagiAttention Backend

Dense Megatron/TE attention remains the default. To use the optional MagiAttention range backend:

```bash
E2D2_ATTENTION_BACKEND=magi \
MAGI_ROOT=/path/to/MagiAttention \
bash $REPO/scripts/train_megatron_e2d2_ar_fineweb.sh
```

This expects MagiAttention to be installed in `$MAGI_ROOT/.venv-e2d2` and added to `PYTHONPATH` by the launch script. The Magi path currently requires `--attention-dropout 0.0` and is intended for single-GPU/no-context-parallel experiments.

## Released checkpoints (safetensors)

Importing `megatron_e2d2` registers the `safetensors_dist` sharded-load strategy in Megatron-Core
(`hf_checkpoint.install()`), so the released weights (raw Megatron fqns as safetensors shards,
exported by `tools/export_safetensors.py`) load with the stock flags
`--ckpt-format torch_dist --auto-detect-ckpt-format --no-load-optim --no-load-rng`; nothing
changes for `torch_dist` directories. The common state (`args`, `iteration`) is rebuilt from
`diffar_metadata.json` when `common.pt` is absent. Scripts that do not import this package
(`scripts/sample_gpt_megatron.py`) import it for that reason. CPU tests:
`python megatron_e2d2/test_hf_checkpoint.py`.

## Clean Stream Compression

The Megatron frontend supports the following clean-only compression modes:

```bash
--e2d2-clean-compression none|linear|qformer
--e2d2-clean-compression-rate 4
--e2d2-clean-qformer-num-layers 1
```

Only the clean stream is compressed; the noisy stream and decoder stay at token
length, so `ar_prefix` remains compatible.  The compression rate must divide
`--e2d2-diff-block-size` and must not exceed it.  The Q-Former cross-attention
is structurally local: query `i` attends only the `d` clean tokens in its own
compression chunk, avoiding a large sparse `(L/d, L)` attention map.
