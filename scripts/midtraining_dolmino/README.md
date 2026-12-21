# Dolmino Midtraining Scripts

Utilities for DeepSeek-V2-Lite midtraining on
`allenai/dolma3_dolmino_mix-100B-1125`.

Supported model paths:

- **Baseline AR** (`MODEL=ar`): initialized from `PRETRAIN_CHECKPOINT_DIR`, e.g. the released
  `16B-ar-pretrain` checkpoint on Hugging Face
- **DiffAR** (`MODEL=diffar`): initialized from `PRETRAIN_CHECKPOINT_DIR`, e.g. the released
  `16B-diffar-pretrain` checkpoint on Hugging Face

## Set before running

All scripts read their paths from the environment and fail fast (`Set VAR …`) when one is missing:
`PROJECT_ROOT`, `MEGATRON_PATH` (or `MEGATRON_ROOT`), `VENV_PATH` (or `VENV_ROOT`), `DEEPSEEK_HF_CACHE`
(or `HF_HOME`) for the DeepSeek-V3 tokenizer, `DEEPSEEK_ROOT` and `DATA_CACHE_PATH` (validation
entry point and 16B launchers), and for `prepare_dolmino_megatron_data.sh` `DATA_ROOT`, `RAW_ZST_DIR`,
`RAW_JSONL_DIR`. The environment variables are listed in the Quickstart section of the top-level
`README.md`.

## Workflow

1. Profile document lengths with the exact DeepSeek-V3 tokenizer:

```bash
python scripts/midtraining_dolmino/profile_dolmino_lengths.py \
  --max-documents 100000 \
  --output-json out/dolmino_length_profile_100k.json
```

2. Download raw HF `.jsonl.zst` shards, export JSONL, and convert to Megatron indexed shards:

```bash
bash scripts/midtraining_dolmino/prepare_dolmino_megatron_data.sh
```

Use `MAX_DOCUMENTS` for a sampled conversion smoke test, or leave it at `0` for
the full dataset. By default the wrapper downloads `ingredient1` shards to
`RAW_ZST_DIR`, exports JSONL to `RAW_JSONL_DIR`, and writes `token_count.json`
under `DATA_ROOT`. Set `SKIP_DOWNLOAD=1` to reuse an existing raw download.

3. Dry-run the midtraining launcher (baseline AR by default):

```bash
MODEL=ar MODE=dryrun bash scripts/midtraining_dolmino/run_midtraining_validation.sh
```

4. Run the managed smoke and pilot stages after verifying `PRETRAIN_CHECKPOINT_DIR`,
`DATA_ROOT`, tokenizer, token budget, LR schedule, and checkpoint iteration:

```bash
MODEL=ar MODE=smoke bash scripts/midtraining_dolmino/run_midtraining_validation.sh
MODEL=ar MODE=pilot bash scripts/midtraining_dolmino/run_midtraining_validation.sh
```

For DiffAR (Prefix+CS+AR) midtraining, set `MODEL=diffar`.

## Files

- `profile_dolmino_lengths.py`: profiles token length percentiles and token mass
  above context thresholds.
- `export_dolmino_hf_jsonl.py`: streams HF rows into sharded JSONL.
- `download_dolmino_zst.py`: downloads raw Dolmino `.jsonl.zst` shards locally.
- `prepare_dolmino_megatron_data.sh`: exports, preprocesses with Megatron, and
  counts indexed tokens.
- `count_megatron_indexed_tokens.py`: summarizes token/document counts for
  Megatron indexed prefixes.
- `train_ar_muon_deepseek_v2_lite_alltoall_dolmino_midtrain_multinode.sh`:
  baseline AR Dolmino midtraining launcher (Megatron `pretrain_gpt.py`).
- `train_diffar_muon_deepseek_v2_lite_alltoall_dolmino_midtrain_multinode.sh`:
  DiffAR (Prefix+CS+AR) Dolmino midtraining launcher with explicit pretrain-init and resume
  modes.
- `run_midtraining_validation.sh`: managed dry-run, smoke, and pilot launcher
  (`MODEL=ar` or `MODEL=diffar`).
