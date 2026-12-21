# Examples

## `quickstart_1b.sh` — load, sample and evaluate the released DiffAR 1B checkpoint

One GPU, the environment of README "Installation" (`VENV_ROOT`) and the LLaMA-1 tokenizer snapshot.
From the repository root:

```bash
VENV_ROOT=/path/to/venv HF_HOME=/path/to/hf-cache bash examples/quickstart_1b.sh
```

Steps, each printed before it runs:

1. **Checkpoint.** `CKPT_DIR` if set; else the local copy `$HF_HOME/diffar/1B-diffar`; else
   `huggingface_hub.snapshot_download(repo_id="BellXP/DiffAR", allow_patterns=["1B-diffar/*"])`
   into `$HF_HOME/diffar/`. With `HF_HUB_OFFLINE=1` and no local copy the script stops.
2. **Sampling** with `torchrun -m megatron_diffar.generate` (README "1B inference" flags): two greedy
   completions of `PROMPT` (default `Who are you?`), 64 new tokens, once with
   `--diffar-refresh-mode block` and once with `--diffar-refresh-mode token`.
3. **lm-eval** through `scripts/eval/eval_diffar_1b_fineweb100b_lm_eval.sh` (`DP_SIZE=1`): HellaSwag,
   0-shot, `LM_EVAL_LIMIT=20`, `--diffar-ctf-step 1` (token refresh).

| Variable | Default | Meaning |
|---|---|---|
| `CKPT_DIR` | see step 1 | directory of the released `1B-diffar` checkpoint |
| `VENV_ROOT` | required | Python environment (`bin/python`) |
| `HF_HOME` | required | Hugging Face cache; tokenizer is taken from `hub/models--huggyllama--llama-7b` |
| `TOKENIZER_MODEL` | hub snapshot, else `huggyllama/llama-7b` | tokenizer path or id |
| `REPO` | parent of this directory | repository checkout |
| `OUT_DIR` | `$REPO/out/quickstart_1b` | samples (`samples_<mode>.json`) and lm-eval results |
| `PROMPT`, `MASTER_PORT`, `CUDA_VISIBLE_DEVICES` | `Who are you?`, `6127`, `0` | |

The script ends with three result lines: the number of completions per refresh mode and the HellaSwag
`acc` / `acc_norm` on the 20 examples. Expect about four minutes on one GPU; the 20-example scores are
a smoke check, not the paper numbers.
