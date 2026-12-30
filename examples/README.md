# Examples

## `quickstart_vllm_qwen3_4b.sh` — serve DiffAR v1.2 (Qwen3-4B) on zero-patch `vLLM 0.21.0`

Single-GPU OpenAI-compatible server for `Qwen/Qwen3-4B` + `BellXP/DiffAR-Qwen3-4B-Adapter`
using the zero-patch `vLLM 0.21.0` plugin (`diffar-serve`). Default `MAX_MODEL_LEN` is `10240`
so Qwen3 thinking requests with `max_tokens=4096` do not hit context-limit HTTP 400 errors.

```bash
bash examples/quickstart_vllm_qwen3_4b.sh
# Override preset or pass extra vllm serve flags directly:
PRESET=quality PORT=8001 bash examples/quickstart_vllm_qwen3_4b.sh --max-num-seqs 64
```

| Preset (`PRESET` / `--preset`) | Effective settings |
|---|---|
| `max-speed` | `adaptive_mode=off`, `stride_k=16` |
| `fast` | `adaptive_mode=refresh_head`, `adaptive_tau=0.3` |
| `balanced` *(default)* | `adaptive_mode=refresh_head`, `adaptive_tau=0.2` |
| `quality` | `adaptive_mode=refresh_head`, `adaptive_tau=0.125` |
| `zero-head` | `adaptive_mode=age_entropy`, `adaptive_tau=0.125` |

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `Qwen/Qwen3-4B` | Base Hugging Face model path or repo ID |
| `ADAPTER_PATH` | `BellXP/DiffAR-Qwen3-4B-Adapter` | DiffAR v1.2 adapter directory or HF Hub repo ID |
| `PRESET` | `balanced` | Named serving preset (see table above) |
| `ADAPTIVE_MODE`, `ADAPTIVE_TAU`, `STRIDE_K` | *(from preset)* | Optional explicit overrides for the chosen preset |
| `ADAPTIVE_R_MAX` | `8` | Maximum mid-block refreshes per 16-token block |
| `MAX_MODEL_LEN` | `10240` | Server context length (headroom for Qwen3 thinking mode) |
| `PORT`, `CUDA_VISIBLE_DEVICES` | `8000`, `0` | HTTP port and GPU index |

### Dual-mode chat requests (`enable_thinking=false` / `enable_thinking=true`)

```bash
# Non-thinking (fast direct answer)
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen3-4B",
  "messages": [{"role": "user", "content": "Solve 17 * 23."}],
  "chat_template_kwargs": {"enable_thinking": false},
  "temperature": 0.0,
  "max_tokens": 512
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen/Qwen3-4B",
    messages=[{"role": "user", "content": "Solve 17 * 23."}],
    temperature=0.6,
    top_p=0.95,
    max_tokens=4096,
    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
)
print(resp.choices[0].message.content)
```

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
| `PROMPT`, `MASTER_PORT`, `CUDA_VISIBLE_DEVICES` | `Who are you?`, `6127`, `0` | Prompt text, rendezvous port, and GPU index |

The script ends with three result lines: the number of completions per refresh mode and the HellaSwag
`acc` / `acc_norm` on the 20 examples. Expect about four minutes on one GPU; the 20-example scores are
a smoke check, not the paper numbers.
