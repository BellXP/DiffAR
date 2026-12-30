# DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

<p align="center">
  <a href="https://arxiv.org/abs/2612.30417"><img src="https://img.shields.io/badge/arXiv-2612.30417-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/BellXP/DiffAR-Qwen3-4B-Adapter"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20v1.2-Qwen3--4B%20Adapter-blue.svg" alt="HF v1.2 Qwen3-4B Adapter"></a>
  <a href="https://huggingface.co/BellXP/DiffAR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20v1.0%20%26%20v1.1-Checkpoints-orange.svg" alt="HF v1.0 & v1.1 Checkpoints"></a>
  <a href="https://huggingface.co/collections/BellXP/diffar-6b28a4a224f388f487232ed1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Collection-DiffAR-yellow.svg" alt="HF Collection"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

DiffAR separates parallel masked-block encoding (`E` bidirectional layers) from exact sequential token emission (`D` strictly causal layers) inside a single transformer stack.
One checkpoint spans a test-time speed–quality frontier over block size `S` via fixed encoder refresh strides `k ∈ {1, ..., S}` or adaptive mid-block refresh.
It trains from scratch at 1B–16B scale and retrofits frozen pretrained models like `Qwen/Qwen3-4B` for zero-patch `vLLM 0.21.0` serving.

<p align="center">
  <a href="#releases--model-zoo">Model Zoo</a> ·
  <a href="#quickstart-qwen3-4b-on-zero-patch-vllm-0210">Quickstart</a> ·
  <a href="#v12-headline-results-qwen3-4b-315-s16">v1.2 Results</a> ·
  <a href="#v10--v11-pretraining--thin-decoder-highlights">v1.0 & v1.1 Highlights</a> ·
  <a href="#checkpoints-index">Checkpoints</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Releases & Model Zoo

| Release | Scope | Key Highlights | Links |
|---|---|---|---|
| **v1.2** | `Qwen3-4B` (31/5 retrofit, S=16) | 615.5 MiB adapter + 1.48 MiB TV refresh head, zero-patch `vLLM 0.21.0`, up to 2.71× Decode / 2.35× E2E | [Technical Report](docs/qwen3_retrofit_31_5.md) · [Adapter](https://huggingface.co/BellXP/DiffAR-Qwen3-4B-Adapter) · [Dataset](https://huggingface.co/datasets/BellXP/DiffAR-Qwen3-4B-OnPolicy-DualMode) |
| **v1.1** | 1B (14/5 dense, S=128) | 2-stream residual-fused decoder (`fuse+cs+ar`), 5.25× over GPT-1B at batch size 1 | [Technical Report](docs/fuse_decoder_14_5.md) · [Checkpoint](https://huggingface.co/BellXP/DiffAR/tree/main/1B-diffar-14-5-fuse) |
| **v1.0** | 1B (9/10, S=128) & 16B (13/14 MLA+MoE, S=64) | Public arXiv baseline (`prefix+cs+ar`); 1B 1.97× at parity, 16B +2.66 midtrain avg | [arXiv:2612.30417](https://arxiv.org/abs/2612.30417) · [Checkpoints](https://huggingface.co/BellXP/DiffAR) |

---

## Quickstart (`Qwen3-4B` on Zero-Patch `vLLM 0.21.0`)

Install `vLLM 0.21.0` and the lightweight `diffar_vllm` plugin directly without cloning:

```bash
pip install "vllm==0.21.0" safetensors huggingface_hub
pip install --no-deps "git+https://github.com/BellXP/DiffAR.git@v1.2"

diffar-serve --model Qwen/Qwen3-4B --adapter-path BellXP/DiffAR-Qwen3-4B-Adapter --preset balanced --generation-config vllm --port 8000
```

`diffar-serve` auto-discovers `refresh_head.safetensors`, enables bounded-delay coalescing (`H_ref=3`), and injects the mandatory vLLM flags (block size 16, no prefix caching, no chunked prefill, no cascade attention, no async scheduling, eager mode). Passing `--generation-config vllm` prevents `Qwen/Qwen3-4B`'s stochastic `generation_config.json` defaults (`temperature=0.6`, `top_k=20`, `top_p=0.95`) from overriding greedy requests.

| Preset (`--preset`) | Adaptive Mode | Effective Setting | Intended Use |
|---|---|---|---|
| `max-speed` | `off` | Fixed stride `k=16` (6.94 layers/tok) | Peak throughput without a refresh head |
| `fast` | `refresh_head` | Native-TV head, `τ=0.3` | Fast adaptive serving |
| `balanced` | `refresh_head` | Native-TV head, `τ=0.2` | Default speed–quality balance |
| `quality` | `refresh_head` | Native-TV head, `τ=0.125` | Matches or exceeds Clean-AR math accuracy |
| `zero-head` | `age_entropy` | Entropy trigger, `τ=0.125` | Drop-in adaptive recovery, zero extra weights |

<details>
<summary>OpenAI Python & curl dual-mode client snippets (<code>enable_thinking</code>)</summary>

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

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen3-4B",
  "messages": [{"role": "user", "content": "Solve 17 * 23."}],
  "chat_template_kwargs": {"enable_thinking": false},
  "temperature": 0.0,
  "max_tokens": 512
}'
```

*Start the server with `--generation-config vllm` so omitted sampling parameters default to standard vLLM behavior rather than Qwen3's bundled stochastic config.*

</details>

---

## `v1.2` Headline Results (`Qwen3-4B`, 31/5, S=16)

<p align="center">
  <img src="assets/quality_vs_compute_3bench.png" alt="DiffAR v1.2 Quality vs Compute Across HumanEval, GSM8K, and MATH-500" width="100%">
</p>

<p align="center">
  <img src="assets/vllm_3axis_scaling.png" alt="DiffAR v1.2 Orthogonal 3-Axis vLLM 0.21.0 Systems Scaling" width="100%">
</p>

### Standard Mode (`no_thinking`) Summary

| Policy | HumanEval (%) | GSM8K (%) | MATH-500 (%) | Mean Layers/tok |
|---|---:|---:|---:|---:|
| Clean-AR (36 layers) | 81.10 | 90.67 | 68.20 | 36.00 |
| Fixed stride `k=1` | 82.32 | 90.07 | 70.00 | 36.00 |
| Fixed stride `k=4` | 72.56 | 89.84 | 66.60 | 12.75 |
| Fixed stride `k=8` | 62.20 | 86.66 | 62.60 | 8.88 |
| Fixed stride `k=16` (`max-speed`) | 42.68 | 79.98 | 49.60 | 6.94 |
| `age_entropy` `τ=0.125` (`zero-head`) | 78.05 | 89.76 | 68.80 | 10.55 |
| TV Head `τ=0.3` (`fast`) | 68.90 | 86.43 | 60.60 | 7.95 |
| TV Head `τ=0.2` (`balanced`) | 68.90 | 88.32 | 65.40 | 8.71 |
| TV Head `τ=0.125` (`quality`) | 75.00 | 89.99 | 69.80 | 9.75 |

In orthogonal single-GPU `vLLM 0.21.0` sweeps (0 competing tenants, identical engine flags), DiffAR `k=16` reaches **2.38–2.50× Decode / 2.37–2.43× E2E** at `B=1`, peaks at **2.71× Decode / 2.25× E2E** (`B=16, Lp=8192, Lr=2048`), achieves **2.47× Decode / 2.35× E2E** (`B=16, Lp=4096, Lr=4096`), and sustains **2.03× Decode / 1.80× E2E** at `B=64, Lp=4096`. Full dual-mode (`no_thinking` & `thinking @ 4096`), validation NLL, OOD stability, 3-axis systems tables, KL-vs-TV theory, and figure reproduction live in [`docs/qwen3_retrofit_31_5.md`](docs/qwen3_retrofit_31_5.md).

<details>
<summary>Train a 1.5 MiB Refresh Head for Your Own Model</summary>

```bash
# 1. Collect exact fp32 Total Variation targets on any model/adapter
python scripts/adaptive/collect_tv_data.py \
  --model Qwen/Qwen3-4B --adapter-path BellXP/DiffAR-Qwen3-4B-Adapter \
  --manifest data/manifest.jsonl --out-dir data/tv_shards

# 2. Train and export drop-in refresh_head.safetensors + refresh_head_config.json
python scripts/adaptive/train_refresh_head.py \
  --model Qwen/Qwen3-4B --adapter-path BellXP/DiffAR-Qwen3-4B-Adapter \
  --shard-dir data/tv_shards --out-dir checkpoints/my_refresh_head
```

Uses `torch`, `safetensors`, and `numpy` only.

</details>

---

## `v1.0` & `v1.1` Pretraining & Thin-Decoder Highlights

<p align="center">
  <img src="assets/fig_paradigm.png" alt="DiffAR Paradigm Overview" width="100%">
</p>

### 1B Dense Models (100B FineWeb-Edu, `S=128`, Greedy `B=1`)

| Model | Conditioning | Split | Stride `k` | Six-Task Avg. (%) | `B=1` tok/s | Speedup vs. GPT-1B |
|---|---|---|---:|---:|---:|---:|
| GPT-1B (AR baseline) | Causal AR | 19L | AR | 51.79 | 41.51 | 1.00× |
| `1B-diffar` (`v1.0`) | `prefix+cs+ar` | 9/10 | 128 | 51.74 | 81.78 | 1.97× |
| `1B-diffar` (`v1.0`) | `prefix+cs+ar` | 9/10 | 1 | 53.48 | 43.31 | 1.05× |
| `1B-diffar-14-5-fuse` (`v1.1`) | `fuse+cs+ar` | 14/5 | 128 | 49.21 | 219.08 | 5.25× |
| `1B-diffar-14-5-fuse` (`v1.1`) | `fuse+cs+ar` | 14/5 | 1 | 51.91 | 47.32 | 1.13× |

*`1B-diffar` (`k=1`) throughput comes from the paired 4-GPU stride suite; `1B-diffar-14-5-fuse` speedups are measured against matched idle-GPU GPT-1B (`41.73 tok/s`). Full thin-decoder report: [`docs/fuse_decoder_14_5.md`](docs/fuse_decoder_14_5.md).*

### 16B MLA+MoE Equal-Token Comparison (1.2T Dolma3 + 83.9B Dolmino, `S=64`)

| Stage | Model | Stride `k` | Six-Task Avg. | MMLU (0-shot) | GSM8K (8-shot) | MBPP (3-shot) |
|---|---|---:|---:|---:|---:|---:|
| Pretrain (1.2T) | AR-16B | AR | 66.62 | 56.66 | 31.24 | 39.00 |
| Pretrain (1.2T) | DiffAR-16B | 1 | 68.04 | 54.82 | 36.77 | 43.00 |
| Midtrain (+83.9B) | AR-16B | AR | 68.52 | 62.18 | 63.76 | 47.80 |
| Midtrain (+83.9B) | DiffAR-16B | 1 | 71.18 | 62.14 | 68.84 | 49.40 |
| Midtrain (+83.9B) | DiffAR-16B | 64 | 68.51 | 62.14 | 49.20 | 38.60 |

---

## Checkpoints Index

All 8 Megatron checkpoints live in [BellXP/DiffAR](https://huggingface.co/BellXP/DiffAR) and the `v1.2` Qwen3-4B adapter and dataset in the [DiffAR Collection](https://huggingface.co/collections/BellXP/diffar-6b28a4a224f388f487232ed1):

| Release | Repository / Directory | Description | Split / Block | Training Tokens | Size |
|---|---|---|---|---|---:|
| `v1.0` | `BellXP/DiffAR/1B-diffar` | DiffAR-1B (`prefix+cs+ar`, 2:1) | 9/10, S=128 | 100B FineWeb-Edu | 2.05 GB |
| `v1.0` | `BellXP/DiffAR/1B-gpt` | GPT-1B AR baseline | 19L causal | 100B FineWeb-Edu | 2.05 GB |
| `v1.0` | `BellXP/DiffAR/16B-diffar-pretrain` | DiffAR-16B MLA+MoE (64 experts) | 13/14, S=64 | 1.2T Dolma3 | 32.16 GB |
| `v1.0` | `BellXP/DiffAR/16B-diffar-midtrain` | DiffAR-16B midtrained | 13/14, S=64 | +83.9B Dolmino | 32.16 GB |
| `v1.0` | `BellXP/DiffAR/16B-ar-pretrain` | AR-16B baseline | 27L MLA+MoE | 1.2T Dolma3 | 31.63 GB |
| `v1.0` | `BellXP/DiffAR/16B-ar-midtrain` | AR-16B midtrained | 27L MLA+MoE | +83.9B Dolmino | 31.63 GB |
| `v1.1` | `BellXP/DiffAR/1B-diffar-14-5-fuse` | DiffAR-1B (`fuse+cs+ar`, 1:1) | 14/5, S=128 | 100B FineWeb-Edu | 2.06 GB |
| `v1.1` | `BellXP/DiffAR/1B-diffar-14-5-prefix` | DiffAR-1B (`prefix+cs+ar`, 1:1 control) | 14/5, S=128 | 100B FineWeb-Edu | 2.05 GB |
| `v1.2` | `BellXP/DiffAR-Qwen3-4B-Adapter` | Qwen3-4B adapter + TV refresh head | 31/5, S=16 | 62.91B total | 617.0 MiB |
| `v1.2` | `BellXP/DiffAR-Qwen3-4B-OnPolicy-DualMode` | Deduplicated dual-mode rollouts | 5.63M rows | 12.36B unique | 9.86 GB |

---

## Repository Layout & Megatron Installation

| Path | Content |
|---|---|
| `diffar_vllm/` | Zero-patch `vLLM 0.21.0` plugin, CLI (`diffar-serve`), CUDAGraph capture, and Triton kernels |
| `megatron_diffar/` | Core DiffAR model, attention masks, LoRA retrofit, safetensors backend, and evaluators |
| `scripts/adaptive/` | Model-agnostic TV refresh-head data collector and trainer |
| `examples/` | `quickstart_vllm_qwen3_4b.sh`, `quickstart_v12_qwen3_4b.sh`, and `quickstart_1b.sh` |
| `assets/` | Figures plus standalone `figure_data_v12.json` for reproducing v1.2 plots |
| `tools/` | `ridge_lens.py`, `plot_quality_vs_compute_3bench.py`, `plot_vllm_3axis_scaling.py`, exporters |
| `docs/` | `qwen3_retrofit_31_5.md` and `fuse_decoder_14_5.md` |
| `third_party/` | Vendored Megatron-LM (`0.16.0rc0`) and Emerging-Optimizers (Muon) |

<details>
<summary>Megatron-LM environment (for 1B/16B training & evaluation)</summary>

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --prefer-binary torch==2.10.0 wheel ninja pybind11 packaging setuptools einops
NVTE_FRAMEWORK=pytorch pip install --prefer-binary --no-build-isolation "transformer-engine[pytorch]==2.12.0"
pip install --prefer-binary lm-eval==0.4.11 safetensors transformers huggingface_hub sentencepiece pyyaml protobuf
export PYTHONPATH=$(pwd)/third_party/Megatron-LM:$(pwd):$PYTHONPATH
bash examples/quickstart_1b.sh
```

</details>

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

MIT License; see [LICENSE](LICENSE). Vendored dependencies (`third_party/`): Megatron-LM (BSD-3-Clause), Emerging-Optimizers (Apache-2.0). Runtime packages retain their respective upstream licenses.
