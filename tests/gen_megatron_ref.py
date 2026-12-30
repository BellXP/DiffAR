#!/usr/bin/env python3
"""Generate Megatron DiffAR v1.2 golden reference tensors for M0 & M2 parity verification.

Run using the Megatron reference Python environment:
    CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        /zhangjingwei/code/deepseek-v3-local/.venv/bin/python tests/gen_megatron_ref.py \
        --out /tmp/diffar_v12_megatron_ref.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


def _build_prompt_ids(hf_model: str, max_len: int = 1280) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_model)
    base_text = (
        "The history of artificial intelligence began in antiquity, with myths, stories and rumors "
        "of artificial beings endowed with intelligence or consciousness by master craftsmen. "
        "In 1956, the Dartmouth workshop established artificial intelligence as an academic discipline. "
        "Modern large language models combine transformer architectures with efficient inference serving. "
    ) * 64
    ids = tok.encode(base_text, add_special_tokens=False)
    assert len(ids) >= max_len, f"Need at least {max_len} tokens, got {len(ids)}"
    return ids[:max_len]


def _megatron_argv(prog: str, hf_model: str, adapter_dir: str) -> list[str]:
    return [
        prog,
        "--transformer-impl", "transformer_engine",
        "--encoder-num-layers", "31",
        "--decoder-num-layers", "5",
        "--hidden-size", "2560",
        "--ffn-hidden-size", "9728",
        "--num-attention-heads", "32",
        "--group-query-attention",
        "--num-query-groups", "8",
        "--kv-channels", "128",
        "--qk-layernorm",
        "--normalization", "RMSNorm",
        "--norm-epsilon", "1e-6",
        "--swiglu",
        "--disable-bias-linear",
        "--position-embedding-type", "rope",
        "--rotary-base", "1000000",
        "--seq-length", "2048",
        "--max-position-embeddings", "2048",
        "--attention-dropout", "0.0",
        "--hidden-dropout", "0.0",
        "--vocab-size", "151936",
        "--padded-vocab-size", "151936",
        "--make-vocab-size-divisible-by", "64",
        "--diffar-valid-vocab-size", "151669",
        "--diffar-mask-token-id", "151669",
        "--diffar-eod-token-id", "151645",
        "--diffar-block-size", "16",
        "--diffar-decoder-conditioning", "fuse+cs+ar",
        "--diffar-refresh-mode", "block",
        "--diffar-attention-backend", "flex",
        "--diffar-fuse-zero-init",
        "--diffar-no-encoder-final-norm",
        "--diffar-trainable-mask-embedding",
        "--diffar-gated-lora",
        "--diffar-lora-rank", "128",
        "--diffar-lora-alpha", "256.0",
        "--diffar-lora-clean-stream", "off",
        "--bf16",
        "--tensor-model-parallel-size", "1",
        "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", "1",
        "--tokenizer-type", "HuggingFaceTokenizer",
        "--tokenizer-model", hf_model,
        "--trust-remote-code",
        "--diffar-init-from-hf", hf_model,
        "--diffar-load-adapter", adapter_dir,
        "--micro-batch-size", "1",
        "--sample-temperature", "0.0",
        "--sample-top-k", "0",
        "--sample-top-p", "1.0",
        "--sample-use-kv-cache",
        "--sample-use-encoder-kv-cache",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-model", default="/public/hf_models/Qwen3-4B")
    parser.add_argument(
        "--adapter-dir",
        default="/xupeng/exp_runs/diffar/updates/v12_qwen3_31_5/exports/BellXP_DiffAR-Qwen3-4B-Adapter",
    )
    parser.add_argument(
        "--megatron-code",
        default="/xupeng/exp_runs/diffar/updates/v12_qwen3_31_5/code",
    )
    parser.add_argument("--out", default="/tmp/diffar_v12_megatron_ref.pt")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--skip-m2", action="store_true")
    cli = parser.parse_args()

    code_root = Path(cli.megatron_code)
    sys.path.insert(0, str(code_root))
    sys.path.insert(0, str(code_root / "third_party" / "Megatron-LM"))

    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(29811 + (os.getpid() % 1000))
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    prompt_ids = _build_prompt_ids(cli.hf_model, max_len=1280)

    import megatron_diffar.generate as gen_mod
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
    from megatron.training import get_args
    from megatron.training.initialize import initialize_megatron
    from megatron_diffar.data import shift_right_per_block
    from megatron_diffar.masks import (
        make_causal_clean_encoder_flex_attention_mask,
        make_decoder_fuse_cs_ar_flex_attention_mask,
    )

    sys.argv = _megatron_argv("gen_megatron_ref.py", cli.hf_model, cli.adapter_dir)
    initialize_megatron(
        extra_args_provider=gen_mod._add_sampling_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    args.num_layers = int(args.encoder_num_layers) + int(args.decoder_num_layers)
    tokenizer = build_tokenizer(args)
    model = gen_mod._build_model().eval()
    dev = torch.device("cuda", torch.cuda.current_device())
    # Never stop early on EOS and keep eager so _sample_token captures exact step logits
    gen_mod._resolve_stop_eos_token_id = lambda *a, **kw: None
    args.sample_use_cuda_graph = False

    out: dict = {
        "prompt_ids": prompt_ids,
        "m0": {},
        "m2": {},
    }

    with torch.inference_mode():
        # --- M0.1: QKV Gated-LoRA output on layer 0 for de-interleave parity ---
        torch.manual_seed(1234)
        x_probe = torch.randn((4, 1, 2560), dtype=torch.bfloat16, device=dev)
        qkv_mod = model.encoder.layers[0].self_attention.linear_qkv
        # Evaluate Megatron linear_qkv WITH LoRA active (clean_len=0) and WITHOUT LoRA (clean_len=4)
        with model.lora_stream_context(4):
            qkv_clean_meg, _ = qkv_mod(x_probe)
        with model.lora_stream_context(0):
            qkv_noisy_meg, _ = qkv_mod(x_probe)
        qkv_delta_meg = (qkv_noisy_meg - qkv_clean_meg).squeeze(1)  # [4, 6144]
        # De-interleave Megatron [4, 8, 6, 128] -> Q [4, 4096], K [4, 1024], V [4, 1024]
        d4 = qkv_delta_meg.view(4, 8, 6, 128)
        qkv_delta_cont = torch.cat(
            [d4[:, :, :4].reshape(4, 4096), d4[:, :, 4:5].reshape(4, 1024), d4[:, :, 5:6].reshape(4, 1024)],
            dim=-1,
        )
        # Also compute the normalized input that Megatron's TE LayerNormLinear fed to LoRA
        ln_w = qkv_mod.base.layer_norm_weight
        x_normed = torch.nn.functional.rms_norm(x_probe.squeeze(1), (2560,), ln_w, 1e-6)
        out["m0"]["qkv_x_normed"] = x_normed.cpu()
        out["m0"]["qkv_lora_delta_qkv_contiguous"] = qkv_delta_cont.cpu()

        # --- M0.2: Clean-AR logits on Lp=32 ---
        p32 = torch.tensor(prompt_ids[:32], dtype=torch.long, device=dev).unsqueeze(0)
        dec_in = shift_right_per_block(p32, 16, 151669)
        enc_mask = make_causal_clean_encoder_flex_attention_mask(32, 16, 1, device=dev)
        dec_mask = make_decoder_fuse_cs_ar_flex_attention_mask(32, 16, 1, device=dev)
        clean_logits_32 = model(
            clean_input_ids=p32,
            noisy_input_ids=p32,
            decoder_input_ids=dec_in,
            encoder_attention_mask=enc_mask,
            decoder_attention_mask=dec_mask,
            return_clean_stream_logits=True,
            prefix_input_ids=p32,
        )
        out["m0"]["clean_ar_logits_32"] = clean_logits_32[0].cpu()  # [32, 151936]

        # --- M0.3: Step-0 Noisy Encode + Fuse + 5L Decode logits for Lp in {1, 16, 19, 32} ---
        step0_refs = {}
        for lp in (1, 16, 19, 32):
            x_lp = torch.tensor(prompt_ids[:lp], dtype=torch.long, device=dev).unsqueeze(0)
            captured_logits = []
            orig_sample_token = gen_mod._sample_token

            def _capture_sample(logits_in, *a, **kw):
                captured_logits.append(logits_in.detach().float().cpu())
                return orig_sample_token(logits_in, *a, **kw)

            gen_mod._sample_token = _capture_sample
            args.diffar_refresh_stride = 16
            args.sample_max_new_tokens = 1
            try:
                gen_out = gen_mod.generate_stride(model, x_lp, tokenizer, args)
            finally:
                gen_mod._sample_token = orig_sample_token
            step0_refs[lp] = {
                "logits": captured_logits[0][0].to(torch.bfloat16),  # [151936]
                "next_tok": int(gen_out[0, lp].item()),
            }
        out["m0"]["step0"] = step0_refs
        print("[gen_megatron_ref] M0 references generated.")

        # --- M2: Full greedy generation matrix (k in {1,4,8,16} x Lp in {1,15,16,19,31,32,256,1024}) ---
        if not cli.skip_m2:
            ks = (1, 4, 8, 16)
            lps = (1, 15, 16, 19, 31, 32, 256, 1024)
            for k in ks:
                for lp in lps:
                    x_lp = torch.tensor(prompt_ids[:lp], dtype=torch.long, device=dev).unsqueeze(0)
                    top3_vals_list = []
                    top3_ids_list = []
                    full_logits_list = []
                    save_full = (lp == 19 and k == 4) or (lp == 32 and k == 16)
                    orig_sample_token = gen_mod._sample_token

                    def _capture_m2(logits_in, *a, **kw):
                        # logits_in: [1, V]
                        vals, idxs = torch.topk(logits_in[0, :151669].float(), k=3)
                        top3_vals_list.append(vals.cpu())
                        top3_ids_list.append(idxs.cpu())
                        if save_full and len(full_logits_list) < 32:
                            full_logits_list.append(logits_in[0, :151669].to(torch.bfloat16).cpu())
                        return orig_sample_token(logits_in, *a, **kw)

                    gen_mod._sample_token = _capture_m2
                    args.diffar_refresh_stride = k
                    args.sample_max_new_tokens = cli.max_new_tokens
                    try:
                        gen_out = gen_mod.generate_stride(model, x_lp, tokenizer, args)
                    finally:
                        gen_mod._sample_token = orig_sample_token

                    gen_ids = gen_out[0, lp:].tolist()
                    entry = {
                        "gen_ids": gen_ids,
                        "top3_vals": torch.stack(top3_vals_list, dim=0),
                        "top3_ids": torch.stack(top3_ids_list, dim=0),
                    }
                    if save_full:
                        entry["step_logits_32"] = torch.stack(full_logits_list, dim=0)
                    out["m2"][(k, lp)] = entry
                    print(f"[gen_megatron_ref] M2 done: k={k:2d}, Lp={lp:4d}, first5={gen_ids[:5]}")

    out_path = Path(cli.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(out_path))
    print(f"[gen_megatron_ref] Saved golden reference to {out_path}")


if __name__ == "__main__":
    main()
