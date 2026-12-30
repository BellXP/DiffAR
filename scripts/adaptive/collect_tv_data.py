"""Clean, model-agnostic Native-TV training data collector for DiffAR v1.2 refresh heads.

Collects (h_n, h_dec_curr, h_dec_prev, prev_tok, prev_is_null, age, offset, blk_ref,
q_curr_stats, q_prev_stats, tv_j, kl_j, mismatch_j, is_val) shards using pure HuggingFace
Qwen3 + DiffAR adapter weights (no internal paths, parameterized block_size=S).

Example:
  python scripts/adaptive/collect_tv_data.py \
      --model Qwen/Qwen3-4B \
      --adapter-path BellXP/DiffAR-Qwen3-4B-Adapter \
      --manifest data/manifest.jsonl \
      --out-dir data/tv_shards
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def _resolve_local_or_hub(target: str) -> Path:
    p = Path(target)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=target))


def _load_configs(model_dir: Path, adapter_dir: Path) -> dict[str, Any]:
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        hf_cfg = json.load(f)
    adapter_cfg: dict[str, Any] = {}
    ac_path = adapter_dir / "adapter_config.json"
    if ac_path.is_file():
        with ac_path.open("r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)

    enc_layers = int(adapter_cfg.get("encoder_num_layers", hf_cfg["num_hidden_layers"] - 5))
    dec_layers = int(adapter_cfg.get("decoder_num_layers", hf_cfg["num_hidden_layers"] - enc_layers))
    num_heads = int(hf_cfg["num_attention_heads"])
    num_kv_heads = int(hf_cfg.get("num_key_value_heads", num_heads))
    hidden_size = int(hf_cfg["hidden_size"])
    head_dim = int(hf_cfg.get("head_dim", hidden_size // num_heads))
    valid_vocab = int(adapter_cfg.get("valid_vocab_size", hf_cfg["vocab_size"]))
    return {
        "hidden_size": hidden_size,
        "ffn_hidden_size": int(hf_cfg["intermediate_size"]),
        "num_layers": int(hf_cfg["num_hidden_layers"]),
        "encoder_num_layers": enc_layers,
        "decoder_num_layers": dec_layers,
        "num_attention_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": float(hf_cfg.get("rms_norm_eps", 1e-6)),
        "vocab_size": int(hf_cfg["vocab_size"]),
        "valid_vocab_size": valid_vocab,
        "block_size": int(adapter_cfg.get("block_size", 16)),
        "mask_token_id": int(adapter_cfg.get("mask_token_id", valid_vocab)),
        "eod_token_id": int(adapter_cfg.get("eod_token_id", hf_cfg.get("eos_token_id", 151645))),
        "lora_rank": int(adapter_cfg.get("lora_rank", 128)),
        "lora_alpha": float(adapter_cfg.get("lora_alpha", 256.0)),
    }


def compute_tv_kl_mismatch_stats(
    h_full_sel: torch.Tensor,
    h_dec_sel: torch.Tensor,
    lm_head_w: torch.Tensor,
    *,
    valid_vocab_size: int,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked exact fp32 TV(p_full, q_dec), KL(p_full || q_dec), mismatch (uint8), q_stats [N, 3]."""
    n = h_full_sel.shape[0]
    tv_out = torch.empty(n, dtype=torch.float32, device=h_full_sel.device)
    kl_out = torch.empty(n, dtype=torch.float32, device=h_full_sel.device)
    mm_out = torch.empty(n, dtype=torch.uint8, device=h_full_sel.device)
    qs_out = torch.empty((n, 3), dtype=torch.float32, device=h_full_sel.device)
    w_valid = lm_head_w[:valid_vocab_size]
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        p_log = F.linear(h_full_sel[s:e], w_valid).float()
        q_log = F.linear(h_dec_sel[s:e], w_valid).float()
        logp = F.log_softmax(p_log, dim=-1)
        p = logp.exp()
        logq = F.log_softmax(q_log, dim=-1)
        q = logq.exp()
        tv = (0.5 * (p - q).abs().sum(dim=-1)).clamp(0.0, 1.0)
        kl = (p * (logp - logq)).sum(dim=-1).clamp(min=0.0)
        mm = (p_log.argmax(dim=-1) != q_log.argmax(dim=-1)).to(torch.uint8)
        ent = (-(q * logq).sum(dim=-1)).clamp(min=0.0)
        top2 = q.topk(2, dim=-1).values
        tv_out[s:e] = tv
        kl_out[s:e] = kl
        mm_out[s:e] = mm
        qs_out[s:e, 0] = ent
        qs_out[s:e, 1] = top2[:, 0]
        qs_out[s:e, 2] = top2[:, 0] - top2[:, 1]
    return tv_out, kl_out, mm_out, qs_out


def flush_shard(
    out_dir: Path,
    shard_idx: int,
    buffers: dict[str, list[torch.Tensor]],
    meta: dict[str, Any],
) -> Path:
    """Persist one collected tensor shard to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = {k: torch.cat(v, dim=0).contiguous() for k, v in buffers.items()}
    shard_path = out_dir / f"shard_{shard_idx:04d}.pt"
    torch.save(shard, shard_path)
    meta_path = out_dir / f"shard_{shard_idx:04d}.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                **meta,
                "shard_idx": shard_idx,
                "num_rows": int(shard["tv_j"].shape[0]),
            },
            f,
            indent=2,
        )
    for v in buffers.values():
        v.clear()
    return shard_path


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps).to(x.dtype)


def _gated_lora(x: torch.Tensor, ag_w: torch.Tensor, b_w: torch.Tensor, scale2: float) -> torch.Tensor:
    ag = F.linear(x, ag_w)
    a, g = ag.chunk(2, dim=-1)
    return F.linear(a * torch.sigmoid(g), b_w) * scale2


def collect_teacher_forced_tv_shards(
    args: argparse.Namespace,
    model_dir: Path,
    adapter_dir: Path,
    cfg: dict[str, Any],
) -> None:
    """Teacher-forced Native-TV collector over a JSONL manifest of token-ID sequences.

    Each JSONL line must contain: {"tokens": [int, ...], "prompt_len": int, "is_val": 0|1}
    (optional "source": str). Runs in pure HuggingFace PyTorch with zero external dependencies.
    """
    from transformers import AutoModelForCausalLM

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    S = args.block_size if args.block_size is not None else cfg["block_size"]
    enc_l = cfg["encoder_num_layers"]
    dec_l = cfg["decoder_num_layers"]
    n_tot = cfg["num_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_kv_heads"]
    hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    vv = cfg["valid_vocab_size"]
    mask_id = cfg["mask_token_id"]
    eod_id = cfg["eod_token_id"]
    scale2 = 2.0 * float(cfg["lora_alpha"]) / float(cfg["lora_rank"])

    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device=str(device))
    mask_emb = sd["mask_embedding"].to(device=device, dtype=torch.bfloat16)
    null_emb = sd["fuse_null_emb"].to(device=device, dtype=torch.bfloat16)
    fuse_nw = sd["fuse_norm.weight"].to(device=device, dtype=torch.bfloat16)
    fuse_pw = sd["fuse_proj.weight"].to(device=device, dtype=torch.bfloat16)
    embed_w = base.model.embed_tokens.weight
    lm_head_w = base.lm_head.weight

    def _get_lora(li: int, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        pfx = f"layers.{li}.{name}"
        return (
            sd[f"{pfx}.lora_AG"].to(device=device, dtype=torch.bfloat16),
            sd[f"{pfx}.lora_B"].to(device=device, dtype=torch.bfloat16),
        )

    def _attn_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
        if n_kv != n_heads:
            rep = n_heads // n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    @torch.inference_mode()
    def _run_doc(tokens: list[int], prompt_len: int, is_val: int) -> dict[str, torch.Tensor] | None:
        seq_len = min(len(tokens), args.max_seq_len)
        n_full_blks = seq_len // S
        start_blk = max(0, prompt_len // S)
        if n_full_blks <= start_blk:
            return None

        ids = torch.tensor(tokens[: n_full_blks * S], dtype=torch.long, device=device)
        pos = torch.arange(ids.shape[0], dtype=torch.long, device=device).unsqueeze(0)
        x = embed_w[ids].unsqueeze(0)  # [1, T, H]
        rotary = base.model.rotary_emb(x, pos)
        cos, sin = rotary

        # Full causal 36L pass -> clean KV cache per layer + teacher hidden states h_full
        h = x
        k_cache: list[torch.Tensor] = []
        v_cache: list[torch.Tensor] = []
        for li in range(n_tot):
            layer = base.model.layers[li]
            h_in = _rms_norm(h, layer.input_layernorm.weight, eps)
            q = layer.self_attn.q_proj(h_in).view(1, -1, n_heads, hd).transpose(1, 2)
            k = layer.self_attn.k_proj(h_in).view(1, -1, n_kv, hd).transpose(1, 2)
            v = layer.self_attn.v_proj(h_in).view(1, -1, n_kv, hd).transpose(1, 2)
            q = _rms_norm(q, layer.self_attn.q_norm.weight, eps)
            k = _rms_norm(k, layer.self_attn.k_norm.weight, eps)
            q = (q * cos.unsqueeze(1)) + (torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * sin.unsqueeze(1))
            k = (k * cos.unsqueeze(1)) + (torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * sin.unsqueeze(1))
            k_cache.append(k)
            v_cache.append(v)
            ao = _attn_sdpa(q, k, v, causal=True).transpose(1, 2).contiguous().view(1, -1, n_heads * hd)
            h = h + layer.self_attn.o_proj(ao)
            h_m = _rms_norm(h, layer.post_attention_layernorm.weight, eps)
            h = h + layer.mlp(h_m)
        h_full = _rms_norm(h, base.model.norm.weight, eps).squeeze(0)  # [T, H]

        # Sample candidate blocks and run noisy 31L + 5L decoder
        blk_indices = list(range(start_blk, n_full_blks))
        if len(blk_indices) > args.max_blocks_per_doc:
            blk_indices = sorted(rng.choice(blk_indices, size=args.max_blocks_per_doc, replace=False).tolist())

        rows: dict[str, list[torch.Tensor]] = {
            k: []
            for k in (
                "h_n_j", "h_dec_j", "h_dec_prev", "prev_tok", "prev_is_null",
                "age", "offset", "blk_ref", "q_curr_stats", "q_prev_stats",
                "tv_j", "kl_j", "mismatch_j", "is_val",
            )
        }
        for bi in blk_indices:
            bs = bi * S
            # Choose random refresh anchor inside block (0 = full-block stale, >0 = mid-block refresh)
            anchor = int(rng.integers(0, max(1, S - 2)))
            blk_ref = 0 if anchor == 0 else int(rng.integers(1, 4))
            n_ids = tokens[bs : bs + anchor] + [mask_id] * (S - anchor)
            n_ids_t = torch.tensor(n_ids, dtype=torch.long, device=device)
            nx = torch.where((n_ids_t == mask_id).unsqueeze(-1), mask_emb, embed_w[n_ids_t]).unsqueeze(0)
            npos = pos[:, bs : bs + S]
            ncos, nsin = cos[:, bs : bs + S], sin[:, bs : bs + S]
            nh = nx
            for li in range(enc_l):
                layer = base.model.layers[li]
                h_in = _rms_norm(nh, layer.input_layernorm.weight, eps)
                q_ag, q_b = _get_lora(li, "self_attn.qkv_proj")
                qkv_d = _gated_lora(h_in, q_ag, q_b, scale2)
                dq, dk, dv = qkv_d.split([n_heads * hd, n_kv * hd, n_kv * hd], dim=-1)
                q = (layer.self_attn.q_proj(h_in) + dq).view(1, S, n_heads, hd).transpose(1, 2)
                k = (layer.self_attn.k_proj(h_in) + dk).view(1, S, n_kv, hd).transpose(1, 2)
                v = (layer.self_attn.v_proj(h_in) + dv).view(1, S, n_kv, hd).transpose(1, 2)
                q = _rms_norm(q, layer.self_attn.q_norm.weight, eps)
                k = _rms_norm(k, layer.self_attn.k_norm.weight, eps)
                q = (q * ncos.unsqueeze(1)) + (torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * nsin.unsqueeze(1))
                k = (k * ncos.unsqueeze(1)) + (torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * nsin.unsqueeze(1))
                kt = torch.cat([k_cache[li][:, :, :bs], k], dim=2)
                vt = torch.cat([v_cache[li][:, :, :bs], v], dim=2)
                ao = _attn_sdpa(q, kt, vt, causal=False).transpose(1, 2).contiguous().view(1, S, n_heads * hd)
                o_ag, o_b = _get_lora(li, "self_attn.o_proj")
                nh = nh + layer.self_attn.o_proj(ao) + _gated_lora(ao, o_ag, o_b, scale2)
                h_m = _rms_norm(nh, layer.post_attention_layernorm.weight, eps)
                gu_ag, gu_b = _get_lora(li, "mlp.gate_up_proj")
                dn_ag, dn_b = _get_lora(li, "mlp.down_proj")
                gu = torch.cat([layer.mlp.gate_proj(h_m), layer.mlp.up_proj(h_m)], dim=-1) + _gated_lora(h_m, gu_ag, gu_b, scale2)
                g_p, u_p = gu.chunk(2, dim=-1)
                act = layer.mlp.act_fn(g_p) * u_p
                nh = nh + layer.mlp.down_proj(act) + _gated_lora(act, dn_ag, dn_b, scale2)
            h_n = nh.squeeze(0)  # [S, H]

            # Fuse + 5L causal decoder over block
            pt_list = [0 if (bs + o == 0) else tokens[bs + o - 1] for o in range(S)]
            pn_list = [True if (bs + o == 0) else (tokens[bs + o - 1] == eod_id) for o in range(S)]
            pt_t = torch.tensor(pt_list, dtype=torch.long, device=device)
            pn_t = torch.tensor(pn_list, dtype=torch.bool, device=device)
            pe = torch.where(pn_t.unsqueeze(-1), null_emb, embed_w[pt_t])
            u_f = h_n + F.linear(_rms_norm(pe, fuse_nw, eps), fuse_pw)
            dh = u_f.unsqueeze(0)
            for li in range(enc_l, n_tot):
                layer = base.model.layers[li]
                h_in = _rms_norm(dh, layer.input_layernorm.weight, eps)
                q_ag, q_b = _get_lora(li, "self_attn.qkv_proj")
                dq, dk, dv = _gated_lora(h_in, q_ag, q_b, scale2).split([n_heads * hd, n_kv * hd, n_kv * hd], dim=-1)
                q = (layer.self_attn.q_proj(h_in) + dq).view(1, S, n_heads, hd).transpose(1, 2)
                k = (layer.self_attn.k_proj(h_in) + dk).view(1, S, n_kv, hd).transpose(1, 2)
                v = (layer.self_attn.v_proj(h_in) + dv).view(1, S, n_kv, hd).transpose(1, 2)
                q = _rms_norm(q, layer.self_attn.q_norm.weight, eps)
                k = _rms_norm(k, layer.self_attn.k_norm.weight, eps)
                q = (q * ncos.unsqueeze(1)) + (torch.cat([-q[..., hd // 2 :], q[..., : hd // 2]], dim=-1) * nsin.unsqueeze(1))
                k = (k * ncos.unsqueeze(1)) + (torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1) * nsin.unsqueeze(1))
                kt = torch.cat([k_cache[li][:, :, :bs], k], dim=2)
                vt = torch.cat([v_cache[li][:, :, :bs], v], dim=2)
                if bs > 0:
                    mask = torch.ones((S, bs + S), dtype=torch.bool, device=device)
                    mask[:, bs:] = torch.tril(torch.ones((S, S), dtype=torch.bool, device=device))
                    ao = F.scaled_dot_product_attention(
                        q,
                        kt.repeat_interleave(n_heads // n_kv, dim=1) if n_kv != n_heads else kt,
                        vt.repeat_interleave(n_heads // n_kv, dim=1) if n_kv != n_heads else vt,
                        attn_mask=mask,
                    )
                else:
                    ao = _attn_sdpa(q, kt, vt, causal=True)
                ao = ao.transpose(1, 2).contiguous().view(1, S, n_heads * hd)
                o_ag, o_b = _get_lora(li, "self_attn.o_proj")
                dh = dh + layer.self_attn.o_proj(ao) + _gated_lora(ao, o_ag, o_b, scale2)
                h_m = _rms_norm(dh, layer.post_attention_layernorm.weight, eps)
                gu_ag, gu_b = _get_lora(li, "mlp.gate_up_proj")
                dn_ag, dn_b = _get_lora(li, "mlp.down_proj")
                gu = torch.cat([layer.mlp.gate_proj(h_m), layer.mlp.up_proj(h_m)], dim=-1) + _gated_lora(h_m, gu_ag, gu_b, scale2)
                g_p, u_p = gu.chunk(2, dim=-1)
                act = layer.mlp.act_fn(g_p) * u_p
                dh = dh + layer.mlp.down_proj(act) + _gated_lora(act, dn_ag, dn_b, scale2)
            h_dec = _rms_norm(dh, base.model.norm.weight, eps).squeeze(0)  # [S, H]

            tv, kl, mm, qs = compute_tv_kl_mismatch_stats(
                h_full[bs : bs + S], h_dec, lm_head_w, valid_vocab_size=vv
            )
            offs = list(range(anchor + 1, S))
            if not offs:
                continue
            idx_t = torch.tensor(offs, dtype=torch.long, device=device)
            prev_idx_t = idx_t - 1
            rows["h_n_j"].append(h_n[idx_t].cpu())
            rows["h_dec_j"].append(h_dec[idx_t].cpu())
            rows["h_dec_prev"].append(h_dec[prev_idx_t].cpu())
            rows["prev_tok"].append(pt_t[idx_t].cpu())
            rows["prev_is_null"].append(pn_t[idx_t].to(torch.uint8).cpu())
            rows["age"].append((idx_t - anchor).to(torch.uint8).cpu())
            rows["offset"].append(idx_t.to(torch.uint8).cpu())
            rows["blk_ref"].append(torch.full((len(offs),), blk_ref, dtype=torch.uint8))
            rows["q_curr_stats"].append(qs[idx_t].cpu())
            rows["q_prev_stats"].append(qs[prev_idx_t].cpu())
            rows["tv_j"].append(tv[idx_t].cpu())
            rows["kl_j"].append(kl[idx_t].cpu())
            rows["mismatch_j"].append(mm[idx_t].cpu())
            rows["is_val"].append(torch.full((len(offs),), is_val, dtype=torch.uint8))

        if not rows["tv_j"]:
            return None
        return {k: torch.cat(v, dim=0) for k, v in rows.items()}

    out_dir = Path(args.out_dir)
    buffers: dict[str, list[torch.Tensor]] = {
        k: []
        for k in (
            "h_n_j", "h_dec_j", "h_dec_prev", "prev_tok", "prev_is_null",
            "age", "offset", "blk_ref", "q_curr_stats", "q_prev_stats",
            "tv_j", "kl_j", "mismatch_j", "is_val",
        )
    }
    shard_idx = 0
    total_rows = 0
    t0 = time.time()
    meta = {
        "model": str(args.model),
        "adapter_path": str(args.adapter_path),
        "block_size": S,
        "hidden_size": cfg["hidden_size"],
        "valid_vocab_size": vv,
    }
    with Path(args.manifest).open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if args.max_docs and line_idx >= args.max_docs:
                break
            rec = json.loads(line)
            res = _run_doc(rec["tokens"], int(rec.get("prompt_len", 0)), int(rec.get("is_val", 0)))
            if res is None:
                continue
            for k, v in res.items():
                buffers[k].append(v)
            total_rows += int(res["tv_j"].shape[0])
            if sum(t.shape[0] for t in buffers["tv_j"]) >= args.shard_rows:
                p = flush_shard(out_dir, shard_idx, buffers, meta)
                print(f"[collect] wrote {p} (cum_rows={total_rows:,}, elapsed={time.time()-t0:.1f}s)", flush=True)
                shard_idx += 1

    if buffers["tv_j"]:
        p = flush_shard(out_dir, shard_idx, buffers, meta)
        print(f"[collect] wrote {p} (cum_rows={total_rows:,}, elapsed={time.time()-t0:.1f}s)", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Model-agnostic Native-TV data collector for DiffAR adaptive refresh heads."
    )
    ap.add_argument("--model", required=True, help="HF base model path or repo ID (e.g. Qwen/Qwen3-4B)")
    ap.add_argument("--adapter-path", required=True, help="DiffAR adapter directory or HF Hub repo ID")
    ap.add_argument("--manifest", required=True, help="JSONL manifest with {'tokens', 'prompt_len', 'is_val'}")
    ap.add_argument("--out-dir", required=True, help="Output directory for shard_*.pt files")
    ap.add_argument("--block-size", type=int, default=None, help="Override block_size (default: from adapter_config.json)")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--max-blocks-per-doc", type=int, default=8)
    ap.add_argument("--max-docs", type=int, default=0, help="Limit number of docs (0 = all)")
    ap.add_argument("--shard-rows", type=int, default=100_000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=2026)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    model_dir = _resolve_local_or_hub(args.model)
    adapter_dir = _resolve_local_or_hub(args.adapter_path)
    cfg = _load_configs(model_dir, adapter_dir)
    collect_teacher_forced_tv_shards(args, model_dir, adapter_dir, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
