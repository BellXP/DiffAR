"""Clean, model-agnostic, zero-extra-dep trainer for DiffAR Native-TV refresh heads.

Exports drop-in auto-discoverable artifacts:
  - <out_dir>/refresh_head.safetensors
  - <out_dir>/refresh_head_config.json  (includes default_tau=0.2, default_policy='geom', block_size=S)

Dependencies: torch, safetensors, numpy ONLY (NO scipy / scikit-learn required!).

Example:
  python scripts/adaptive/train_refresh_head.py \
      --model Qwen/Qwen3-4B \
      --adapter-path BellXP/DiffAR-Qwen3-4B-Adapter \
      --shard-dir data/tv_shards \
      --out-dir checkpoints/my_refresh_head
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffar_vllm.refresh_head import (
    DEFAULT_REFRESH_POLICY,
    DEFAULT_REFRESH_R_MAX,
    DEFAULT_REFRESH_TAU,
    DiffARRefreshHeadTV,
    tv_trigger_score,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _resolve_local_or_hub(target: str) -> Path:
    p = Path(target)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=target))


def _load_model_dims(model_dir: Path, adapter_dir: Path) -> dict[str, Any]:
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        hf_cfg = json.load(f)
    adapter_cfg: dict[str, Any] = {}
    ac_path = adapter_dir / "adapter_config.json"
    if ac_path.is_file():
        with ac_path.open("r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
    valid_vocab = int(adapter_cfg.get("valid_vocab_size", hf_cfg["vocab_size"]))
    return {
        "hidden_size": int(hf_cfg["hidden_size"]),
        "vocab_size": int(hf_cfg["vocab_size"]),
        "valid_vocab_size": valid_vocab,
        "block_size": int(adapter_cfg.get("block_size", 16)),
        "mask_token_id": int(adapter_cfg.get("mask_token_id", valid_vocab)),
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Average-tie ranks in pure NumPy (matches scipy.stats.rankdata(method='average'))."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = x.shape[0]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_corr_np(x: np.ndarray, y: np.ndarray) -> float:
    """Pure NumPy Spearman rank correlation (no scipy required)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else float("nan")


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC in pure NumPy (no sklearn required)."""
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(yt.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(ys)
    sum_pos_ranks = float(ranks[yt == 1].sum())
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-safe Average Precision in pure NumPy (matches sklearn.metrics.average_precision_score)."""
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(yt.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    distinct_indices = np.where(np.diff(ys_s) != 0)[0]
    threshold_idxs = np.r_[distinct_indices, yt_s.size - 1]
    tps = np.cumsum(yt_s, dtype=np.float64)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps
    prec = tps / (tps + fps)
    rec = tps / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def compute_tv_metrics(sc: np.ndarray, tv: np.ndarray, kl: np.ndarray, mm: np.ndarray) -> dict[str, float]:
    if len(tv) < 50:
        return {
            "n": int(len(tv)),
            "spearman_tv": float("nan"),
            "auroc_tv_05": float("nan"),
            "ap_tv_05": float("nan"),
            "ap_kl_075": float("nan"),
            "ap_mm": float("nan"),
        }
    yt = (tv > 0.5).astype(np.int8)
    yk = (kl > 0.75).astype(np.int8)
    ym = (mm > 0).astype(np.int8)
    return {
        "n": int(len(tv)),
        "spearman_tv": round(spearman_corr_np(sc, tv), 4),
        "auroc_tv_05": round(roc_auc_score_np(yt, sc), 4),
        "ap_tv_05": round(average_precision_np(yt, sc), 4),
        "ap_kl_075": round(average_precision_np(yk, sc), 4),
        "ap_mm": round(average_precision_np(ym, sc), 4),
    }


def load_frozen_embs(
    model_dir: Path,
    adapter_dir: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load frozen token embedding table + adapter mask_embedding & fuse_null_emb."""
    idx_file = model_dir / "model.safetensors.index.json"
    embed_key = "model.embed_tokens.weight"
    if idx_file.is_file():
        with idx_file.open("r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        emb_sd = load_file(str(model_dir / wm[embed_key]), device="cpu")
        ew = emb_sd[embed_key].to(device=device, dtype=torch.bfloat16)
    else:
        emb_sd = load_file(str(model_dir / "model.safetensors"), device="cpu")
        ew = emb_sd[embed_key].to(device=device, dtype=torch.bfloat16)
    asd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    me = asd["mask_embedding"].to(device=device, dtype=torch.bfloat16)
    ne = asd["fuse_null_emb"].to(device=device, dtype=torch.bfloat16)
    return ew, me, ne


def make_prev_emb(
    prev_tok: torch.Tensor,
    prev_is_null: torch.Tensor,
    ew: torch.Tensor,
    me: torch.Tensor,
    ne: torch.Tensor,
    mask_token_id: int,
) -> torch.Tensor:
    pe = ew[prev_tok]
    is_m = (prev_tok == mask_token_id).unsqueeze(-1)
    pe = torch.where(is_m, me, pe)
    return torch.where(prev_is_null.bool().unsqueeze(-1), ne, pe)


def load_shards_cpu(shard_dir: Path) -> dict[str, torch.Tensor]:
    paths = sorted(shard_dir.glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No shard_*.pt files found in {shard_dir}")
    chunks = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    data = {k: torch.cat([c[k] for c in chunks], dim=0) for k in chunks[0]}
    del chunks
    return data


def predict_tv(
    head: DiffARRefreshHeadTV,
    data: dict[str, torch.Tensor],
    idx_cpu: torch.Tensor,
    ew: torch.Tensor,
    me: torch.Tensor,
    ne: torch.Tensor,
    mask_token_id: int,
    device: torch.device,
    bs: int = 8192,
) -> np.ndarray:
    head.eval()
    head.prepare_fused_weights()
    n = int(idx_cpu.shape[0])
    out_all = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n, bs):
            e = min(n, s + bs)
            ix = idx_cpu[s:e]
            pt = data["prev_tok"][ix].to(device, non_blocking=True)
            pn = data["prev_is_null"][ix].to(device, non_blocking=True)
            pe = make_prev_emb(pt, pn, ew, me, ne, mask_token_id)
            pred = head.predict_tv(
                data["h_n_j"][ix].to(device, non_blocking=True),
                data["h_dec_j"][ix].to(device, non_blocking=True),
                data["h_dec_prev"][ix].to(device, non_blocking=True),
                pe,
                data["age"][ix].to(device, non_blocking=True),
                data["offset"][ix].to(device, non_blocking=True),
                data["blk_ref"][ix].to(device, non_blocking=True),
                data["q_curr_stats"][ix].to(device, non_blocking=True),
                data["q_prev_stats"][ix].to(device, non_blocking=True),
            )
            out_all[s:e] = pred.cpu().numpy()
    return out_all


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Model-agnostic, zero-extra-dep trainer for DiffAR Native-TV refresh heads."
    )
    ap.add_argument("--model", required=True, help="HF base model path or repo ID")
    ap.add_argument("--adapter-path", required=True, help="DiffAR adapter directory or HF Hub repo ID")
    ap.add_argument("--shard-dir", required=True, help="Directory containing shard_*.pt files")
    ap.add_argument("--out-dir", required=True, help="Output dir for refresh_head.{safetensors,_config.json}")
    ap.add_argument("--block-size", type=int, default=None, help="Override block_size (default: from adapter_config.json)")
    ap.add_argument("--d-proj", type=int, default=64)
    ap.add_argument("--d-trunk", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr-max", type=float, default=1.5e-3)
    ap.add_argument("--lr-min", type=float, default=2e-5)
    ap.add_argument("--default-tau", type=float, default=DEFAULT_REFRESH_TAU)
    ap.add_argument("--default-policy", default=DEFAULT_REFRESH_POLICY, choices=("geom", "lin", "age", "raw"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    model_dir = _resolve_local_or_hub(args.model)
    adapter_dir = _resolve_local_or_hub(args.adapter_path)
    dims = _load_model_dims(model_dir, adapter_dir)
    block_size = args.block_size if args.block_size is not None else dims["block_size"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ew, me, ne = load_frozen_embs(model_dir, adapter_dir, device)
    data = load_shards_cpu(Path(args.shard_dir))

    is_val = data["is_val"].bool()
    train_idx = torch.where(~is_val)[0]
    val_idx = torch.where(is_val)[0]
    if train_idx.numel() == 0 or val_idx.numel() == 0:
        raise ValueError("Dataset must contain both train (is_val=0) and validation (is_val=1) rows.")

    head = DiffARRefreshHeadTV(
        hidden_size=dims["hidden_size"],
        d_proj=args.d_proj,
        d_trunk=args.d_trunk,
        block_size=block_size,
    ).to(device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr_max, weight_decay=1e-2)
    n_train = int(train_idx.numel())
    steps_per_ep = math.ceil(n_train / args.batch_size)
    total_steps = args.epochs * steps_per_ep

    def _set_lr(step: int) -> None:
        t = min(1.0, step / max(1, total_steps - 1))
        lr = args.lr_min + 0.5 * (args.lr_max - args.lr_min) * (1.0 + math.cos(math.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr

    val_tv = data["tv_j"][val_idx].numpy()
    val_kl = data["kl_j"][val_idx].numpy()
    val_mm = data["mismatch_j"][val_idx].numpy()
    val_age = data["age"][val_idx]
    val_off = data["offset"][val_idx]

    best_sel = -1.0
    best_ep = 0
    best_sd: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    global_step = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        head._w_4proj_t = None  # ensure grad flows through w_n/w_d/w_dp/w_e during training
        perm = train_idx[torch.randperm(n_train)]
        sum_loss = 0.0
        n_batches = 0
        for s in range(0, n_train, args.batch_size):
            e = min(n_train, s + args.batch_size)
            ix = perm[s:e]
            _set_lr(global_step)
            global_step += 1

            pt = data["prev_tok"][ix].to(device, non_blocking=True)
            pn = data["prev_is_null"][ix].to(device, non_blocking=True)
            pe = make_prev_emb(pt, pn, ew, me, ne, dims["mask_token_id"])
            tv_t = data["tv_j"][ix].to(device, non_blocking=True).float()

            # Keep _w_4proj_t differentiable in train mode
            head._w_4proj_t = torch.stack(
                [head.w_n.weight.t(), head.w_d.weight.t(), head.w_dp.weight.t(), head.w_e.weight.t()],
                dim=0,
            )
            o_tv = head(
                data["h_n_j"][ix].to(device, non_blocking=True),
                data["h_dec_j"][ix].to(device, non_blocking=True),
                data["h_dec_prev"][ix].to(device, non_blocking=True),
                pe,
                data["age"][ix].to(device, non_blocking=True),
                data["offset"][ix].to(device, non_blocking=True),
                data["blk_ref"][ix].to(device, non_blocking=True),
                data["q_curr_stats"][ix].to(device, non_blocking=True),
                data["q_prev_stats"][ix].to(device, non_blocking=True),
            ).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(o_tv, tv_t)
            sl1 = F.smooth_l1_loss(torch.sigmoid(o_tv), tv_t, beta=0.05)
            loss = bce + sl1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sum_loss += float(loss.item())
            n_batches += 1

        preds = predict_tv(head, data, val_idx, ew, me, ne, dims["mask_token_id"], device)
        metrics = compute_tv_metrics(preds, val_tv, val_kl, val_mm)
        sel = float(metrics["ap_tv_05"] + metrics["spearman_tv"])
        trig = tv_trigger_score(
            torch.from_numpy(preds), val_age, val_off, policy=args.default_policy, block_size=block_size
        ).numpy()
        rec = {
            "epoch": ep,
            "train_loss": round(sum_loss / max(1, n_batches), 5),
            "sel": round(sel, 4),
            "pred_tv_mean": round(float(preds.mean()), 4),
            f"frac_{args.default_policy}_gt_{args.default_tau}": round(float((trig > args.default_tau).mean()), 4),
            "metrics": metrics,
            "wall_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(f"[train] {json.dumps(rec)}", flush=True)
        if sel > best_sel:
            best_sel = sel
            best_ep = ep
            best_sd = {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in head.state_dict().items()}

    assert best_sd is not None
    weights_path = out_dir / "refresh_head.safetensors"
    save_file(best_sd, str(weights_path))
    cfg = {
        "arch": "DiffARRefreshHeadTV",
        "hidden_size": dims["hidden_size"],
        "block_size": block_size,
        "d_proj": args.d_proj,
        "d_trunk": args.d_trunk,
        "n_scalars": 24,
        "n_params": head.n_params(),
        "n_outputs": 1,
        "output_activation": "sigmoid",
        "dtype": "bfloat16",
        "default_policy": args.default_policy,
        "default_tau": args.default_tau,
        "r_max_default": DEFAULT_REFRESH_R_MAX,
        "best_epoch": best_ep,
        "sha256": _sha256_file(weights_path),
        "history": history,
    }
    cfg_path = out_dir / "refresh_head_config.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"[done] exported {weights_path} and {cfg_path} (best_epoch={best_ep})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
