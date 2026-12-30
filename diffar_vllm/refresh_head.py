"""Vectorized Native-TV adaptive refresh head (DiffARRefreshHeadTV) for DiffAR v1.2.

Architecture (777,378 params, ~1.484 MiB bf16 at H=2560, S=16):
  - 4 Unit-RMS inputs: [h_n, h_dec_curr, h_dec_prev, prev_emb]
  - Packed batched GEMM: [4, B, H] @ [4, H, d_proj] (single torch.bmm kernel)
  - 24 bounded OOD-safe fp32 scalars + age_emb(S, 16) + off_emb(S, 8) + scalar_proj(24, 24)
  - Compact residual MLP trunk (d_trunk=192) -> single scalar o_tv -> pred_tv = sigmoid(o_tv) in (0, 1)
  - Zero-magic-number default trigger formula (AM-GM bounded in [0, 1]):
      geom: (sqrt(age * (S - off)) / (S / 2)) * pred_tv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

HIDDEN_SIZE = 2560
DEFAULT_BLOCK_SIZE = 16
RMS_EPS = 1e-6

VALID_REFRESH_POLICIES = ("geom", "lin", "age", "raw")
DEFAULT_REFRESH_POLICY = "geom"
DEFAULT_REFRESH_TAU = 0.2
DEFAULT_REFRESH_R_MAX = 8
_DISCOVER_FILENAMES = ("refresh_head.safetensors", "v13_head_tv_10stream.safetensors")
_FORBIDDEN_KEY_SUBSTRINGS = ("code_pivot", "nuisance", "head_l1")


def _rms_and_unit(x: torch.Tensor, eps: float = RMS_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (rms[N], unit_x[N, D]) in fp32 for OOD scale invariance across Lp=64..8192."""
    xf = x.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1) + eps)
    return rms, xf / rms.unsqueeze(-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


def build_v2_scalars(
    rms_n: torch.Tensor,
    u_n: torch.Tensor,
    rms_d: torch.Tensor,
    u_d: torch.Tensor,
    rms_dp: torch.Tensor,
    u_dp: torch.Tensor,
    u_e: torch.Tensor,
    age: torch.Tensor,
    offset: torch.Tensor,
    blk_ref: torch.Tensor,
    q_curr_stats: torch.Tensor,
    q_prev_stats: torch.Tensor,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    r_max_norm: float = 8.0,
) -> torch.Tensor:
    """Build exact 24 bounded OOD-safe fp32 scalars for the Native-TV refresh head."""
    s_f = float(block_size)
    age_f = (age.float() / s_f).clamp(0.0, 1.0)
    rem_f = ((s_f - offset.float()) / s_f).clamp(0.0, 1.0)
    bref_f = (blk_ref.float().clamp(min=0.0, max=r_max_norm)) / max(r_max_norm, 1.0)

    h_c_raw = q_curr_stats[:, 0].float()
    p1_c = q_curr_stats[:, 1].float().clamp(0.0, 1.0)
    mg_c = q_curr_stats[:, 2].float().clamp(0.0, 1.0)
    p2_c = (p1_c - mg_c).clamp(min=0.0)
    hc = (h_c_raw / 5.0).clamp(0.0, 2.0)
    top2_comp_c = (1.0 - p1_c / (p1_c + p2_c + 1e-6)).clamp(0.0, 1.0)
    tail_mass_c = (1.0 - p1_c - p2_c).clamp(0.0, 1.0)

    h_p_raw = q_prev_stats[:, 0].float()
    p1_p = q_prev_stats[:, 1].float().clamp(0.0, 1.0)
    mg_p = q_prev_stats[:, 2].float().clamp(0.0, 1.0)
    hp = (h_p_raw / 5.0).clamp(0.0, 2.0)

    dh = ((h_c_raw - h_p_raw).clamp(-5.0, 5.0)) / 5.0
    dp1 = (p1_c - p1_p).clamp(-1.0, 1.0)

    cos_nd = (u_n * u_d).mean(dim=-1).clamp(-1.0, 1.0)
    cos_ndp = (u_n * u_dp).mean(dim=-1).clamp(-1.0, 1.0)
    cos_ddp = (u_d * u_dp).mean(dim=-1).clamp(-1.0, 1.0)
    cos_ne = (u_n * u_e).mean(dim=-1).clamp(-1.0, 1.0)
    cos_de = (u_d * u_e).mean(dim=-1).clamp(-1.0, 1.0)

    lr_nd = (torch.log((rms_n + 1e-6) / (rms_d + 1e-6)).clamp(-4.0, 4.0)) / 4.0
    lr_ddp = (torch.log((rms_d + 1e-6) / (rms_dp + 1e-6)).clamp(-4.0, 4.0)) / 4.0

    # Order: q_curr(6), q_prev(4), cross(2), geom(5), cos(5), log_rms(2) = 24
    return torch.stack(
        [
            hc, 1.0 - p1_c, 1.0 - mg_c, top2_comp_c, tail_mass_c, age_f * hc,
            hp, 1.0 - p1_p, 1.0 - mg_p, age_f * hp,
            dh, dp1,
            age_f, torch.sqrt(age_f.clamp(min=0.0)), rem_f, age_f * rem_f, bref_f,
            cos_nd, cos_ndp, cos_ddp, cos_ne, cos_de,
            lr_nd, lr_ddp,
        ],
        dim=-1,
    )


def tv_trigger_score(
    pred_tv: torch.Tensor,
    age: torch.Tensor,
    offset: torch.Tensor,
    policy: str = DEFAULT_REFRESH_POLICY,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    """Zero-magic-number trigger score bounded in [0, 1] by AM-GM (0 <= age <= offset <= S).

    Formulas:
      - geom: (sqrt(age * (S - off)) / (S / 2)) * pred_tv
      - lin:  (age * (S - off) / (S / 2)^2) * pred_tv
      - age:  (age / S) * pred_tv
      - raw:  pred_tv
    """
    tv = pred_tv.float().clamp(0.0, 1.0)
    if policy == "raw":
        return tv
    s_f = float(block_size)
    half_s = s_f * 0.5
    age_f = age.float().clamp(0.0, s_f)
    if policy == "age":
        return (age_f / s_f) * tv
    rem_f = (s_f - offset.float()).clamp(0.0, s_f)
    if policy == "geom":
        return (torch.sqrt((age_f * rem_f).clamp(min=0.0)) / half_s) * tv
    if policy == "lin":
        return ((age_f * rem_f) / (half_s * half_s)) * tv
    raise ValueError(
        f"Unsupported refresh_policy={policy!r}; expected one of {VALID_REFRESH_POLICIES}."
    )


class DiffARRefreshHeadTV(nn.Module):
    """Compact vectorized Native-TV refresh head (777,378 params, ~1.484 MiB bf16 at S=16)."""

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        d_proj: int = 64,
        d_trunk: int = 192,
        block_size: int = DEFAULT_BLOCK_SIZE,
        proj_dropout: float = 0.25,
        trunk_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_proj = int(d_proj)
        self.d_trunk = int(d_trunk)
        self.block_size = int(block_size)
        self.n_scalars = 24
        self.in_dim = 6 * self.d_proj + 16 + 8 + self.n_scalars  # 432

        self.w_n = nn.Linear(self.hidden_size, self.d_proj, bias=False)
        self.w_d = nn.Linear(self.hidden_size, self.d_proj, bias=False)
        self.w_dp = nn.Linear(self.hidden_size, self.d_proj, bias=False)
        self.w_e = nn.Linear(self.hidden_size, self.d_proj, bias=False)
        self.proj_drop = nn.Dropout(proj_dropout)

        self.age_emb = nn.Embedding(self.block_size, 16)
        self.off_emb = nn.Embedding(self.block_size, 8)
        self.scalar_proj = nn.Linear(self.n_scalars, 24)

        self.in_norm = _RMSNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.d_trunk)
        self.mid_norm = _RMSNorm(self.d_trunk)
        self.fc2 = nn.Linear(self.d_trunk, self.d_trunk)
        self.drop1 = nn.Dropout(trunk_dropout)
        self.drop2 = nn.Dropout(trunk_dropout)
        self.out_proj = nn.Linear(self.d_trunk, 1)
        self.scalar_skip = nn.Linear(self.n_scalars, 1)

        # Packed non-persistent [4, H, d_proj] projection buffer for 1-call torch.bmm
        self.register_buffer("_w_4proj_t", None, persistent=False)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def prepare_fused_weights(self) -> torch.Tensor:
        """Pack [w_n, w_d, w_dp, w_e] into a contiguous [4, H, d_proj] buffer for bmm."""
        packed = torch.stack(
            [
                self.w_n.weight.detach().t(),
                self.w_d.weight.detach().t(),
                self.w_dp.weight.detach().t(),
                self.w_e.weight.detach().t(),
            ],
            dim=0,
        ).contiguous()
        self._w_4proj_t = packed
        return packed

    def _get_fused_proj(self) -> torch.Tensor:
        w = self._w_4proj_t
        if (
            w is None
            or w.device != self.w_n.weight.device
            or w.dtype != self.w_n.weight.dtype
        ):
            w = self.prepare_fused_weights()
        return w

    def forward(
        self,
        h_n: torch.Tensor,
        h_dec_curr: torch.Tensor,
        h_dec_prev: torch.Tensor,
        prev_emb: torch.Tensor,
        age: torch.Tensor,
        offset: torch.Tensor,
        blk_ref: torch.Tensor,
        q_curr_stats: torch.Tensor,
        q_prev_stats: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized forward returning raw TV logit o_tv [N, 1]. CUDAGraph-safe in eval mode."""
        # Stack [N, 4, H] for 1-call fp32 Unit-RMSNorm + 1 batched GEMM [4, N, H] @ [4, H, d_proj]
        x = torch.stack([h_n, h_dec_curr, h_dec_prev, prev_emb], dim=1)
        xf = x.float()
        rms = torch.sqrt(xf.square().mean(dim=-1) + RMS_EPS)  # [N, 4]
        u = xf / rms.unsqueeze(-1)  # [N, 4, H]

        rms_n, rms_d, rms_dp = rms[:, 0], rms[:, 1], rms[:, 2]
        u_n, u_d, u_dp, u_e = u[:, 0], u[:, 1], u[:, 2], u[:, 3]

        s = build_v2_scalars(
            rms_n, u_n, rms_d, u_d, rms_dp, u_dp, u_e,
            age, offset, blk_ref, q_curr_stats, q_prev_stats,
            block_size=self.block_size,
        )

        w4 = self._get_fused_proj()
        dt = w4.dtype
        p_all = torch.bmm(u.to(dt).permute(1, 0, 2), w4)  # [4, N, d_proj]
        if self.training:
            p_all = self.proj_drop(p_all)
        p_n, p_d, p_dp, p_e = p_all[0], p_all[1], p_all[2], p_all[3]
        delta = p_n - p_d
        pi = p_n * p_d

        max_idx = self.block_size - 1
        age_c = age.clamp(0, max_idx).long()
        off_c = offset.clamp(0, max_idx).long()
        s_d = s.to(dt)
        m = torch.cat(
            [self.age_emb(age_c), self.off_emb(off_c), F.silu(self.scalar_proj(s_d))],
            dim=-1,
        )
        z = torch.cat([p_n, p_d, p_dp, p_e, delta, pi, m], dim=-1)

        h = F.silu(self.fc1(self.in_norm(z)))
        if self.training:
            h = self.drop1(h)
        h = F.silu(h + self.fc2(self.mid_norm(h)))
        if self.training:
            h = self.drop2(h)
        return self.out_proj(h) + self.scalar_skip(s_d)

    def predict_tv(
        self,
        h_n: torch.Tensor,
        h_dec_curr: torch.Tensor,
        h_dec_prev: torch.Tensor,
        prev_emb: torch.Tensor,
        age: torch.Tensor,
        offset: torch.Tensor,
        blk_ref: torch.Tensor,
        q_curr_stats: torch.Tensor,
        q_prev_stats: torch.Tensor,
    ) -> torch.Tensor:
        o_tv = self.forward(
            h_n, h_dec_curr, h_dec_prev, prev_emb,
            age, offset, blk_ref, q_curr_stats, q_prev_stats,
        )
        return torch.sigmoid(o_tv.squeeze(-1).float())

    def score_policy_fast(
        self,
        h_n: torch.Tensor,
        h_dec_curr: torch.Tensor,
        h_dec_prev: torch.Tensor,
        prev_emb: torch.Tensor,
        age: torch.Tensor,
        offset: torch.Tensor,
        blk_ref: torch.Tensor,
        q_curr_stats: torch.Tensor,
        q_prev_stats: torch.Tensor,
        policy: str = DEFAULT_REFRESH_POLICY,
    ) -> torch.Tensor:
        """CUDAGraph-safe trigger scoring returning fp32 scores [N] in [0, 1]."""
        pred_tv = self.predict_tv(
            h_n, h_dec_curr, h_dec_prev, prev_emb,
            age, offset, blk_ref, q_curr_stats, q_prev_stats,
        )
        return tv_trigger_score(pred_tv, age, offset, policy=policy, block_size=self.block_size)


# Canonical alias
DiffARRefreshHead = DiffARRefreshHeadTV


def find_refresh_head_config_file(weights_path: Path) -> Path | None:
    candidates = [
        weights_path.parent / "refresh_head_config.json",
        weights_path.with_name(f"{weights_path.stem}_config.json"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def read_refresh_head_meta(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    cfg_path = find_refresh_head_config_file(p)
    if cfg_path is None:
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_refresh_head_defaults(meta: dict[str, Any]) -> tuple[float, str]:
    """Return (default_tau, default_policy) from sidecar JSON or canonical TV defaults."""
    raw_tau = meta.get("default_tau")
    tau = float(raw_tau) if raw_tau is not None else DEFAULT_REFRESH_TAU
    raw_pol = meta.get("default_policy")
    pol = str(raw_pol).strip() if raw_pol else DEFAULT_REFRESH_POLICY
    if pol not in VALID_REFRESH_POLICIES:
        pol = DEFAULT_REFRESH_POLICY
    return tau, pol


def resolve_refresh_head_path(
    refresh_head_path: str | None,
    adapter_path: str | None = None,
) -> Path | None:
    """Resolve Native-TV refresh head safetensors from explicit path or adapter_path auto-discovery."""
    explicit = (refresh_head_path or "").strip()
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        if p.is_dir():
            for fname in _DISCOVER_FILENAMES:
                cand = p / fname
                if cand.is_file():
                    return cand
            raise FileNotFoundError(
                f"No refresh head safetensors ({', '.join(_DISCOVER_FILENAMES)}) found in directory: {p}"
            )
        raise FileNotFoundError(f"Refresh head path not found: {p}")

    if adapter_path:
        ap = Path(adapter_path)
        search_dir = ap.parent if ap.is_file() else ap
        for fname in _DISCOVER_FILENAMES:
            cand = search_dir / fname
            if cand.is_file():
                return cand
    return None


def load_refresh_head(
    path: str | Path,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[DiffARRefreshHeadTV, dict[str, Any]]:
    """Load Native-TV DiffARRefreshHeadTV weights, pack bmm buffers, and return meta."""
    p = Path(path)
    if p.is_dir():
        resolved = resolve_refresh_head_path(str(p))
        assert resolved is not None
        p = resolved
    if not p.is_file():
        raise FileNotFoundError(f"Refresh head weights not found: {p}")

    meta = read_refresh_head_meta(p)
    sd = load_file(str(p), device="cpu")
    for k in sd:
        kl = k.lower()
        for bad in _FORBIDDEN_KEY_SUBSTRINGS:
            if bad in kl:
                raise ValueError(
                    f"Refresh head checkpoint {p} contains unsupported tensor key: {k!r}"
                )
    if "out_proj.weight" in sd and sd["out_proj.weight"].shape[0] != 1:
        raise ValueError(
            f"Refresh head checkpoint {p} has {sd['out_proj.weight'].shape[0]} outputs; "
            "expected single-output Native-TV head (n_outputs=1)."
        )

    head = DiffARRefreshHeadTV(
        hidden_size=int(meta.get("hidden_size", HIDDEN_SIZE)),
        d_proj=int(meta.get("d_proj", 64)),
        d_trunk=int(meta.get("d_trunk", 192)),
        block_size=int(meta.get("block_size", DEFAULT_BLOCK_SIZE)),
    )
    head.load_state_dict(sd, strict=True)
    head.to(device=device, dtype=dtype)
    head.eval()
    for param in head.parameters():
        param.requires_grad_(False)
    head.prepare_fused_weights()
    return head, meta


@torch.inference_mode()
def score_refresh_head(
    head: DiffARRefreshHeadTV,
    h_n: torch.Tensor,
    h_dec_curr: torch.Tensor,
    h_dec_prev: torch.Tensor,
    prev_emb: torch.Tensor,
    age: torch.Tensor,
    offset: torch.Tensor,
    blk_ref: torch.Tensor,
    q_curr_stats: torch.Tensor,
    q_prev_stats: torch.Tensor,
    policy: str = DEFAULT_REFRESH_POLICY,
) -> torch.Tensor:
    """Score candidate mid-block refresh steps returning fp32 scores [N] in [0, 1]."""
    if policy not in VALID_REFRESH_POLICIES:
        raise ValueError(
            f"Unsupported refresh_policy={policy!r}; expected one of {VALID_REFRESH_POLICIES}."
        )
    if h_n.shape[0] == 0:
        return torch.empty((0,), dtype=torch.float32, device=h_n.device)
    return head.score_policy_fast(
        h_n, h_dec_curr, h_dec_prev, prev_emb,
        age, offset, blk_ref, q_curr_stats, q_prev_stats,
        policy=policy,
    )
