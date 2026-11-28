# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MuonS ``forward_scale`` buffer initialization helpers."""

from __future__ import annotations

import logging
import math
from typing import Optional

from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)

# Depth-aware init: log once per distinct 1-based layer index (proj + fc2 share the same depth).
_MUONS_DEPTH_AWARE_LOGGED_DEPTHS: set[int] = set()


def compute_muons_forward_scale_init_buffer_value(
    *,
    config,
    init_scale: float,
    scale_init_val: float,
    muons_forward_scale_depth_1_based: Optional[int],
    muons_apply_depth_aware_forward_scale: bool,
    log_module_tag: str,
) -> float:
    """Return the scalar used to fill the ``forward_scale`` buffer at init.

    If ``config.muons_depth_aware_forward_scale_init`` is False, or
    ``muons_apply_depth_aware_forward_scale`` is False, uses the legacy value
    ``init_scale / scale_init_val``.

    Otherwise uses ``init_scale * sqrt(depth) / scale_init_val`` with 1-based
    ``muons_forward_scale_depth_1_based``.

    When depth-aware init is active, logs once per distinct ``layer_depth_1_based``
    (rank 0) so each depth appears in the log; ``first hit`` names an example module.
    """
    global _MUONS_DEPTH_AWARE_LOGGED_DEPTHS
    depth_aware = bool(getattr(config, "muons_depth_aware_forward_scale_init", False))
    use_depth = depth_aware and muons_apply_depth_aware_forward_scale
    if not use_depth:
        return init_scale / scale_init_val
    if muons_forward_scale_depth_1_based is None:
        raise ValueError(
            "muons_depth_aware_forward_scale_init is True and "
            "muons_apply_depth_aware_forward_scale=True requires "
            f"muons_forward_scale_depth_1_based (module={log_module_tag})"
        )
    d = float(muons_forward_scale_depth_1_based)
    if d < 1.0:
        raise ValueError(
            "muons_forward_scale_depth_1_based must be >= 1 (1-based), "
            f"got {muons_forward_scale_depth_1_based}"
        )
    val = init_scale * math.sqrt(d) / scale_init_val
    depth_int = int(muons_forward_scale_depth_1_based)
    if depth_int not in _MUONS_DEPTH_AWARE_LOGGED_DEPTHS:
        _MUONS_DEPTH_AWARE_LOGGED_DEPTHS.add(depth_int)
        log_single_rank(
            logger,
            logging.INFO,
            "[MuonS] depth-aware forward_scale init "
            "(linear_proj + MoE linear_fc2 routed/shared only): "
            f"layer_depth_1_based={depth_int}, init_scale={init_scale}, "
            f"scale_init_val={scale_init_val:.6g}, forward_scale_buffer={val:.6g} "
            f"(first hit: {log_module_tag})",
        )
    return val
