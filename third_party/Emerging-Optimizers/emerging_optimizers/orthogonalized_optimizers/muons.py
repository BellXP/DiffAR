# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Callable, Literal

import torch
from torch.optim.optimizer import ParamsT

from emerging_optimizers import registry
from emerging_optimizers.mixin import WeightDecayT
from emerging_optimizers.orthogonalized_optimizers import muon_utils
from emerging_optimizers.orthogonalized_optimizers.muon import MuonScaleT, get_muon_scale_factor
from emerging_optimizers.orthogonalized_optimizers.muon_utils import NSCoeffT
from emerging_optimizers.orthogonalized_optimizers.orthogonalized_optimizer import OrthogonalizedOptimizer
from emerging_optimizers.utils import FP32MatmulPrecT

__all__ = ["MuonS"]


MuonSConstraintMode = Literal["tp_local"]


@registry.register_optimizer("muons")
class MuonS(OrthogonalizedOptimizer):
    """MuonS (projected gradient variant).

    This variant applies the standard Muon update, then projects the updated weights
    back into a unit-norm constraint set.

    Default constraint mode is **TP-local**:
    - If the parameter is sharded along dim=1 (RowParallelLinear-style), normalize along dim=0
      (column-wise) so the constraint is locally correct without collectives.
    - Otherwise normalize along dim=-1 (row-wise for (out, in) layout).

    Note: This intentionally differs from the original "global row-wise" MuonS constraint
    when using tensor parallel sharding along the last dimension.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        *,
        nesterov: bool = False,
        weight_decay_method: WeightDecayT = "decoupled",
        fp32_matmul_prec: FP32MatmulPrecT = "medium",
        coefficient_type: NSCoeffT = "quintic",
        num_ns_steps: int = 5,
        scale_mode: MuonScaleT = "spectral",
        extra_scale_factor: float = 1.0,
        constraint_mode: MuonSConstraintMode = "tp_local",
        use_syrk: bool = False,
        scaled_orthogonalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.constraint_mode = constraint_mode

        if scaled_orthogonalize_fn is None:
            if num_ns_steps < 1:
                raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")

            def scaled_orthogonalize_fn(grad: torch.Tensor) -> torch.Tensor:
                orth_grad = muon_utils.newton_schulz(
                    grad,
                    steps=num_ns_steps,
                    coefficient_type=coefficient_type,
                    use_syrk=use_syrk,
                )
                scale_factor = get_muon_scale_factor(grad.size(-2), grad.size(-1), mode=scale_mode)
                return orth_grad * scale_factor * extra_scale_factor

        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
            scaled_orthogonalize_fn=scaled_orthogonalize_fn,
        )

    @staticmethod
    def _get_projection_dim(p: torch.Tensor) -> int:
        """Choose a norm dimension that is locally correct under common TP sharding."""
        partition_dim = getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None

        # Megatron/TE convention:
        # - ColumnParallelLinear: shard along dim=0 => row-wise norm (dim=-1) is local.
        # - RowParallelLinear: shard along dim=1 => column-wise norm (dim=0) is local.
        if partition_dim == 1:
            return 0  # column-wise
        return -1  # row-wise

    @torch.no_grad()
    def post_weight_update_fn_inplace(self, p: torch.Tensor) -> None:
        if self.constraint_mode != "tp_local":
            raise ValueError(f"Unknown MuonS constraint_mode: {self.constraint_mode}")

        if p.ndim != 2:
            raise ValueError("MuonS only supports 2D parameters.")

        dim = self._get_projection_dim(p)
        # Project onto unit ball per selected axis.
        # p <- p / max(1, ||p||) with norm computed along `dim`.
        norm = p.norm(dim=dim, keepdim=True).clamp_min(1e-8)
        scale = torch.where(norm > 1.0, 1.0 / norm, torch.ones_like(norm))
        p.mul_(scale)

