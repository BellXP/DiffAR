"""DiffAR v1.2 runner controller (Wave 2: Opt-E1/E2, Opt-B2 36L P234, Opt-D Mix5L, H_ref Coalescing)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger

from .config import DiffARServeConfig
from .cudagraph import DiffARCUDAGraphManager, make_p4_pack_views, p4_pack_layout
from .kernels import fused_logit_entropy_top2_triton
from .model import DiffARQwen3ForCausalLM
from .state import (
    DiffARReqState,
    build_phase_attn_metadata,
    setup_diffar_kv_cache_scratch_blocks,
)

logger = init_logger(__name__)


class DiffARRunnerController:
    """Attached to vLLM's GPUModelRunner when running DiffARQwen3ForCausalLM."""

    def __init__(self, runner: Any, model: DiffARQwen3ForCausalLM) -> None:
        self.runner = runner
        self.model = model
        self.cfg: DiffARServeConfig = model.diffar_config
        self.device: torch.device = runner.device
        self.dtype: torch.dtype = model.mask_embedding.dtype
        self.max_num_reqs: int = int(runner.max_num_reqs)
        self.max_model_len: int = int(runner.max_model_len)
        S = self.cfg.block_size
        self.aligned_max_seq_len: int = ((self.max_model_len + S - 1) // S) * S

        self.num_gpu_blocks: int = 0
        self.dec_bt_cols: int = (self.max_model_len + S - 1) // S + 1
        self.free_slots: list[int] = list(range(self.max_num_reqs - 1, -1, -1))
        self.states: dict[str, DiffARReqState] = {}

        # Row `self.max_num_reqs` is a permanent zero dummy slot for padded CUDAGraph rows.
        self.h_n_buf: torch.Tensor = torch.zeros(
            (self.max_num_reqs + 1, S, self.cfg.hidden_size),
            dtype=self.dtype,
            device=self.device,
        )
        self.slot_dec_bt_gpu: torch.Tensor = torch.zeros(
            (self.max_num_reqs + 1, self.dec_bt_cols), dtype=torch.int32, device=self.device
        )
        self.slot_dec_bt_pin: torch.Tensor = torch.zeros(
            (self.max_num_reqs + 1, self.dec_bt_cols), dtype=torch.int32, pin_memory=True
        )
        self.slot_dec_bt_np: np.ndarray = self.slot_dec_bt_pin.numpy()
        self._arange_s: np.ndarray = np.arange(S, dtype=np.int64)

        # Native-TV adaptive flags
        self._adaptive_enabled: bool = self.cfg.adaptive_mode != "off"
        self._use_refresh_head: bool = self.cfg.adaptive_mode == "refresh_head"

        # Pre-allocated pinned CPU staging buffers (zero pageable H2D allocations in steady state)
        M = self.max_num_reqs
        S1 = S + 1
        _pin = lambda shape, dt: torch.empty(shape, dtype=dt, pin_memory=True)
        # Opt-C: Single-copy packed P4 H2D metadata buffer
        self._p4_layout, p4_raw_bytes = p4_pack_layout(
            M,
            adaptive_enabled=self._adaptive_enabled,
            use_refresh_head=self._use_refresh_head,
        )
        self._p4_meta_raw_pin = _pin((p4_raw_bytes,), torch.uint8)
        self._p4_meta_raw_pin.zero_()
        _p4v = make_p4_pack_views(self._p4_meta_raw_pin, self._p4_layout)
        self._p4_req_slots, self._p4_offsets = _p4v["req_slots"], _p4v["offsets"]
        self._p4_prev_tok, self._p4_prev_null = _p4v["prev_tok"], _p4v["prev_null"]
        self._p4_positions, self._p4_slots, self._p4_seq_lens = (
            _p4v["positions"], _p4v["slot_mapping"], _p4v["seq_lens"]
        )
        # Pre-allocated pinned + GPU index buffers for index_copy_ / index_fill_ (Opt-C)
        self._p12_ridx_pin, self._p12_ridx_gpu = _pin((M,), torch.long), torch.empty((M,), dtype=torch.long, device=self.device)
        self._p3r_ridx_pin, self._p3r_ridx_gpu = _pin((M,), torch.long), torch.empty((M,), dtype=torch.long, device=self.device)
        self._p4_ridx_pin, self._p4_ridx_gpu = _pin((M,), torch.long), torch.empty((M,), dtype=torch.long, device=self.device)
        self._ref_ridx_pin, self._ref_ridx_gpu = _pin((M,), torch.long), torch.empty((M,), dtype=torch.long, device=self.device)
        self._skip_ridx_pin, self._skip_ridx_gpu = _pin((M,), torch.long), torch.empty((M,), dtype=torch.long, device=self.device)

        # P2 standalone (31L noisy encode)
        self._p2_noisy_ids, self._p2_positions = _pin((M, S), torch.long), _pin((M, S), torch.long)
        self._p2_req_slots, self._p2_prefix_lens = _pin((M,), torch.long), _pin((M,), torch.int32)
        # P12 fused dual-stream (36L clean commit + noisy encode + P4[0])
        self._p12_clean_ids, self._p12_clean_pos, self._p12_clean_slots = (
            _pin((M * S,), torch.long), _pin((M * S,), torch.long), _pin((M * S,), torch.int64)
        )
        self._p12_noisy_ids, self._p12_noisy_pos = _pin((M, S), torch.long), _pin((M, S), torch.long)
        self._p12_req_slots, self._p12_seq_lens = _pin((M,), torch.long), _pin((M,), torch.int32)
        self._p12_p2_plens = _pin((M,), torch.int32)
        self._p12_dec_pos = _pin((M * S1,), torch.long)
        self._p12_dec_slots = _pin((M * S1,), torch.int64)
        self._p12_prev_tok = _pin((M,), torch.long)
        self._p12_prev_null = _pin((M,), torch.bool)
        self._p12_dec_seq_lens = _pin((M,), torch.int32)
        # P3 mid-block rebuild (Q_reb in {5, 9, 13, 16}; fused P3r+P4r for ALL modes)
        self._p3r_req_slots = _pin((M,), torch.long)
        self._p3r_block_starts = _pin((M,), torch.int32)
        self._p3r_seq_lens = _pin((M,), torch.int32)
        self._p3r_target_offs = _pin((M,), torch.long)
        self._p3r_prev_tok, self._p3r_prev_null = _pin((M, S), torch.long), _pin((M, S), torch.bool)
        self._p3r_positions, self._p3r_slots = _pin((M, S), torch.long), _pin((M, S), torch.int64)
        self._p3r_q_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {
            q: (
                _pin((M, q), torch.long),
                _pin((M, q), torch.bool),
                _pin((M, q), torch.long),
                _pin((M, q), torch.int64),
            )
            for q in (5, 9, 13)
        }

        # Opt-D: Persistent L31 post-norm clean buffers for split mixed-batch piggybacking
        if M >= 2:
            self.c_norm31_buf: torch.Tensor | None = torch.zeros(
                (M + 1, S, self.cfg.hidden_size), dtype=self.dtype, device=self.device
            )
            self.c_res31_buf: torch.Tensor | None = torch.zeros(
                (M + 1, S, self.cfg.hidden_size), dtype=self.dtype, device=self.device
            )
        else:
            self.c_norm31_buf = None
            self.c_res31_buf = None

        # Opt-B2: Shared P2r pinned buffers whenever mid-block refresh can occur (adaptive OR stride_k < S)
        if self._adaptive_enabled or self.cfg.stride_k < S:
            self._p2r_noisy_ids, self._p2r_positions = _pin((M, S), torch.long), _pin((M, S), torch.long)
            self._p2r_req_slots, self._p2r_prefix_lens = _pin((M,), torch.long), _pin((M,), torch.int32)
        else:
            self._p2r_noisy_ids = None
            self._p2r_positions = None
            self._p2r_req_slots = None
            self._p2r_prefix_lens = None

        # Native-TV adaptive mid-block refresh state & race-free pinned buffers
        if self._adaptive_enabled:
            self._p4_ages = _p4v["ages"]
            self._p4_brefs = _p4v["blk_refs"] if self._use_refresh_head else _pin((M,), torch.long)
            self._p4_elig = _p4v["eligible"]
            self._trig_pin = _pin((M,), torch.uint8)
            self._q_partial_buf: torch.Tensor | None = torch.empty(
                (max(64, M), 16, 5), dtype=torch.float32, device=self.device
            )
        else:
            self._q_partial_buf = None

        if self._use_refresh_head:
            self.last_h_dec_buf: torch.Tensor | None = torch.zeros(
                (M + 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device
            )
            self.last_q_stats_buf: torch.Tensor | None = torch.zeros(
                (M + 1, 3), dtype=torch.float32, device=self.device
            )
        else:
            self.last_h_dec_buf = None
            self.last_q_stats_buf = None

        self._layer_names_all: list[str] = []
        self._layer_names_dec: list[str] = []
        self._attn_builder: Any = None
        self.cg_manager = DiffARCUDAGraphManager(runner, model)
        self.stats: dict[str, int] = {
            k: 0
            for k in (
                "steps", "clean_commits", "noisy_encodes", "dec_rebuilds",
                "cg_replays", "p2_cg_replays", "p1_cg_replays", "p12_cg_replays",
                "p234_cg_replays", "mix5l_cg_replays", "p3_cg_replays",
                "eager_dec_steps", "resumed_preemptions",
            )
        }
        self.adaptive_stats: dict[str, int] = {}
        self.reset_adaptive_stats()

    def reset_adaptive_stats(self) -> None:
        self.adaptive_stats = {
            "total_refreshes": 0,
            "full_blocks": 0,
            "full_block_refreshes": 0,
            "discarded_p4": 0,
            "sum_trig_age": 0,
            "sum_trig_off": 0,
            "hold_steps": 0,
            "flush_steps": 0,
            "held_req_steps": 0,
            "coalesced_reqs": 0,
            "max_batch_ref": 0,
        }

    def get_adaptive_stats(self) -> dict[str, int | float]:
        s = self.adaptive_stats
        fb = int(s["full_blocks"])
        fbr = int(s["full_block_refreshes"])
        tr = int(s["total_refreshes"])
        fl = int(s["flush_steps"])
        cr = int(s["coalesced_reqs"])
        return {
            "total_refreshes": tr,
            "full_blocks": fb,
            "full_block_refreshes": fbr,
            "r_bar": (float(fbr) / float(fb)) if fb > 0 else 0.0,
            "mean_trig_age": (float(s["sum_trig_age"]) / float(tr)) if tr > 0 else 0.0,
            "mean_trig_off": (float(s["sum_trig_off"]) / float(tr)) if tr > 0 else 0.0,
            "discarded_p4": int(s["discarded_p4"]),
            "hold_steps": int(s["hold_steps"]),
            "flush_steps": fl,
            "held_req_steps": int(s["held_req_steps"]),
            "coalesced_reqs": cr,
            "mean_batch_ref": (float(cr) / float(fl)) if fl > 0 else 0.0,
            "max_batch_ref": int(s["max_batch_ref"]),
        }

    def _reset_slot_adaptive_bufs(self, req_slot: int) -> None:
        if self._use_refresh_head:
            assert self.last_h_dec_buf is not None and self.last_q_stats_buf is not None
            self.last_h_dec_buf[req_slot].zero_()
            self.last_q_stats_buf[req_slot].zero_()

    def _flush_full_block_stats(self, st: DiffARReqState) -> None:
        if (
            self._adaptive_enabled
            and st.blk_started_full
            and st.blk_gen_count == self.cfg.block_size
            and not st.blk_stats_flushed
        ):
            self.adaptive_stats["full_blocks"] += 1
            self.adaptive_stats["full_block_refreshes"] += st.blk_ref
            st.blk_stats_flushed = True

    @property
    def decode_graphs(self) -> dict[int, Any]:
        return self.cg_manager.graphs

    def on_kv_cache_initialized(
        self,
        kv_caches: dict[str, torch.Tensor],
        kernel_block_sizes: list[int],
    ) -> None:
        (
            self.num_gpu_blocks,
            new_dec_bt_cols,
            self._layer_names_all,
            self._layer_names_dec,
            self._attn_builder,
        ) = setup_diffar_kv_cache_scratch_blocks(
            self.runner, self.cfg, kv_caches, kernel_block_sizes
        )
        if new_dec_bt_cols != self.dec_bt_cols:
            self.dec_bt_cols = new_dec_bt_cols
            self.slot_dec_bt_gpu = torch.zeros(
                (self.max_num_reqs + 1, self.dec_bt_cols), dtype=torch.int32, device=self.device
            )
            self.slot_dec_bt_pin = torch.zeros(
                (self.max_num_reqs + 1, self.dec_bt_cols), dtype=torch.int32, pin_memory=True
            )
            self.slot_dec_bt_np = self.slot_dec_bt_pin.numpy()
        self.cg_manager.clear()

    def capture_decode_5l_cudagraphs(self) -> int:
        return self.cg_manager.warmup_and_capture(
            num_gpu_blocks=self.num_gpu_blocks,
            dec_bt_cols=self.dec_bt_cols,
            layer_names_all=self._layer_names_all,
            layer_names_dec=self._layer_names_dec,
            attn_builder=self._attn_builder,
            h_n_buf=self.h_n_buf,
            slot_dec_bt_gpu=self.slot_dec_bt_gpu,
            last_h_dec_buf=self.last_h_dec_buf,
            last_q_stats_buf=self.last_q_stats_buf,
            q_partial_buf=self._q_partial_buf,
            c_norm31_buf=self.c_norm31_buf,
            c_res31_buf=self.c_res31_buf,
        )

    def alloc_slot(self) -> int:
        if not self.free_slots:
            raise RuntimeError(
                f"DiffAR req_slot pool exhausted (max_num_reqs={self.max_num_reqs}, "
                f"active={len(self.states)})"
            )
        return self.free_slots.pop()

    def free_slot(self, slot: int) -> None:
        self.free_slots.append(slot)

    def b_priv(self, req_slot: int) -> int:
        return self.num_gpu_blocks + req_slot

    def _set_slot_bt_full(self, req_slot: int, clean_blocks: list[int], bp: int) -> None:
        n = len(clean_blocks)
        row_np = self.slot_dec_bt_np[req_slot]
        if n > 0:
            row_np[:n] = clean_blocks
        row_np[n] = bp
        self.slot_dec_bt_gpu[req_slot, : n + 1].copy_(
            self.slot_dec_bt_pin[req_slot, : n + 1], non_blocking=True
        )

    def _update_slot_bt_commit(
        self, req_slot: int, commit_blk_idx: int, phys_blk: int, bp: int, *, flush: bool = True
    ) -> tuple[int, int]:
        row_np = self.slot_dec_bt_np[req_slot]
        row_np[commit_blk_idx] = phys_blk
        c_end = commit_blk_idx + 1
        if commit_blk_idx + 1 < self.dec_bt_cols:
            row_np[commit_blk_idx + 1] = bp
            c_end = commit_blk_idx + 2
        if flush:
            self.slot_dec_bt_gpu[req_slot, commit_blk_idx:c_end].copy_(
                self.slot_dec_bt_pin[req_slot, commit_blk_idx:c_end],
                non_blocking=True,
            )
        return commit_blk_idx, c_end

    def _copy_idx_to_gpu(
        self, indices: list[int], pin_buf: torch.Tensor, gpu_buf: torch.Tensor
    ) -> torch.Tensor:
        n = len(indices)
        pin_buf.numpy()[:n] = indices
        dst = gpu_buf[:n]
        dst.copy_(pin_buf[:n], non_blocking=True)
        return dst

    def sync_states_after_update(self, scheduler_output: Any) -> None:
        """Mirror vLLM _update_states lifecycle: finished -> preempted -> new -> resumed."""
        for req_id in scheduler_output.finished_req_ids:
            st = self.states.pop(req_id, None)
            if st is not None:
                self._flush_full_block_stats(st)
                self._reset_slot_adaptive_bufs(st.req_slot)
                self.free_slot(st.req_slot)

        preempted = getattr(scheduler_output, "preempted_req_ids", None)
        if preempted:
            for req_id in preempted:
                st = self.states.pop(req_id, None)
                if st is not None:
                    self._reset_slot_adaptive_bufs(st.req_slot)
                    self.free_slot(st.req_slot)

        for new_req in scheduler_output.scheduled_new_reqs:
            rid = new_req.req_id
            old = self.states.pop(rid, None)
            if old is not None:
                self._reset_slot_adaptive_bufs(old.req_slot)
                self.free_slot(old.req_slot)
            slot = self.alloc_slot()
            self._reset_slot_adaptive_bufs(slot)
            self.states[rid] = DiffARReqState(req_slot=slot)

        req_data = scheduler_output.scheduled_cached_reqs
        resumed_ids = getattr(req_data, "resumed_req_ids", None) or ()
        for rid in resumed_ids:
            self.stats["resumed_preemptions"] += 1
            st = self.states.get(rid)
            if st is not None:
                st.reset_for_recompute()
                self._reset_slot_adaptive_bufs(st.req_slot)
            else:
                slot = self.alloc_slot()
                self._reset_slot_adaptive_bufs(slot)
                self.states[rid] = DiffARReqState(req_slot=slot)

        for rid in self.runner.input_batch.req_ids:
            if rid not in self.states:
                slot = self.alloc_slot()
                self._reset_slot_adaptive_bufs(slot)
                self.states[rid] = DiffARReqState(req_slot=slot)

    def on_tokens_sampled(
        self,
        req_ids: list[str],
        valid_sampled_token_ids: list[list[int]],
    ) -> None:
        adaptive = bool(getattr(self, "_adaptive_enabled", False))
        for req_idx, req_id in enumerate(req_ids):
            sampled = valid_sampled_token_ids[req_idx]
            if not sampled:
                continue
            st = self.states.get(req_id)
            if st is not None:
                st.revealed_ids.append(int(sampled[0]))
                st.offset += 1
                if adaptive:
                    st.blk_gen_count += 1
                    if st.blk_gen_count == self.cfg.block_size:
                        self._flush_full_block_stats(st)

    # ------------------------------------------------------------------
    # Heterogeneous execute_model (P1e -> Fused P1+P2 -> P2 -> P3r/P3e -> P4)
    # ------------------------------------------------------------------

    def execute_diffar_step(self, scheduler_output: Any) -> torch.Tensor:
        with self.runner.vllm_config.kernel_config.ir_op_priority.set_priority():
            return self._execute_diffar_step_inner(scheduler_output)

    def _execute_diffar_step_inner(self, scheduler_output: Any) -> torch.Tensor:
        r = self.runner
        cfg = self.cfg
        S = cfg.block_size
        k = cfg.stride_k
        eod_id = cfg.eod_token_id
        mask_id = cfg.mask_token_id
        arange_s = self._arange_s
        max_pos = self.max_model_len - 1
        adaptive = bool(getattr(self, "_adaptive_enabled", False))
        r_max = cfg.adaptive_r_max

        req_ids: list[str] = r.input_batch.req_ids
        num_reqs = len(req_ids)
        self.stats["steps"] += 1
        r.discard_request_mask.np[:num_reqs] = False

        p1e_tokens, p1e_positions, p1e_slots, p1e_qsl, p1e_seq_lens, p1e_bt_rows = [], [], [], [0], [], []
        p12_count, p2_count, p3r_count, p3r_max_n, p4_count = 0, 0, 0, 0, 0

        S1 = S + 1
        p12_cids_np, p12_cpos_np, p12_cslots_np = (
            self._p12_clean_ids.numpy(), self._p12_clean_pos.numpy(), self._p12_clean_slots.numpy()
        )
        p12_nids_np, p12_npos_np = self._p12_noisy_ids.numpy(), self._p12_noisy_pos.numpy()
        p12_rslots_np, p12_sl_np = self._p12_req_slots.numpy(), self._p12_seq_lens.numpy()
        p12_p2_plens_np = self._p12_p2_plens.numpy() if hasattr(self, "_p12_p2_plens") else None
        p12_dpos_np, p12_dslots_np = self._p12_dec_pos.numpy(), self._p12_dec_slots.numpy()
        p12_ptok_np, p12_pnull_np = self._p12_prev_tok.numpy(), self._p12_prev_null.numpy()
        p12_dsl_np = self._p12_dec_seq_lens.numpy()
        p12_req_indices: list[int] = []
        p12_is_identity = True
        bt_dirty = False
        bt_rmin, bt_rmax = self.max_num_reqs, 0
        bt_cmin, bt_cmax = self.dec_bt_cols, 0

        p2_ids_np, p2_pos_np = self._p2_noisy_ids.numpy(), self._p2_positions.numpy()
        p2_rslots_np, p2_plens_np = self._p2_req_slots.numpy(), self._p2_prefix_lens.numpy()

        has_p2r = self._p2r_noisy_ids is not None
        p2r_ids_np = self._p2r_noisy_ids.numpy() if has_p2r else None
        p2r_pos_np = self._p2r_positions.numpy() if has_p2r else None
        p2r_rslots_np = self._p2r_req_slots.numpy() if has_p2r else None
        p2r_plens_np = self._p2r_prefix_lens.numpy() if has_p2r else None

        p3r_rslots_np, p3r_bs_np = self._p3r_req_slots.numpy(), self._p3r_block_starts.numpy()
        p3r_ptok_np, p3r_pnull_np = self._p3r_prev_tok.numpy(), self._p3r_prev_null.numpy()
        p3r_pos_np, p3r_slots_np = self._p3r_positions.numpy(), self._p3r_slots.numpy()
        p3r_toffs_np = self._p3r_target_offs.numpy()
        p3r_req_indices: list[int] = []
        p3r_is_identity = True

        p3e_req_slots, p3e_offsets, p3e_prev_toks, p3e_prev_nulls = [], [], [], []
        p3e_positions, p3e_slots, p3e_qsl, p3e_seq_lens, p3e_bt_req_slots = [], [], [0], [], []
        p3e_logit_tok_indices, p3e_logit_req_indices = [], []

        p4_req_indices: list[int] = []
        p4_req_ids: list[str] = []
        pending_ref_list: list[tuple[int, str]] = []
        any_p4_eligible = False
        p4_is_identity = True

        p4_rslots_np, p4_offs_np = self._p4_req_slots.numpy(), self._p4_offsets.numpy()
        p4_ptok_np, p4_pnull_np = self._p4_prev_tok.numpy(), self._p4_prev_null.numpy()
        p4_pos_np, p4_slots_np, p4_sl_np = self._p4_positions.numpy(), self._p4_slots.numpy(), self._p4_seq_lens.numpy()
        p4_ages_np = self._p4_ages.numpy() if adaptive else None
        p4_brefs_np = self._p4_brefs.numpy() if adaptive else None
        p4_elig_np = self._p4_elig.numpy() if adaptive else None

        for req_idx, req_id in enumerate(req_ids):
            req_state = r.requests[req_id]
            st = self.states[req_id]
            vllm_blocks: list[int] = req_state.block_ids[0]
            rslot = st.req_slot
            bp = self.b_priv(rslot)

            if not st.is_prefilled:
                prompt_toks = req_state.prompt_token_ids
                out_toks = req_state.output_token_ids
                all_toks = prompt_toks if not out_toks else (prompt_toks + out_toks)
                lp = len(prompt_toks)
                l_known = len(all_toks)
                aligned_len = (l_known // S) * S
                block_start = aligned_len
                offset = l_known - block_start
                prompt_rem = (lp - block_start) if block_start < lp else 0
                # P1-3: Zero-FLOP preemption-resume refresh under adaptive_mode != "off"
                if adaptive and out_toks:
                    last_enc_offset = offset
                else:
                    last_enc_offset = prompt_rem + ((offset - prompt_rem) // k) * k

                st.block_start = block_start
                st.prompt_rem = prompt_rem
                st.offset = offset
                st.revealed_ids = list(all_toks[block_start:l_known])
                st.last_clean_tok = all_toks[block_start - 1] if block_start > 0 else -1
                st.prev_tok_hist.clear()
                st.prev_null_hist.clear()
                for off in range(offset + 1):
                    abs_pos = block_start + off
                    if abs_pos == 0:
                        st.prev_tok_hist.append(0)
                        st.prev_null_hist.append(True)
                    else:
                        pt = all_toks[abs_pos - 1]
                        st.prev_tok_hist.append(pt)
                        st.prev_null_hist.append(pt == eod_id)
                st.is_prefilled = True
                if adaptive:
                    st.age = 0 if out_toks else max(0, offset - prompt_rem)
                    st.blk_ref = 0
                    st.blk_started_full = False
                    st.blk_gen_count = 0
                    st.blk_stats_flushed = False
                    st.pending_refresh = False
                    st.pending_hold_age = 0
                    self._reset_slot_adaptive_bufs(rslot)

                n_clean_blks = aligned_len // S
                self._set_slot_bt_full(rslot, vllm_blocks[:n_clean_blks], bp)

                if aligned_len == S and offset == 0:
                    # Trap 1 fix: ONLY Lp==16 (offset==0) enters fused P1+P2+P4[0] and skips P4
                    base_t = p12_count * S
                    base_d = p12_count * S1
                    phys0 = vllm_blocks[0]
                    p12_cids_np[base_t : base_t + S] = all_toks[:S]
                    p12_cpos_np[base_t : base_t + S] = arange_s
                    p12_cslots_np[base_t : base_t + S] = phys0 * S + arange_s
                    p12_nids_np[p12_count] = mask_id
                    pos_row = S + arange_s
                    if S + S - 1 > max_pos:
                        np.minimum(pos_row, max_pos, out=pos_row)
                    p12_npos_np[p12_count] = pos_row
                    p12_rslots_np[p12_count] = rslot
                    p12_sl_np[p12_count] = S
                    if p12_p2_plens_np is not None:
                        p12_p2_plens_np[p12_count] = S
                    p12_dpos_np[base_d : base_d + S] = arange_s
                    p12_dpos_np[base_d + S] = S if S <= max_pos else max_pos
                    p12_dslots_np[base_d : base_d + S] = phys0 * S + arange_s
                    p12_dslots_np[base_d + S] = bp * S
                    p12_ptok_np[p12_count] = st.prev_tok_hist[0]
                    p12_pnull_np[p12_count] = st.prev_null_hist[0]
                    p12_dsl_np[p12_count] = S1
                    if req_idx != p12_count:
                        p12_is_identity = False
                    p12_req_indices.append(req_idx)
                    p12_count += 1
                    p4_is_identity = False
                    continue
                else:
                    if aligned_len > 0:
                        p1e_tokens.extend(all_toks[:aligned_len])
                        p1e_positions.extend(range(aligned_len))
                        for bi in range(n_clean_blks):
                            bslot = vllm_blocks[bi] * S
                            p1e_slots.extend(range(bslot, bslot + S))
                        p1e_qsl.append(len(p1e_tokens))
                        p1e_seq_lens.append(aligned_len)
                        p1e_bt_rows.append(vllm_blocks[:n_clean_blks])

                    p2_ids_np[p2_count, :last_enc_offset] = all_toks[block_start : block_start + last_enc_offset]
                    p2_ids_np[p2_count, last_enc_offset:] = mask_id
                    pos_row = block_start + arange_s
                    if block_start + S - 1 > max_pos:
                        np.minimum(pos_row, max_pos, out=pos_row)
                    p2_pos_np[p2_count] = pos_row
                    p2_rslots_np[p2_count] = rslot
                    p2_plens_np[p2_count] = block_start
                    p2_count += 1

                if offset > 0:
                    n_dec_toks = offset + 1
                    p3e_req_slots.extend([rslot] * n_dec_toks)
                    p3e_offsets.extend(range(n_dec_toks))
                    p3e_prev_toks.extend(st.prev_tok_hist)
                    p3e_prev_nulls.extend(st.prev_null_hist)
                    p3e_positions.extend(range(block_start, block_start + n_dec_toks))
                    base_bp = bp * S
                    p3e_slots.extend(range(base_bp, base_bp + n_dec_toks))
                    p3e_qsl.append(len(p3e_positions))
                    p3e_seq_lens.append(block_start + n_dec_toks)
                    p3e_bt_req_slots.append(rslot)
                    p3e_logit_tok_indices.append(len(p3e_positions) - 1)
                    p3e_logit_req_indices.append(req_idx)
                    p4_is_identity = False
                else:
                    if req_idx != p4_count:
                        p4_is_identity = False
                    p4_req_indices.append(req_idx)
                    if adaptive:
                        p4_req_ids.append(req_id)
                        assert p4_ages_np is not None and p4_brefs_np is not None and p4_elig_np is not None
                        p4_ages_np[p4_count] = 0
                        p4_brefs_np[p4_count] = 0
                        p4_elig_np[p4_count] = False
                    p4_rslots_np[p4_count] = rslot
                    p4_offs_np[p4_count] = 0
                    p4_ptok_np[p4_count] = st.prev_tok_hist[0]
                    p4_pnull_np[p4_count] = st.prev_null_hist[0]
                    p4_pos_np[p4_count] = block_start
                    p4_slots_np[p4_count] = bp * S
                    p4_sl_np[p4_count] = block_start + 1
                    p4_count += 1
            elif adaptive and st.offset != S and st.pending_refresh:
                # P0-5: Request was already triggered & held for coalesced refresh; skip P4 & hist append
                pending_ref_list.append((req_idx, req_id))
                p4_is_identity = False
                continue
            else:
                if st.offset == S:
                    self.stats["clean_commits"] += 1
                    commit_blk_idx = st.block_start // S
                    phys = vllm_blocks[commit_blk_idx]
                    c0, c1 = self._update_slot_bt_commit(rslot, commit_blk_idx, phys, bp, flush=False)
                    bt_dirty = True
                    if rslot < bt_rmin:
                        bt_rmin = rslot
                    if rslot + 1 > bt_rmax:
                        bt_rmax = rslot + 1
                    if c0 < bt_cmin:
                        bt_cmin = c0
                    if c1 > bt_cmax:
                        bt_cmax = c1
                    old_start = st.block_start
                    new_start = old_start + S

                    prev_tok = st.revealed_ids[-1]
                    prev_null = prev_tok == eod_id

                    base_t = p12_count * S
                    base_d = p12_count * S1
                    p12_cids_np[base_t : base_t + S] = st.revealed_ids
                    cpos_row = old_start + arange_s
                    p12_cpos_np[base_t : base_t + S] = cpos_row
                    cslots_row = phys * S + arange_s
                    p12_cslots_np[base_t : base_t + S] = cslots_row
                    p12_nids_np[p12_count] = mask_id
                    pos_row = new_start + arange_s
                    if new_start + S - 1 > max_pos:
                        np.minimum(pos_row, max_pos, out=pos_row)
                    p12_npos_np[p12_count] = pos_row
                    p12_rslots_np[p12_count] = rslot
                    p12_sl_np[p12_count] = new_start
                    if p12_p2_plens_np is not None:
                        p12_p2_plens_np[p12_count] = new_start
                    p12_dpos_np[base_d : base_d + S] = cpos_row
                    p12_dpos_np[base_d + S] = new_start if new_start <= max_pos else max_pos
                    p12_dslots_np[base_d : base_d + S] = cslots_row
                    p12_dslots_np[base_d + S] = bp * S
                    p12_ptok_np[p12_count] = prev_tok
                    p12_pnull_np[p12_count] = prev_null
                    p12_dsl_np[p12_count] = new_start + 1
                    if req_idx != p12_count:
                        p12_is_identity = False
                    p12_req_indices.append(req_idx)
                    p12_count += 1

                    st.last_clean_tok = prev_tok
                    st.block_start = new_start
                    st.prompt_rem = 0
                    st.offset = 0
                    st.revealed_ids.clear()
                    st.prev_tok_hist.clear()
                    st.prev_null_hist.clear()
                    st.prev_tok_hist.append(prev_tok)
                    st.prev_null_hist.append(prev_null)
                    if adaptive:
                        self._flush_full_block_stats(st)
                        st.age = 0
                        st.blk_ref = 0
                        st.blk_started_full = True
                        st.blk_gen_count = 0
                        st.blk_stats_flushed = False
                        st.pending_refresh = False
                        st.pending_hold_age = 0
                    p4_is_identity = False
                    continue
                else:
                    prev_tok = st.revealed_ids[-1]
                    prev_null = prev_tok == eod_id
                    st.prev_tok_hist.append(prev_tok)
                    st.prev_null_hist.append(prev_null)
                    if adaptive:
                        is_el = False
                        if st.offset > st.prompt_rem:
                            st.age += 1
                            is_el = (st.age >= 1) and (st.blk_ref < r_max)
                        assert p4_ages_np is not None and p4_brefs_np is not None and p4_elig_np is not None
                        p4_ages_np[p4_count] = st.age
                        p4_brefs_np[p4_count] = st.blk_ref
                        p4_elig_np[p4_count] = is_el
                        if is_el:
                            any_p4_eligible = True
                    elif st.offset > st.prompt_rem and (st.offset - st.prompt_rem) % k == 0:
                        # Opt-B2: Route fixed-stride k < 16 mid-block refresh into fused 36L P2+P3r+P4r!
                        assert (
                            p2r_ids_np is not None
                            and p2r_pos_np is not None
                            and p2r_rslots_np is not None
                            and p2r_plens_np is not None
                        )
                        pos_row = st.block_start + arange_s
                        if st.block_start + S - 1 > max_pos:
                            np.minimum(pos_row, max_pos, out=pos_row)
                        p2r_ids_np[p3r_count, : st.offset] = st.revealed_ids[: st.offset]
                        p2r_ids_np[p3r_count, st.offset :] = mask_id
                        p2r_pos_np[p3r_count] = pos_row
                        p2r_rslots_np[p3r_count] = rslot
                        p2r_plens_np[p3r_count] = st.block_start

                        self.stats["dec_rebuilds"] += 1
                        off = st.offset
                        n_tok = off + 1
                        if n_tok > p3r_max_n:
                            p3r_max_n = n_tok
                        p3r_rslots_np[p3r_count] = rslot
                        p3r_bs_np[p3r_count] = st.block_start
                        p3r_ptok_np[p3r_count, :n_tok] = st.prev_tok_hist[:n_tok]
                        p3r_ptok_np[p3r_count, n_tok:] = 0
                        p3r_pnull_np[p3r_count, :n_tok] = st.prev_null_hist[:n_tok]
                        p3r_pnull_np[p3r_count, n_tok:] = True
                        p3r_pos_np[p3r_count] = pos_row
                        p3r_slots_np[p3r_count, :n_tok] = bp * S + arange_s[:n_tok]
                        p3r_slots_np[p3r_count, n_tok:] = -1
                        p3r_toffs_np[p3r_count] = off
                        if req_idx != p3r_count:
                            p3r_is_identity = False
                        p3r_req_indices.append(req_idx)
                        p3r_count += 1
                        p4_is_identity = False
                        continue

                if req_idx != p4_count:
                    p4_is_identity = False
                p4_req_indices.append(req_idx)
                if adaptive:
                    p4_req_ids.append(req_id)
                p4_rslots_np[p4_count] = rslot
                p4_offs_np[p4_count] = st.offset
                p4_ptok_np[p4_count] = prev_tok
                p4_pnull_np[p4_count] = prev_null
                p4_pos_np[p4_count] = st.block_start + st.offset
                p4_slots_np[p4_count] = bp * S + st.offset
                p4_sl_np[p4_count] = st.block_start + st.offset + 1
                p4_count += 1

        # Opt-C: Single batched H2D bounding-box copy for all block-commit slot_dec_bt mutations
        if bt_dirty:
            self.slot_dec_bt_gpu[bt_rmin:bt_rmax, bt_cmin:bt_cmax].copy_(
                self.slot_dec_bt_pin[bt_rmin:bt_rmax, bt_cmin:bt_cmax],
                non_blocking=True,
            )

        fast_p124_only = (
            (not p1e_tokens)
            and (p2_count == 0)
            and (p3r_count == 0)
            and (not p3e_logit_req_indices)
            and (not pending_ref_list)
            and (p4_count == 0)
            and (p12_count == num_reqs)
            and p12_is_identity
        )
        fast_p3r_only = (
            (not p1e_tokens)
            and (p12_count == 0)
            and (p2_count == 0)
            and (not p3e_logit_req_indices)
            and (not pending_ref_list)
            and (p4_count == 0)
            and (p3r_count == num_reqs)
            and p3r_is_identity
        )
        fast_p4_only = (
            (p12_count == 0)
            and (p3r_count == 0)
            and (not p3e_logit_req_indices)
            and (not pending_ref_list)
            and (p4_count == num_reqs)
            and p4_is_identity
        )
        final_logits: torch.Tensor | None = (
            None
            if (fast_p124_only or fast_p3r_only or fast_p4_only)
            else torch.empty((num_reqs, cfg.padded_vocab_size), dtype=self.dtype, device=self.device)
        )

        # ---- Opt-D eligibility: cross-request mixed-batch L31..L35 piggybacking ----
        mix_bucket = (
            self.cg_manager.find_mix5l_bucket(p12_count, p4_count)
            if (p12_count > 0 and p4_count > 0)
            else None
        )
        use_mix5l = mix_bucket is not None

        # ---- Execute Phase 1a (Variable-length eager Clean Prefill) ----
        if p1e_tokens:
            self._exec_phase1_eager(p1e_tokens, p1e_positions, p1e_slots, p1e_qsl, p1e_seq_lens, p1e_bt_rows)

        # ---- Execute Fused Phase 1+2+4[0] (when NOT piggybacked via Opt-D Mix5L) ----
        if p12_count > 0 and not use_mix5l:
            self.stats["noisy_encodes"] += p12_count
            logits_p124 = self._exec_phase12_fused(p12_count)
            if fast_p124_only:
                return logits_p124
            assert final_logits is not None
            # MANDATORY shared-pool aliasing guard: copy out BEFORE P2/P234/P4 replay on self._pool!
            p12_idx_gpu = self._copy_idx_to_gpu(p12_req_indices, self._p12_ridx_pin, self._p12_ridx_gpu)
            final_logits.index_copy_(0, p12_idx_gpu, logits_p124)

        # ---- Execute Standalone Phase 2 (31L Noisy Encode strictly for initial/resumed prefills) ----
        if p2_count > 0:
            self.stats["noisy_encodes"] += p2_count
            self._exec_phase2_noisy_enc(p2_count)

        # ---- Execute Opt-B2 Fused 36L Mid-Block Refresh (P2+P3r+P4r for fixed k<16) ----
        if p3r_count > 0:
            self.stats["noisy_encodes"] += p3r_count
            logits_p3r = self._exec_phase234_refresh(p3r_count, p3r_max_n)
            if fast_p3r_only:
                return logits_p3r
            assert final_logits is not None
            # MANDATORY shared-pool aliasing guard: copy out BEFORE P4/Mix5L replays on self._pool!
            p3r_idx_gpu = self._copy_idx_to_gpu(p3r_req_indices, self._p3r_ridx_pin, self._p3r_ridx_gpu)
            final_logits.index_copy_(0, p3r_idx_gpu, logits_p3r)

        # ---- Execute Phase 3a (Eager 5L Initial Partial-Prompt Prefill with logits) ----
        if p3e_positions:
            self._exec_phase3_prefill_eager(
                p3e_req_slots, p3e_offsets, p3e_prev_toks, p3e_prev_nulls, p3e_positions, p3e_slots,
                p3e_qsl, p3e_seq_lens, p3e_bt_req_slots, p3e_logit_tok_indices, p3e_logit_req_indices,
                final_logits,
            )

        # ---- Execute Opt-D Mixed-Batch (P12 Enc31 + Unified 5L [17*B_c; 1*B_o]) ----
        precomputed_p4: tuple[torch.Tensor, torch.Tensor | None] | None = None
        if use_mix5l:
            assert mix_bucket is not None and final_logits is not None
            bc, bo = mix_bucket
            self.stats["noisy_encodes"] += p12_count
            logits_com, logits_oth, trig_oth = self.cg_manager.replay_mix5l(
                bc,
                bo,
                p12_count,
                p4_count,
                pin_clean_ids=self._p12_clean_ids,
                pin_clean_pos=self._p12_clean_pos,
                pin_clean_slots=self._p12_clean_slots,
                pin_noisy_ids=self._p12_noisy_ids,
                pin_noisy_pos=self._p12_noisy_pos,
                pin_com_req_slots=self._p12_req_slots,
                pin_com_seq_lens=self._p12_seq_lens,
                pin_com_p2_plens=self._p12_p2_plens,
                pin_com_dec_pos=self._p12_dec_pos,
                pin_com_dec_slots=self._p12_dec_slots,
                pin_com_prev_tok=self._p12_prev_tok,
                pin_com_prev_null=self._p12_prev_null,
                pin_com_dec_seq_lens=self._p12_dec_seq_lens,
                pin_oth_req_slots=self._p4_req_slots,
                pin_oth_offsets=self._p4_offsets,
                pin_oth_prev_tok=self._p4_prev_tok,
                pin_oth_prev_null=self._p4_prev_null,
                pin_oth_pos=self._p4_positions,
                pin_oth_slots=self._p4_slots,
                pin_oth_seq_lens=self._p4_seq_lens,
                pin_oth_ages=self._p4_ages if adaptive else None,
                pin_oth_blk_refs=self._p4_brefs if self._use_refresh_head else None,
                pin_oth_eligible=self._p4_elig if adaptive else None,
            )
            self.stats["mix5l_cg_replays"] += 1
            self.stats["p12_cg_replays"] += 1
            self.stats["p1_cg_replays"] += 1
            self.stats["cg_replays"] += 1
            # MANDATORY shared-pool aliasing guard: copy logits_com out BEFORE adaptive P234 replay!
            p12_idx_gpu = self._copy_idx_to_gpu(p12_req_indices, self._p12_ridx_pin, self._p12_ridx_gpu)
            final_logits.index_copy_(0, p12_idx_gpu, logits_com)
            precomputed_p4 = (logits_oth, trig_oth)

        # ---- Execute Phase 4 (+ In-Graph Adaptive + Fused 36L P234 + H_ref Coalescing) ----
        if p4_count > 0 or pending_ref_list:
            if not adaptive:
                if precomputed_p4 is not None:
                    logits_p4 = precomputed_p4[0]
                else:
                    logits_p4 = self._exec_phase4_dec_1tok(p4_count)
                if fast_p4_only:
                    return logits_p4
                assert final_logits is not None
                req_idx_gpu = self._copy_idx_to_gpu(p4_req_indices, self._p4_ridx_pin, self._p4_ridx_gpu)
                final_logits.index_copy_(0, req_idx_gpu, logits_p4)
            else:
                out_p4 = self._exec_phase4_with_l0_adaptive(
                    p4_count=p4_count,
                    p4_req_ids=p4_req_ids,
                    p4_req_indices=p4_req_indices,
                    any_p4_eligible=any_p4_eligible,
                    pending_ref_list=pending_ref_list,
                    fast_p4_only=fast_p4_only,
                    final_logits=final_logits,
                    precomputed_p4=precomputed_p4,
                )
                if fast_p4_only:
                    assert out_p4 is not None
                    return out_p4

        assert final_logits is not None
        return final_logits

    def _pack_bt(self, bt_rows: list[list[int]]) -> torch.Tensor:
        max_cols = max(1, max((len(row) for row in bt_rows), default=1))
        bt_np = np.zeros((len(bt_rows), max_cols), dtype=np.int32)
        for i, row in enumerate(bt_rows):
            if row:
                bt_np[i, : len(row)] = row
        return torch.from_numpy(bt_np).to(self.device, non_blocking=True)

    def _exec_phase1_eager(
        self,
        tokens: list[int],
        positions: list[int],
        slots: list[int],
        qsl: list[int],
        seq_lens: list[int],
        bt_rows: list[list[int]],
    ) -> None:
        ids_gpu = torch.tensor(tokens, dtype=torch.long, device=self.device)
        pos_gpu = torch.tensor(positions, dtype=torch.long, device=self.device)
        slots_gpu = torch.tensor(slots, dtype=torch.int64, device=self.device)
        qsl_cpu = torch.tensor(qsl, dtype=torch.int32)
        sl_cpu = torch.tensor(seq_lens, dtype=torch.int32)
        bt_gpu = self._pack_bt(bt_rows)
        attn_meta = build_phase_attn_metadata(
            self._attn_builder,
            self._layer_names_all,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=sl_cpu,
            block_table_gpu=bt_gpu,
            slot_mapping_gpu=slots_gpu,
            positions_gpu=pos_gpu,
            max_query_len=int((qsl_cpu[1:] - qsl_cpu[:-1]).max().item()),
            max_seq_len=int(sl_cpu.max().item()),
            is_prefilling=torch.ones((len(seq_lens),), dtype=torch.bool),
        )
        with set_forward_context(
            attn_meta,
            self.runner.vllm_config,
            num_tokens=len(tokens),
            slot_mapping={ln: slots_gpu for ln in self._layer_names_all},
        ):
            self.model.forward_clean_36l(ids_gpu, pos_gpu)

    def _exec_phase12_fused(self, b_com: int) -> torch.Tensor:
        bucket = self.cg_manager.find_p12_bucket(b_com)
        if bucket is not None:
            logits_0 = self.cg_manager.replay_p12_fused(
                bucket,
                b_com,
                pin_clean_ids=self._p12_clean_ids,
                pin_clean_pos=self._p12_clean_pos,
                pin_clean_slots=self._p12_clean_slots,
                pin_noisy_ids=self._p12_noisy_ids,
                pin_noisy_pos=self._p12_noisy_pos,
                pin_req_slots=self._p12_req_slots,
                pin_seq_lens=self._p12_seq_lens,
                pin_dec_pos=self._p12_dec_pos,
                pin_dec_slots=self._p12_dec_slots,
                pin_prev_tok=self._p12_prev_tok,
                pin_prev_null=self._p12_prev_null,
                pin_dec_seq_lens=self._p12_dec_seq_lens,
                pin_p2_prefix_lens=self._p12_p2_plens,
            )
            self.stats["p12_cg_replays"] += 1
            self.stats["p1_cg_replays"] += 1
            return logits_0

        S = self.cfg.block_size
        S1 = S + 1
        n_toks = b_com * S
        n_dec_toks = b_com * S1
        layer_names_enc = self._layer_names_all[: self.cfg.num_encoder_layers]
        layer_names_dec = self._layer_names_dec

        cids_gpu = self._p12_clean_ids[:n_toks].to(self.device, non_blocking=True)
        cpos_gpu = self._p12_clean_pos[:n_toks].to(self.device, non_blocking=True)
        cslots_gpu = self._p12_clean_slots[:n_toks].to(self.device, non_blocking=True)
        nids_gpu = self._p12_noisy_ids[:b_com].to(self.device, non_blocking=True)
        npos_gpu = self._p12_noisy_pos[:b_com].to(self.device, non_blocking=True)
        rslots_gpu = self._p12_req_slots[:b_com].to(self.device, non_blocking=True)
        dpos_gpu = self._p12_dec_pos[:n_dec_toks].to(self.device, non_blocking=True)
        dslots_gpu = self._p12_dec_slots[:n_dec_toks].to(self.device, non_blocking=True)
        ptok_gpu = self._p12_prev_tok[:b_com].to(self.device, non_blocking=True)
        pnull_gpu = self._p12_prev_null[:b_com].to(self.device, non_blocking=True)

        sl_cpu = self._p12_seq_lens[:b_com].clone()
        sl_gpu = sl_cpu.to(self.device, non_blocking=True)
        dsl_cpu = self._p12_dec_seq_lens[:b_com].clone()
        dsl_gpu = dsl_cpu.to(self.device, non_blocking=True)
        bt_dec_gpu = self.slot_dec_bt_gpu[rslots_gpu].contiguous()
        bt_enc_gpu = bt_dec_gpu[:, : self.dec_bt_cols - 1].contiguous()
        qsl_cpu = torch.arange(0, n_toks + 1, S, dtype=torch.int32)
        dqsl_cpu = torch.arange(0, n_dec_toks + 1, S1, dtype=torch.int32)
        is_pref = torch.ones((b_com,), dtype=torch.bool)

        attn_meta_enc = build_phase_attn_metadata(
            self._attn_builder,
            layer_names_enc,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=sl_cpu,
            block_table_gpu=bt_enc_gpu,
            slot_mapping_gpu=cslots_gpu,
            positions_gpu=cpos_gpu,
            max_query_len=S,
            max_seq_len=int(sl_cpu.max().item()),
            is_prefilling=is_pref,
            seq_lens_gpu=sl_gpu,
        )
        attn_meta_dec = build_phase_attn_metadata(
            self._attn_builder,
            layer_names_dec,
            self.device,
            query_start_loc_cpu=dqsl_cpu,
            seq_lens_cpu=dsl_cpu,
            block_table_gpu=bt_dec_gpu,
            slot_mapping_gpu=dslots_gpu,
            positions_gpu=dpos_gpu,
            max_query_len=S1,
            max_seq_len=int(dsl_cpu.max().item()),
            is_prefilling=is_pref,
            seq_lens_gpu=dsl_gpu,
        )
        attn_meta_all = {**attn_meta_enc, **attn_meta_dec}
        slot_map_all = {
            **{ln: cslots_gpu for ln in layer_names_enc},
            **{ln: dslots_gpu for ln in layer_names_dec},
        }
        with set_forward_context(
            attn_meta_all,
            self.runner.vllm_config,
            num_tokens=n_dec_toks,
            slot_mapping=slot_map_all,
        ):
            h_n, h_dec_0, logits_0 = self.model.forward_clean_commit_noisy_enc_and_p4_36l(
                cids_gpu, cpos_gpu, nids_gpu, npos_gpu,
                dpos_gpu, ptok_gpu, pnull_gpu, bt_enc_gpu, sl_gpu,
            )
        self.h_n_buf.index_copy_(0, rslots_gpu, h_n)
        if self._use_refresh_head:
            assert self.last_h_dec_buf is not None and self.last_q_stats_buf is not None
            q_0 = fused_logit_entropy_top2_triton(
                logits_0,
                valid_vocab_size=self.cfg.valid_vocab_size,
                _partial_buf=self._q_partial_buf,
            )
            self.last_h_dec_buf.index_copy_(0, rslots_gpu, h_dec_0)
            self.last_q_stats_buf.index_copy_(0, rslots_gpu, q_0)
        return logits_0

    def _exec_phase2_noisy_enc(self, b_enc: int, *, use_refresh_bufs: bool = False) -> None:
        if use_refresh_bufs:
            pin_ids, pin_pos = self._p2r_noisy_ids, self._p2r_positions
            pin_rslots, pin_plens = self._p2r_req_slots, self._p2r_prefix_lens
        else:
            pin_ids, pin_pos = self._p2_noisy_ids, self._p2_positions
            pin_rslots, pin_plens = self._p2_req_slots, self._p2_prefix_lens

        bucket = self.cg_manager.find_p2_bucket(b_enc)
        if bucket is not None:
            self.cg_manager.replay_p2(
                bucket,
                b_enc,
                pin_noisy_ids=pin_ids,
                pin_positions=pin_pos,
                pin_req_slots=pin_rslots,
                pin_prefix_lens=pin_plens,
            )
            self.stats["p2_cg_replays"] += 1
            return

        noisy_ids_gpu = pin_ids[:b_enc].to(self.device, non_blocking=True)
        pos_gpu = pin_pos[:b_enc].to(self.device, non_blocking=True)
        rslots_gpu = pin_rslots[:b_enc].to(self.device, non_blocking=True)
        prefix_lens_gpu = pin_plens[:b_enc].to(self.device, non_blocking=True)
        bt_gpu = self.slot_dec_bt_gpu[rslots_gpu, : self.dec_bt_cols - 1].contiguous()
        h_n = self.model.forward_noisy_encoder_31l(noisy_ids_gpu, pos_gpu, bt_gpu, prefix_lens_gpu)
        self.h_n_buf.index_copy_(0, rslots_gpu, h_n)

    def _exec_phase234_refresh(self, b_ref: int, max_n_reb: int) -> torch.Tensor:
        """Opt-B2: Execute fused 36L P2 + P3r + P4r mid-block refresh (CUDAGraph or eager fallback)."""
        assert (
            self._p2r_noisy_ids is not None
            and self._p2r_positions is not None
            and self._p2r_req_slots is not None
            and self._p2r_prefix_lens is not None
        )
        q_reb = self.cfg.block_size
        for qb in self.cg_manager.p234_q_buckets:
            if max_n_reb <= qb:
                q_reb = qb
                break
        self._p3r_seq_lens.numpy()[:b_ref] = self._p3r_block_starts.numpy()[:b_ref] + q_reb
        if q_reb in self._p3r_q_bufs:
            pin_ptok, pin_pnull, _pin_pos, pin_slots = self._p3r_q_bufs[q_reb]
            pin_ptok.numpy()[:b_ref] = self._p3r_prev_tok.numpy()[:b_ref, :q_reb]
            pin_pnull.numpy()[:b_ref] = self._p3r_prev_null.numpy()[:b_ref, :q_reb]
            pin_slots.numpy()[:b_ref] = self._p3r_slots.numpy()[:b_ref, :q_reb]
        else:
            pin_ptok, pin_pnull = self._p3r_prev_tok, self._p3r_prev_null
            pin_slots = self._p3r_slots

        bucket = self.cg_manager.find_p234_bucket(q_reb, b_ref)
        if bucket is not None:
            self.stats["p234_cg_replays"] += 1
            self.stats["p3_cg_replays"] += 1
            self.stats["p2_cg_replays"] += 1
            return self.cg_manager.replay_p234_refresh(
                q_reb,
                bucket,
                b_ref,
                pin_req_slots=self._p2r_req_slots,
                pin_noisy_ids=self._p2r_noisy_ids,
                pin_positions_16=self._p2r_positions,
                pin_p2_prefix_lens=self._p2r_prefix_lens,
                pin_prev_tok=pin_ptok,
                pin_prev_null=pin_pnull,
                pin_slots=pin_slots,
                pin_p3_seq_lens=self._p3r_seq_lens,
                pin_target_offs=self._p3r_target_offs,
            )

        # Eager fallback (matches fused 36L P2 + P3r + P4r semantics identically)
        n_toks = b_ref * q_reb
        rslots_gpu = self._p2r_req_slots[:b_ref].to(self.device, non_blocking=True)
        noisy_ids_gpu = self._p2r_noisy_ids[:b_ref].to(self.device, non_blocking=True)
        pos16_gpu = self._p2r_positions[:b_ref].to(self.device, non_blocking=True)
        p2_plens_gpu = self._p2r_prefix_lens[:b_ref].to(self.device, non_blocking=True)
        bt_full_gpu = self.slot_dec_bt_gpu[rslots_gpu].contiguous()
        h_n = self.model.forward_noisy_encoder_31l(noisy_ids_gpu, pos16_gpu, bt_full_gpu, p2_plens_gpu)
        self.h_n_buf.index_copy_(0, rslots_gpu, h_n)

        h_in = (
            h_n if q_reb == self.cfg.block_size else h_n[:, :q_reb, :].contiguous()
        ).view(n_toks, self.cfg.hidden_size)
        pos_gpu = (
            pos16_gpu if q_reb == self.cfg.block_size else pos16_gpu[:, :q_reb].contiguous()
        ).view(-1)
        prev_tok_gpu = pin_ptok[:b_ref].to(self.device, non_blocking=True).reshape(-1)
        prev_null_gpu = pin_pnull[:b_ref].to(self.device, non_blocking=True).reshape(-1)
        slots_gpu = pin_slots[:b_ref].to(self.device, non_blocking=True).reshape(-1)
        sl_cpu = self._p3r_seq_lens[:b_ref].clone()
        sl_gpu = sl_cpu.to(self.device, non_blocking=True)
        qsl_cpu = torch.arange(0, n_toks + 1, q_reb, dtype=torch.int32)
        attn_meta = build_phase_attn_metadata(
            self._attn_builder,
            self._layer_names_dec,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=sl_cpu,
            block_table_gpu=bt_full_gpu,
            slot_mapping_gpu=slots_gpu,
            positions_gpu=pos_gpu,
            max_query_len=q_reb,
            max_seq_len=max(int(sl_cpu.max().item()), q_reb),
            is_prefilling=torch.ones((b_ref,), dtype=torch.bool),
            seq_lens_gpu=sl_gpu,
        )
        with set_forward_context(
            attn_meta,
            self.runner.vllm_config,
            num_tokens=n_toks,
            slot_mapping={ln: slots_gpu for ln in self._layer_names_dec},
        ):
            u_fused = self.model.fuse_hidden(h_in, prev_tok_gpu, prev_null_gpu)
            toffs_gpu = self._p3r_target_offs[:b_ref].to(self.device, non_blocking=True)
            target_tok_idx = torch.arange(b_ref, dtype=torch.long, device=self.device) * q_reb + toffs_gpu
            h_last = self.model.forward_decoder_5l(
                u_fused,
                pos_gpu,
                return_logits=False,
                kv_only=False,
                target_tok_indices=target_tok_idx,
            )
            assert h_last is not None
            logits_r = self.model.compute_logits(h_last)
            assert logits_r is not None
        if self._use_refresh_head:
            assert self.last_h_dec_buf is not None and self.last_q_stats_buf is not None
            q_r = fused_logit_entropy_top2_triton(
                logits_r,
                valid_vocab_size=self.cfg.valid_vocab_size,
                _partial_buf=self._q_partial_buf,
            )
            self.last_h_dec_buf.index_copy_(0, rslots_gpu, h_last)
            self.last_q_stats_buf.index_copy_(0, rslots_gpu, q_r)
        return logits_r

    def _exec_phase3_prefill_eager(
        self,
        req_slots: list[int],
        offsets: list[int],
        prev_toks: list[int],
        prev_nulls: list[bool],
        positions: list[int],
        slots: list[int],
        qsl: list[int],
        seq_lens: list[int],
        bt_req_slots: list[int],
        logit_tok_indices: list[int],
        logit_req_indices: list[int],
        final_logits: torch.Tensor | None,
    ) -> None:
        slot_t = torch.tensor(req_slots, dtype=torch.long, device=self.device)
        off_t = torch.tensor(offsets, dtype=torch.long, device=self.device)
        h_in = self.h_n_buf[slot_t, off_t]
        prev_tok_gpu = torch.tensor(prev_toks, dtype=torch.long, device=self.device)
        prev_null_gpu = torch.tensor(prev_nulls, dtype=torch.bool, device=self.device)
        pos_gpu = torch.tensor(positions, dtype=torch.long, device=self.device)
        slots_gpu = torch.tensor(slots, dtype=torch.int64, device=self.device)
        qsl_cpu = torch.tensor(qsl, dtype=torch.int32)
        sl_cpu = torch.tensor(seq_lens, dtype=torch.int32)
        bt_rslots_gpu = torch.tensor(bt_req_slots, dtype=torch.long, device=self.device)
        bt_gpu = self.slot_dec_bt_gpu[bt_rslots_gpu].contiguous()
        attn_meta = build_phase_attn_metadata(
            self._attn_builder,
            self._layer_names_dec,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=sl_cpu,
            block_table_gpu=bt_gpu,
            slot_mapping_gpu=slots_gpu,
            positions_gpu=pos_gpu,
            max_query_len=int((qsl_cpu[1:] - qsl_cpu[:-1]).max().item()),
            max_seq_len=int(sl_cpu.max().item()),
            is_prefilling=torch.ones((len(seq_lens),), dtype=torch.bool),
        )
        with set_forward_context(
            attn_meta,
            self.runner.vllm_config,
            num_tokens=len(positions),
            slot_mapping={ln: slots_gpu for ln in self._layer_names_dec},
        ):
            u_fused = self.model.fuse_hidden(h_in, prev_tok_gpu, prev_null_gpu)
            if logit_tok_indices:
                assert final_logits is not None
                idx_gpu = torch.tensor(logit_tok_indices, dtype=torch.long, device=self.device)
                hidden_last = self.model.forward_decoder_5l(
                    u_fused, pos_gpu, return_logits=False, target_tok_indices=idx_gpu
                )
                assert hidden_last is not None
                logits_p3 = self.model.compute_logits(hidden_last)
                assert logits_p3 is not None
                req_idx_gpu = torch.tensor(logit_req_indices, dtype=torch.long, device=self.device)
                final_logits.index_copy_(0, req_idx_gpu, logits_p3)
                if self._use_refresh_head:
                    assert self.last_h_dec_buf is not None and self.last_q_stats_buf is not None
                    self.last_h_dec_buf.index_copy_(0, bt_rslots_gpu, hidden_last)
                    q_p3 = fused_logit_entropy_top2_triton(
                        logits_p3,
                        valid_vocab_size=self.cfg.valid_vocab_size,
                        _partial_buf=self._q_partial_buf,
                    )
                    self.last_q_stats_buf.index_copy_(0, bt_rslots_gpu, q_p3)
            else:
                self.model.forward_decoder_5l(u_fused, pos_gpu, return_logits=False, kv_only=True)

    def _exec_phase4_dec_1tok(self, b_dec: int) -> torch.Tensor:
        bucket = self.cg_manager.find_bucket(b_dec)
        if bucket is not None:
            self.stats["cg_replays"] += 1
            return self.cg_manager.replay_p4(
                bucket,
                b_dec,
                pin_req_slots=self._p4_req_slots,
                pin_offsets=self._p4_offsets,
                pin_prev_tok=self._p4_prev_tok,
                pin_prev_null=self._p4_prev_null,
                pin_positions=self._p4_positions,
                pin_slots=self._p4_slots,
                pin_seq_lens=self._p4_seq_lens,
                pin_meta_raw=self._p4_meta_raw_pin,
            )

        self.stats["eager_dec_steps"] += 1
        rslots_gpu = self._p4_req_slots[:b_dec].to(self.device, non_blocking=True)
        offs_gpu = self._p4_offsets[:b_dec].to(self.device, non_blocking=True)
        h_in = self.h_n_buf[rslots_gpu, offs_gpu]
        prev_tok_gpu = self._p4_prev_tok[:b_dec].to(self.device, non_blocking=True)
        prev_null_gpu = self._p4_prev_null[:b_dec].to(self.device, non_blocking=True)
        pos_gpu = self._p4_positions[:b_dec].to(self.device, non_blocking=True)
        slots_gpu = self._p4_slots[:b_dec].to(self.device, non_blocking=True)
        sl_cpu = self._p4_seq_lens[:b_dec].clone()
        sl_gpu = sl_cpu.to(self.device, non_blocking=True)
        bt_gpu = self.slot_dec_bt_gpu[rslots_gpu].contiguous()
        qsl_cpu = torch.arange(0, b_dec + 1, dtype=torch.int32)
        attn_meta = build_phase_attn_metadata(
            self._attn_builder,
            self._layer_names_dec,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=sl_cpu,
            block_table_gpu=bt_gpu,
            slot_mapping_gpu=slots_gpu,
            positions_gpu=pos_gpu,
            max_query_len=1,
            max_seq_len=int(sl_cpu.max().item()),
            is_prefilling=torch.zeros((b_dec,), dtype=torch.bool),
            seq_lens_gpu=sl_gpu,
        )
        with set_forward_context(
            attn_meta,
            self.runner.vllm_config,
            num_tokens=b_dec,
            slot_mapping={ln: slots_gpu for ln in self._layer_names_dec},
        ):
            u_fused = self.model.fuse_hidden(h_in, prev_tok_gpu, prev_null_gpu)
            logits = self.model.forward_decoder_5l(u_fused, pos_gpu, return_logits=True)
            assert logits is not None
            return logits

    def _exec_phase4_adaptive_1tok(self, b_dec: int) -> tuple[torch.Tensor, torch.Tensor]:
        """P0-1: Execute P4 + entropy + head/age_entropy + history update + trig_mask in ONE CUDAGraph."""
        bucket = self.cg_manager.find_bucket(b_dec)
        if bucket is not None:
            self.stats["cg_replays"] += 1
            return self.cg_manager.replay_p4_adaptive(
                bucket,
                b_dec,
                pin_req_slots=self._p4_req_slots,
                pin_offsets=self._p4_offsets,
                pin_prev_tok=self._p4_prev_tok,
                pin_prev_null=self._p4_prev_null,
                pin_positions=self._p4_positions,
                pin_slots=self._p4_slots,
                pin_seq_lens=self._p4_seq_lens,
                pin_ages=self._p4_ages,
                pin_blk_refs=self._p4_brefs if self._use_refresh_head else None,
                pin_eligible=self._p4_elig,
                pin_meta_raw=self._p4_meta_raw_pin,
            )

        # Eager fallback (matches in-graph semantics identically)
        cfg = self.cfg
        S = cfg.block_size
        self.stats["eager_dec_steps"] += 1
        rslots_gpu = self._p4_req_slots[:b_dec].to(self.device, non_blocking=True)
        offs_gpu = self._p4_offsets[:b_dec].to(self.device, non_blocking=True)
        h_in = self.h_n_buf[rslots_gpu, offs_gpu]
        prev_tok_gpu = self._p4_prev_tok[:b_dec].to(self.device, non_blocking=True)
        prev_null_gpu = self._p4_prev_null[:b_dec].to(self.device, non_blocking=True)
        pos_gpu = self._p4_positions[:b_dec].to(self.device, non_blocking=True)
        slots_gpu = self._p4_slots[:b_dec].to(self.device, non_blocking=True)
        ages_gpu = self._p4_ages[:b_dec].to(self.device, non_blocking=True)
        elig_gpu = self._p4_elig[:b_dec].to(self.device, non_blocking=True)
        sl_cpu = self._p4_seq_lens[:b_dec].clone()
        sl_gpu = sl_cpu.to(self.device, non_blocking=True)
        bt_gpu = self.slot_dec_bt_gpu[rslots_gpu].contiguous()
        qsl_cpu = torch.arange(0, b_dec + 1, dtype=torch.int32)
        attn_meta = build_phase_attn_metadata(
            self._attn_builder,
            self._layer_names_dec,
            self.device,
            query_start_loc_cpu=qsl_cpu,
            seq_lens_cpu=sl_cpu,
            block_table_gpu=bt_gpu,
            slot_mapping_gpu=slots_gpu,
            positions_gpu=pos_gpu,
            max_query_len=1,
            max_seq_len=int(sl_cpu.max().item()),
            is_prefilling=torch.zeros((b_dec,), dtype=torch.bool),
            seq_lens_gpu=sl_gpu,
        )
        with set_forward_context(
            attn_meta,
            self.runner.vllm_config,
            num_tokens=b_dec,
            slot_mapping={ln: slots_gpu for ln in self._layer_names_dec},
        ):
            if self._use_refresh_head:
                u_fused, prev_emb = self.model.fuse_hidden_with_emb(h_in, prev_tok_gpu, prev_null_gpu)
                h_dec, logits = self.model.forward_decoder_5l_with_hidden(u_fused, pos_gpu)
            else:
                u_fused = self.model.fuse_hidden(h_in, prev_tok_gpu, prev_null_gpu)
                logits = self.model.forward_decoder_5l(u_fused, pos_gpu, return_logits=True)
                assert logits is not None
                prev_emb = None
                h_dec = None

        q_p4 = fused_logit_entropy_top2_triton(
            logits,
            valid_vocab_size=cfg.valid_vocab_size,
            _partial_buf=self._q_partial_buf,
        )
        if self._use_refresh_head:
            assert self.model.refresh_head is not None
            assert h_dec is not None and prev_emb is not None
            assert self.last_h_dec_buf is not None and self.last_q_stats_buf is not None
            brefs_gpu = self._p4_brefs[:b_dec].to(self.device, non_blocking=True)
            scores = self.model.refresh_head.score_policy_fast(
                h_in,
                h_dec,
                self.last_h_dec_buf[rslots_gpu],
                prev_emb,
                ages_gpu,
                offs_gpu,
                brefs_gpu,
                q_p4,
                self.last_q_stats_buf[rslots_gpu],
                policy=cfg.refresh_policy,
            )
            trig_gpu = (elig_gpu & (scores > cfg.adaptive_tau)).to(torch.uint8)
            self.last_h_dec_buf.index_copy_(0, rslots_gpu, h_dec)
            self.last_q_stats_buf.index_copy_(0, rslots_gpu, q_p4)
        else:
            scores = (ages_gpu.float() / float(S)) * q_p4[:, 0]
            trig_gpu = (elig_gpu & (scores > cfg.adaptive_tau)).to(torch.uint8)
        return logits, trig_gpu

    def _exec_phase4_with_l0_adaptive(
        self,
        *,
        p4_count: int,
        p4_req_ids: list[str],
        p4_req_indices: list[int],
        any_p4_eligible: bool,
        pending_ref_list: list[tuple[int, str]],
        fast_p4_only: bool,
        final_logits: torch.Tensor | None,
        precomputed_p4: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> torch.Tensor | None:
        cfg = self.cfg
        S = cfg.block_size
        mask_id = cfg.mask_token_id
        arange_s = self._arange_s
        max_pos = self.max_model_len - 1
        astats = self.adaptive_stats

        logits_p4: torch.Tensor | None = None
        newly_trig_p4_idx: list[int] = []
        if p4_count > 0:
            if precomputed_p4 is not None:
                logits_p4, trig_mask_gpu = precomputed_p4
                assert trig_mask_gpu is not None
            else:
                logits_p4, trig_mask_gpu = self._exec_phase4_adaptive_1tok(p4_count)
            # P0-1: Sync ONLY 1 pinned uint8[p4_count] slice when any row is eligible
            if any_p4_eligible:
                self._trig_pin[:p4_count].copy_(trig_mask_gpu[:p4_count])
                trig_np = self._trig_pin.numpy()[:p4_count]
                newly_trig_p4_idx = np.nonzero(trig_np)[0].tolist()

        # Combined refresh candidate set: (req_idx, req_id, p4_i_or_-1)
        all_ref: list[tuple[int, str, int]] = [
            (ridx, rid, -1) for ridx, rid in pending_ref_list
        ]
        for p4_i in newly_trig_p4_idx:
            all_ref.append((p4_req_indices[p4_i], p4_req_ids[p4_i], p4_i))

        if not all_ref:
            if fast_p4_only:
                assert logits_p4 is not None
                return logits_p4
            assert final_logits is not None and logits_p4 is not None
            req_idx_gpu = self._copy_idx_to_gpu(p4_req_indices, self._p4_ridx_pin, self._p4_ridx_gpu)
            final_logits.index_copy_(0, req_idx_gpu, logits_p4)
            return None

        # ---- P0-5: H_ref bounded-delay refresh coalescing via native discard_request_mask ----
        hold_steps = cfg.refresh_coalesce_hold_steps
        n_decode = len(pending_ref_list) + p4_count
        min_coalesce = max(8, n_decode // 4)
        max_hold_age = max(self.states[rid].pending_hold_age for _, rid, _ in all_ref)
        should_hold = (
            hold_steps > 0
            and p4_count > 4
            and 0 < len(all_ref) < min_coalesce
            and len(all_ref) < n_decode
            and max_hold_age < hold_steps
        )
        if should_hold:
            discard_np = self.runner.discard_request_mask.np
            for ridx, rid, _ in all_ref:
                discard_np[ridx] = True
                st = self.states[rid]
                st.pending_refresh = True
                st.pending_hold_age += 1
            astats["hold_steps"] += 1
            astats["held_req_steps"] += len(all_ref)

            if fast_p4_only:
                assert logits_p4 is not None
                return logits_p4
            assert final_logits is not None
            if logits_p4 is not None:
                req_idx_gpu = self._copy_idx_to_gpu(p4_req_indices, self._p4_ridx_pin, self._p4_ridx_gpu)
                final_logits.index_copy_(0, req_idx_gpu, logits_p4)
            if pending_ref_list:
                skip_idx_gpu = self._copy_idx_to_gpu(
                    [ridx for ridx, _ in pending_ref_list], self._skip_ridx_pin, self._skip_ridx_gpu
                )
                final_logits.index_fill_(0, skip_idx_gpu, 0.0)
            return None

        # ---- Shared CUDAGraph pool aliasing guard! ----
        # Copy first-pass logits_p4 OUT of the shared CUDAGraph pool BEFORE replaying P2r / Fused P3r+P4r.
        out_logits: torch.Tensor | None = None
        if logits_p4 is not None:
            if fast_p4_only:
                out_logits = logits_p4.clone()
            else:
                assert final_logits is not None
                req_idx_gpu = self._copy_idx_to_gpu(p4_req_indices, self._p4_ridx_pin, self._p4_ridx_gpu)
                final_logits.index_copy_(0, req_idx_gpu, logits_p4)

        # ---- Stage coalesced refresh rows into race-free P2r + Fused P3r+P4r pinned buffers ----
        b_ref = len(all_ref)
        p2r_ids_np, p2r_pos_np = self._p2r_noisy_ids.numpy(), self._p2r_positions.numpy()
        p2r_rslots_np, p2r_plens_np = self._p2r_req_slots.numpy(), self._p2r_prefix_lens.numpy()
        p3r_rslots_np, p3r_bs_np = self._p3r_req_slots.numpy(), self._p3r_block_starts.numpy()
        p3r_ptok_np, p3r_pnull_np = self._p3r_prev_tok.numpy(), self._p3r_prev_null.numpy()
        p3r_pos_np, p3r_slots_np = self._p3r_positions.numpy(), self._p3r_slots.numpy()
        p3r_toffs_np = self._p3r_target_offs.numpy()

        p3r_max_n = 0
        ref_req_indices: list[int] = []
        ref_p4_indices: list[int] = []
        for bi, (ridx, rid, p4_i) in enumerate(all_ref):
            st = self.states[rid]
            rslot = st.req_slot
            bp = self.b_priv(rslot)
            off = st.offset
            bs = st.block_start
            n_tok = off + 1  # P0-2: include target step `off` in single-pass Fused P3r+P4r

            pos_row = bs + arange_s
            if bs + S - 1 > max_pos:
                np.minimum(pos_row, max_pos, out=pos_row)

            # P2r: 31L noisy re-encode with revealed tokens 0..off-1, masks off..S-1
            p2r_ids_np[bi, :off] = st.revealed_ids[:off]
            p2r_ids_np[bi, off:] = mask_id
            p2r_pos_np[bi] = pos_row
            p2r_rslots_np[bi] = rslot
            p2r_plens_np[bi] = bs

            # Fused P3r+P4r: 5L RebuildAndDecode over 0..off (writes b_priv[0..off], slot_mapping[off+1:]=-1)
            if n_tok > p3r_max_n:
                p3r_max_n = n_tok
            p3r_rslots_np[bi] = rslot
            p3r_bs_np[bi] = bs
            p3r_ptok_np[bi, :n_tok] = st.prev_tok_hist[:n_tok]
            p3r_ptok_np[bi, n_tok:] = 0
            p3r_pnull_np[bi, :n_tok] = st.prev_null_hist[:n_tok]
            p3r_pnull_np[bi, n_tok:] = True
            p3r_pos_np[bi] = pos_row
            p3r_slots_np[bi, :n_tok] = bp * S + arange_s[:n_tok]
            p3r_slots_np[bi, n_tok:] = -1
            p3r_toffs_np[bi] = off

            ref_req_indices.append(ridx)
            if p4_i >= 0:
                ref_p4_indices.append(p4_i)

            astats["total_refreshes"] += 1
            astats["discarded_p4"] += 1
            astats["sum_trig_age"] += st.age
            astats["sum_trig_off"] += off
            st.blk_ref += 1
            st.age = 0
            st.pending_refresh = False
            st.pending_hold_age = 0

        astats["flush_steps"] += 1
        astats["coalesced_reqs"] += b_ref
        if b_ref > astats["max_batch_ref"]:
            astats["max_batch_ref"] = b_ref

        self.stats["noisy_encodes"] += b_ref
        self.stats["dec_rebuilds"] += b_ref
        logits_r = self._exec_phase234_refresh(b_ref, p3r_max_n)

        if fast_p4_only:
            assert out_logits is not None
            ref_p4_idx_gpu = self._copy_idx_to_gpu(ref_p4_indices, self._ref_ridx_pin, self._ref_ridx_gpu)
            out_logits.index_copy_(0, ref_p4_idx_gpu, logits_r)
            return out_logits

        assert final_logits is not None
        ref_req_idx_gpu = self._copy_idx_to_gpu(ref_req_indices, self._ref_ridx_pin, self._ref_ridx_gpu)
        final_logits.index_copy_(0, ref_req_idx_gpu, logits_r)
        return None


def is_diffar_runner(runner: Any) -> bool:
    """Return True iff the runner hosts a DiffARQwen3ForCausalLM model."""
    model = getattr(runner, "model", None)
    if model is None:
        return False
    raw = runner.get_model() if hasattr(runner, "get_model") else model
    return isinstance(raw, DiffARQwen3ForCausalLM)


def get_or_create_ctrl(runner: Any) -> DiffARRunnerController:
    """Lazily attach and return the DiffARRunnerController for a DiffAR runner."""
    ctrl = getattr(runner, "_diffar_ctrl", None)
    if ctrl is None:
        raw = runner.get_model()
        assert isinstance(raw, DiffARQwen3ForCausalLM)
        ctrl = DiffARRunnerController(runner, raw)
        runner._diffar_ctrl = ctrl
    return ctrl
