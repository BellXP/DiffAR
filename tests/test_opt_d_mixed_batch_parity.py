"""Direct parity & staggered-CB verification for Opt-D (cross-request mixed-batch L31..L35 piggybacking)."""

from __future__ import annotations

import gc
import os
import time

import pytest
import torch

HF_MODEL = "/public/hf_models/Qwen3-4B"
ADAPTER_DIR = "/xupeng/exp_runs/diffar/updates/v12_qwen3_31_5/exports/BellXP_DiffAR-Qwen3-4B-Adapter"
TV_HEAD_CKPT = "/xupeng/exp_runs/diffar/updates/v13_qwen3_adaptive_20261224/checkpoints/v13_head_tv_10stream.safetensors"


def _make_llm(adaptive_mode: str, max_num_seqs: int = 32, max_model_len: int = 512, stride_k: int = 16):
    from vllm import LLM

    add_cfg = {
        "adapter_path": ADAPTER_DIR,
        "stride_k": stride_k,
        "enable_cudagraph": True,
        "adaptive_mode": adaptive_mode,
        "adaptive_tau": 0.2,
        "adaptive_r_max": 8,
        "refresh_policy": "geom",
        "refresh_coalesce_hold_steps": 0,
    }
    if adaptive_mode == "refresh_head":
        add_cfg["refresh_head_path"] = TV_HEAD_CKPT
    t0 = time.perf_counter()
    llm = LLM(
        model=HF_MODEL,
        tokenizer=HF_MODEL,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max(16384, max_num_seqs * 16),
        gpu_memory_utilization=0.40,
        block_size=16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        disable_cascade_attn=True,
        async_scheduling=False,
        enforce_eager=True,
        hf_overrides={"architectures": ["DiffARQwen3ForCausalLM"]},
        additional_config={"diffar": add_cfg},
    )
    dt = time.perf_counter() - t0
    return llm, dt


def _destroy_llm(llm):
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def _get_ctrl(llm):
    return llm.llm_engine.model_executor.driver_worker.worker.model_runner._diffar_ctrl


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("adaptive_mode", ["off", "age_entropy", "refresh_head"])
def test_opt_d_mixed_batch_parity(adaptive_mode: str):
    from vllm import SamplingParams

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    llm, init_s = _make_llm(adaptive_mode, max_num_seqs=32, max_model_len=512, stride_k=16)
    try:
        ctrl = _get_ctrl(llm)
        cgm = ctrl.cg_manager
        S = 16
        S1 = 17
        assert len(cgm.p12_enc31_graphs) > 0, "p12_enc31_graphs missing!"
        assert len(cgm.p14_mix5l_graphs) > 0, "p14_mix5l_graphs missing!"
        print(
            f"\n[Opt-D {adaptive_mode}] init={init_s:.2f}s, "
            f"enc31={list(cgm.p12_enc31_graphs.keys())}, mix5l={len(cgm.p14_mix5l_graphs)} graphs"
        )

        # ---- 1) Direct parity vs 1D (p12_graphs + graphs) for (b_com=3, b_other=5) -> (4, 8) ----
        b_com, b_oth = 3, 5
        bc, bo = cgm.find_mix5l_bucket(b_com, b_oth)
        assert (bc, bo) == (4, 8), f"Unexpected mix5l bucket: {(bc, bo)}"
        runner = ctrl.runner
        torch.manual_seed(123)

        com_rslots = [0, 1, 2]
        oth_rslots = [3, 4, 5, 6, 7]
        com_old_starts = [16, 32, 48]
        oth_bs = [16, 32, 16, 48, 32]
        oth_offs = [3, 7, 1, 11, 5]
        oth_ages = [2, 5, 1, 8, 4]
        oth_brefs = [0, 1, 0, 2, 1]
        oth_elig = [True, True, False, True, True]

        # Populate clean prefix KV caches (L0..L35) and disjoint block tables
        next_blk = 10
        com_phys = []
        for i, rs in enumerate(com_rslots):
            n_pre = com_old_starts[i] // S
            pre_blks = list(range(next_blk, next_blk + n_pre))
            next_blk += n_pre
            phys_c = next_blk
            next_blk += 1
            com_phys.append((pre_blks, phys_c))
            bp = ctrl.b_priv(rs)
            ctrl._set_slot_bt_full(rs, pre_blks + [phys_c], bp)
            for li in range(36):
                kv = runner.kv_caches[li]
                bdim = 1 if kv.shape[0] == 2 else 0
                for cb in pre_blks:
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = cb
                    kv[tuple(sl)].normal_(0.0, 0.1)

        for i, rs in enumerate(oth_rslots):
            n_pre = oth_bs[i] // S
            pre_blks = list(range(next_blk, next_blk + n_pre))
            next_blk += n_pre
            bp = ctrl.b_priv(rs)
            ctrl._set_slot_bt_full(rs, pre_blks, bp)
            ctrl.h_n_buf[rs].normal_(0.0, 0.2)
            for li in range(36):
                kv = runner.kv_caches[li]
                bdim = 1 if kv.shape[0] == 2 else 0
                for cb in pre_blks:
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = cb
                    kv[tuple(sl)].normal_(0.0, 0.1)
                if li >= 31:
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = bp
                    sl[bdim + 1] = slice(0, oth_offs[i])
                    kv[tuple(sl)].normal_(0.0, 0.1)

        # Save initial adaptive history buffers
        init_h_dec = ctrl.last_h_dec_buf.clone() if ctrl._use_refresh_head else None
        init_q_stats = ctrl.last_q_stats_buf.clone() if ctrl._use_refresh_head else None
        if init_h_dec is not None:
            for rs in oth_rslots:
                init_h_dec[rs].normal_(0.0, 0.2)
                init_q_stats[rs].uniform_(0.0, 1.0)

        # Populate pinned staging buffers
        for i, rs in enumerate(com_rslots):
            old_s = com_old_starts[i]
            new_s = old_s + S
            pre_blks, phys_c = com_phys[i]
            bp = ctrl.b_priv(rs)
            c_toks = torch.arange(100 + i * 20, 100 + i * 20 + S)
            bt_t = i * S
            bd_t = i * S1
            ctrl._p12_clean_ids[bt_t : bt_t + S] = c_toks
            ctrl._p12_clean_pos[bt_t : bt_t + S] = torch.arange(old_s, old_s + S)
            ctrl._p12_clean_slots[bt_t : bt_t + S] = phys_c * S + torch.arange(S)
            ctrl._p12_noisy_ids[i] = 151669
            ctrl._p12_noisy_pos[i] = torch.arange(new_s, new_s + S)
            ctrl._p12_req_slots[i] = rs
            ctrl._p12_seq_lens[i] = new_s
            ctrl._p12_p2_plens[i] = new_s
            ctrl._p12_dec_pos[bd_t : bd_t + S] = torch.arange(old_s, old_s + S)
            ctrl._p12_dec_pos[bd_t + S] = new_s
            ctrl._p12_dec_slots[bd_t : bd_t + S] = phys_c * S + torch.arange(S)
            ctrl._p12_dec_slots[bd_t + S] = bp * S
            ctrl._p12_prev_tok[i] = int(c_toks[-1])
            ctrl._p12_prev_null[i] = (i == 0)
            ctrl._p12_dec_seq_lens[i] = new_s + 1

        for i, rs in enumerate(oth_rslots):
            bs_i = oth_bs[i]
            off_i = oth_offs[i]
            bp = ctrl.b_priv(rs)
            ctrl._p4_req_slots[i] = rs
            ctrl._p4_offsets[i] = off_i
            ctrl._p4_prev_tok[i] = 500 + i * 7
            ctrl._p4_prev_null[i] = (i == 2)
            ctrl._p4_positions[i] = bs_i + off_i
            ctrl._p4_slots[i] = bp * S + off_i
            ctrl._p4_seq_lens[i] = bs_i + off_i + 1
            if ctrl._adaptive_enabled:
                ctrl._p4_ages[i] = oth_ages[i]
                ctrl._p4_elig[i] = oth_elig[i]
                if ctrl._use_refresh_head:
                    ctrl._p4_brefs[i] = oth_brefs[i]

        def _reset_outputs():
            for i, rs in enumerate(com_rslots):
                _, phys_c = com_phys[i]
                bp = ctrl.b_priv(rs)
                for li in range(36):
                    kv = runner.kv_caches[li]
                    bdim = 1 if kv.shape[0] == 2 else 0
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = phys_c
                    kv[tuple(sl)].zero_()
                    if li >= 31:
                        sl2 = [slice(None)] * kv.ndim
                        sl2[bdim] = bp
                        sl2[bdim + 1] = 0
                        kv[tuple(sl2)].zero_()
            for i, rs in enumerate(oth_rslots):
                bp = ctrl.b_priv(rs)
                for li in range(31, 36):
                    kv = runner.kv_caches[li]
                    bdim = 1 if kv.shape[0] == 2 else 0
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = bp
                    sl[bdim + 1] = oth_offs[i]
                    kv[tuple(sl)].zero_()
            if ctrl._use_refresh_head:
                ctrl.last_h_dec_buf.copy_(init_h_dec)
                ctrl.last_q_stats_buf.copy_(init_q_stats)

        def _snap_kv_l31():
            snaps = []
            for i, rs in enumerate(com_rslots):
                _, phys_c = com_phys[i]
                bp = ctrl.b_priv(rs)
                kv = runner.kv_caches[31]
                bdim = 1 if kv.shape[0] == 2 else 0
                sl = [slice(None)] * kv.ndim
                sl[bdim] = phys_c
                snaps.append(kv[tuple(sl)].clone())
                sl2 = [slice(None)] * kv.ndim
                sl2[bdim] = bp
                sl2[bdim + 1] = 0
                snaps.append(kv[tuple(sl2)].clone())
            for i, rs in enumerate(oth_rslots):
                bp = ctrl.b_priv(rs)
                kv = runner.kv_caches[31]
                bdim = 1 if kv.shape[0] == 2 else 0
                sl = [slice(None)] * kv.ndim
                sl[bdim] = bp
                sl[bdim + 1] = oth_offs[i]
                snaps.append(kv[tuple(sl)].clone())
            return snaps

        def _snap_kv():
            snaps = []
            for i, rs in enumerate(com_rslots):
                _, phys_c = com_phys[i]
                bp = ctrl.b_priv(rs)
                for li in range(36):
                    kv = runner.kv_caches[li]
                    bdim = 1 if kv.shape[0] == 2 else 0
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = phys_c
                    snaps.append(kv[tuple(sl)].clone())
                    if li >= 31:
                        sl2 = [slice(None)] * kv.ndim
                        sl2[bdim] = bp
                        sl2[bdim + 1] = 0
                        snaps.append(kv[tuple(sl2)].clone())
            for i, rs in enumerate(oth_rslots):
                bp = ctrl.b_priv(rs)
                for li in range(31, 36):
                    kv = runner.kv_caches[li]
                    bdim = 1 if kv.shape[0] == 2 else 0
                    sl = [slice(None)] * kv.ndim
                    sl[bdim] = bp
                    sl[bdim + 1] = oth_offs[i]
                    snaps.append(kv[tuple(sl)].clone())
            return snaps

        with torch.inference_mode():
            # Reference: Wave 1 1D p12_graphs + graphs
            _reset_outputs()
            ref_com = ctrl._exec_phase12_fused(b_com).clone()
            if adaptive_mode == "off":
                ref_oth = ctrl._exec_phase4_dec_1tok(b_oth).clone()
                ref_trig = None
            else:
                ref_oth, ref_trig = ctrl._exec_phase4_adaptive_1tok(b_oth)
                ref_oth, ref_trig = ref_oth.clone(), ref_trig.clone()
            torch.cuda.synchronize()
            ref_kv = _snap_kv()
            ref_kv_l31 = _snap_kv_l31()
            ref_hdec = ctrl.last_h_dec_buf[:8].clone() if ctrl._use_refresh_head else None
            ref_q = ctrl.last_q_stats_buf[:8].clone() if ctrl._use_refresh_head else None

            # Opt-D: Mixed-batch split Enc31 + Mix5L
            _reset_outputs()
            mix_com, mix_oth, mix_trig = cgm.replay_mix5l(
                bc,
                bo,
                b_com,
                b_oth,
                pin_clean_ids=ctrl._p12_clean_ids,
                pin_clean_pos=ctrl._p12_clean_pos,
                pin_clean_slots=ctrl._p12_clean_slots,
                pin_noisy_ids=ctrl._p12_noisy_ids,
                pin_noisy_pos=ctrl._p12_noisy_pos,
                pin_com_req_slots=ctrl._p12_req_slots,
                pin_com_seq_lens=ctrl._p12_seq_lens,
                pin_com_p2_plens=ctrl._p12_p2_plens,
                pin_com_dec_pos=ctrl._p12_dec_pos,
                pin_com_dec_slots=ctrl._p12_dec_slots,
                pin_com_prev_tok=ctrl._p12_prev_tok,
                pin_com_prev_null=ctrl._p12_prev_null,
                pin_com_dec_seq_lens=ctrl._p12_dec_seq_lens,
                pin_oth_req_slots=ctrl._p4_req_slots,
                pin_oth_offsets=ctrl._p4_offsets,
                pin_oth_prev_tok=ctrl._p4_prev_tok,
                pin_oth_prev_null=ctrl._p4_prev_null,
                pin_oth_pos=ctrl._p4_positions,
                pin_oth_slots=ctrl._p4_slots,
                pin_oth_seq_lens=ctrl._p4_seq_lens,
                pin_oth_ages=ctrl._p4_ages if ctrl._adaptive_enabled else None,
                pin_oth_blk_refs=ctrl._p4_brefs if ctrl._use_refresh_head else None,
                pin_oth_eligible=ctrl._p4_elig if ctrl._adaptive_enabled else None,
            )
            mix_com = mix_com.clone()
            mix_oth = mix_oth.clone()
            mix_trig = mix_trig.clone() if mix_trig is not None else None
            torch.cuda.synchronize()
            mix_kv = _snap_kv()
            mix_kv_l31 = _snap_kv_l31()
            mix_hdec = ctrl.last_h_dec_buf[:8].clone() if ctrl._use_refresh_head else None
            mix_q = ctrl.last_q_stats_buf[:8].clone() if ctrl._use_refresh_head else None

        # Print real relative metrics & cosine similarity (synthetic random inputs amplify 1-ULP GEMM tile shift)
        vv = ctrl.cfg.valid_vocab_size
        com_ld = (mix_com[:, :vv] - ref_com[:, :vv]).abs().max().item()
        oth_ld = (mix_oth[:, :vv] - ref_oth[:, :vv]).abs().max().item()
        com_cos = torch.nn.functional.cosine_similarity(
            mix_com[:, :vv].float(), ref_com[:, :vv].float(), dim=-1
        ).min().item()
        oth_cos = torch.nn.functional.cosine_similarity(
            mix_oth[:, :vv].float(), ref_oth[:, :vv].float(), dim=-1
        ).min().item()
        com_t1 = (mix_com[:, :vv].argmax(-1) == ref_com[:, :vv].argmax(-1)).all().item()
        oth_t1_cnt = int((mix_oth[:, :vv].argmax(-1) == ref_oth[:, :vv].argmax(-1)).sum().item())
        kv_d = max((a - b).abs().max().item() for a, b in zip(mix_kv, ref_kv))
        kv_l31_d = max((a - b).abs().max().item() for a, b in zip(mix_kv_l31, ref_kv_l31))
        kv_rel = max((a - b).abs().mean().item() / max(b.abs().mean().item(), 1e-6) for a, b in zip(mix_kv, ref_kv))
        trig_eq = True if ref_trig is None else torch.equal(mix_trig, ref_trig)
        hdec_d = 0.0 if ref_hdec is None else (mix_hdec - ref_hdec).abs().max().item()
        q_d = 0.0 if ref_q is None else (mix_q - ref_q).abs().max().item()
        print(
            f"  [Direct Parity {adaptive_mode}] com_ld={com_ld:.2e} (cos={com_cos:.6f}, top1={com_t1}), "
            f"oth_ld={oth_ld:.2e} (cos={oth_cos:.6f}, top1={oth_t1_cnt}/{b_oth}), "
            f"kv_l31_diff={kv_l31_d:.2e}, kv_all_diff={kv_d:.2e} (rel_mean={kv_rel:.4f}), "
            f"trig_eq={trig_eq}, hdec_d={hdec_d:.2e}, q_d={q_d:.2e}"
        )
        assert com_t1 and com_cos > 0.999
        assert oth_cos > 0.990 and kv_l31_d <= 0.25
        assert trig_eq
        if ref_hdec is not None:
            hdec_cos = torch.nn.functional.cosine_similarity(
                mix_hdec[:8].float(), ref_hdec[:8].float(), dim=-1
            ).min().item()
            assert hdec_cos > 0.980, f"hdec_cos={hdec_cos}"

        # ---- 2) Staggered Continuous-Batching E2E smoke (real Qwen3-4B activations, guarantees b_com > 0 & b_other > 0) ----
        prompts = [{"prompt_token_ids": [1000 + i + j for j in range(16 + (i % 4) * 5)]} for i in range(8)]
        sp = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)
        ctrl.stats["mix5l_cg_replays"] = 0
        outs_mix = llm.generate(prompts, sp, use_tqdm=False)
        mix_hits = ctrl.stats["mix5l_cg_replays"]

        # Compare against 1D Wave 1 fallback (disable mix5l lookup temporarily)
        saved_bc = cgm.mix5l_b_com_sizes
        cgm.mix5l_b_com_sizes = []
        try:
            outs_1d = llm.generate(prompts, sp, use_tqdm=False)
        finally:
            cgm.mix5l_b_com_sizes = saved_bc

        tok_same = sum(
            int(a == b)
            for om, o1 in zip(outs_mix, outs_1d)
            for a, b in zip(om.outputs[0].token_ids, o1.outputs[0].token_ids)
        )
        tok_tot = sum(len(o.outputs[0].token_ids) for o in outs_mix)
        seq_exact = sum(int(list(om.outputs[0].token_ids) == list(o1.outputs[0].token_ids)) for om, o1 in zip(outs_mix, outs_1d))
        print(
            f"  [Staggered CB {adaptive_mode}] mix5l_cg_replays={mix_hits}, "
            f"seq_exact={seq_exact}/8, tok_match={tok_same}/{tok_tot} ({100.0*tok_same/tok_tot:.2f}%)"
        )
        assert mix_hits > 0, f"Expected mix5l_cg_replays > 0 in staggered CB for {adaptive_mode}!"
        assert tok_same / tok_tot >= 0.90, f"Unexpectedly low staggered CB match: {tok_same}/{tok_tot}"
    finally:
        _destroy_llm(llm)
