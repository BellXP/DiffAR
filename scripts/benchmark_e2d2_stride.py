#!/usr/bin/env python
"""Stride-k refresh generation for the Prefix+CS+AR (ar_prefix_with_causal_clean_stream) E2D2 model.

This is a wrapper around the dev repo's scripts/benchmark_e2d2_generation_speed_cscar.py (loaded by
path, never edited): the stock block-refresh sampler ``generate_e2d2_cscar_cached`` is replaced by a
stride version and the stock ``main()`` is called, so every other flag, the timing loop and the output
JSON are unchanged (the output JSON's ``e2d2_config`` gains a ``refresh_stride`` key).

New flags
  --e2d2-refresh-stride K        K >= 1.  The encoder is re-run on the current block before the decoder step
                                 at block offsets residual + K, residual + 2K, ... (and always at a block's first
                                 decoder step, because the block is new) -- the window anchoring of the
                                 coarse-to-fine scorer, which restarts at every block's first unreleased position.
                                 Default = block size, i.e. the stock block-refresh sampler.  Cost per block of S
                                 positions: S decoder steps + ceil((S-residual)/K) encoder passes (+ one chunked
                                 KV rebuild per window after the first).
  --stride-validate              Greedy correctness checks before the benchmark loop (report goes to
                                 --cscar-validation-output-path like the stock --cscar-validate):
                                   * endpoint K = S   : token stream == stock generate_e2d2_cscar_cached
                                   * endpoint K = 1   : token stream == stock uncached generate_e2d2 with
                                                        --e2d2-encoder-refresh token (no KV cache)
                                   * every K         : step logits == the coarse-to-fine likelihood scorer's
                                                        forward (lm_eval_megatron._score_e2d2_coarse_to_fine
                                                        inputs/masks, replayed window by window)
  --stride-validation-ks         comma list, default "1,2,8,32,blocksize"
  --stride-validation-prompt-lengths  comma list, default "4,32" (prefixes of the stock probe text)
  --stride-validation-full-report  optional path for the full report (ids, per-position diffs)

Why the refresh needs a chunked decoder prefill
  In the scorer, the decoder is run in one forward per window: the noisy-stream K/V that position j
  attends at layer l are projected from position q <= j's *layer-l input*, which was produced by
  attention at layers < l against the current window's encoder states.  So after re-encoding the block,
  the noisy-stream K/V of the already-emitted block positions [0, offset) must be re-derived by running
  those positions through the decoder layers (query i attends prefix keys j < i, every clean key, noisy
  keys q <= i), not by projecting the new encoder states layer by layer.  Within a window the noisy K/V
  appended by earlier steps stay valid.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

# repository holding the stock scripts/ (this one by default; DIFFAR_DEV overrides)
DEV_ROOT = os.environ.get("DIFFAR_DEV", str(Path(__file__).resolve().parents[1]))
DEV_SCRIPTS = str(Path(DEV_ROOT) / "scripts")
for p in (DEV_ROOT, DEV_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_by_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bm = _load_by_path("_dev_benchmark_e2d2_cscar", str(Path(DEV_SCRIPTS) / "benchmark_e2d2_generation_speed_cscar.py"))
STOCK_GENERATE = bm.generate_e2d2_cscar_cached  # the block-refresh sampler (kept for the K = S check)

_PRINTED = False


# --------------------------------------------------------------------------------------------------
# stride-k sampler
# --------------------------------------------------------------------------------------------------
def _rebuild_noisy_kv_cscar(
    model,
    noisy_encoder_hidden: torch.Tensor,
    *,
    offset: int,
    block_start: int,
    layer_caches: list[dict],
    dec_clean_cache: dict,
    base_rope: torch.Tensor | None,
) -> None:
    """Re-derive the noisy-stream K/V of block positions [0, offset) from refreshed encoder states.

    Chunked prefill through the decoder: query i (block offset) attends the prefix-token keys j < i
    (one per processed position, so there are exactly `offset` of them), every clean-stream key and the
    noisy keys q <= i.  Same per-layer layout as _decode_one_cscar_token_cached
    ([prefix | clean | noisy]); the per-layer noisy lists are replaced by one chunk tensor so the
    following single-token steps keep appending to them.
    """
    n = noisy_encoder_hidden.size(0)
    if n != offset:
        raise ValueError(f"refresh rebuild expected {offset} positions, got {n}")
    device = noisy_encoder_hidden.device
    rope = base_rope[block_start : block_start + n].contiguous() if base_rope is not None else None
    q_pos = torch.arange(n, device=device).unsqueeze(1)
    hidden_states = noisy_encoder_hidden
    for layer_idx, (layer, cache) in enumerate(zip(model.decoder.layers, layer_caches)):
        normed_decoder = bm.apply_module(layer.input_layernorm)(hidden_states)
        if isinstance(normed_decoder, tuple):
            normed_decoder, residual = normed_decoder
        else:
            residual = hidden_states
        if layer.config.fp32_residual_connection:
            residual = residual.float()

        attention = layer.cross_attention
        query = bm._project_cross_attention_q(attention, normed_decoder)
        key, value = bm._project_cross_attention_kv(attention, normed_decoder)
        if rope is not None:
            query = bm._apply_rope(model, query, rope)
            key = bm._apply_rope(model, key, rope)

        prefix_key = torch.cat(cache["prefix_keys"], dim=0) if cache["prefix_keys"] else None
        prefix_value = torch.cat(cache["prefix_values"], dim=0) if cache["prefix_values"] else None
        clean_key = dec_clean_cache["keys"][layer_idx]
        clean_value = dec_clean_cache["values"][layer_idx]
        if prefix_key.size(0) != n:
            raise ValueError(
                f"refresh rebuild: {prefix_key.size(0)} prefix keys for {n} block positions"
            )
        n_prefix, n_clean = n, (clean_key.size(0) if clean_key is not None else 0)
        full_key = torch.cat([k for k in (prefix_key, clean_key, key) if k is not None], dim=0)
        full_value = torch.cat([v for v in (prefix_value, clean_value, value) if v is not None], dim=0)
        k_pos = torch.arange(2 * n + n_clean, device=device).unsqueeze(0)
        allowed = (
            ((k_pos < n_prefix) & (k_pos < q_pos))  # prefix keys strictly before the query
            | ((k_pos >= n_prefix) & (k_pos < n_prefix + n_clean))  # every clean key
            | ((k_pos >= n_prefix + n_clean) & ((k_pos - n_prefix - n_clean) <= q_pos))  # noisy q <= i
        )
        attention_mask = (~allowed).unsqueeze(0).unsqueeze(0)
        context_layer = bm._dense_attention_from_megatron_mask(query, full_key, full_value, attention_mask)
        attention_output_with_bias = attention.linear_proj(context_layer)
        with layer.bias_dropout_add_exec_handler():
            hidden_states = layer.cross_attn_bda(layer.training, layer.config.bias_dropout_fusion)(
                attention_output_with_bias, residual, layer.hidden_dropout
            )
        hidden_states = layer._forward_mlp(hidden_states)
        cache["noisy_keys"] = [key]
        cache["noisy_values"] = [value]


@torch.inference_mode()
def generate_e2d2_cscar_stride(model, prompt: torch.Tensor, tokenizer, args) -> torch.Tensor:
    """Stride-k refresh generation (see module docstring).  Steps (1) and the prefix/clean caches are the
    stock ones; only the encoder refresh inside the block loop is new."""
    if args.e2d2_decoder_conditioning != bm.CSCAR_CONDITIONING:
        raise ValueError(
            "generate_e2d2_cscar_stride requires "
            f"--e2d2-decoder-conditioning {bm.CSCAR_CONDITIONING}, got "
            f"{args.e2d2_decoder_conditioning!r}."
        )
    if args.e2d2_clean_compression != "none":
        raise ValueError("generate_e2d2_cscar_stride requires --e2d2-clean-compression none.")
    if args.e2d2_encoder_refresh != "block":
        raise ValueError(
            "generate_e2d2_cscar_stride requires --e2d2-encoder-refresh block (the stride is a "
            "scoring-equivalent generation mode of the block-refresh checkpoint, not the token refresh flag)."
        )
    if int(getattr(args, "e2d2_corrector_steps", 0)) != 0:
        raise ValueError("generate_e2d2_cscar_stride requires --e2d2-corrector-steps 0.")
    if getattr(model.config, "multi_latent_attention", False):
        raise ValueError("E2D2 CSCaR KV-cache generation does not support MLA yet.")

    block_size = int(args.e2d2_diff_block_size)
    stride = int(getattr(args, "e2d2_refresh_stride", 0) or block_size)
    if stride < 1:
        raise ValueError(f"--e2d2-refresh-stride must be >= 1, got {stride}")
    mask_token_id = int(args.e2d2_mask_token_id)
    max_new_tokens = int(args.sample_max_new_tokens)
    if max_new_tokens <= 0:
        return prompt

    seq_length = int(args.seq_length)
    max_prefix_len = max(seq_length - block_size, 0)
    if seq_length % block_size != 0:
        raise ValueError(f"seq_length={seq_length} must be divisible by block_size={block_size}")
    if mask_token_id < 0:
        raise ValueError("--e2d2-mask-token-id must resolve to a non-negative token id")

    device = prompt.device
    batch_size = prompt.size(0)
    initial_curr_len = min(prompt.size(1), max_prefix_len) if max_prefix_len > 0 else 0
    initial_residual = initial_curr_len % block_size
    n_blocks = math.ceil((max_new_tokens + initial_residual) / block_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(args.seed))

    out = prompt
    valid_vocab_size = None
    encoder_cache = bm._init_e2d2_encoder_cache(model)
    dec_clean_cache = bm._init_cscar_decoder_clean_cache(model)
    emitted = 0  # generated tokens since the prompt end (residual prompt tokens do not count)
    stats = {"encoder_passes": 0, "kv_rebuilds": 0, "blocks": 0, "decoder_steps": 0}

    global _PRINTED
    for _ in range(n_blocks):
        x0 = out[:, -max_prefix_len:] if max_prefix_len > 0 else out[:, :0]
        curr_len = x0.size(1)
        aligned_len = (curr_len // block_size) * block_size
        residual = curr_len - aligned_len
        block_start = aligned_len

        # 1) extend encoder clean cache + decoder clean-stream KV cache (stock).
        bm._extend_cscar_caches(model, encoder_cache, dec_clean_cache, x0[:, :aligned_len], block_size=block_size)

        # 2) encode the noisy block once at block start (residual tokens + MASKs) -- stock step.
        noisy_block = torch.full((batch_size, block_size), mask_token_id, dtype=torch.long, device=device)
        if residual > 0:
            noisy_block[:, :residual] = x0[:, aligned_len:curr_len]
        noisy_encoder_hidden = bm._encode_noisy_block_cscar(
            model, encoder_cache, noisy_block, block_start=block_start
        )
        stats["encoder_passes"] += 1
        stats["blocks"] += 1

        # 3) per-block decoder caches: prefix-token KV and noisy-stream KV (stock).
        base_rope = model._rope(block_start + block_size) if model.position_embedding_type == "rope" else None
        layer_caches = [
            {"prefix_keys": [], "prefix_values": [], "noisy_keys": [], "noisy_values": []}
            for _ in range(len(model.decoder.layers))
        ]

        block_tokens = []
        for offset in range(block_size):
            position = block_start + offset
            # stride refresh: before the decoder step at block offset residual + m*K (m >= 1).  Windows are
            # anchored at the block's first decoder step (offset == residual), exactly as
            # _score_e2d2_coarse_to_fine anchors on the first unreleased position of each block; the block's
            # first step is covered by the block-start encode.
            if offset > residual and (offset - residual) % stride == 0:
                noisy_block = torch.full(
                    (batch_size, block_size), mask_token_id, dtype=torch.long, device=device
                )
                if residual > 0:
                    noisy_block[:, :residual] = x0[:, aligned_len:curr_len]
                if block_tokens:
                    noisy_block[:, residual:offset] = torch.cat(block_tokens, dim=1)
                noisy_encoder_hidden = bm._encode_noisy_block_cscar(
                    model, encoder_cache, noisy_block, block_start=block_start
                )
                stats["encoder_passes"] += 1
                _rebuild_noisy_kv_cscar(
                    model,
                    noisy_encoder_hidden[:offset],
                    offset=offset,
                    block_start=block_start,
                    layer_caches=layer_caches,
                    dec_clean_cache=dec_clean_cache,
                    base_rope=base_rope,
                )
                stats["kv_rebuilds"] += 1

            # 4) the stock single-token decoder step.
            hidden_states = noisy_encoder_hidden[offset : offset + 1]
            decoded = bm._decode_one_cscar_token_cached(
                model,
                hidden_states,
                position=position,
                layer_caches=layer_caches,
                dec_clean_cache=dec_clean_cache,
                base_rope=base_rope,
            )
            stats["decoder_steps"] += 1

            if offset < residual:
                token = x0[:, aligned_len + offset : aligned_len + offset + 1]
            else:
                logits = bm._cached_e2d2_step_logits(model, decoded)
                step_logits = logits[:, -1, :]
                if valid_vocab_size is None:
                    valid_vocab_size = bm._infer_valid_vocab_size(args, tokenizer, step_logits.size(-1))
                token = bm._sample_token_synced(step_logits, generator, args, valid_vocab_size)
                block_tokens.append(token)
                emitted += 1

            bm._append_prefix_token_to_decoder_cache(
                model, layer_caches, token, position=position, base_rope=base_rope
            )

        out = torch.cat([out, torch.cat(block_tokens, dim=1)], dim=1)

    if not _PRINTED:
        _PRINTED = True
        blocks = max(1, stats["blocks"])
        bm.print_rank_0(
            f"[stride] e2d2_refresh_stride={stride} block_size={block_size}: "
            f"encoder passes per block = {stats['encoder_passes'] / blocks:.2f} "
            f"(S/K = {block_size / stride:.2f} for full blocks), "
            f"noisy-KV rebuilds per block = {stats['kv_rebuilds'] / blocks:.2f}, "
            f"decoder steps per block = {stats['decoder_steps'] / blocks:.1f}, blocks = {stats['blocks']}"
        )
    return out[:, : prompt.size(1) + max_new_tokens]


bm.generate_e2d2_cscar_cached = generate_e2d2_cscar_stride


# --------------------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------------------
def _parse_ints(value: str, block_size: int) -> list[int]:
    out = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        out.append(block_size if item in ("blocksize", "block_size", "S") else int(item))
    return out


def _capture_step_logits(fn, prompt: torch.Tensor) -> tuple[list[int], torch.Tensor]:
    """Run `fn()` (a generator) and return (generated ids, step logits [T, V] float32 on CPU) by
    intercepting _sample_token_synced calls (used by all three generators).  The uncached generate_e2d2
    resolves it in its own module (sample_e2d2_megatron), the cached ones in the cscar module, so both
    namespaces are patched."""
    sampler_module = sys.modules["sample_e2d2_megatron"]
    original = bm._sample_token_synced
    captured: list[torch.Tensor] = []

    def recorder(logits, generator, args, valid_vocab_size):
        captured.append(logits.detach().float().cpu())
        return original(logits, generator, args, valid_vocab_size)

    bm._sample_token_synced = recorder
    sampler_module._sample_token_synced = recorder
    try:
        result = fn()
        torch.cuda.synchronize()
    finally:
        bm._sample_token_synced = original
        sampler_module._sample_token_synced = original
    prompt_len = int(prompt.size(1))
    ids = [int(v) for v in result[0, prompt_len:].tolist()]  # generated tokens only
    if len(captured) < len(ids):
        raise RuntimeError(f"captured {len(captured)} step-logit tensors for {len(ids)} generated tokens")
    return ids, torch.cat(captured[: len(ids)], dim=0)  # generators emit a full last block, then truncate


@torch.inference_mode()
def _ctf_reference_logits(model, prompt: torch.Tensor, gen_ids: list[int], k: int, lm, stub, eot_id: int, args):
    """Replay MegatronLMEvalModel._score_e2d2_coarse_to_fine on prompt + gen_ids and return the logits the
    scorer produced for every generated position (window by window), plus the window index of each."""
    block_size = int(args.e2d2_diff_block_size)
    mask_token_id = int(args.e2d2_mask_token_id)
    seq = [int(v) for v in prompt[0].tolist()] + list(gen_ids)
    n, prompt_len = len(seq), int(prompt.size(1))
    padded_len = max(block_size, int(math.ceil(n / block_size) * block_size))
    clean = torch.full((1, padded_len), eot_id, dtype=torch.long, device=stub.device)
    clean[0, :n] = torch.tensor(seq, dtype=torch.long, device=stub.device)
    continuation_mask = torch.zeros_like(clean, dtype=torch.bool)
    continuation_mask[0, prompt_len:n] = True
    padding_mask = torch.arange(padded_len, device=stub.device).unsqueeze(0) >= n
    decoder_input = lm.MegatronLMEvalModel._shift_right_per_block(clean, block_size, mask_token_id)
    encoder_mask, decoder_mask = lm.MegatronLMEvalModel._make_e2d2_causal_clean_stream_masks(
        stub, padded_len, block_size, 1
    )
    noisy = clean.masked_fill(continuation_mask | padding_mask, mask_token_id)
    remaining = continuation_mask & ~padding_mask
    ref = None
    window_of = [-1] * n
    w = 0
    while bool(remaining.any().item()):
        score_mask = torch.zeros_like(remaining)
        pos = remaining[0].nonzero(as_tuple=False).flatten()
        block_start = (int(pos[0]) // block_size) * block_size
        in_block = pos[(pos >= block_start) & (pos < block_start + block_size)]
        score_mask[0, in_block[:k]] = True
        logits = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=clean,
            lm_labels=None,
        )
        sel = score_mask[0].nonzero(as_tuple=False).flatten().tolist()
        if ref is None:
            ref = torch.zeros(n, int(logits.size(-1)), dtype=torch.float32)
        ref[sel] = logits[0, sel].detach().float().cpu()
        for p in sel:
            window_of[p] = w
        w += 1
        noisy = torch.where(score_mask, clean, noisy)
        remaining = remaining & ~score_mask
    return ref, window_of


@torch.inference_mode()
def _prefix_visibility_probe(model, prompt, gen_ids, lm, stub, eot_id, args):
    """Does the scorer-style full-sequence forward let the noisy query at position p see the prefix key at p
    (the true token x_p) or its own decoder_input?  Perturb one input at a time and measure |dlogits| at p."""
    block_size = int(args.e2d2_diff_block_size)
    mask_token_id = int(args.e2d2_mask_token_id)
    seq = [int(v) for v in prompt[0].tolist()] + list(gen_ids[:8])
    n, prompt_len = len(seq), int(prompt.size(1))
    padded_len = max(block_size, int(math.ceil(n / block_size) * block_size))
    clean = torch.full((1, padded_len), eot_id, dtype=torch.long, device=stub.device)
    clean[0, :n] = torch.tensor(seq, dtype=torch.long, device=stub.device)
    cont = torch.zeros_like(clean, dtype=torch.bool)
    cont[0, prompt_len:n] = True
    pad = torch.arange(padded_len, device=stub.device).unsqueeze(0) >= n
    dec_in = lm.MegatronLMEvalModel._shift_right_per_block(clean, block_size, mask_token_id)
    enc_mask, dec_mask = lm.MegatronLMEvalModel._make_e2d2_causal_clean_stream_masks(stub, padded_len, block_size, 1)
    noisy = clean.masked_fill(cont | pad, mask_token_id)
    noisy[0, prompt_len] = clean[0, prompt_len]  # window 1 of K=1: position 4 revealed
    p = prompt_len + 1  # position 5: query should see x_{<5} only

    def fwd(prefix=clean, decoder_input=dec_in, noisy_in=noisy):
        return model(clean_input_ids=clean, noisy_input_ids=noisy_in, decoder_input_ids=decoder_input,
                     encoder_attention_mask=enc_mask, decoder_attention_mask=dec_mask,
                     prefix_input_ids=prefix, lm_labels=None).detach().float().cpu()  # [batch, seq, vocab]

    base = fwd()
    alt = clean.clone(); alt[0, p] = (int(clean[0, p]) + 1) % 32000
    alt2 = clean.clone(); alt2[0, p - 1] = (int(clean[0, p - 1]) + 1) % 32000
    dec_all_mask = torch.full_like(clean, mask_token_id)
    noisy_leak = noisy.clone(); noisy_leak[0, p] = clean[0, p]
    out = {
        "position_p": p,
        "abs_dlogits_at_p_when_prefix_token_p_changed": float((fwd(prefix=alt) - base)[0, p].abs().max()),
        "abs_dlogits_at_p_when_prefix_token_p_minus_1_changed": float((fwd(prefix=alt2) - base)[0, p].abs().max()),
        "abs_dlogits_at_p_when_decoder_input_all_mask": float((fwd(decoder_input=dec_all_mask) - base)[0, p].abs().max()),
        "abs_dlogits_at_p_when_noisy_token_p_revealed": float((fwd(noisy_in=noisy_leak) - base)[0, p].abs().max()),
        "abs_dlogits_at_p_when_prefix_all_mask": float((fwd(prefix=torch.full_like(clean, mask_token_id)) - base)[0, p].abs().max()),
        "abs_dlogits_at_p_when_prefix_shifted_right": float((fwd(prefix=dec_in) - base)[0, p].abs().max()),
    }
    return out


def _token_compare(a: list[int], b: list[int]) -> dict:
    n = min(len(a), len(b))
    matches = [a[i] == b[i] for i in range(n)]
    first = next((i for i, ok in enumerate(matches) if not ok), None)
    return {
        "compared_tokens": n,
        "exact_match": all(matches) and len(a) == len(b),
        "first_divergence_position": first,
        "top1_agreement_rate": (sum(matches) / n) if n else 1.0,
    }


def _run_stride_validation(model, tokenizer, args, device) -> dict:
    block_size = int(args.e2d2_diff_block_size)
    ks = _parse_ints(args.stride_validation_ks, block_size)
    prompt_lengths = [int(x) for x in args.stride_validation_prompt_lengths.split(",") if x.strip()]
    new_tokens = int(args.cscar_validation_new_tokens)
    probe_ids = bm._encode(tokenizer, bm._VALIDATION_PROBE_TEXT)
    if len(probe_ids) < max(prompt_lengths):
        raise ValueError("Validation probe text is too short for the requested prompt lengths.")
    sampler_decode = sys.modules["sample_e2d2_megatron"]._decode
    lm = _load_by_path("_dev_lm_eval_megatron", str(Path(DEV_SCRIPTS) / "lm_eval_megatron.py"))
    stub = SimpleNamespace(args=args, device=device)
    eot_id = getattr(tokenizer, "eod", None)
    if eot_id is None:
        eot_id = getattr(tokenizer, "eos_id", None)
    if eot_id is None:
        eot_id = 0

    keys = ("sample_max_new_tokens", "sample_temperature", "sample_top_k", "sample_top_p",
            "sample_use_kv_cache", "sample_use_encoder_kv_cache", "e2d2_encoder_refresh", "e2d2_refresh_stride")
    original = {key: getattr(args, key) for key in keys}
    args.sample_max_new_tokens = new_tokens
    args.sample_temperature = 0.0
    args.sample_top_k = 0
    args.sample_top_p = 1.0
    probes = []
    full = {"block_size": block_size, "ks": ks, "new_tokens": new_tokens, "probes": []}
    try:
        for prompt_len in prompt_lengths:
            prompt = torch.tensor(probe_ids[:prompt_len], dtype=torch.long, device=device).unsqueeze(0)

            # endpoint references
            args.sample_use_kv_cache = True
            args.sample_use_encoder_kv_cache = True
            args.e2d2_encoder_refresh = "block"
            stock_ids, stock_logits = _capture_step_logits(lambda: STOCK_GENERATE(model, prompt, tokenizer, args), prompt)
            args.sample_use_kv_cache = False
            args.sample_use_encoder_kv_cache = False
            args.e2d2_encoder_refresh = "token"
            unc_ids, unc_logits = _capture_step_logits(lambda: bm.generate_e2d2(model, prompt, tokenizer, args), prompt)
            args.e2d2_encoder_refresh = "block"
            stock_vs_unc = _token_compare(stock_ids, unc_ids)

            for k in ks:
                args.sample_use_kv_cache = True
                args.sample_use_encoder_kv_cache = True
                args.e2d2_refresh_stride = k
                ids, step_logits = _capture_step_logits(lambda: generate_e2d2_cscar_stride(model, prompt, tokenizer, args), prompt)
                ref, window_of = _ctf_reference_logits(model, prompt, ids, k, lm, stub, eot_id, args)

                gen_pos = list(range(prompt_len, prompt_len + len(ids)))
                ref_gen = ref[gen_pos]
                d_logit = (step_logits - ref_gen).abs().max(dim=-1).values
                lp_step = torch.log_softmax(step_logits, dim=-1)
                lp_ref = torch.log_softmax(ref_gen, dim=-1)
                d_lp = (lp_step - lp_ref).abs().max(dim=-1).values
                n_windows = window_of[gen_pos[-1]] + 1
                mismatch = (step_logits.argmax(-1) != ref_gen.argmax(-1)).nonzero(as_tuple=False).flatten().tolist()
                gen_t = torch.tensor(ids)
                margins = []
                for t in mismatch:
                    ts = torch.topk(step_logits[t], 2).values
                    tr = torch.topk(ref_gen[t], 2).values
                    margins.append({"gen_offset": t, "stride_top2": [round(v, 3) for v in ts.tolist()],
                                    "scorer_top2": [round(v, 3) for v in tr.tolist()],
                                    "generated_token": ids[t]})
                diag = {
                    "argmax_mismatch_positions": mismatch,
                    "argmax_mismatch_margins": margins,
                    "max_abs_logprob_diff_of_generated_token": float(
                        (lp_step.gather(1, gen_t[:, None]) - lp_ref.gather(1, gen_t[:, None])).abs().max()
                    ),
                    "first8_abs_logit_diff": [round(v, 3) for v in d_logit[:8].tolist()],
                    "first8_stride_argmax": step_logits[:8].argmax(-1).tolist(),
                    "first8_scorer_argmax": ref_gen[:8].argmax(-1).tolist(),
                    "first8_tokens": ids[:8],
                    "scorer_pos0_vs_dev_uncached_pos0_abs_logit_diff": float((ref_gen[0] - unc_logits[0]).abs().max()),
                    "scorer_pos0_vs_stock_pos0_abs_logit_diff": float((ref_gen[0] - stock_logits[0]).abs().max()),
                    "stride_pos0_vs_stock_pos0_abs_logit_diff": float((step_logits[0] - stock_logits[0]).abs().max()),
                }
                windows = [[] for _ in range(n_windows)]
                for t, p in enumerate(gen_pos):
                    windows[window_of[p]].append(t)

                probe = {
                    "prompt_tokens": prompt_len,
                    "K": k,
                    "generated_tokens": len(ids),
                    "windows": n_windows,
                    "window_lengths": [len(w) for w in windows][:8] + (["..."] if n_windows > 8 else []),
                    "diagnostics": diag,
                    "scorer_reference": {
                        "max_abs_logit_diff": float(d_logit.max()),
                        "mean_abs_logit_diff": float(d_logit.mean()),
                        "max_abs_logprob_diff": float(d_lp.max()),
                        "mean_abs_logprob_diff": float(d_lp.mean()),
                        "max_abs_logprob_diff_of_generated_token": diag["max_abs_logprob_diff_of_generated_token"],
                        "argmax_mismatch_margins": margins,
                        "argmax_agreement_rate": float((step_logits.argmax(-1) == ref_gen.argmax(-1)).float().mean()),
                        "generated_token_equals_scorer_argmax_rate": float(
                            (torch.tensor(ids) == ref_gen.argmax(-1)).float().mean()
                        ),
                    },
                }
                if k == block_size:
                    probe["endpoint_reference"] = "stock generate_e2d2_cscar_cached (block refresh)"
                    probe["endpoint"] = _token_compare(ids, stock_ids)
                    probe["endpoint"]["max_abs_logit_diff"] = float((step_logits - stock_logits).abs().max())
                    probe["exact_match"] = probe["endpoint"]["exact_match"]
                elif k == 1:
                    probe["endpoint_reference"] = "stock uncached generate_e2d2 --e2d2-encoder-refresh token"
                    probe["endpoint"] = _token_compare(ids, unc_ids)
                    probe["endpoint"]["max_abs_logit_diff"] = float((step_logits - unc_logits).abs().max())
                    probe["exact_match"] = probe["endpoint"]["exact_match"]
                else:
                    probe["endpoint_reference"] = None
                    probe["exact_match"] = None
                fd = (probe.get("endpoint") or {}).get("first_divergence_position")
                if fd is not None:
                    ref_ids = stock_ids if k == block_size else unc_ids
                    other = stock_logits if k == block_size else unc_logits
                    top = torch.topk(step_logits[fd], 5)
                    probe["first_divergence"] = {
                        "generated_offset": fd,
                        "stride_token": ids[fd], "reference_token": ref_ids[fd],
                        "stride_top5": list(zip(top.indices.tolist(), [round(v, 3) for v in top.values.tolist()])),
                        "stride_logit_of_reference_token": float(step_logits[fd, ref_ids[fd]]),
                        "reference_logit_of_stride_token": float(other[fd, ids[fd]]),
                        "reference_logit_of_reference_token": float(other[fd, ref_ids[fd]]),
                    }
                if k == 8:
                    text = sampler_decode(tokenizer, probe_ids[:prompt_len] + ids)
                    probe["text_head_120chars"] = text[:120]
                    firsts = [
                        {"window": w, "gen_offset": wlist[0], "token_id": ids[wlist[0]],
                         "token": sampler_decode(tokenizer, [ids[wlist[0]]])}
                        for w, wlist in enumerate(windows)
                    ]
                    probe["window_first_position_tokens"] = firsts
                    bm.print_rank_0(f"[stride-validate] prompt_tokens={prompt_len} K=8 generated text: {text[:120]!r}")
                    bm.print_rank_0(
                        "[stride-validate] K=8 per-window first-position tokens: "
                        + " | ".join(f"w{d['window']}@{d['gen_offset']}:{d['token']!r}" for d in firsts)
                    )
                probes.append(probe)
                full["probes"].append({
                    **probe, "ids": ids, "stock_ids": stock_ids, "uncached_token_ids": unc_ids,
                    "per_position_abs_logit_diff": [round(v, 5) for v in d_logit.tolist()],
                    "per_position_abs_logprob_diff": [round(v, 6) for v in d_lp.tolist()],
                    "window_of": [window_of[p] for p in gen_pos],
                })
                bm.print_rank_0(f"[stride-validate] diag K={k}: {json.dumps(diag)}")
                bm.print_rank_0(
                    f"[stride-validate] prompt_tokens={prompt_len} K={k}: scorer max|dlogit|="
                    f"{probe['scorer_reference']['max_abs_logit_diff']:.4g} max|dlogprob|="
                    f"{probe['scorer_reference']['max_abs_logprob_diff']:.4g} argmax_agree="
                    f"{probe['scorer_reference']['argmax_agreement_rate']:.4f}; "
                    + (
                        f"endpoint={probe['endpoint_reference']}: exact_match={probe['exact_match']} "
                        f"first_div={fd} max|dlogit|={probe['endpoint']['max_abs_logit_diff']:.4g}"
                        if probe.get("endpoint") else "interior K (no endpoint)"
                    )
                )
    finally:
        for key, value in original.items():
            setattr(args, key, value)

    if getattr(args, "stride_validation_full_report", None) and torch.distributed.get_rank() == 0:
        Path(args.stride_validation_full_report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stride_validation_full_report).write_text(json.dumps(full, indent=1), encoding="utf-8")
        bm.print_rank_0(f"[stride-validate] wrote full report to {args.stride_validation_full_report}")

    visibility = None
    if getattr(args, "stride_visibility_probe", False):
        args.sample_use_kv_cache = True
        args.e2d2_encoder_refresh = "block"
        ids0, _ = _capture_step_logits(lambda: generate_e2d2_cscar_stride(model, prompt, tokenizer, args), prompt)
        visibility = _prefix_visibility_probe(model, prompt, ids0, lm, stub, eot_id, args)
        bm.print_rank_0(f"[stride-validate] prefix visibility probe: {json.dumps(visibility)}")
    endpoint_probes = [p for p in probes if p["exact_match"] is not None]
    summary = {
        "conditioning": bm.CSCAR_CONDITIONING,
        "generation": "greedy (temperature 0, top-k 0, top-p 1)",
        "validator": "stride: endpoints vs stock samplers, every K vs coarse-to-fine scorer forward",
        "new_tokens_per_probe": new_tokens,
        "probe_prompt_lengths": prompt_lengths,
        "ks": ks,
        "exact_match_rate": (sum(1 for p in endpoint_probes if p["exact_match"]) / len(endpoint_probes))
        if endpoint_probes else 0.0,
        "scorer_max_abs_logit_diff_over_all_K": max(p["scorer_reference"]["max_abs_logit_diff"] for p in probes),
        "scorer_max_abs_logprob_diff_over_all_K": max(p["scorer_reference"]["max_abs_logprob_diff"] for p in probes),
        "prefix_visibility_probe": visibility,
        "probes": probes,
    }
    return summary


bm._run_validation = _run_stride_validation

# tag the output JSON with the stride (main()'s payload is otherwise untouched)
_stock_write_output = bm._write_output


def _write_output_tagged(path: str, payload: dict) -> None:
    cfg = payload.get("e2d2_config")
    if isinstance(cfg, dict) and "refresh_stride" not in cfg:
        cfg["refresh_stride"] = getattr(bm.get_args(), "e2d2_refresh_stride", None) or cfg.get("diff_block_size")
    _stock_write_output(path, payload)


bm._write_output = _write_output_tagged


# --------------------------------------------------------------------------------------------------
# argument parsing: Megatron builds the parser itself, so wrap the stock extra-args provider
# --------------------------------------------------------------------------------------------------
_stock_add_cscar_args = bm._add_cscar_args


class _StrideParser(argparse.ArgumentParser):
    """The parser Megatron builds, with the stride flags added; --stride-validate implies --cscar-validate
    (main() runs the validator -- ours replaces _run_validation -- and writes its report)."""

    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if getattr(parsed, "stride_validate", False):
            parsed.cscar_validate = True
        return parsed


def _add_stride_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = _stock_add_cscar_args(parser)
    parser.__class__ = _StrideParser  # Megatron only calls parser.parse_args() on it afterwards
    group = parser.add_argument_group("stride-k refresh")
    group.add_argument(
        "--e2d2-refresh-stride", type=int, default=None,
        help="Re-encode the current block before the decoder step at block offsets residual + K, residual + 2K, ... "
             "(always at a block's first decoder step). Default: block size (= stock block refresh).",
    )
    group.add_argument("--stride-validate", action="store_true",
                       help="Greedy validation (endpoints vs stock samplers, every K vs the scorer forward) "
                            "before benchmarking; report goes to --cscar-validation-output-path.")
    group.add_argument("--stride-validation-ks", type=str, default="1,2,8,32,blocksize",
                       help="Comma-separated strides to validate ('blocksize' = --e2d2-diff-block-size).")
    group.add_argument("--stride-validation-prompt-lengths", type=str, default="4,32",
                       help="Comma-separated probe prompt token lengths (prefixes of the stock probe text).")
    group.add_argument("--stride-visibility-probe", action="store_true",
                       help="Also run the one-position prefix/decoder_input visibility probe on the last prompt.")
    group.add_argument("--stride-validation-full-report", type=str, default=None,
                       help="Optional path for the full validation report (ids, per-position diffs).")
    return parser


bm._add_cscar_args = _add_stride_args


if __name__ == "__main__":
    bm.main()
