"""Parity checks for Megatron E2D2 Q-Former clean-compression KV cache.

Run:
    PYTHONPATH=/path/to/Megatron-LM:$PYTHONPATH python megatron_e2d2/test_qformer_kv_cache.py
"""

from __future__ import annotations

from types import SimpleNamespace
import os
import tempfile
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEGATRON_ROOT = Path(os.environ.get("MEGATRON_ROOT", os.environ.get("MEGATRON_PATH", "")) or PROJECT_ROOT / "third_party" / "Megatron-LM")
sys.path.insert(0, str(PROJECT_ROOT))
if MEGATRON_ROOT.exists():
    sys.path.insert(0, str(MEGATRON_ROOT))

try:
    import torch.distributed as dist  # noqa: E402
    from megatron.core import parallel_state, tensor_parallel  # noqa: E402
    from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
    from megatron_e2d2.model import (  # noqa: E402
        CleanQFormerCompressor,
        E2D2ARModel,
        E2D2ModelConfig,
    )
    from scripts.sample_e2d2_megatron import (  # noqa: E402
        _build_e2d2_decoder_static_cache,
        _build_masks,
        _cached_e2d2_step_logits,
        _decode_logits,
        _decode_one_e2d2_token_cached,
        _embed_single_position,
        _append_prefix_token_to_decoder_cache,
        _encode_current_noisy_with_encoder_cache,
        _clean_encoder_hidden_from_cache,
        _init_e2d2_encoder_cache,
        generate_e2d2,
    )
except ImportError as exc:  # pragma: no cover - dependency availability is environment-specific.
    print(f"SKIP: Megatron dependencies are not importable: {exc}")
    raise SystemExit(0) from exc


def check(name: str, condition: bool) -> bool:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}")
    return bool(condition)


def _tiny_config(hidden_size: int, num_heads: int) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        ffn_hidden_size=hidden_size * 4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        add_bias_linear=True,
        transformer_impl="local",
    )


def _assert_incremental_matches_full(
    *,
    seq_len: int,
    batch_size: int,
    hidden_size: int,
    num_heads: int,
    block_size: int,
    compression_rate: int,
    num_layers: int,
) -> None:
    torch.manual_seed(1234 + seq_len + compression_rate + num_layers)
    config = _tiny_config(hidden_size, num_heads)
    compressor = CleanQFormerCompressor(
        config,
        max_sequence_length=seq_len,
        compression_rate=compression_rate,
        diff_block_size=block_size,
        num_layers=num_layers,
    ).eval()
    x = torch.randn(seq_len, batch_size, hidden_size)

    full = compressor(x)
    cache = compressor.init_cache()
    pieces = []
    for start in range(0, seq_len, block_size):
        pieces.append(
            compressor.forward_incremental(
                x[start : start + block_size],
                cache,
                pos_offset=start,
            )
        )
    incremental = torch.cat(pieces, dim=0)

    torch.testing.assert_close(incremental, full, rtol=1e-5, atol=1e-6)
    expected_queries = seq_len // compression_rate
    if cache["cached_clean_len"] != seq_len:
        raise AssertionError("cached clean length did not advance to the full sequence length")
    if cache["cached_query_len"] != expected_queries:
        raise AssertionError("cached query length did not match compressed sequence length")
    for key, value in zip(cache["layer_keys"], cache["layer_values"], strict=True):
        if key is None or value is None:
            raise AssertionError("cache did not store every Q-Former layer")
        if key.size(2) != expected_queries or value.size(2) != expected_queries:
            raise AssertionError("cached K/V length did not match compressed sequence length")


def _assert_invalid_cases() -> None:
    config = _tiny_config(hidden_size=16, num_heads=4)
    compressor = CleanQFormerCompressor(
        config,
        max_sequence_length=16,
        compression_rate=2,
        diff_block_size=8,
        num_layers=1,
    ).eval()
    cache = compressor.init_cache()

    try:
        compressor.forward_incremental(torch.randn(3, 1, 16), cache, pos_offset=0)
    except ValueError:
        pass
    else:
        raise AssertionError("unaligned clean block was accepted")

    try:
        compressor.forward_incremental(torch.randn(8, 1, 16), cache, pos_offset=2)
    except ValueError:
        pass
    else:
        raise AssertionError("non-contiguous cache extension was accepted")

    compressor.train()
    try:
        compressor.forward_incremental(torch.randn(8, 1, 16), cache, pos_offset=0)
    except ValueError:
        pass
    else:
        raise AssertionError("training-mode cached compression was accepted")


def _init_single_rank_cuda(seed: int) -> None:
    if not dist.is_initialized():
        init_file = tempfile.NamedTemporaryFile(delete=False)
        init_file.close()
        dist.init_process_group(
            "nccl",
            init_method=f"file://{init_file.name}",
            rank=0,
            world_size=1,
        )
    torch.cuda.set_device(0)
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
        )
    tensor_parallel.model_parallel_cuda_manual_seed(seed)


def _tiny_e2d2_model(
    conditioning: str = "teacher_forcing",
    *,
    clean_compression: str = "qformer",
) -> E2D2ARModel:
    def stack_config() -> TransformerConfig:
        return TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            ffn_hidden_size=32,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            add_bias_linear=True,
            transformer_impl="local",
            use_cpu_initialization=True,
        )

    clean_compression_rate = 2 if clean_compression in {"linear", "qformer"} else 1
    e2d2_config = E2D2ModelConfig(
        encoder_num_layers=1,
        decoder_num_layers=1,
        vocab_size=32,
        max_sequence_length=16,
        diff_block_size=4,
        mask_token_id=31,
        clean_compression=clean_compression,
        clean_compression_rate=clean_compression_rate,
        clean_qformer_num_layers=1,
        clean_qformer_use_kv_cache=clean_compression == "qformer",
        attention_backend="dense",
        decoder_conditioning=conditioning,
    )
    return E2D2ARModel(
        stack_config(),
        stack_config(),
        e2d2_config,
        transformer_impl="local",
    ).cuda().eval()


def _generation_args(
    *,
    cached: bool,
    conditioning: str = "teacher_forcing",
    clean_compression: str = "qformer",
) -> SimpleNamespace:
    clean_compression_rate = 2 if clean_compression in {"linear", "qformer"} else 1
    return SimpleNamespace(
        e2d2_diff_block_size=4,
        e2d2_mask_token_id=31,
        sample_max_new_tokens=8,
        seq_length=16,
        e2d2_encoder_refresh="block",
        e2d2_confidence_refinement_steps=1,
        seed=123,
        e2d2_attention_backend="dense",
        e2d2_decoder_conditioning=conditioning,
        e2d2_clean_compression=clean_compression,
        e2d2_clean_compression_rate=clean_compression_rate,
        e2d2_clean_qformer_use_kv_cache=cached and clean_compression == "qformer",
        sample_temperature=0.0,
        sample_top_k=0,
        sample_top_p=1.0,
        sample_valid_vocab_size=31,
        e2d2_corrector_steps=0,
        sample_use_kv_cache=cached,
        sample_use_encoder_kv_cache=cached,
    )


def _block_inputs(
    *,
    prefix: torch.Tensor,
    block_size: int,
    seq_len: int,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    batch_size = prefix.size(0)
    curr_len = prefix.size(1)
    aligned_len = (curr_len // block_size) * block_size
    residual = curr_len - aligned_len
    block_start = aligned_len
    clean = torch.full((batch_size, seq_len), mask_token_id, dtype=torch.long, device=prefix.device)
    noisy = torch.full_like(clean, mask_token_id)
    decoder_input = torch.full_like(clean, mask_token_id)

    if aligned_len > 0:
        clean[:, :aligned_len] = prefix[:, :aligned_len]
        noisy[:, :aligned_len] = prefix[:, :aligned_len]
    if residual > 0:
        residual_tokens = prefix[:, aligned_len:]
        clean[:, block_start : block_start + residual] = residual_tokens
        noisy[:, block_start : block_start + residual] = residual_tokens
        decoder_input[:, block_start + 1 : block_start + residual + 1] = residual_tokens

    return clean, noisy, decoder_input, block_start, residual


def _assert_cached_block_matches_full(
    model: E2D2ARModel,
    args: SimpleNamespace,
    *,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    decoder_input: torch.Tensor,
    block_start: int,
) -> None:
    block_size = int(args.e2d2_diff_block_size)
    seq_len = clean.size(1)
    masks_cache: dict = {}
    encoder_mask, decoder_mask = _build_masks(seq_len, clean.size(0), args, clean.device, masks_cache)

    full_encoder_hidden = model._encode(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        encoder_attention_mask=encoder_mask,
    )
    clean_latent_mode = args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent"
    if clean_latent_mode:
        full_clean_hidden, full_encoder_hidden = model._encode_streams(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            encoder_attention_mask=encoder_mask,
        )
        full_decoder_hidden = model._decode(
            decoder_input_ids=decoder_input,
            encoder_hidden_states=full_encoder_hidden,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=noisy,
            clean_encoder_hidden_states=full_clean_hidden,
        )
        full_logits = _decode_logits(
            model,
            decoder_input,
            full_encoder_hidden,
            decoder_mask,
            prefix_input=noisy,
            clean_encoder_hidden_states=full_clean_hidden,
        )
    else:
        full_decoder_hidden = model._decode(
            decoder_input_ids=decoder_input,
            encoder_hidden_states=full_encoder_hidden,
            decoder_attention_mask=decoder_mask,
        )
        full_logits = _decode_logits(
            model,
            decoder_input,
            full_encoder_hidden,
            decoder_mask,
        )

    encoder_cache = _init_e2d2_encoder_cache(model)
    qformer_cache = (
        model._init_clean_compression_cache()
        if args.e2d2_clean_compression == "qformer"
        else None
    )
    cached_encoder_hidden = _encode_current_noisy_with_encoder_cache(
        model,
        clean,
        noisy,
        block_start=block_start,
        block_size=block_size,
        encoder_cache=encoder_cache,
        qformer_cache=qformer_cache,
    )
    torch.testing.assert_close(
        cached_encoder_hidden,
        full_encoder_hidden[block_start : block_start + block_size],
        rtol=1e-4,
        atol=1e-4,
    )
    clean_context_len = None
    clean_len = None
    context_rope_positions = None
    if clean_latent_mode:
        cached_clean_hidden = _clean_encoder_hidden_from_cache(encoder_cache)
        expected_clean_len = block_start // int(args.e2d2_clean_compression_rate)
        if cached_clean_hidden is None:
            cached_clean_hidden = cached_encoder_hidden[:0]
        torch.testing.assert_close(
            cached_clean_hidden,
            full_clean_hidden[:expected_clean_len],
            rtol=1e-4,
            atol=1e-4,
        )
        static_context = cached_clean_hidden
        clean_context_len = expected_clean_len
        clean_len = seq_len // int(args.e2d2_clean_compression_rate)
        context_rope_positions = torch.arange(
            0,
            block_start,
            int(args.e2d2_clean_compression_rate),
            dtype=torch.long,
            device=clean.device,
        )
    else:
        static_context = cached_encoder_hidden

    layer_caches, base_rope = _build_e2d2_decoder_static_cache(
        model,
        static_context,
        seq_len,
        context_start=0 if clean_latent_mode else block_start,
        context_rope_positions=context_rope_positions,
        clean_len=clean_len,
        clean_context_len=clean_context_len,
    )
    for offset in range(block_size):
        position = block_start + offset
        if clean_latent_mode:
            hidden_states = cached_encoder_hidden[offset : offset + 1]
        elif offset == 0:
            decoder_token = torch.full(
                (clean.size(0), 1),
                int(args.e2d2_mask_token_id),
                dtype=torch.long,
                device=clean.device,
            )
            hidden_states = _embed_single_position(model, decoder_token, position)
        else:
            decoder_token = noisy[:, position - 1 : position]
            hidden_states = _embed_single_position(model, decoder_token, position)
        hidden_states = _decode_one_e2d2_token_cached(
            model,
            hidden_states,
            position=position,
            block_start=block_start,
            seq_len=seq_len,
            decoder_mask=decoder_mask,
            layer_caches=layer_caches,
            base_rope=base_rope,
        )
        step_logits = _cached_e2d2_step_logits(model, hidden_states)[:, -1, :]
        torch.testing.assert_close(
            hidden_states,
            full_decoder_hidden[position : position + 1],
            rtol=1e-4,
            atol=1e-4,
        )
        if clean_latent_mode:
            _append_prefix_token_to_decoder_cache(
                model,
                layer_caches,
                noisy[:, position : position + 1],
                position=position,
                base_rope=base_rope,
            )
        torch.testing.assert_close(
            step_logits,
            full_logits[:, position, :],
            rtol=1e-4,
            atol=1e-4,
        )


def _assert_activation_routes_match(model: E2D2ARModel) -> None:
    args = _generation_args(cached=True)
    cases = [
        torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.long, device="cuda"),
        torch.tensor([[5, 6, 7, 8, 9, 10], [10, 9, 8, 7, 6, 5]], dtype=torch.long, device="cuda"),
        torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=torch.long, device="cuda"),
    ]
    for prefix in cases:
        curr_len = prefix.size(1)
        aligned_len = (curr_len // int(args.e2d2_diff_block_size)) * int(args.e2d2_diff_block_size)
        seq_len = aligned_len + int(args.e2d2_diff_block_size)
        clean, noisy, decoder_input, block_start, _ = _block_inputs(
            prefix=prefix,
            block_size=int(args.e2d2_diff_block_size),
            seq_len=seq_len,
            mask_token_id=int(args.e2d2_mask_token_id),
        )
        _assert_cached_block_matches_full(
            model,
            args,
            clean=clean,
            noisy=noisy,
            decoder_input=decoder_input,
            block_start=block_start,
        )


def _assert_clean_latent_activation_routes_match(
    model: E2D2ARModel,
    *,
    clean_compression: str = "qformer",
) -> None:
    args = _generation_args(
        cached=True,
        conditioning="ar_prefix_with_clean_latent",
        clean_compression=clean_compression,
    )
    cases = [
        torch.tensor([[1, 2], [3, 4]], dtype=torch.long, device="cuda"),
        torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.long, device="cuda"),
        torch.tensor([[5, 6, 7, 8, 9, 10], [10, 9, 8, 7, 6, 5]], dtype=torch.long, device="cuda"),
        torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=torch.long, device="cuda"),
    ]
    for prefix in cases:
        curr_len = prefix.size(1)
        aligned_len = (curr_len // int(args.e2d2_diff_block_size)) * int(args.e2d2_diff_block_size)
        seq_len = aligned_len + int(args.e2d2_diff_block_size)
        clean, noisy, decoder_input, block_start, _ = _block_inputs(
            prefix=prefix,
            block_size=int(args.e2d2_diff_block_size),
            seq_len=seq_len,
            mask_token_id=int(args.e2d2_mask_token_id),
        )
        # Materialize current-block prefix tokens to exercise dynamic prefix K/V.
        fill = torch.arange(seq_len, dtype=torch.long, device="cuda").unsqueeze(0)
        fill = (fill + 7) % int(args.sample_valid_vocab_size)
        noisy[:, block_start:seq_len] = fill[:, block_start:seq_len]
        _assert_cached_block_matches_full(
            model,
            args,
            clean=clean,
            noisy=noisy,
            decoder_input=decoder_input,
            block_start=block_start,
        )


def _assert_generation_routes_match() -> None:
    if not torch.cuda.is_available():
        print("  SKIP  generation route parity requires CUDA")
        return

    seed = 7
    _init_single_rank_cuda(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = _tiny_e2d2_model()
    _assert_activation_routes_match(model)
    print("  PASS  cached vs non-cached encoder/decoder activations and logits")

    prompt = torch.tensor(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
        ],
        dtype=torch.long,
        device="cuda",
    )
    tokenizer = SimpleNamespace(vocab_size=31)

    noncached = generate_e2d2(model, prompt, tokenizer, _generation_args(cached=False))
    cached = generate_e2d2(model, prompt, tokenizer, _generation_args(cached=True))
    if not torch.equal(noncached, cached):
        raise AssertionError(
            f"generation outputs differ: noncached={noncached.cpu().tolist()} "
            f"cached={cached.cpu().tolist()}"
        )

    clean_latent_model = _tiny_e2d2_model(conditioning="ar_prefix_with_clean_latent")
    _assert_clean_latent_activation_routes_match(clean_latent_model)
    print("  PASS  clean-latent cached vs non-cached encoder/decoder activations and logits")
    noncached = generate_e2d2(
        clean_latent_model,
        prompt,
        tokenizer,
        _generation_args(cached=False, conditioning="ar_prefix_with_clean_latent"),
    )
    cached = generate_e2d2(
        clean_latent_model,
        prompt,
        tokenizer,
        _generation_args(cached=True, conditioning="ar_prefix_with_clean_latent"),
    )
    if not torch.equal(noncached, cached):
        raise AssertionError(
            f"clean-latent generation outputs differ: noncached={noncached.cpu().tolist()} "
            f"cached={cached.cpu().tolist()}"
        )
    print("  PASS  clean-latent cached vs non-cached greedy generation")

    clean_latent_none_model = _tiny_e2d2_model(
        conditioning="ar_prefix_with_clean_latent",
        clean_compression="none",
    )
    _assert_clean_latent_activation_routes_match(
        clean_latent_none_model,
        clean_compression="none",
    )
    print("  PASS  clean-latent no-compression cached vs non-cached activations/logits")
    noncached = generate_e2d2(
        clean_latent_none_model,
        prompt,
        tokenizer,
        _generation_args(
            cached=False,
            conditioning="ar_prefix_with_clean_latent",
            clean_compression="none",
        ),
    )
    cached = generate_e2d2(
        clean_latent_none_model,
        prompt,
        tokenizer,
        _generation_args(
            cached=True,
            conditioning="ar_prefix_with_clean_latent",
            clean_compression="none",
        ),
    )
    if not torch.equal(noncached, cached):
        raise AssertionError(
            "clean-latent no-compression generation outputs differ: "
            f"noncached={noncached.cpu().tolist()} cached={cached.cpu().tolist()}"
        )
    print("  PASS  clean-latent no-compression cached vs non-cached greedy generation")

    full_prefix_model = _tiny_e2d2_model(
        conditioning="ar_full_causal_prefix",
        clean_compression="none",
    )
    residual_prompt = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6],
            [7, 8, 9, 10, 11, 12],
        ],
        dtype=torch.long,
        device="cuda",
    )
    full_prefix_args = _generation_args(
        cached=False,
        conditioning="ar_full_causal_prefix",
        clean_compression="none",
    )
    generated = generate_e2d2(full_prefix_model, residual_prompt, tokenizer, full_prefix_args)
    expected_len = residual_prompt.size(1) + int(full_prefix_args.sample_max_new_tokens)
    if generated.shape != (residual_prompt.size(0), expected_len):
        raise AssertionError(
            f"full-prefix generation shape mismatch: got {tuple(generated.shape)}, "
            f"expected {(residual_prompt.size(0), expected_len)}"
        )
    print("  PASS  full-prefix non-cached greedy generation with residual prompt")

    try:
        generate_e2d2(
            full_prefix_model,
            residual_prompt,
            tokenizer,
            _generation_args(
                cached=True,
                conditioning="ar_full_causal_prefix",
                clean_compression="none",
            ),
        )
    except ValueError as exc:
        if "KV-cache generation currently supports" not in str(exc):
            raise AssertionError(f"unexpected cached full-prefix error: {exc}") from exc
    else:
        raise AssertionError("cached full-prefix generation was unexpectedly accepted")
    print("  PASS  full-prefix cached generation is explicitly unsupported")

    for clean_compression in ("none", "linear", "qformer"):
        clean_stream_model = _tiny_e2d2_model(
            conditioning="ar_prefix_with_clean_stream",
            clean_compression=clean_compression,
        )
        clean_stream_args = _generation_args(
            cached=False,
            conditioning="ar_prefix_with_clean_stream",
            clean_compression=clean_compression,
        )
        generated = generate_e2d2(
            clean_stream_model,
            residual_prompt,
            tokenizer,
            clean_stream_args,
        )
        expected_len = residual_prompt.size(1) + int(clean_stream_args.sample_max_new_tokens)
        if generated.shape != (residual_prompt.size(0), expected_len):
            raise AssertionError(
                f"clean-stream {clean_compression} generation shape mismatch: "
                f"got {tuple(generated.shape)}, expected {(residual_prompt.size(0), expected_len)}"
            )
        print(f"  PASS  clean-stream {clean_compression} non-cached residual generation")

    try:
        generate_e2d2(
            _tiny_e2d2_model(
                conditioning="ar_prefix_with_clean_stream",
                clean_compression="qformer",
            ),
            residual_prompt,
            tokenizer,
            _generation_args(
                cached=True,
                conditioning="ar_prefix_with_clean_stream",
                clean_compression="qformer",
            ),
        )
    except ValueError as exc:
        if "Cached ar_prefix_with_clean_stream generation is not supported yet" not in str(exc):
            raise AssertionError(f"unexpected cached clean-stream error: {exc}") from exc
    else:
        raise AssertionError("cached clean-stream generation was unexpectedly accepted")
    print("  PASS  clean-stream cached generation is explicitly unsupported")


def _cleanup_distributed() -> None:
    if parallel_state.model_parallel_is_initialized():
        parallel_state.destroy_model_parallel()
    if dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    ok = True
    print("=== Q-Former KV cache parity ===")
    cases = [
        dict(seq_len=32, batch_size=2, hidden_size=16, num_heads=4, block_size=8, compression_rate=2, num_layers=1),
        dict(seq_len=32, batch_size=2, hidden_size=16, num_heads=4, block_size=8, compression_rate=4, num_layers=2),
        dict(seq_len=48, batch_size=1, hidden_size=24, num_heads=4, block_size=12, compression_rate=3, num_layers=2),
    ]
    for case in cases:
        name = (
            f"seq={case['seq_len']} block={case['block_size']} "
            f"rate={case['compression_rate']} layers={case['num_layers']}"
        )
        try:
            _assert_incremental_matches_full(**case)
        except Exception as exc:
            print(f"  FAIL  {name}: {exc}")
            ok = False
        else:
            ok &= check(name, True)

    print("\n=== Invalid cached-compression inputs ===")
    try:
        _assert_invalid_cases()
    except Exception as exc:
        print(f"  FAIL  invalid cases: {exc}")
        ok = False
    else:
        ok &= check("invalid cases rejected", True)

    print("\n=== Generation route parity ===")
    try:
        _assert_generation_routes_match()
    except Exception as exc:
        print(f"  FAIL  cached vs non-cached generation: {exc}")
        ok = False
    else:
        ok &= check("cached vs non-cached greedy generation", True)

    _cleanup_distributed()
    print(f"\n{'ALL TESTS PASSED' if ok else 'SOME TESTS FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
