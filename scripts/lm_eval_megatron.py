#!/usr/bin/env python
"""Run lm-eval tasks on local Megatron checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from lm_eval import evaluator
from lm_eval.api.model import TemplateLM
from lm_eval.utils import (
    get_rolling_token_windows,
    handle_non_serializable,
    make_disjoint_window,
    make_table,
)
from tqdm import tqdm

from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model, unwrap_model

from gpt_builders import gpt_builder
from model_provider import model_provider as gpt_model_provider
from megatron_e2d2.masks import (
    make_causal_clean_encoder_attention_mask,
    make_causal_clean_encoder_flex_attention_mask,
    make_causal_clean_encoder_magi_attention_mask,
    make_compressed_encoder_attention_mask,
    make_compressed_encoder_flex_attention_mask,
    make_compressed_encoder_magi_attention_mask,
    make_decoder_attention_mask,
    make_decoder_causal_clean_stream_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_flex_attention_mask,
    make_decoder_causal_clean_stream_bidirectional_magi_attention_mask,
    make_decoder_causal_clean_stream_flex_attention_mask,
    make_decoder_causal_clean_stream_magi_attention_mask,
    make_decoder_clean_stream_attention_mask,
    make_decoder_clean_stream_bidirectional_attention_mask,
    make_decoder_clean_stream_bidirectional_flex_attention_mask,
    make_decoder_clean_stream_bidirectional_magi_attention_mask,
    make_decoder_clean_stream_flex_attention_mask,
    make_decoder_clean_stream_magi_attention_mask,
    make_decoder_flex_attention_mask,
    make_decoder_full_latents_attention_mask,
    make_decoder_full_latents_bidirectional_attention_mask,
    make_decoder_full_latents_bidirectional_flex_attention_mask,
    make_decoder_full_latents_bidirectional_magi_attention_mask,
    make_decoder_full_latents_flex_attention_mask,
    make_decoder_full_latents_magi_attention_mask,
    make_decoder_full_prefix_attention_mask,
    make_decoder_full_prefix_bidirectional_attention_mask,
    make_decoder_full_prefix_bidirectional_flex_attention_mask,
    make_decoder_full_prefix_bidirectional_magi_attention_mask,
    make_decoder_full_prefix_flex_attention_mask,
    make_decoder_full_prefix_magi_attention_mask,
    make_decoder_magi_attention_mask,
    make_decoder_magi_attention_mask_full,
    make_decoder_prefix_bidirectional_attention_mask,
    make_decoder_prefix_bidirectional_flex_attention_mask,
    make_decoder_prefix_bidirectional_magi_attention_mask,
    make_decoder_prefix_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask,
    make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask,
    make_decoder_prefix_clean_latent_attention_mask,
    make_decoder_prefix_clean_latent_flex_attention_mask,
    make_decoder_prefix_clean_latent_magi_attention_mask,
    make_decoder_prefix_flex_attention_mask,
    make_decoder_prefix_magi_attention_mask,
    make_decoder_tf_full_cross_attention_mask,
    make_decoder_tf_full_cross_flex_attention_mask,
    make_decoder_tf_full_cross_magi_attention_mask,
    make_encoder_attention_mask,
    make_encoder_flex_attention_mask,
    make_encoder_magi_attention_mask,
)
from megatron_e2d2.model import build_e2d2_model_from_args
from sample_e2d2_megatron import generate_e2d2
from sample_gpt_megatron import generate_gpt


def _str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y"}:
        return True
    if lowered in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def _optional_number(value: str | None) -> int | float | None:
    if value is None or value.lower() in {"none", "null", ""}:
        return None
    parsed = float(value)
    if parsed.is_integer():
        return int(parsed)
    return parsed


def _add_eval_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group("lm-eval")
    group.add_argument("--eval-architecture", choices=["gpt", "e2d2"], required=True)
    group.add_argument("--lm-eval-tasks", default="hellaswag")
    group.add_argument("--lm-eval-num-fewshot", type=int, default=0)
    group.add_argument("--lm-eval-batch-size", type=int, default=8)
    group.add_argument("--lm-eval-limit", type=_optional_number, default=None)
    group.add_argument("--lm-eval-output-path", type=str, required=True)
    group.add_argument("--lm-eval-cache-path", type=str, default=None)
    group.add_argument("--lm-eval-cache-requests", type=_str_to_bool, default=False)
    group.add_argument("--lm-eval-bootstrap-iters", type=int, default=100000)
    group.add_argument("--lm-eval-log-samples", type=_str_to_bool, default=False)
    group.add_argument("--lm-eval-verbosity", type=str, default="INFO")
    group.add_argument(
        "--lm-eval-keep-leading-bos",
        type=_str_to_bool,
        default=False,
        help="Keep tokenizer-inserted leading BOS tokens in encoded requests.",
    )
    group.add_argument(
        "--lm-eval-gen-max-tokens",
        type=int,
        default=64,
        help=(
            "Fallback generation length for generate_until tasks when the task does not set "
            "max_gen_toks. When --lm-eval-cap-task-gen-max-tokens is set, also caps task-provided "
            "limits (for example mmlu_pro's default 2048)."
        ),
    )
    group.add_argument(
        "--lm-eval-cap-task-gen-max-tokens",
        type=_str_to_bool,
        default=False,
        help="Cap task-provided max_gen_toks to --lm-eval-gen-max-tokens.",
    )
    group.add_argument("--sample-temperature", type=float, default=0.0)
    group.add_argument("--sample-top-k", type=int, default=0)
    group.add_argument("--sample-top-p", type=float, default=1.0)
    group.add_argument("--sample-valid-vocab-size", type=int, default=None)
    group.add_argument(
        "--sample-use-kv-cache",
        action="store_true",
        help="Use model KV cache for generate_until tasks when supported.",
    )
    group.add_argument(
        "--sample-use-encoder-kv-cache",
        action="store_true",
        help="Use E2D2 encoder KV cache for generate_until tasks.",
    )

    e2d2 = parser.add_argument_group("E2D2 inference")
    e2d2.add_argument("--e2d2-diff-block-size", type=int, default=64)
    e2d2.add_argument("--e2d2-mask-token-id", type=int, default=-1)
    e2d2.add_argument("--e2d2-attention-backend", choices=["dense", "magi", "flex"], default="dense")
    e2d2.add_argument(
        "--e2d2-decoder-conditioning",
        choices=[
            "teacher_forcing",
            "teacher_forcing_full_cross",
            "self_condition",
            "ar_prefix",
            "ar_full_causal_prefix",
            "ar_prefix_with_clean_latent",
            "ar_prefix_with_full_latents",
            "ar_prefix_with_clean_stream",
            "ar_prefix_with_causal_clean_stream",
        ],
        default="teacher_forcing",
    )
    e2d2.add_argument(
        "--e2d2-clean-compression",
        choices=["none", "linear", "qformer"],
        default="none",
    )
    e2d2.add_argument("--e2d2-clean-compression-rate", type=int, default=1)
    e2d2.add_argument("--e2d2-clean-qformer-num-layers", type=int, default=1)
    e2d2.add_argument(
        "--e2d2-corruption-mode",
        choices=["random_mask", "block_causal", "hybrid"],
        default="random_mask",
        help="Accepted for checkpoint/training config compatibility; eval scoring uses --e2d2-eval-corruption-mode.",
    )
    e2d2.add_argument(
        "--e2d2-hybrid-random-mask-prob",
        type=float,
        default=0.5,
        help="Accepted for checkpoint/training config compatibility.",
    )
    e2d2.add_argument(
        "--e2d2-eval-corruption-mode",
        choices=["full_mask", "coarse_to_fine", "monte_carlo", "full_mask_with_correct"],
        default="full_mask",
    )
    e2d2.add_argument(
        "--e2d2-likelihood-stream",
        choices=["noisy", "clean"],
        default="noisy",
        help=(
            "Stream used for E2D2 loglikelihood scoring. 'noisy' keeps denoising/"
            "refresh-style scoring; 'clean' uses the APCCS clean next-token stream "
            "in one forward pass."
        ),
    )
    e2d2.add_argument("--e2d2-coarse-to-fine-step", type=int, default=1)
    e2d2.add_argument(
        "--e2d2-eval-block-align-tokens",
        type=int,
        default=0,
        help=(
            "Prepend this many tokens before each eval sequence so short prompts start in a "
            "later diffusion block. Each block uses the last (block_size-1) tokens from a real "
            "training document plus EOD (</s>). 0 disables."
        ),
    )
    e2d2.add_argument(
        "--e2d2-eval-block-align-data-path",
        type=str,
        default=None,
        help=(
            "Indexed training .bin or prefix path for --e2d2-eval-block-align-tokens. "
            "Defaults to fineweb_edu_100b_llama when unset."
        ),
    )
    e2d2.add_argument(
        "--e2d2-eval-block-align-seed",
        type=int,
        default=1234,
        help="RNG seed for sampling training-document suffixes used in block-align prefix.",
    )
    e2d2.add_argument("--e2d2-monte-carlo-samples", type=int, default=4)
    e2d2.add_argument("--e2d2-monte-carlo-seed", type=int, default=1234)
    e2d2.add_argument(
        "--e2d2-encoder-refresh",
        choices=["block", "token", "confidence"],
        default="block",
    )
    e2d2.add_argument("--e2d2-confidence-refinement-steps", type=int, default=16)
    e2d2.add_argument("--e2d2-clean-qformer-use-kv-cache", action="store_true")
    e2d2.add_argument("--e2d2-corrector-steps", type=int, default=0)
    e2d2.add_argument(
        "--e2d2-corrector-attention",
        choices=["causal", "bidirectional"],
        default="bidirectional",
    )
    e2d2.add_argument(
        "--e2d2-corrector-prefix-source",
        choices=["y_pred", "clean_label"],
        default="y_pred",
    )
    e2d2.add_argument(
        "--e2d2-corrector-update-mode",
        choices=["parallel", "autoregressive"],
        default="parallel",
    )
    e2d2.add_argument("--e2d2-self-correction-loss-weight", type=float, default=0.0)
    e2d2.add_argument(
        "--e2d2-self-correction-weight-mode",
        choices=["mask_probability", "constant"],
        default="mask_probability",
    )
    return parser


_BLOCK_ALIGN_SCAN_TOKENS = 10_000_000


def _block_align_data_path(data_path: Optional[str]) -> str:
    """CLI flag wins; otherwise E2D2_EVAL_BLOCK_ALIGN_DATA_PATH from the environment."""
    return data_path or os.environ.get("E2D2_EVAL_BLOCK_ALIGN_DATA_PATH", "")


def _resolve_block_align_bin_path(data_path: Optional[str]) -> Path:
    prefix = _block_align_data_path(data_path)
    if not prefix:
        raise FileNotFoundError(
            "Block-align training data path is empty. "
            "Pass --e2d2-eval-block-align-data-path or set E2D2_EVAL_BLOCK_ALIGN_DATA_PATH to an indexed .bin or prefix."
        )
    path = Path(prefix)
    if path.suffix == ".bin":
        bin_path = path
    else:
        bin_path = path.with_suffix(".bin")
    if not bin_path.is_file():
        raise FileNotFoundError(
            f"Block-align training data not found: {bin_path}. "
            "Pass --e2d2-eval-block-align-data-path or set E2D2_EVAL_BLOCK_ALIGN_DATA_PATH to an indexed .bin or prefix."
        )
    return bin_path


def _training_eos_positions(
    data: np.memmap,
    eod_id: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Return EOD indices and window offset within a bounded training-data slice."""
    scan_len = min(_BLOCK_ALIGN_SCAN_TOKENS, int(data.size))
    if scan_len <= 0:
        raise ValueError("Training data is empty")
    max_offset = max(0, int(data.size) - scan_len)
    offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
    window = data[offset : offset + scan_len]
    eos_positions = np.flatnonzero(window == eod_id)
    if eos_positions.size < 2:
        raise ValueError(
            f"Expected at least two EOD markers in a {scan_len}-token training slice"
        )
    return eos_positions, offset


def _sample_training_document_tokens(
    data: np.memmap,
    eod_id: int,
    min_len: int,
    rng: np.random.Generator,
    max_attempts: int = 256,
) -> list[int]:
    for _ in range(max_attempts):
        eos_positions, offset = _training_eos_positions(data, eod_id, rng)
        doc_end_idx = int(rng.integers(1, eos_positions.size))
        start = offset + int(eos_positions[doc_end_idx - 1]) + 1
        end = offset + int(eos_positions[doc_end_idx])
        if end - start < min_len:
            continue
        return data[start:end].astype(np.int64).tolist()
    raise ValueError(
        f"Could not sample a training document with at least {min_len} tokens "
        f"after {max_attempts} attempts"
    )


def build_eval_block_align_prefix(
    align: int,
    block_size: int,
    eod_id: int,
    *,
    data_path: Optional[str] = None,
    seed: int = 1234,
) -> list[int]:
    """Build prefix as repeated [doc_tail(block_size-1) + EOD] blocks from training data."""
    if align <= 0:
        return []
    if align % block_size != 0:
        raise ValueError(
            f"align={align} must be a multiple of block_size={block_size} for block-align prefix"
        )
    bin_path = _resolve_block_align_bin_path(data_path)
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    prefix: list[int] = []
    for _ in range(align // block_size):
        doc_tokens = _sample_training_document_tokens(
            data,
            eod_id,
            block_size - 1,
            rng,
        )
        prefix.extend(doc_tokens[-(block_size - 1) :])
        prefix.append(int(eod_id))
    if len(prefix) != align:
        raise RuntimeError(f"block-align prefix length {len(prefix)} != align {align}")
    return prefix


def _validate_eval_block_align_args(args) -> None:
    align = int(getattr(args, "e2d2_eval_block_align_tokens", 0))
    block_size = int(args.e2d2_diff_block_size)
    if align < 0:
        raise ValueError("--e2d2-eval-block-align-tokens must be non-negative")
    if align > 0 and align % block_size != 0:
        raise ValueError(
            f"--e2d2-eval-block-align-tokens={align} must be 0 or a multiple of "
            f"--e2d2-diff-block-size={block_size}"
        )
    if align > 0:
        _resolve_block_align_bin_path(getattr(args, "e2d2_eval_block_align_data_path", None))


def _validate_clean_compression_args(args) -> None:
    mode = args.e2d2_clean_compression
    rate = int(args.e2d2_clean_compression_rate)
    block_size = int(args.e2d2_diff_block_size)
    if rate <= 0:
        raise ValueError("--e2d2-clean-compression-rate must be positive")
    if mode == "none" and rate != 1:
        raise ValueError("--e2d2-clean-compression-rate must be 1 when compression is 'none'")
    if args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream" and mode != "none":
        raise ValueError(
            "--e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream "
            "requires --e2d2-clean-compression none"
        )
    if mode != "none":
        if rate > block_size:
            raise ValueError("--e2d2-clean-compression-rate must not exceed block size")
        if block_size % rate != 0:
            raise ValueError("--e2d2-diff-block-size must be divisible by compression rate")
        if int(args.seq_length) % rate != 0:
            raise ValueError("--seq-length must be divisible by compression rate")
        if mode == "qformer" and int(args.e2d2_clean_qformer_num_layers) <= 0:
            raise ValueError("--e2d2-clean-qformer-num-layers must be positive")


def _e2d2_model_provider(pre_process=True, post_process=True, config=None, **kwargs):
    del kwargs
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("E2D2 lm-eval currently expects --pipeline-model-parallel-size 1")
    if args.e2d2_mask_token_id < 0:
        args.e2d2_mask_token_id = args.vocab_size or args.padded_vocab_size - 1
    if args.e2d2_mask_token_id >= args.padded_vocab_size:
        raise ValueError(
            f"e2d2 mask id {args.e2d2_mask_token_id} is outside padded vocab "
            f"size {args.padded_vocab_size}; pass the checkpoint's --padded-vocab-size"
        )
    _validate_clean_compression_args(args)
    if not pre_process or not post_process:
        raise ValueError("E2D2 lm-eval does not support pipeline stage partial models")
    if config is None:
        config = core_transformer_config_from_args(args)
    return build_e2d2_model_from_args(args, config)


def _unwrap_single_model(model):
    unwrapped = unwrap_model(model)
    if isinstance(unwrapped, list):
        if len(unwrapped) != 1:
            raise ValueError("lm-eval bridge expects exactly one model chunk")
        return unwrapped[0]
    return unwrapped


def _as_list(value: int | Iterable[int]) -> list[int]:
    if isinstance(value, int):
        return [value]
    return list(value)


class TorchDistributedAccelerator:
    """Small subset of Accelerate's API used by lm-eval for DP aggregation."""

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        gathered = [torch.empty_like(tensor) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered, tensor.contiguous())
        if tensor.dim() == 0:
            return torch.stack(gathered)
        return torch.cat(gathered, dim=0)

    @staticmethod
    def wait_for_everyone() -> None:
        torch.distributed.barrier()


class MegatronLMEvalModel(TemplateLM):
    backend = "causal"

    def __init__(
        self,
        model,
        tokenizer,
        architecture: str,
        batch_size: int,
        data_parallel_eval: bool,
    ) -> None:
        super().__init__()
        self.model = _unwrap_single_model(model)
        self.model.eval()
        self.tokenizer = tokenizer
        self.architecture = architecture
        self.batch_size = batch_size
        self.args = get_args()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._actual_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self._actual_world_size = (
            torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        )
        if data_parallel_eval:
            self._rank = self._actual_rank
            self._world_size = self._actual_world_size
            self.accelerator = TorchDistributedAccelerator(self.device)
        else:
            self._rank = 0
            self._world_size = 1
            self.accelerator = None
        self.max_batch_size = batch_size
        self.batch_sizes = {}
        self.logits_cache = True
        self._mc_generator = torch.Generator(device=self.device)
        self._mc_generator.manual_seed(int(self.args.e2d2_monte_carlo_seed) + self._actual_rank)

        self._eot_token_id = getattr(tokenizer, "eod", None)
        if self._eot_token_id is None:
            self._eot_token_id = getattr(tokenizer, "eos_id", None)
        if self._eot_token_id is None:
            self._eot_token_id = 0
        self._eval_block_align_prefix: list[int] | None = None
        align = self._eval_block_align_token_count()
        if align > 0:
            self._eval_block_align_prefix = build_eval_block_align_prefix(
                align,
                int(self.args.e2d2_diff_block_size),
                self.eot_token_id,
                data_path=getattr(self.args, "e2d2_eval_block_align_data_path", None),
                seed=int(getattr(self.args, "e2d2_eval_block_align_seed", 1234)),
            )

    @property
    def eot_token_id(self) -> int:
        return int(self._eot_token_id)

    @property
    def max_length(self) -> int:
        return int(self.args.seq_length)

    @property
    def tokenizer_name(self) -> str:
        return str(getattr(self.args, "tokenizer_model", "megatron-tokenizer"))

    def _bos_token_id(self) -> int | None:
        for name in ("bos", "bos_id"):
            try:
                value = getattr(self.tokenizer, name, None)
            except Exception:
                value = None
            if value is not None:
                return int(value)
        return None

    def tok_encode(
        self, string: str, add_special_tokens: bool | None = None, **kwargs
    ) -> list[int]:
        del kwargs
        ids = [int(x) for x in self.tokenizer.tokenize(string)]
        bos_id = self._bos_token_id()
        keep_bos = self.args.lm_eval_keep_leading_bos or add_special_tokens is True
        if not keep_bos and bos_id is not None and ids[:1] == [bos_id]:
            ids = ids[1:]
        return ids

    def tok_decode(self, tokens, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return self.tokenizer.detokenize(_as_list(tokens))

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        outputs: list[str] = []
        request_args = [req.args for req in requests]
        for context, gen_kwargs in tqdm(
            request_args,
            desc="Running generate_until requests",
            disable=disable_tqdm or self._actual_rank != 0,
        ):
            gen_kwargs = dict(gen_kwargs or {})
            outputs.append(self._generate_text(context, gen_kwargs))
        return outputs

    def _resolve_max_gen_toks(self, gen_kwargs: dict) -> int:
        gen_kwargs = dict(gen_kwargs or {})
        raw = gen_kwargs.get("max_gen_toks")
        if raw is None:
            for key in ("max_new_tokens", "max_tokens", "max_completion_tokens"):
                if key in gen_kwargs:
                    raw = gen_kwargs[key]
                    break
        if raw is None:
            max_gen_toks = int(self.args.lm_eval_gen_max_tokens)
        else:
            max_gen_toks = int(raw)
        if getattr(self.args, "lm_eval_cap_task_gen_max_tokens", False):
            max_gen_toks = min(max_gen_toks, int(self.args.lm_eval_gen_max_tokens))
        return max(max_gen_toks, 0)

    def _generation_overrides(self, gen_kwargs: dict, max_gen_toks: int) -> dict:
        gen_kwargs = dict(gen_kwargs or {})
        overrides = {
            "sample_max_new_tokens": max_gen_toks,
            "sample_temperature": float(gen_kwargs.get("temperature", self.args.sample_temperature)),
            "sample_top_k": int(gen_kwargs.get("top_k", self.args.sample_top_k)),
            "sample_top_p": float(gen_kwargs.get("top_p", self.args.sample_top_p)),
        }
        if gen_kwargs.get("do_sample") is False:
            overrides["sample_temperature"] = 0.0
        return overrides

    @staticmethod
    def _has_stop_sequence(text: str, until: list[str]) -> bool:
        return any(stop and text.find(stop) >= 0 for stop in until)

    def _run_generation(
        self, prompt: torch.Tensor, prompt_len: int, overrides: dict
    ) -> list[int]:
        old_values = {name: getattr(self.args, name, None) for name in overrides}
        try:
            for name, value in overrides.items():
                setattr(self.args, name, value)
            if self.architecture == "gpt":
                output_ids = generate_gpt(self.model, prompt, self.tokenizer, self.args)[0].tolist()
            elif self.architecture == "e2d2":
                output_ids = generate_e2d2(self.model, prompt, self.tokenizer, self.args)[0].tolist()
            else:
                raise NotImplementedError(f"generate_until is not implemented for {self.architecture}.")
        finally:
            for name, value in old_values.items():
                setattr(self.args, name, value)
        return output_ids

    def _generate_text_e2d2(
        self,
        prompt: torch.Tensor,
        prompt_len: int,
        max_gen_toks: int,
        until: list[str],
        gen_kwargs: dict,
    ) -> str:
        block_size = int(self.args.e2d2_diff_block_size)
        generated = 0
        current_prompt = prompt
        current_prompt_len = prompt_len
        new_ids: list[int] = []

        while generated < max_gen_toks:
            chunk = min(block_size, max_gen_toks - generated)
            overrides = self._generation_overrides(gen_kwargs, chunk)
            output_ids = self._run_generation(current_prompt, current_prompt_len, overrides)
            new_ids.extend(output_ids[current_prompt_len:])
            generated = len(new_ids)
            completion = self.tok_decode(new_ids)
            if self._has_stop_sequence(completion, until):
                return self._trim_until(completion, until)
            if len(output_ids) - current_prompt_len < chunk or generated >= max_gen_toks:
                return self._trim_until(completion, until)
            current_prompt = torch.tensor(
                output_ids, dtype=torch.long, device=self.device
            ).unsqueeze(0)
            current_prompt_len = len(output_ids)

        return self._trim_until(self.tok_decode(new_ids), until)

    def _generate_text(self, context: str, gen_kwargs: dict) -> str:
        prompt_ids = self.tok_encode(context)
        if not prompt_ids:
            prompt_ids = [self.prefix_token_id]

        max_gen_toks = self._resolve_max_gen_toks(gen_kwargs)
        until = self._normalize_until(gen_kwargs.get("until"))
        max_prefix_len = self._max_generation_prefix_length(max_gen_toks)
        prompt_ids = prompt_ids[-max_prefix_len:]
        prompt = torch.tensor(prompt_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        prompt_len = prompt.size(1)

        if self.architecture == "e2d2" and until:
            return self._generate_text_e2d2(prompt, prompt_len, max_gen_toks, until, gen_kwargs)

        overrides = self._generation_overrides(gen_kwargs, max_gen_toks)
        output_ids = self._run_generation(prompt, prompt_len, overrides)
        completion = self.tok_decode(output_ids[prompt_len:])
        return self._trim_until(completion, until)

    def _max_generation_prefix_length(self, max_gen_toks: int) -> int:
        if self.architecture == "e2d2":
            block_size = int(self.args.e2d2_diff_block_size)
            return max(self.max_length - block_size, 1)
        if self.architecture == "gpt" and getattr(self.args, "sample_use_kv_cache", False):
            return max(self.max_length - max_gen_toks, 1)
        return max(self.max_length, 1)

    def _normalize_until(self, until) -> list[str]:
        if until is None:
            stops: list[str] = []
        elif isinstance(until, str):
            stops = [until]
        else:
            stops = [str(item) for item in until if item is not None]

        eot_text = self.tok_decode([self.eot_token_id])
        if eot_text and eot_text not in stops:
            stops.append(eot_text)
        return stops

    @staticmethod
    def _trim_until(text: str, until: list[str]) -> str:
        stop_positions = [text.find(stop) for stop in until if stop]
        stop_positions = [pos for pos in stop_positions if pos >= 0]
        if not stop_positions:
            return text
        return text[: min(stop_positions)]

    def _valid_prediction_vocab_size(self, logits_vocab_size: int) -> int:
        if self.args.sample_valid_vocab_size is not None:
            return min(int(self.args.sample_valid_vocab_size), logits_vocab_size)
        if int(self.args.e2d2_mask_token_id) > 0:
            return min(int(self.args.e2d2_mask_token_id), logits_vocab_size)
        if getattr(self.args, "vocab_size", None) is not None:
            return min(int(self.args.vocab_size), logits_vocab_size)
        return logits_vocab_size

    def _argmax_valid_tokens(self, logits: torch.Tensor, mask_token_id: int) -> torch.Tensor:
        scores = logits.detach().float().clone()
        vocab_size = scores.size(-1)
        valid_vocab_size = self._valid_prediction_vocab_size(vocab_size)
        if valid_vocab_size < vocab_size:
            scores[..., valid_vocab_size:] = float("-inf")
        if 0 <= mask_token_id < vocab_size:
            scores[..., mask_token_id] = float("-inf")
        return scores.argmax(dim=-1)

    def _eval_block_align_token_count(self) -> int:
        return int(getattr(self.args, "e2d2_eval_block_align_tokens", 0))

    def _prepend_eval_block_align_prefix(self, tokens: list[int]) -> list[int]:
        if not self._eval_block_align_prefix:
            return tokens
        return self._eval_block_align_prefix + tokens

    def _build_e2d2_eval_sequence(self, context_enc: list[int], continuation_enc: list[int]) -> list[int]:
        seq = self._prepend_eval_block_align_prefix(context_enc + continuation_enc)
        return seq[-self.max_length :]

    def _validate_corrector_prefix_args(self) -> None:
        if self.args.e2d2_corrector_prefix_source != "clean_label":
            return
        if self.args.e2d2_decoder_conditioning not in {
            "ar_prefix",
            "ar_full_causal_prefix",
            "ar_prefix_with_clean_latent",
            "ar_prefix_with_full_latents",
            "ar_prefix_with_clean_stream",
            "ar_prefix_with_causal_clean_stream",
        }:
            raise ValueError(
                "--e2d2-corrector-prefix-source clean_label requires "
                "--e2d2-decoder-conditioning ar_prefix, ar_full_causal_prefix, "
                "ar_prefix_with_clean_latent, ar_prefix_with_full_latents, "
                "ar_prefix_with_clean_stream, or ar_prefix_with_causal_clean_stream"
            )
        if self.args.e2d2_corrector_attention != "causal":
            raise ValueError(
                "--e2d2-corrector-prefix-source clean_label requires "
                "--e2d2-corrector-attention causal to avoid future clean-label leakage"
            )

    def _make_e2d2_corrector_decoder_mask(
        self,
        seq_len: int,
        block_size: int,
        batch_size: int,
    ):
        backend = self.args.e2d2_attention_backend
        conditioning = self.args.e2d2_decoder_conditioning
        corrector_attention = self.args.e2d2_corrector_attention
        compression_rate = int(self.args.e2d2_clean_compression_rate)

        if backend == "magi":
            if conditioning == "ar_prefix":
                return (
                    make_decoder_prefix_bidirectional_magi_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_prefix_magi_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                )
            if conditioning == "ar_full_causal_prefix":
                return (
                    make_decoder_full_prefix_bidirectional_magi_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_full_prefix_magi_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                )
            if conditioning == "ar_prefix_with_clean_latent":
                return (
                    make_decoder_prefix_clean_latent_bidirectional_magi_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_prefix_clean_latent_magi_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "ar_prefix_with_full_latents":
                return (
                    make_decoder_full_latents_bidirectional_magi_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_full_latents_magi_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "ar_prefix_with_clean_stream":
                return (
                    make_decoder_clean_stream_bidirectional_magi_attention_mask(
                        seq_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_clean_stream_magi_attention_mask(
                        seq_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "ar_prefix_with_causal_clean_stream":
                return (
                    make_decoder_causal_clean_stream_bidirectional_magi_attention_mask(
                        seq_len,
                        block_size,
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_causal_clean_stream_magi_attention_mask(
                        seq_len,
                        block_size,
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "teacher_forcing_full_cross":
                return make_decoder_tf_full_cross_magi_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    batch_size,
                    device=self.device,
                )
            return make_decoder_magi_attention_mask(seq_len, block_size, batch_size, device=self.device)

        if backend == "flex":
            if conditioning == "ar_prefix":
                return (
                    make_decoder_prefix_bidirectional_flex_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_prefix_flex_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                )
            if conditioning == "ar_full_causal_prefix":
                return (
                    make_decoder_full_prefix_bidirectional_flex_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_full_prefix_flex_attention_mask(
                        seq_len, block_size, batch_size, device=self.device
                    )
                )
            if conditioning == "ar_prefix_with_clean_latent":
                return (
                    make_decoder_prefix_clean_latent_bidirectional_flex_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_prefix_clean_latent_flex_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "ar_prefix_with_full_latents":
                return (
                    make_decoder_full_latents_bidirectional_flex_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_full_latents_flex_attention_mask(
                        seq_len,
                        block_size,
                        compression_rate,
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "ar_prefix_with_clean_stream":
                return (
                    make_decoder_clean_stream_bidirectional_flex_attention_mask(
                        seq_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_clean_stream_flex_attention_mask(
                        seq_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "ar_prefix_with_causal_clean_stream":
                return (
                    make_decoder_causal_clean_stream_bidirectional_flex_attention_mask(
                        seq_len,
                        block_size,
                        batch_size,
                        device=self.device,
                    )
                    if corrector_attention == "bidirectional"
                    else make_decoder_causal_clean_stream_flex_attention_mask(
                        seq_len,
                        block_size,
                        batch_size,
                        device=self.device,
                    )
                )
            if conditioning == "teacher_forcing_full_cross":
                return make_decoder_tf_full_cross_flex_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    batch_size,
                    device=self.device,
                )
            return make_decoder_flex_attention_mask(seq_len, block_size, batch_size, device=self.device)

        if conditioning == "ar_prefix":
            return (
                make_decoder_prefix_bidirectional_attention_mask(
                    seq_len, block_size, device=self.device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_attention_mask(seq_len, block_size, device=self.device)
            )
        if conditioning == "ar_full_causal_prefix":
            return (
                make_decoder_full_prefix_bidirectional_attention_mask(
                    seq_len, block_size, device=self.device
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_prefix_attention_mask(seq_len, block_size, device=self.device)
            )
        if conditioning == "ar_prefix_with_clean_latent":
            return (
                make_decoder_prefix_clean_latent_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    device=self.device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_prefix_clean_latent_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    device=self.device,
                )
            )
        if conditioning == "ar_prefix_with_full_latents":
            return (
                make_decoder_full_latents_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    device=self.device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_full_latents_attention_mask(
                    seq_len,
                    block_size,
                    compression_rate,
                    device=self.device,
                )
            )
        if conditioning == "ar_prefix_with_clean_stream":
            return (
                make_decoder_clean_stream_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    device=self.device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    device=self.device,
                )
            )
        if conditioning == "ar_prefix_with_causal_clean_stream":
            return (
                make_decoder_causal_clean_stream_bidirectional_attention_mask(
                    seq_len,
                    block_size,
                    device=self.device,
                )
                if corrector_attention == "bidirectional"
                else make_decoder_causal_clean_stream_attention_mask(
                    seq_len,
                    block_size,
                    device=self.device,
                )
            )
        if conditioning == "teacher_forcing_full_cross":
            return make_decoder_tf_full_cross_attention_mask(
                seq_len,
                block_size,
                compression_rate,
                device=self.device,
            )
        return make_decoder_attention_mask(seq_len, block_size, device=self.device)

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> list[float]:
        all_results: list[float] = []
        for (string,) in tqdm(
            [req.args for req in requests],
            desc="Running rolling loglikelihood",
            disable=disable_tqdm or self._actual_rank != 0,
        ):
            rolling_token_windows = list(
                map(
                    make_disjoint_window,
                    get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            window_reqs = [(None,) + window for window in rolling_token_windows]
            window_scores = self._loglikelihood_tokens(window_reqs, disable_tqdm=True)
            score = float(sum(item[0] for item in window_scores))
            all_results.append(score)
            self.cache_hook.add_partial("loglikelihood_rolling", (string,), score)
        return all_results

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str] | None, list[int], list[int]]],
        disable_tqdm: bool = False,
        override_bs: int | None = None,
    ) -> list[tuple[float, bool]]:
        indexed = list(enumerate(requests))
        indexed.sort(key=lambda item: -(len(item[1][1]) + len(item[1][2])))
        results: list[tuple[float, bool] | None] = [None] * len(requests)
        batch_size = override_bs or self.batch_size

        pbar = tqdm(
            total=len(indexed),
            desc="Running loglikelihood requests",
            disable=disable_tqdm or self._actual_rank != 0,
        )
        with torch.inference_mode():
            for start in range(0, len(indexed), batch_size):
                chunk = indexed[start : start + batch_size]
                if self.architecture == "gpt":
                    answers = self._score_gpt_chunk([entry for _, entry in chunk])
                else:
                    answers = self._score_e2d2_chunk([entry for _, entry in chunk])
                for (original_idx, request), answer in zip(chunk, answers, strict=True):
                    results[original_idx] = answer
                    request_str = request[0]
                    if request_str is not None:
                        self.cache_hook.add_partial("loglikelihood", request_str, answer)
                pbar.update(len(chunk))
        pbar.close()
        return [item for item in results if item is not None]

    def _score_gpt_chunk(self, chunk) -> list[tuple[float, bool]]:
        sequences: list[list[int]] = []
        cont_tokens: list[list[int]] = []
        input_lengths: list[int] = []
        max_input_len = 0

        for _, context_enc, continuation_enc in chunk:
            if len(continuation_enc) > self.max_length:
                raise ValueError("Continuation is longer than model sequence length.")
            seq = (context_enc + continuation_enc)[-(self.max_length + 1) :]
            inp = seq[:-1]
            if not inp:
                inp = [self.prefix_token_id]
            sequences.append(inp)
            cont_tokens.append(continuation_enc)
            input_lengths.append(len(inp))
            max_input_len = max(max_input_len, len(inp))

        tokens = torch.full(
            (len(sequences), max_input_len),
            self.eot_token_id,
            dtype=torch.long,
            device=self.device,
        )
        for row, seq in enumerate(sequences):
            tokens[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

        position_ids = torch.arange(max_input_len, dtype=torch.long, device=self.device).unsqueeze(0)
        position_ids = position_ids.expand_as(tokens)
        attention_mask = torch.triu(
            torch.ones((max_input_len, max_input_len), dtype=torch.bool, device=self.device),
            diagonal=1,
        ).view(1, 1, max_input_len, max_input_len)

        logits = self.model(
            tokens,
            position_ids,
            attention_mask,
            labels=None,
            runtime_gather_output=True,
        )
        log_probs = F.log_softmax(logits.float(), dim=-1)

        answers = []
        for row, (inplen, cont) in enumerate(zip(input_lengths, cont_tokens, strict=True)):
            cont_tensor = torch.tensor(cont, dtype=torch.long, device=self.device)
            selected = log_probs[row, inplen - len(cont) : inplen, :]
            greedy = bool(torch.equal(selected.argmax(dim=-1), cont_tensor))
            score = float(selected.gather(1, cont_tensor.unsqueeze(1)).sum().item())
            answers.append((score, greedy))
        return answers

    def _make_e2d2_causal_clean_stream_masks(
        self,
        padded_len: int,
        block_size: int,
        batch_size: int,
    ):
        if self.args.e2d2_attention_backend == "magi":
            encoder_mask = make_causal_clean_encoder_magi_attention_mask(
                padded_len, block_size, batch_size, device=self.device
            )
            decoder_mask = make_decoder_causal_clean_stream_magi_attention_mask(
                padded_len, block_size, batch_size, device=self.device
            )
        elif self.args.e2d2_attention_backend == "flex":
            encoder_mask = make_causal_clean_encoder_flex_attention_mask(
                padded_len, block_size, batch_size, device=self.device
            )
            decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
                padded_len, block_size, batch_size, device=self.device
            )
        else:
            encoder_mask = make_causal_clean_encoder_attention_mask(
                padded_len, block_size, device=self.device
            )
            decoder_mask = make_decoder_causal_clean_stream_attention_mask(
                padded_len, block_size, device=self.device
            )
        return encoder_mask, decoder_mask

    def _score_e2d2_clean_stream_chunk(self, chunk) -> list[tuple[float, bool]]:
        if self.args.e2d2_decoder_conditioning != "ar_prefix_with_causal_clean_stream":
            raise ValueError(
                "--e2d2-likelihood-stream clean requires "
                "--e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream"
            )

        block_size = int(self.args.e2d2_diff_block_size)
        mask_token_id = int(self.args.e2d2_mask_token_id)
        sequences: list[list[int]] = []
        cont_tokens: list[list[int]] = []
        input_lengths: list[int] = []
        max_input_len = 0

        for _, context_enc, continuation_enc in chunk:
            if len(continuation_enc) > self.max_length:
                raise ValueError("Continuation is longer than model sequence length.")

            score_tokens = self._prepend_eval_block_align_prefix(context_enc + continuation_enc)
            if len(score_tokens) == len(continuation_enc):
                score_tokens = [self.prefix_token_id] + score_tokens
            score_tokens = score_tokens[-(self.max_length + 1) :]
            seq = score_tokens[:-1]
            if not seq:
                seq = [self.prefix_token_id]

            sequences.append(seq)
            cont_tokens.append(continuation_enc)
            input_lengths.append(len(seq))
            max_input_len = max(max_input_len, len(seq))

        padded_len = int(math.ceil(max_input_len / block_size) * block_size)
        padded_len = max(block_size, padded_len)
        clean = torch.full(
            (len(sequences), padded_len),
            self.eot_token_id,
            dtype=torch.long,
            device=self.device,
        )

        for row, seq in enumerate(sequences):
            clean[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

        # The clean-stream query is causally isolated from the noisy stream, so
        # the noisy side can mirror the clean input for one-pass AR scoring.
        noisy = clean.clone()
        decoder_input = torch.full_like(clean, mask_token_id)
        encoder_mask, decoder_mask = self._make_e2d2_causal_clean_stream_masks(
            padded_len, block_size, len(sequences)
        )
        logits = self.model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=clean,
            lm_labels=None,
            return_clean_stream_logits=True,
        )
        if parallel_state.get_tensor_model_parallel_world_size() > 1:
            logits = gather_from_tensor_model_parallel_region(logits)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        answers = []
        for row, (inplen, cont) in enumerate(zip(input_lengths, cont_tokens, strict=True)):
            cont_tensor = torch.tensor(cont, dtype=torch.long, device=self.device)
            selected = log_probs[row, inplen - len(cont) : inplen, :]
            greedy = bool(torch.equal(selected.argmax(dim=-1), cont_tensor))
            score = float(selected.gather(1, cont_tensor.unsqueeze(1)).sum().item())
            answers.append((score, greedy))
        return answers

    def _score_e2d2_chunk(self, chunk) -> list[tuple[float, bool]]:
        if self.args.e2d2_likelihood_stream == "clean":
            return self._score_e2d2_clean_stream_chunk(chunk)

        block_size = int(self.args.e2d2_diff_block_size)
        mask_token_id = int(self.args.e2d2_mask_token_id)
        sequences: list[list[int]] = []
        cont_tokens: list[list[int]] = []
        seq_lengths: list[int] = []
        max_seq_len = 0

        for _, context_enc, continuation_enc in chunk:
            if len(continuation_enc) > self.max_length:
                raise ValueError("Continuation is longer than model sequence length.")
            seq = self._build_e2d2_eval_sequence(context_enc, continuation_enc)
            if not seq:
                seq = [self.prefix_token_id]
            sequences.append(seq)
            cont_tokens.append(continuation_enc)
            seq_lengths.append(len(seq))
            max_seq_len = max(max_seq_len, len(seq))

        padded_len = int(math.ceil(max_seq_len / block_size) * block_size)
        padded_len = max(block_size, padded_len)
        clean = torch.full(
            (len(sequences), padded_len),
            self.eot_token_id,
            dtype=torch.long,
            device=self.device,
        )
        continuation_mask = torch.zeros_like(clean, dtype=torch.bool)

        for row, (seq, cont) in enumerate(zip(sequences, cont_tokens, strict=True)):
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=self.device)
            clean[row, : len(seq)] = seq_tensor
            cont_start = len(seq) - len(cont)
            continuation_mask[row, cont_start : len(seq)] = True

        positions = torch.arange(padded_len, device=self.device).unsqueeze(0)
        lengths = torch.tensor(seq_lengths, dtype=torch.long, device=self.device).unsqueeze(1)
        padding_mask = positions >= lengths

        decoder_input = self._shift_right_per_block(clean, block_size, mask_token_id)
        if self.args.e2d2_attention_backend == "magi":
            if self.args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                encoder_mask = make_causal_clean_encoder_magi_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
            else:
                encoder_mask = (
                    make_encoder_magi_attention_mask(
                        padded_len, block_size, len(sequences), device=self.device
                    )
                    if self.args.e2d2_clean_compression == "none"
                    else make_compressed_encoder_magi_attention_mask(
                        padded_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        len(sequences),
                        device=self.device,
                    )
                )
            if self.args.e2d2_decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_magi_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
            elif self.args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
                decoder_mask = make_decoder_full_prefix_magi_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_magi_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
                decoder_mask = make_decoder_full_latents_magi_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
                decoder_mask = make_decoder_clean_stream_magi_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                decoder_mask = make_decoder_causal_clean_stream_magi_attention_mask(
                    padded_len,
                    block_size,
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
                decoder_mask = make_decoder_tf_full_cross_magi_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            else:
                decoder_mask = make_decoder_magi_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
        elif self.args.e2d2_attention_backend == "flex":
            if self.args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                encoder_mask = make_causal_clean_encoder_flex_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
            else:
                encoder_mask = (
                    make_encoder_flex_attention_mask(
                        padded_len, block_size, len(sequences), device=self.device
                    )
                    if self.args.e2d2_clean_compression == "none"
                    else make_compressed_encoder_flex_attention_mask(
                        padded_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        len(sequences),
                        device=self.device,
                    )
                )
            if self.args.e2d2_decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_flex_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
            elif self.args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
                decoder_mask = make_decoder_full_prefix_flex_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_flex_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
                decoder_mask = make_decoder_full_latents_flex_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
                decoder_mask = make_decoder_clean_stream_flex_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                decoder_mask = make_decoder_causal_clean_stream_flex_attention_mask(
                    padded_len,
                    block_size,
                    len(sequences),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
                decoder_mask = make_decoder_tf_full_cross_flex_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    len(sequences),
                    device=self.device,
                )
            else:
                decoder_mask = make_decoder_flex_attention_mask(
                    padded_len, block_size, len(sequences), device=self.device
                )
        else:
            if self.args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                encoder_mask = make_causal_clean_encoder_attention_mask(
                    padded_len, block_size, device=self.device
                )
            else:
                encoder_mask = (
                    make_encoder_attention_mask(padded_len, block_size, device=self.device)
                    if self.args.e2d2_clean_compression == "none"
                    else make_compressed_encoder_attention_mask(
                        padded_len,
                        block_size,
                        int(self.args.e2d2_clean_compression_rate),
                        device=self.device,
                    )
                )
            if self.args.e2d2_decoder_conditioning == "ar_prefix":
                decoder_mask = make_decoder_prefix_attention_mask(
                    padded_len, block_size, device=self.device
                )
            elif self.args.e2d2_decoder_conditioning == "ar_full_causal_prefix":
                decoder_mask = make_decoder_full_prefix_attention_mask(
                    padded_len, block_size, device=self.device
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_clean_latent":
                decoder_mask = make_decoder_prefix_clean_latent_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_full_latents":
                decoder_mask = make_decoder_full_latents_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_clean_stream":
                decoder_mask = make_decoder_clean_stream_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "ar_prefix_with_causal_clean_stream":
                decoder_mask = make_decoder_causal_clean_stream_attention_mask(
                    padded_len,
                    block_size,
                    device=self.device,
                )
            elif self.args.e2d2_decoder_conditioning == "teacher_forcing_full_cross":
                decoder_mask = make_decoder_tf_full_cross_attention_mask(
                    padded_len,
                    block_size,
                    int(self.args.e2d2_clean_compression_rate),
                    device=self.device,
                )
            else:
                decoder_mask = make_decoder_attention_mask(padded_len, block_size, device=self.device)

        if self.args.e2d2_eval_corruption_mode == "monte_carlo":
            return self._score_e2d2_monte_carlo(
                clean=clean,
                continuation_mask=continuation_mask,
                decoder_input=decoder_input,
                encoder_mask=encoder_mask,
                decoder_mask=decoder_mask,
                block_size=block_size,
                mask_token_id=mask_token_id,
                padding_mask=padding_mask,
                cont_tokens=cont_tokens,
                seq_lengths=seq_lengths,
            )
        if self.args.e2d2_eval_corruption_mode == "coarse_to_fine":
            return self._score_e2d2_coarse_to_fine(
                clean=clean,
                continuation_mask=continuation_mask,
                decoder_input=decoder_input,
                encoder_mask=encoder_mask,
                decoder_mask=decoder_mask,
                block_size=block_size,
                mask_token_id=mask_token_id,
                padding_mask=padding_mask,
                cont_tokens=cont_tokens,
                seq_lengths=seq_lengths,
            )
        if self.args.e2d2_eval_corruption_mode == "full_mask_with_correct":
            return self._score_e2d2_full_mask_with_correct(
                clean=clean,
                continuation_mask=continuation_mask,
                decoder_input=decoder_input,
                encoder_mask=encoder_mask,
                decoder_mask=decoder_mask,
                block_size=block_size,
                mask_token_id=mask_token_id,
                padding_mask=padding_mask,
                cont_tokens=cont_tokens,
                seq_lengths=seq_lengths,
            )

        noisy = clean.masked_fill(continuation_mask | padding_mask, mask_token_id)
        logits = self.model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=clean,
            lm_labels=None,
        )
        if parallel_state.get_tensor_model_parallel_world_size() > 1:
            logits = gather_from_tensor_model_parallel_region(logits)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        answers = []
        for row, (seq_len, cont) in enumerate(zip(seq_lengths, cont_tokens, strict=True)):
            cont_tensor = torch.tensor(cont, dtype=torch.long, device=self.device)
            selected = log_probs[row, seq_len - len(cont) : seq_len, :]
            greedy = bool(torch.equal(selected.argmax(dim=-1), cont_tensor))
            score = float(selected.gather(1, cont_tensor.unsqueeze(1)).sum().item())
            answers.append((score, greedy))
        return answers

    def _score_e2d2_full_mask_with_correct(
        self,
        *,
        clean: torch.Tensor,
        continuation_mask: torch.Tensor,
        decoder_input: torch.Tensor,
        encoder_mask,
        decoder_mask,
        block_size: int,
        mask_token_id: int,
        padding_mask: torch.Tensor,
        cont_tokens: list[list[int]],
        seq_lengths: list[int],
    ) -> list[tuple[float, bool]]:
        self._validate_corrector_prefix_args()

        noisy = clean.masked_fill(continuation_mask | padding_mask, mask_token_id)
        denoise_logits = self.model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=clean,
            lm_labels=None,
        )
        if parallel_state.get_tensor_model_parallel_world_size() > 1:
            denoise_logits = gather_from_tensor_model_parallel_region(denoise_logits)

        predicted = self._argmax_valid_tokens(denoise_logits, mask_token_id)
        prediction_mask = continuation_mask & ~padding_mask
        correction_source = clean.clone()
        correction_source[prediction_mask] = predicted[prediction_mask]
        correction_source = correction_source.masked_fill(padding_mask, self.eot_token_id)

        if self.args.e2d2_decoder_conditioning in {"teacher_forcing", "teacher_forcing_full_cross"}:
            correction_decoder_input = self._shift_right_per_block(
                correction_source, block_size, mask_token_id
            )
        else:
            correction_decoder_input = decoder_input

        if self.args.e2d2_corrector_prefix_source == "clean_label":
            correction_prefix = clean
        else:
            correction_prefix = correction_source

        corrector_decoder_mask = self._make_e2d2_corrector_decoder_mask(
            clean.size(1), block_size, clean.size(0)
        )
        corrected_logits = self.model(
            clean_input_ids=clean,
            noisy_input_ids=correction_source,
            decoder_input_ids=correction_decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=corrector_decoder_mask,
            prefix_input_ids=correction_prefix,
            lm_labels=None,
        )
        if parallel_state.get_tensor_model_parallel_world_size() > 1:
            corrected_logits = gather_from_tensor_model_parallel_region(corrected_logits)
        log_probs = F.log_softmax(corrected_logits.float(), dim=-1)

        answers = []
        for row, (seq_len, cont) in enumerate(zip(seq_lengths, cont_tokens, strict=True)):
            cont_tensor = torch.tensor(cont, dtype=torch.long, device=self.device)
            selected = log_probs[row, seq_len - len(cont) : seq_len, :]
            greedy = bool(torch.equal(selected.argmax(dim=-1), cont_tensor))
            score = float(selected.gather(1, cont_tensor.unsqueeze(1)).sum().item())
            answers.append((score, greedy))
        return answers

    def _score_e2d2_coarse_to_fine(
        self,
        *,
        clean: torch.Tensor,
        continuation_mask: torch.Tensor,
        decoder_input: torch.Tensor,
        encoder_mask,
        decoder_mask,
        block_size: int,
        mask_token_id: int,
        padding_mask: torch.Tensor,
        cont_tokens: list[list[int]],
        seq_lengths: list[int],
    ) -> list[tuple[float, bool]]:
        step_size = int(self.args.e2d2_coarse_to_fine_step)
        if step_size <= 0:
            raise ValueError("--e2d2-coarse-to-fine-step must be positive")

        noisy = clean.masked_fill(continuation_mask | padding_mask, mask_token_id)
        remaining_mask = continuation_mask & ~padding_mask
        score_sums = torch.zeros(clean.size(0), dtype=torch.float32, device=self.device)
        greedy_matches = torch.ones_like(continuation_mask, dtype=torch.bool)

        while bool(remaining_mask.any().item()):
            score_mask = torch.zeros_like(remaining_mask)
            for row in range(clean.size(0)):
                remaining_positions = remaining_mask[row].nonzero(as_tuple=False).flatten()
                if remaining_positions.numel() == 0:
                    continue

                first_pos = int(remaining_positions[0].item())
                block_start = (first_pos // block_size) * block_size
                block_end = block_start + block_size
                in_block = remaining_positions[
                    (remaining_positions >= block_start) & (remaining_positions < block_end)
                ]
                score_mask[row, in_block[:step_size]] = True

            logits = self.model(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                decoder_input_ids=decoder_input,
                encoder_attention_mask=encoder_mask,
                decoder_attention_mask=decoder_mask,
                prefix_input_ids=clean,
                lm_labels=None,
            )
            if parallel_state.get_tensor_model_parallel_world_size() > 1:
                logits = gather_from_tensor_model_parallel_region(logits)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            token_log_probs = log_probs.gather(2, clean.unsqueeze(-1)).squeeze(-1)
            score_sums += (token_log_probs * score_mask.float()).sum(dim=1)

            greedy_matches[score_mask] = log_probs.argmax(dim=-1)[score_mask] == clean[score_mask]
            noisy = torch.where(score_mask, clean, noisy)
            remaining_mask = remaining_mask & ~score_mask

        answers = []
        for row, (seq_len, cont) in enumerate(zip(seq_lengths, cont_tokens, strict=True)):
            cont_start = seq_len - len(cont)
            row_cont_mask = continuation_mask[row, cont_start:seq_len]
            greedy = bool(greedy_matches[row, cont_start:seq_len][row_cont_mask].all().item())
            answers.append((float(score_sums[row].item()), greedy))
        return answers

    def _score_e2d2_monte_carlo(
        self,
        *,
        clean: torch.Tensor,
        continuation_mask: torch.Tensor,
        decoder_input: torch.Tensor,
        encoder_mask,
        decoder_mask,
        block_size: int,
        mask_token_id: int,
        padding_mask: torch.Tensor,
        cont_tokens: list[list[int]],
        seq_lengths: list[int],
    ) -> list[tuple[float, bool]]:
        num_samples = int(self.args.e2d2_monte_carlo_samples)
        if num_samples <= 0:
            raise ValueError("--e2d2-monte-carlo-samples must be positive")

        batch_size = clean.size(0)
        sample_mean_sums = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

        for _ in range(num_samples):
            sampled_mask = self._sample_continuation_mask(
                continuation_mask, block_size, generator=self._mc_generator
            )
            noisy = clean.masked_fill(sampled_mask | padding_mask, mask_token_id)
            logits = self.model(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                decoder_input_ids=decoder_input,
                encoder_attention_mask=encoder_mask,
                decoder_attention_mask=decoder_mask,
                prefix_input_ids=clean,
                lm_labels=None,
            )
            if parallel_state.get_tensor_model_parallel_world_size() > 1:
                logits = gather_from_tensor_model_parallel_region(logits)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            token_log_probs = log_probs.gather(2, clean.unsqueeze(-1)).squeeze(-1)
            masked_scores = token_log_probs * sampled_mask.float()
            sample_token_counts = sampled_mask.sum(dim=1).float().clamp_min(1.0)
            sample_mean_sums += masked_scores.sum(dim=1) / sample_token_counts

        answers = []
        for row, (seq_len, cont) in enumerate(zip(seq_lengths, cont_tokens, strict=True)):
            del seq_len
            mean_logprob = float(sample_mean_sums[row].item()) / num_samples
            # lm-eval expects a summed continuation score. The MC objective estimates
            # per-sample masked-token loss, so scale the averaged sample mean back
            # to continuation length.
            answers.append((mean_logprob * len(cont), False))
        return answers

    @staticmethod
    def _sample_continuation_mask(
        continuation_mask: torch.Tensor,
        block_size: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        batch, seq_len = continuation_mask.shape
        blocks = continuation_mask.view(batch, seq_len // block_size, block_size)
        rates = torch.rand(
            batch,
            seq_len // block_size,
            1,
            device=continuation_mask.device,
            generator=generator,
        )
        sampled = (
            torch.rand(
                batch,
                seq_len // block_size,
                block_size,
                device=continuation_mask.device,
                generator=generator,
            )
            < rates
        ) & blocks

        # Match the training invariant on supervised blocks: if a block contains
        # continuation tokens, ensure at least one continuation token is masked.
        has_continuation = blocks.any(dim=-1)
        empty = has_continuation & ~sampled.any(dim=-1)
        if empty.any():
            scores = torch.rand(
                batch,
                seq_len // block_size,
                block_size,
                device=continuation_mask.device,
                generator=generator,
            ).masked_fill(~blocks, -1.0)
            forced_idx = scores.argmax(dim=-1, keepdim=True)
            forced = torch.zeros_like(sampled).scatter_(-1, forced_idx, True)
            sampled = sampled | (forced & empty.unsqueeze(-1))

        return sampled.view(batch, seq_len)

    @staticmethod
    def _shift_right_per_block(tokens: torch.Tensor, block_size: int, mask_token_id: int) -> torch.Tensor:
        batch, seq_len = tokens.shape
        if seq_len % block_size != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by block_size={block_size}")
        blocks = tokens.view(batch, seq_len // block_size, block_size)
        shifted = torch.empty_like(blocks)
        shifted[:, :, 0] = mask_token_id
        shifted[:, :, 1:] = blocks[:, :, :-1]
        return shifted.view(batch, seq_len)


def _build_model(architecture: str):
    if architecture == "gpt":
        provider = partial(gpt_model_provider, gpt_builder)
    else:
        provider = _e2d2_model_provider
    model = get_model(provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
    load_checkpoint(model, optimizer=None, opt_param_scheduler=None, strict=True)
    for module in model:
        module.eval()
    return model


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_eval_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    if args.pipeline_model_parallel_size > 1:
        raise ValueError("This lm-eval bridge currently expects pipeline model parallel size 1.")
    if args.context_parallel_size > 1:
        raise ValueError("This lm-eval bridge currently expects context parallel size 1.")
    if args.padded_vocab_size is None:
        raise ValueError("Pass --padded-vocab-size to match the checkpoint embedding shape.")
    _validate_clean_compression_args(args)
    _validate_eval_block_align_args(args)
    if (
        args.eval_architecture == "e2d2"
        and args.e2d2_likelihood_stream == "clean"
        and args.e2d2_decoder_conditioning != "ar_prefix_with_causal_clean_stream"
    ):
        raise ValueError(
            "--e2d2-likelihood-stream clean requires "
            "--e2d2-decoder-conditioning ar_prefix_with_causal_clean_stream"
        )
    if args.eval_architecture == "e2d2":
        encoder_layers = int(args.encoder_num_layers or args.num_layers)
        decoder_layers = int(args.decoder_num_layers or args.num_layers)
        args.num_layers = encoder_layers + decoder_layers
    dp_world_size = parallel_state.get_data_parallel_world_size()
    tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
    data_parallel_eval = dp_world_size > 1
    if data_parallel_eval and tp_world_size > 1:
        raise ValueError("Data-parallel lm-eval sharding currently requires TP_SIZE=1.")
    if data_parallel_eval:
        print_rank_0(f"Using lm-eval data parallelism across {dp_world_size} model replicas.")
    tokenizer = build_tokenizer(args)
    if int(args.e2d2_eval_block_align_tokens) > 0:
        align = int(args.e2d2_eval_block_align_tokens)
        block_size = int(args.e2d2_diff_block_size)
        eod_id = int(getattr(tokenizer, "eod", getattr(tokenizer, "eos_id", 2)))
        prefix = build_eval_block_align_prefix(
            align,
            block_size,
            eod_id,
            data_path=getattr(args, "e2d2_eval_block_align_data_path", None),
            seed=int(getattr(args, "e2d2_eval_block_align_seed", 1234)),
        )
        data_path = _block_align_data_path(getattr(args, "e2d2_eval_block_align_data_path", None))
        print_rank_0(
            "E2D2 eval block-align prefix enabled: "
            f"{align} tokens from training data ({data_path}), "
            f"each {block_size}-token block = last {block_size - 1} doc tokens + EOD id={eod_id}."
        )
        preview = tokenizer.detokenize(prefix[-min(32, len(prefix)) :])
        print_rank_0(f"Block-align prefix tail preview: {preview!r}")

    model = _build_model(args.eval_architecture)
    lm = MegatronLMEvalModel(
        model=model,
        tokenizer=tokenizer,
        architecture=args.eval_architecture,
        batch_size=args.lm_eval_batch_size,
        data_parallel_eval=data_parallel_eval,
    )

    tasks = [task.strip() for task in args.lm_eval_tasks.split(",") if task.strip()]
    use_cache = args.lm_eval_cache_path
    if use_cache is not None and use_cache.lower() in {"none", "null", ""}:
        use_cache = None
    cache_requests = args.lm_eval_cache_requests
    if tp_world_size > 1:
        # TP ranks must execute exactly the same forwards; a rank-local cache hit
        # would otherwise make one rank skip collectives while peers enter them.
        print_rank_0("Disabling lm-eval caches for multi-rank tensor-parallel evaluation.")
        use_cache = None
        cache_requests = False
    results = evaluator.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.lm_eval_num_fewshot,
        batch_size=args.lm_eval_batch_size,
        limit=args.lm_eval_limit,
        use_cache=use_cache,
        cache_requests=cache_requests,
        bootstrap_iters=args.lm_eval_bootstrap_iters,
        log_samples=args.lm_eval_log_samples,
        verbosity=args.lm_eval_verbosity,
    )

    if torch.distributed.get_rank() == 0 and results is not None:
        output_path = Path(args.lm_eval_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, default=handle_non_serializable)
        print(make_table(results))
        print_rank_0(f"lm-eval results written to {output_path}")

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
