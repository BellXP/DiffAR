"""Held-out corpus NLL benchmark: DiffAR noisy-stream CTF-1 vs AR teacher forcing.

Like-for-like comparison on identical held-out token spans:
  * DiffAR side (``--bench-architecture diffar``): the first diffusion block of each
    2048-token sequence is the visible prompt; the remaining ``seq_len - block``
    tokens are scored through the NOISY stream with the coarse-to-fine step-1
    protocol (deterministic left-to-right reveal, exactly replicating
    ``megatron_diffar.lm_eval_adapter._score_diffar_coarse_to_fine`` with
    ``--diffar-ctf-step 1``).
  * GPT side (``--bench-architecture gpt``): plain teacher-forced causal NLL of
    the identical scored span (positions [block, seq_len)) on the same tokens.

Data: the training validation split of the FineWeb-Edu-100B llama-tokenized
Megatron index (documents [round(0.98*N), N), the exact range Megatron's
``--split 98,2,0`` assigns to validation), read through
``megatron.core.datasets.indexed_dataset.IndexedDataset``. Both the hybrid run
and the AR baseline trained with that split, so these documents were held out
from both models' training gradients.

Outputs a raw JSON (per-rank shards merged on rank 0) with per-sequence NLLs,
aggregate statistics, the exact document ids, and a SHA-256 of the token matrix
so the two runs can be checked for identical spans.

This file is eval-only: it loads checkpoints with ``--skip-train`` semantics and
never writes checkpoints or tensorboard state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import megatron_diffar.lm_eval_adapter as bridge
from megatron.training import get_args
from megatron.training import initialize_megatron
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer

from megatron_diffar.masks import (
    make_causal_clean_encoder_flex_attention_mask,
    make_decoder_causal_clean_stream_flex_attention_mask,
    make_decoder_fuse_cs_ar_flex_attention_mask,
)
from megatron_diffar.model import CAUSAL_CLEAN_ENCODER_MODES
from megatron_diffar.data import shift_right_per_block


def _make_bench_decoder_mask(seq_len: int, block: int, batch: int, args, device):
    if args.diffar_decoder_conditioning == "fuse+cs+ar":
        return make_decoder_fuse_cs_ar_flex_attention_mask(seq_len, block, batch, device=device)
    return make_decoder_causal_clean_stream_flex_attention_mask(seq_len, block, batch, device=device)


DEFAULT_DATA_PREFIX = os.environ.get("DATA_PATH", os.environ.get("DATA_ROOT", ""))
DEFAULT_VALID_FRACTION_START = 0.98  # matches --split 98,2,0 split matrix (0.98, 1.0)


def _add_bench_args(parser):
    # Chain the lm-eval bridge's args (diffar flags, sampling flags, ...) first:
    # model building, checkpoint loading, and mask config all read them.
    parser = bridge._add_eval_args(parser)
    for action in parser._actions:
        # lm-eval specific outputs are never written by this benchmark.
        if action.dest == "lm_eval_output_path":
            action.required = False
    group = parser.add_argument_group("corpus NLL benchmark")
    group.add_argument(
        "--bench-architecture",
        choices=["diffar", "gpt"],
        required=True,
        help="diffar scores the noisy stream via CTF-1; gpt scores teacher-forced AR NLL.",
    )
    group.add_argument("--bench-data-prefix", type=str, default=DEFAULT_DATA_PREFIX)
    group.add_argument(
        "--bench-valid-fraction-start",
        type=float,
        default=DEFAULT_VALID_FRACTION_START,
        help="Start fraction of the Megatron validation split (0.98 for --split 98,2,0).",
    )
    group.add_argument(
        "--bench-valid-doc-offset",
        type=int,
        default=0,
        help="Skip this many documents at the start of the validation split.",
    )
    group.add_argument("--bench-num-seqs", type=int, default=64)
    group.add_argument("--bench-batch-size", type=int, default=8, help="Sequences per forward.")
    group.add_argument(
        "--bench-ctf-step",
        type=int,
        default=1,
        help="coarse-to-fine reveal step (1 = token-by-token, deterministic).",
    )
    group.add_argument("--bench-seed", type=int, default=1234)
    group.add_argument(
        "--bench-also-clean-stream",
        action="store_true",
        help="DiffAR only: additionally report the Prefix+CS+AR clean-stream teacher-forced NLL "
        "(single forward, return_clean_stream_logits=True) on the same span.",
    )
    group.add_argument(
        "--bench-also-training-corruption",
        action="store_true",
        help="DiffAR only: additionally report the noisy-stream NLL at a seeded training-style "
        "random_mask corruption state (per-block random rate), scored on masked positions "
        "of the scored span. This is the in-distribution reference for the paper's "
        "training-time noisy-stream loss.",
    )
    group.add_argument("--bench-output-path", type=str, required=True)
    return parser


def _load_validation_sequences(args) -> tuple[list[list[int]], dict]:
    """Read the first --bench-num-seqs documents of the training validation split."""
    if not args.bench_data_prefix:
        raise SystemExit(
            "Set DATA_PATH or DATA_ROOT to the indexed corpus prefix, or pass --bench-data-prefix (see README, Quickstart)"
        )
    dataset = IndexedDataset(args.bench_data_prefix)
    num_docs = len(dataset)
    beg = int(round(args.bench_valid_fraction_start * float(num_docs)))
    end = int(round(1.0 * float(num_docs)))
    start_doc = beg + int(args.bench_valid_doc_offset)
    seq_len = int(args.seq_length)
    sequences: list[list[int]] = []
    doc_ids: list[int] = []
    for doc_id in range(start_doc, end):
        doc = dataset.get(doc_id)
        if len(doc) != seq_len:
            raise ValueError(
                f"validation document {doc_id} has {len(doc)} tokens, expected {seq_len}; "
                "this benchmark expects the pre-chunked fineweb_edu_100b_llama index"
            )
        sequences.append([int(t) for t in doc])
        doc_ids.append(doc_id)
        if len(sequences) >= int(args.bench_num_seqs):
            break
    if len(sequences) < int(args.bench_num_seqs):
        raise ValueError(f"only {len(sequences)} validation documents available")
    info = {
        "data_prefix": args.bench_data_prefix,
        "num_index_documents": num_docs,
        "valid_doc_range": [beg, end],
        "valid_fraction_start": args.bench_valid_fraction_start,
        "first_doc_id": doc_ids[0],
        "doc_ids": doc_ids,
        "seq_len": seq_len,
    }
    return sequences, info


def _score_diffar_ctf(model, clean: torch.Tensor, args, device):
    """Replicate megatron_diffar.lm_eval_adapter._score_diffar_coarse_to_fine (step k, uniform rows).

    The prompt block [0, block) stays clean in the noisy stream; every scored
    position starts masked and is revealed left-to-right, `step` tokens of the
    leftmost unfinished block per iteration, each reveal preceded by a forward
    whose logits score the just-revealed positions.
    """
    block = int(args.diffar_block_size)
    mask_id = int(args.diffar_mask_token_id)
    step = int(args.bench_ctf_step)
    batch, seq_len = clean.shape
    if seq_len % block != 0:
        raise ValueError(f"seq_len {seq_len} not divisible by block {block}")

    continuation_mask = torch.zeros_like(clean, dtype=torch.bool)
    continuation_mask[:, block:] = True
    noisy = clean.masked_fill(continuation_mask, mask_id)
    decoder_input = shift_right_per_block(clean, block, mask_id)
    encoder_mask = make_causal_clean_encoder_flex_attention_mask(
        seq_len, block, batch, device=device
    )
    decoder_mask = _make_bench_decoder_mask(seq_len, block, batch, args, device)

    nll_sum = torch.zeros(batch, dtype=torch.float64, device=device)
    scored_count = 0
    remaining = continuation_mask.clone()
    iterations = 0
    per_position: list[list[float]] = [[] for _ in range(batch)]
    t0 = time.time()
    while bool(remaining.any().item()):
        score_mask = torch.zeros_like(remaining)
        for row in range(batch):
            positions = remaining[row].nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            first = int(positions[0].item())
            block_start = (first // block) * block
            in_block = positions[(positions >= block_start) & (positions < block_start + block)]
            score_mask[row, in_block[:step]] = True

        logits = model(
            clean_input_ids=clean,
            noisy_input_ids=noisy,
            decoder_input_ids=decoder_input,
            encoder_attention_mask=encoder_mask,
            decoder_attention_mask=decoder_mask,
            prefix_input_ids=clean,
            lm_labels=None,
        )
        # Rowwise log-softmax restricted to the scored positions (identical math
        # to the eval bridge, without materializing the full [b, s, v] float32).
        flat = logits[score_mask]
        log_probs = _masked_log_softmax(flat, args)
        targets = clean[score_mask]
        token_nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        # Per-row scatter-add (for k>1, token_nll has length B*k, not B).
        row_idx = score_mask.nonzero(as_tuple=False)[:, 0]
        nll_sum.index_add_(0, row_idx, token_nll.double())
        # record per-position values in reveal order (uniform rows: left to right)
        row_of = row_idx.tolist()
        for row, value in zip(row_of, token_nll.tolist()):
            per_position[row].append(float(value))
        scored_count += int(score_mask.sum().item())
        noisy = torch.where(score_mask, clean, noisy)
        remaining = remaining & ~score_mask
        iterations += 1
        if iterations % 200 == 0 and torch.distributed.get_rank() == 0:
            elapsed = time.time() - t0
            print(f"[ctf] iteration {iterations}: {scored_count} tokens scored "
                  f"({elapsed:.0f}s elapsed)", flush=True)
    assert scored_count == batch * (seq_len - block)
    return nll_sum, scored_count, iterations, per_position


def _masked_log_softmax(logits: torch.Tensor, args) -> torch.Tensor:
    logits_f = logits.float()
    valid_vocab = int(getattr(args, "diffar_valid_vocab_size", -1))
    if 0 < valid_vocab < logits_f.size(-1):
        logits_f = logits_f.clone()
        logits_f[..., valid_vocab:] = float("-inf")
    return F.log_softmax(logits_f, dim=-1)


def _score_diffar_clean_stream(model, clean: torch.Tensor, args, device):
    """Single-forward clean-stream (pure AR over clean latents) NLL on the same span."""
    block = int(args.diffar_block_size)
    mask_id = int(args.diffar_mask_token_id)
    batch, seq_len = clean.shape
    decoder_input = torch.full_like(clean, mask_id)
    encoder_mask = make_causal_clean_encoder_flex_attention_mask(
        seq_len, block, batch, device=device
    )
    decoder_mask = _make_bench_decoder_mask(seq_len, block, batch, args, device)
    logits = model(
        clean_input_ids=clean,
        noisy_input_ids=clean.clone(),
        decoder_input_ids=decoder_input,
        encoder_attention_mask=encoder_mask,
        decoder_attention_mask=decoder_mask,
        prefix_input_ids=clean,
        lm_labels=None,
        return_clean_stream_logits=True,
    )
    log_probs = _masked_log_softmax(logits[:, block - 1 : seq_len - 1, :], args)
    targets = clean[:, block:seq_len]
    tok_lp = log_probs.gather(2, targets.unsqueeze(2)).squeeze(2)
    return -tok_lp.sum(dim=1).double(), int(targets.numel())


def _score_diffar_training_corruption(model, clean: torch.Tensor, args, device, generator):
    """Noisy-stream NLL at a seeded random_mask corruption state (training-like).

    Per scored block, sample a rate t ~ U(0,1) and mask each token with prob t
    (forcing at least one masked token per block), exactly as
    ``megatron_diffar.data.sample_noisy_per_block`` does for corruption_mode
    random_mask. Score masked positions of the scored span; the prompt block
    stays clean. Deterministic given the generator seed.
    """
    block = int(args.diffar_block_size)
    mask_id = int(args.diffar_mask_token_id)
    batch, seq_len = clean.shape
    decoder_input = shift_right_per_block(clean, block, mask_id)
    encoder_mask = make_causal_clean_encoder_flex_attention_mask(
        seq_len, block, batch, device=device
    )
    decoder_mask = _make_bench_decoder_mask(seq_len, block, batch, args, device)

    rates = torch.rand(batch, seq_len // block, 1, generator=generator).to(device)
    blocks = clean.view(batch, seq_len // block, block)
    draws = torch.rand(batch, seq_len // block, block, generator=generator).to(device)
    masked = draws < rates
    empty = ~masked.any(dim=-1, keepdim=True)
    forced = torch.randint(block, (batch, seq_len // block, 1), generator=generator).to(device)
    fallback = torch.zeros_like(masked).scatter(-1, forced, True)
    masked = masked | (empty & fallback)

    scored = torch.zeros_like(masked)
    scored[:, 1:, :] = True  # prompt block excluded from scoring
    eval_mask = (masked & scored).view(batch, seq_len)

    noisy = blocks.masked_fill(masked, mask_id).view(batch, seq_len)
    logits = model(
        clean_input_ids=clean,
        noisy_input_ids=noisy,
        decoder_input_ids=decoder_input,
        encoder_attention_mask=encoder_mask,
        decoder_attention_mask=decoder_mask,
        prefix_input_ids=clean,
        lm_labels=None,
    )
    log_probs = _masked_log_softmax(logits, args)
    tok_lp = log_probs.gather(2, clean.unsqueeze(2)).squeeze(2)
    nll = -(tok_lp * eval_mask.float()).sum(dim=1)
    per_row_counts = eval_mask.sum(dim=1)
    return nll.double(), per_row_counts


def _score_gpt(model, clean: torch.Tensor, prompt_block: int, device):
    """Teacher-forced causal NLL of positions [prompt_block, seq_len)."""
    batch, seq_len = clean.shape
    block = prompt_block
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    position_ids = position_ids.expand_as(clean)
    attention_mask = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
    ).view(1, 1, seq_len, seq_len)
    logits = model(
        clean, position_ids, attention_mask, labels=None, runtime_gather_output=True
    )
    log_probs = F.log_softmax(logits[:, block - 1 : seq_len - 1, :].float(), dim=-1)
    targets = clean[:, block:seq_len]
    tok_lp = log_probs.gather(2, targets.unsqueeze(2)).squeeze(2)
    return -tok_lp.sum(dim=1).double(), int(targets.numel())


def main() -> None:
    initialize_megatron(
        extra_args_provider=_add_bench_args,
        args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
    )
    args = get_args()
    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())

    if args.bench_architecture == "diffar":
        encoder_layers = int(args.encoder_num_layers or args.num_layers)
        decoder_layers = int(args.decoder_num_layers or args.num_layers)
        # 1B checkpoints store num_layers = encoder count; mirror the eval
        # bridge's DIFFAR_EVAL_KEEP_BASE_NUM_LAYERS=1 behavior for those.
        if os.environ.get("DIFFAR_EVAL_KEEP_BASE_NUM_LAYERS") == "1":
            args.num_layers = encoder_layers
        else:
            args.num_layers = encoder_layers + decoder_layers
        if int(getattr(args, "diffar_eod_token_id", -1)) == -1:
            tokenizer = build_tokenizer(args)
            eod = getattr(tokenizer, "eod", None)
            args.diffar_eod_token_id = int(eod) if eod is not None else -2
            if rank == 0:
                print(
                    f"[bench] auto-resolved diffar_eod_token_id={args.diffar_eod_token_id}",
                    flush=True,
                )

    torch.manual_seed(int(args.bench_seed) + rank)

    sequences, data_info = _load_validation_sequences(args)
    tokens_matrix = torch.tensor(sequences, dtype=torch.long)
    span_sha = hashlib.sha256(tokens_matrix.numpy().tobytes()).hexdigest()

    # The prompt block is the first DiffAR diffusion block for both sides; gpt
    # launchers must pass the matching --diffar-block-size (128 here).
    prompt_block = int(args.diffar_block_size)
    if int(args.seq_length) % prompt_block != 0:
        raise ValueError("seq_length must be divisible by the prompt block size")

    # Data-parallel sharding: rank r takes sequences [r::world].
    local_idx = list(range(rank, len(sequences), world))
    model = bridge._unwrap_single_model(bridge._build_model(args.bench_architecture))
    model.eval()

    scored_len = int(args.seq_length) - prompt_block

    per_seq = []
    corruption_gen = torch.Generator(device="cpu")
    corruption_gen.manual_seed(int(args.bench_seed) + 10_000 + rank)
    t_start = time.time()
    with torch.inference_mode():
        for start in range(0, len(local_idx), int(args.bench_batch_size)):
            batch_idx = local_idx[start : start + int(args.bench_batch_size)]
            clean = tokens_matrix[batch_idx].to(device)
            if args.bench_architecture == "diffar":
                nll, count, iters, per_pos = _score_diffar_ctf(model, clean, args, device)
                extra = None
                tc_nll, tc_count = None, None
                if (
                    args.bench_also_clean_stream
                    and args.diffar_decoder_conditioning in CAUSAL_CLEAN_ENCODER_MODES
                ):
                    cs_nll, _ = _score_diffar_clean_stream(model, clean, args, device)
                    extra = cs_nll.tolist()
                if args.bench_also_training_corruption:
                    tc_nll, tc_counts = _score_diffar_training_corruption(
                        model, clean, args, device, corruption_gen
                    )
                    tc_nll = tc_nll.tolist()
                    tc_count = tc_counts.tolist()
            else:
                nll, count = _score_gpt(model, clean, prompt_block, device)
                iters = 1
                extra = None
                per_pos = None
                tc_nll, tc_count = None, None
            for row, seq_i in enumerate(batch_idx):
                per_seq.append(
                    {
                        "global_seq_index": seq_i,
                        "doc_id": data_info["doc_ids"][seq_i],
                        "nll_sum": float(nll[row].item()),
                        "n_tokens": scored_len,
                        "ctf_iterations": iters,
                        "clean_stream_nll_sum": (extra[row] if extra is not None else None),
                        "training_corruption_nll_sum": (
                            tc_nll[row] if tc_nll is not None else None
                        ),
                        "training_corruption_n_tokens": (
                            tc_count[row] if tc_count is not None else None
                        ),
                        "ctf_per_position_nll": (
                            per_pos[row] if per_pos is not None else None
                        ),
                    }
                )
            if rank == 0:
                print(
                    f"[bench] rank0 finished batch at {start + len(batch_idx)}/{len(local_idx)} "
                    f"local seqs ({time.time() - t_start:.0f}s)", flush=True,
                )

    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, per_seq)
    if rank != 0:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
        return

    all_seq = [item for shard in gathered for item in shard]
    all_seq.sort(key=lambda item: item["global_seq_index"])
    nll_means = [item["nll_sum"] / item["n_tokens"] for item in all_seq]
    mean_nll = float(sum(nll_means) / len(nll_means))
    var = float(sum((m - mean_nll) ** 2 for m in nll_means) / (len(nll_means) - 1))
    sem = math.sqrt(var / len(nll_means))
    cs_means = [
        item["clean_stream_nll_sum"] / item["n_tokens"]
        for item in all_seq
        if item["clean_stream_nll_sum"] is not None
    ]
    tc_means = [
        item["training_corruption_nll_sum"] / item["training_corruption_n_tokens"]
        for item in all_seq
        if item["training_corruption_nll_sum"] is not None
        and item["training_corruption_n_tokens"]
    ]
    # per-block CTF profile aggregated over docs (uniform reveal order)
    block_profile = None
    pp_rows = [item["ctf_per_position_nll"] for item in all_seq if item["ctf_per_position_nll"]]
    if pp_rows:
        n_blocks = len(pp_rows[0]) // prompt_block
        block_profile = []
        for b_i in range(n_blocks):
            lo, hi = b_i * prompt_block, (b_i + 1) * prompt_block
            vals = [row[lo:hi] for row in pp_rows]
            mean_b = float(sum(sum(v) for v in vals) / sum(len(v) for v in vals))
            block_profile.append(round(mean_b, 4))

    protocol = (
        f"diffar noisy-stream coarse_to_fine step {args.bench_ctf_step} "
        f"(prompt block [0,{prompt_block}) visible, {scored_len} tokens scored)"
        if args.bench_architecture == "diffar"
        else f"gpt teacher-forced causal NLL (prompt [0,{prompt_block}), {scored_len} tokens scored)"
    )
    result = {
        "benchmark": "corpus_nll_ctf1",
        "architecture": args.bench_architecture,
        "load": args.load,
        "ckpt_step": getattr(args, "ckpt_step", None),
        "protocol": protocol,
        "data": data_info,
        "num_sequences": len(all_seq),
        "tokens_per_sequence_scored": scored_len,
        "total_scored_tokens": sum(item["n_tokens"] for item in all_seq),
        "mean_per_token_nll": mean_nll,
        "mean_per_token_nll_sem_across_docs": sem,
        "clean_stream_mean_per_token_nll": (
            float(sum(cs_means) / len(cs_means)) if cs_means else None
        ),
        "training_corruption_mean_per_token_nll": (
            float(sum(tc_means) / len(tc_means)) if tc_means else None
        ),
        "training_corruption_total_masked_tokens": (
            sum(item["training_corruption_n_tokens"] or 0 for item in all_seq)
            if tc_means else 0
        ),
        "ctf_per_block_mean_nll": block_profile,
        "span_sha256": span_sha,
        "seed": int(args.bench_seed),
        "per_sequence": all_seq,
        "tokens": sequences,
        "gpu_seconds": time.time() - t_start,
        "world_size": world,
    }
    out_path = Path(args.bench_output_path)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"[bench] {args.bench_architecture}: mean per-token NLL = {mean_nll:.4f} "
        f"(SEM {sem:.4f}, {len(all_seq)} docs x {scored_len} tokens) -> {out_path}",
        flush=True,
    )
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
