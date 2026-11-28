#!/usr/bin/env python3
"""Confidence-ordered sequential scoring for DiffAR (eval-only wrapper).

What it adds
------------
The dev repository's ``scripts/lm_eval_megatron.py`` scores likelihood with CTF-k: rounds release the
first ``k`` unreleased positions of a block, left to right, one forward per round.  This wrapper keeps
that entry point, the launcher and every other flag, and replaces only
``MegatronLMEvalModel._score_e2d2_coarse_to_fine`` when ``DIFFAR_CTF_ORDER=confidence``:

* one position is released per forward pass, so the encoder is refreshed after every revealed
  token (the cost of CTF-k=1, i.e. of token refresh);
* the released position is the one the model is most confident about among the unreleased positions
  of the first block with unreleased tokens (maximum probability over the vocabulary);
* every model input is built from the *revealed* sequence: the noisy stream, the decoder input
  (block-wise shift-right of the revealed sequence) and the decoder prefix stream all carry
  ``[mask]`` at unreleased positions.  With the stock inputs the prefix stream would show the
  ground truth to the left of the scored position whether or not those tokens had been released.

Why the score is an exact log-likelihood
----------------------------------------
At each step the logits of the chosen position depend only on revealed tokens (earlier blocks are
fully revealed context; same-block unreleased positions are masked in every stream), and the choice
of position depends only on the model's own probabilities.  The chain rule therefore holds along the
realized order, and the summed log-probabilities are the log-likelihood of the sequence under that
order.

Control
-------
``DIFFAR_CTF_ORDER=random`` releases a uniformly random unreleased position of the block instead (seed
``DIFFAR_CTF_SEED``, default 0).  Same input construction, so it is the exact log-likelihood under a
random order; it separates "this order" from "any order other than left to right".

Self-test
---------
``DIFFAR_CTF_SELFTEST=1`` (with ``--e2d2-coarse-to-fine-step 1``): for every chunk the wrapper also
scores with the stock CTF-k=1 function and with this function under a forced left-to-right order,
prints the maximum absolute difference, and reports the stock scores.  The two must agree to float
noise, which validates the input construction.  ``DIFFAR_CONFIDENCE_FORCE_LTR=1`` forces the
left-to-right order outside the self-test.

Usage::

    DIFFAR_CTF_ORDER=confidence python -m torch.distributed.run --nproc_per_node 1 \\
        scripts/eval_confidence_order.py <lm_eval_megatron args>

Without ``DIFFAR_CTF_ORDER=confidence`` the wrapper behaves exactly like the stock script.  The dev
repository is imported, never modified.
"""
from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.environ.get("DIFFAR_DEV", REPO)  # repository holding the stock scripts/lm_eval_megatron.py


def _load_stock_module():
    """Load the stock ``scripts/lm_eval_megatron.py`` from ``DEV`` under its own module name.

    Loading by path (not by name) matters when this wrapper itself is exposed as
    ``<shadow root>/scripts/lm_eval_megatron.py`` for a launcher that hard-codes that path: an import by
    name would then resolve to the wrapper and recurse.  The stock file is executed with the real
    ``scripts`` directory first on ``sys.path`` so that its own imports resolve as usual.
    """
    import importlib.util  # noqa: PLC0415

    scripts = os.path.join(DEV, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    name = "lm_eval_megatron_stock"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(scripts, "lm_eval_megatron.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_confidence_order(module) -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from megatron.core import parallel_state  # noqa: PLC0415

    stock = module.MegatronLMEvalModel._score_e2d2_coarse_to_fine
    force_ltr_env = os.environ.get("DIFFAR_CONFIDENCE_FORCE_LTR", "0") == "1"
    selftest = os.environ.get("DIFFAR_CTF_SELFTEST", "0") == "1"
    order_env = os.environ.get("DIFFAR_CTF_ORDER", "confidence")  # confidence | random (control)
    rng = torch.Generator().manual_seed(int(os.environ.get("DIFFAR_CTF_SEED", "0")))

    def score(self, *, clean, continuation_mask, decoder_input, encoder_mask, decoder_mask, block_size,
              mask_token_id, padding_mask, cont_tokens, seq_lengths, force_ltr: bool):
        del decoder_input  # rebuilt from the revealed sequence at every step
        device = self.device
        rows = clean.size(0)
        remaining = continuation_mask & ~padding_mask
        noisy = clean.masked_fill(continuation_mask | padding_mask, mask_token_id)
        score_sums = torch.zeros(rows, dtype=torch.float32, device=device)
        greedy_matches = torch.ones_like(continuation_mask, dtype=torch.bool)

        while bool(remaining.any().item()):
            dec_in = self._shift_right_per_block(noisy, block_size, mask_token_id)
            logits = self.model(
                clean_input_ids=clean,
                noisy_input_ids=noisy,
                decoder_input_ids=dec_in,
                encoder_attention_mask=encoder_mask,
                decoder_attention_mask=decoder_mask,
                prefix_input_ids=noisy,
                lm_labels=None,
            )
            if parallel_state.get_tensor_model_parallel_world_size() > 1:
                from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region  # noqa: PLC0415

                logits = gather_from_tensor_model_parallel_region(logits)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            token_log_probs = log_probs.gather(2, clean.unsqueeze(-1)).squeeze(-1)
            argmax = log_probs.argmax(dim=-1)
            if not force_ltr and order_env == "confidence":
                confidence = log_probs.max(dim=-1).values

            pick = torch.full((rows,), -1, dtype=torch.long)
            for row in range(rows):
                pos = remaining[row].nonzero(as_tuple=False).flatten()
                if pos.numel() == 0:
                    continue
                block_start = (int(pos[0].item()) // block_size) * block_size
                in_block = pos[(pos >= block_start) & (pos < block_start + block_size)]
                if force_ltr:
                    pick[row] = in_block[0]
                elif order_env == "random":  # control: a uniformly random unreleased position of the block
                    pick[row] = in_block[int(torch.randint(in_block.numel(), (1,), generator=rng).item())]
                else:
                    pick[row] = in_block[confidence[row, in_block].argmax()]

            active = torch.nonzero(pick >= 0, as_tuple=False).flatten()
            if active.numel():
                j = pick[active]
                score_sums[active] += token_log_probs[active, j]
                greedy_matches[active, j] = argmax[active, j] == clean[active, j]
                noisy[active, j] = clean[active, j]
                remaining[active, j] = False

        answers = []
        for row, (seq_len, cont) in enumerate(zip(seq_lengths, cont_tokens, strict=True)):
            cont_start = seq_len - len(cont)
            row_cont_mask = continuation_mask[row, cont_start:seq_len]
            greedy = bool(greedy_matches[row, cont_start:seq_len][row_cont_mask].all().item())
            answers.append((float(score_sums[row].item()), greedy))
        return answers

    # ---- block refinement schedules: R rounds per block, several positions revealed per round ----
    rounds_env = int(os.environ.get("DIFFAR_CTF_ROUNDS", "4"))
    schedule_env = os.environ.get("DIFFAR_CTF_SCHEDULE", "confidence")  # confidence | random | left_to_right
    # what is written into the encoder input at a revealed position:
    #   truth  = the ground-truth token (oracle commit; left_to_right/truth is CTF-k, the exact likelihood)
    #   frozen = the decoder's argmax in the reveal round, never changed (generation, committed tokens kept)
    #   update = the decoder's argmax, overwritten in every later round (generation, committed tokens revisited)
    commit_env = os.environ.get("DIFFAR_CTF_COMMIT", "truth")

    def refine(self, *, clean, continuation_mask, decoder_input, encoder_mask, decoder_mask, block_size,
               mask_token_id, padding_mask, cont_tokens, seq_lengths, schedule: str, rounds: int):
        """User's flow: per round one encoder+decoder pass over the block, then a subset of the block's unrevealed
        continuation positions is written in as ground truth.  A position is scored in the round that reveals it,
        before it is written.  rounds=1 is block-refresh scoring; left_to_right with rounds equal to the
        continuation length is CTF-k=1.  Rounds are counted per continuation (at most ``rounds`` forwards per
        chunk whatever the continuation length), so a fixed R is NOT a fixed release step k."""
        del decoder_input  # ignored by this conditioning
        rows = clean.size(0)
        remaining = continuation_mask & ~padding_mask
        noisy = clean.masked_fill(continuation_mask | padding_mask, mask_token_id)
        score_sums = torch.zeros(rows, dtype=torch.float32, device=self.device)
        greedy_matches = torch.ones_like(continuation_mask, dtype=torch.bool)
        round_idx = torch.full((rows,), -1, dtype=torch.long)
        block_of = torch.full((rows,), -1, dtype=torch.long)
        committed = torch.zeros_like(remaining)
        gen = torch.Generator().manual_seed(int(os.environ.get("DIFFAR_CTF_SEED", "0")))

        def run_forward():
            logits = self.model(
                clean_input_ids=clean, noisy_input_ids=noisy,
                decoder_input_ids=self._shift_right_per_block(noisy, block_size, mask_token_id),
                encoder_attention_mask=encoder_mask, decoder_attention_mask=decoder_mask,
                prefix_input_ids=clean, lm_labels=None,
            )
            if parallel_state.get_tensor_model_parallel_world_size() > 1:
                from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region  # noqa: PLC0415

                logits = gather_from_tensor_model_parallel_region(logits)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            return log_probs.gather(2, clean.unsqueeze(-1)).squeeze(-1), log_probs.argmax(dim=-1), log_probs.max(dim=-1).values

        while bool(remaining.any().item()):
            token_lp, argmax, conf = run_forward()
            pick = torch.zeros_like(remaining)
            for row in range(rows):
                pos = remaining[row].nonzero(as_tuple=False).flatten()
                if pos.numel() == 0:
                    continue
                block_start = (int(pos[0].item()) // block_size) * block_size
                if int(block_of[row]) != block_start:
                    block_of[row] = block_start
                    round_idx[row] = 0
                in_block = pos[(pos >= block_start) & (pos < block_start + block_size)]
                n = in_block.numel()
                left = rounds - int(round_idx[row])
                n_rel = n if left <= 1 else -(-n // left)  # ceil; last round takes the rest
                if schedule == "left_to_right":
                    chosen = in_block[:n_rel]
                elif schedule == "random":
                    perm = torch.randperm(n, generator=gen).to(in_block.device)[:n_rel]
                    chosen = in_block[perm]
                else:  # confidence
                    chosen = in_block[conf[row, in_block].argsort(descending=True)[:n_rel]]
                pick[row, chosen] = True
                round_idx[row] += 1
            score_sums += (token_lp * pick.float()).sum(dim=1)
            greedy_matches[pick] = argmax[pick] == clean[pick]
            if commit_env == "truth":
                noisy = torch.where(pick, clean, noisy)
            else:
                committed = committed | pick
                noisy = torch.where(pick, argmax, noisy)
                if commit_env == "update":
                    noisy = torch.where(committed & ~padding_mask, argmax, noisy)
            remaining = remaining & ~pick

        answers = []
        for row, (seq_len, cont) in enumerate(zip(seq_lengths, cont_tokens, strict=True)):
            cont_start = seq_len - len(cont)
            row_cont_mask = continuation_mask[row, cont_start:seq_len]
            greedy = bool(greedy_matches[row, cont_start:seq_len][row_cont_mask].all().item())
            answers.append((float(score_sums[row].item()), greedy))
        return answers

    def patched(self, **kwargs):
        schedule = os.environ.get("DIFFAR_CTF_SCHEDULE")
        if schedule:
            return refine(self, **kwargs, schedule=schedule, rounds=rounds_env)
        if selftest:
            ref = stock(self, **kwargs)
            got = score(self, **kwargs, force_ltr=True)
            diffs = [abs(a[0] - b[0]) for a, b in zip(ref, got, strict=True)]
            same_greedy = all(a[1] == b[1] for a, b in zip(ref, got, strict=True))
            print(f"[confidence-order self-test] chunk: max |diff| vs stock CTF-k1 = {max(diffs):.3e} "
                  f"over {len(diffs)} rows; greedy flags equal: {same_greedy}", flush=True)
            return ref
        return score(self, **kwargs, force_ltr=force_ltr_env)

    module.MegatronLMEvalModel._score_e2d2_coarse_to_fine = patched


def main() -> None:
    module = _load_stock_module()
    if os.environ.get("DIFFAR_CTF_SCHEDULE") or os.environ.get("DIFFAR_CTF_ORDER", "left_to_right") in ("confidence", "random"):
        install_confidence_order(module)
    module.main()


if __name__ == "__main__":
    main()
