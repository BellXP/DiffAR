#!/usr/bin/env python
"""Regression tests for ``probe_dna_design.score`` (CPU, no model needed).

Contract under test: the model's answer is the first line of the completion
(the line following the ``Solution:`` cue); later lines continue the few-shot
pattern ("Constraints: ...") and never override the answer.  An answer that
does not parse scores a constraint_rate of zero instead of passing vacuous
checks.

Run:
  CUDA_VISIBLE_DEVICES="" python scripts/test_probe_dna_design.py
Exit status is non-zero if any case fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_dna_design as pdd  # noqa: E402

ROW = {
    "length": 10,
    "gc_lo": 40,
    "gc_hi": 60,
    "motif": "AC",
    "forbidden": ["GGGG"],
    "max_homopolymer": 3,
    "sequence": "ACGTACGTAC",
}


def _flags(s: dict) -> tuple:
    return (s["parsed_ok"], s["constraint_rate"], s["exact"], s["length_ok"])


def test_answer_then_longer_hallucinated_continuation():
    # The continuation's "Solution:" sequence is twice as long; it must not win.
    completion = ("\nACGTACGTAC\nConstraints:\n1. Length exactly 10 bases.\n"
                  "Solution: ACGTACGTACGTACGTACGT")
    assert _flags(pdd.score(completion, ROW)) == (True, 1.0, True, True)


def test_unparsed_junk_scores_zero():
    completion = "\n C3 C 3\nC3 3 3\n|\n|||"
    s = pdd.score(completion, ROW)
    assert _flags(s) == (False, 0.0, False, False), s


def test_valid_answer():
    assert _flags(pdd.score("\nACGTACGTAC\nConstraints:", ROW)) == (True, 1.0, True, True)


def test_parsed_but_wrong_length():
    s = pdd.score("\nACGTACGTAAC\nConstraints:", ROW)
    assert _flags(s) == (True, 0.8, False, False), s


def test_eos_cutoff_and_leading_whitespace():
    assert _flags(pdd.score("ACGTACGTAC</s>ACGTACGTACGTACGT", ROW)) == (True, 1.0, True, True)
    assert _flags(pdd.score("\n\n   ACGTACGTAC\nConstraints:", ROW)) == (True, 1.0, True, True)


def test_lowercase_answer_is_uppercased():
    assert _flags(pdd.score("\nacgtacgtac\nConstraints:", ROW)) == (True, 1.0, True, True)


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
