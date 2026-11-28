#!/usr/bin/env python
"""Regression tests for ``probe_chem_balance.score`` (CPU, no model needed).

Contract under test: the model's answer is the first line of the completion
(the line following the ``Solution:`` cue).  Later lines continue the few-shot
pattern ("Equation: ...") and never override or break the answer.

Run:
  CUDA_VISIBLE_DEVICES="" python scripts/test_probe_chem_balance.py
Exit status is non-zero if any case fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_chem_balance as pcb  # noqa: E402

ROW = {
    "unbalanced": "Fe + O2 -> Fe3O4",
    "balanced": "3Fe + 2O2 -> Fe3O4",
    "n_compounds": 3,
    "n_elements": 2,
    "coeffs": [3, 2, 1],
}


def _rates(s: dict) -> tuple:
    return (s["parsed_ok"], s["conserved"], s["formula_match"], s["exact"], s["constraint_rate"])


def test_answer_then_fewshot_continuation():
    # Over the whole completion the last regex match is the continuation's
    # "Na + Cl2 -> NaCl\nSolution" (unparseable); the answer is on line one.
    completion = ("\n3Fe + 2O2 -> Fe3O4\n\nEquation:\nH2 + O2 -> H2O\n"
                  "Solution:\n2H2 + O2 -> 2H2O\n\nEquation:\nNa + Cl2 -> NaCl\nSolution:")
    assert _rates(pcb.score(completion, ROW)) == (True, True, True, True, 1.0)


def test_later_echo_does_not_override_answer():
    completion = "\n3Fe + 2O2 -> Fe3O4\n\nEquation:\nFe + O2 -> Fe3O4"
    assert _rates(pcb.score(completion, ROW)) == (True, True, True, True, 1.0)


def test_header_echo_is_not_an_answer():
    # Re-emitting the prompt header first means the model did not answer.
    completion = "\n\nEquation:\nFe + O2 -> Fe3O4\nSolution:\n3Fe + 2O2 -> Fe3O4"
    assert _rates(pcb.score(completion, ROW)) == (False, False, False, False, 0.0)


def test_wrong_but_parseable_answer():
    completion = "\nFe + O2 -> Fe2O3\n\nEquation:"
    assert _rates(pcb.score(completion, ROW)) == (True, False, False, False, 0.25)


def test_conserved_but_wrong_formulas():
    row = {"unbalanced": "H2 + O2 -> H2O", "balanced": "2H2 + O2 -> 2H2O"}
    completion = "\n2H2 + O2 -> H2O2 + H2\n\nEquation:"
    assert _rates(pcb.score(completion, row)) == (True, True, False, False, 0.5)


def test_eos_cutoff_and_empty():
    assert _rates(pcb.score("3Fe + 2O2 -> Fe3O4</s>Equation:", ROW)) == (True, True, True, True, 1.0)
    assert _rates(pcb.score("", ROW)) == (False, False, False, False, 0.0)


def test_leading_whitespace():
    completion = "\n\n   3Fe + 2O2 -> Fe3O4\nEquation:"
    assert _rates(pcb.score(completion, ROW)) == (True, True, True, True, 1.0)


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
