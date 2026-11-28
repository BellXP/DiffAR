"""Chemical equation balancing probe (R12 science track, random-formula v2).

Generation: sample 2-3 reactant and 2-3 product compounds over 2-4 distinct
elements (subscripts 1-4, no parentheses), build the signed element-count
matrix, and keep the equation only when
  (a) the matrix has nullity exactly one (rank k-1), and
  (b) the primitive integer null vector is strictly positive with all
      coefficients <= max_coeff (default 12).
The null vector is computed exactly with the cofactor (minor determinant)
formula, so generation is rejection-light and requires no brute-force search:
solving for the smallest integer coefficients is left to the model.

Row schema: {"unbalanced": "H2 + O2 -> H2O", "balanced": "2H2 + O2 -> 2H2O",
"n_compounds": 4, "n_elements": 3, "coeffs": [2, 1, 2]}
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

import numpy as np

ELEMENTS = ["H", "C", "N", "O", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "K", "Ca", "Fe"]

FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

_TUPLE_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _coeff_tuples(k: int, max_coeff: int) -> np.ndarray:
    """All coefficient tuples 1..max_coeff of length k (cached per (k, max_coeff))."""
    key = (k, max_coeff)
    if key not in _TUPLE_CACHE:
        grid = np.indices((max_coeff,) * k).reshape(k, -1).T + 1
        _TUPLE_CACHE[key] = grid.astype(np.int64)
    return _TUPLE_CACHE[key]


def _parse_formula(formula: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for sym, num in FORMULA_RE.findall(formula):
        out[sym] = out.get(sym, 0) + (int(num) if num else 1)
    return out


def _sample_compounds(rng: random.Random):
    """Sample random formulas (no fixed template families).

    Element identities, subscripts and grouping are randomized; the
    coefficient pattern is NOT constrained by construction (unlike the
    retired template families), so balancing requires real arithmetic.
    """
    n_react = rng.randint(2, 3)
    n_prod = rng.randint(2, 3)
    if n_react + n_prod > 5:
        n_prod = 2
    k = n_react + n_prod
    n_el = rng.randint(k - 1, min(4, k))
    els = rng.sample(ELEMENTS, n_el)
    forms = []
    for _ in range(k):
        size = rng.randint(1, min(3, n_el))
        parts = [(e, rng.randint(1, 4) if rng.random() < 0.8 else 1)
                 for e in rng.sample(els, size)]
        forms.append("".join(f"{e}{n if n > 1 else ''}" for e, n in parts))
    return forms[:n_react], forms[n_react:], k


def _primitive_null_vector(counts: np.ndarray) -> np.ndarray | None:
    """Exact primitive integer null vector via cofactor determinants, or None.

    Valid when nullity is one (rank k-1, hence m >= k-1): pick an invertible
    (k-1)-row subset, v_j = (-1)^j det(minor) solves that subsystem, and the
    remaining rows (in the same row space) are verified explicitly.  The
    solution is unique up to sign and scaled to primitive.
    """
    k = counts.shape[1]
    m = counts.shape[0]
    v = None
    if m == k - 1:
        v = _cofactor_vector(counts)
    else:
        import itertools

        for rows in itertools.combinations(range(m), k - 1):
            cand = _cofactor_vector(counts[list(rows)])
            if cand is not None and not (counts @ cand).any():
                v = cand
                break
    if v is None:
        return None
    v = v // np.gcd.reduce(np.abs(v))
    if (v <= 0).any():
        return None
    return v


def _cofactor_vector(mat: np.ndarray) -> np.ndarray | None:
    """Cofactor null vector of a square (k-1) x k integer matrix, or None."""
    k = mat.shape[1]
    if mat.shape[0] != k - 1:
        return None
    v = np.zeros(k, dtype=np.int64)
    for j in range(k):
        minor = np.delete(mat, j, axis=1)
        det = round(float(np.linalg.det(minor.astype(np.float64))))
        v[j] = int(det) * (-1) ** j
    if not v.any() or (mat @ v).any():
        return None
    return v


def make_row(rng: random.Random, max_coeff: int = 12) -> dict | None:
    for _ in range(200):
        react, prod, k = _sample_compounds(rng)
        compounds = react + prod
        elements = sorted({e for f in compounds for e in _parse_formula(f)})
        if len(elements) < k - 1:
            continue
        counts = np.zeros((len(elements), k), dtype=np.int64)
        for j, f in enumerate(compounds):
            sign = 1 if j < len(react) else -1
            for e, c in _parse_formula(f).items():
                counts[elements.index(e), j] += sign * c
        if np.linalg.matrix_rank(counts) != k - 1:
            continue
        coeffs = _primitive_null_vector(counts)
        if coeffs is None or int(coeffs.max()) > max_coeff:
            continue
        coeffs = coeffs.tolist()

        def side(coefs, forms):
            return " + ".join(f"{c if c > 1 else ''}{f}" for c, f in zip(coefs, forms))

        return {
            "unbalanced": f"{side([1] * len(react), react)} -> {side([1] * len(prod), prod)}",
            "balanced": f"{side(coeffs[: len(react)], react)} -> {side(coeffs[len(react):], prod)}",
            "n_compounds": k,
            "n_elements": len(elements),
            "coeffs": coeffs,
        }
    return None


def _side_atoms(side: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for token in side.split("+"):
        token = token.strip()
        m = re.match(r"^(\d*)([A-Z][a-z]?(?:\d*[A-Z][a-z]?)*\d*)$", token)
        if not m:
            raise ValueError(f"bad token: {token!r}")
        coef = int(m.group(1)) if m.group(1) else 1
        for e, c in _parse_formula(m.group(2)).items():
            out[e] = out.get(e, 0) + coef * c
    return out


def format_doc(row: dict, *, with_solution: bool, header: bool = False) -> str:
    lines = []
    if header:
        lines.append("Balance the chemical equation. Give the smallest integer coefficients.")
    lines.append("Equation:")
    lines.append(row["unbalanced"])
    if with_solution:
        lines.append("Solution:")
        lines.append(row["balanced"])
    return "\n".join(lines)


def score(completion: str, row: dict) -> dict[str, Any]:
    completion = completion.split("</s>")[0]
    # The answer is the single line following the "Solution:" cue; later lines
    # continue the few-shot pattern ("Equation: ...") and are not the answer.
    text = completion.strip().split("\n", 1)[0].strip()
    parsed_ok = conserved = formula_match = exact = False
    matches = re.findall(r"[0-9A-Za-z][0-9A-Za-z\s+]*->[0-9A-Za-z\s+]*", text)
    if matches:
        try:
            left, right = matches[0].strip().split("->")
            l_atoms = _side_atoms(left)
            r_atoms = _side_atoms(right)
            parsed_ok = True
            conserved = bool(l_atoms) and l_atoms == r_atoms
            gold_l, gold_r = row["balanced"].split("->")

            def forms(side: str) -> set[str]:
                return {f.strip().lstrip("0123456789") for f in side.replace(" ", "").split("+")}

            formula_match = forms(gold_l) == forms(left) and forms(gold_r) == forms(right)
            exact = conserved and formula_match and \
                left.replace(" ", "") + "->" + right.replace(" ", "") == row["balanced"].replace(" ", "")
        except (ValueError, KeyError):
            parsed_ok = False
    terms = [parsed_ok, conserved, formula_match, exact]
    return {
        "exact": exact,
        "parsed_ok": parsed_ok,
        "conserved": conserved,
        "formula_match": formula_match,
        "constraint_rate": sum(1 for t in terms if t) / len(terms),
    }
