"""DNA synthesis-feasibility design probe (R12 science track).

Task: emit a DNA sequence satisfying a sampled constraint set that mirrors real
oligo-synthesis ordering rules:
  - GC content within a target band (global composition constraint),
  - required motif present (subsequence constraint),
  - forbidden restriction sites absent (e.g. EcoRI GAATTC, HindIII AAGCTT),
  - no homopolymer runs >= 4 (synthesis/sequencing feasibility).

Row schema: {"length", "gc_lo", "gc_hi", "motif", "forbidden": [...],
"max_homopolymer": 3, "sequence": <gold>}  (gold is solution; constraints are
the rest).
"""

from __future__ import annotations

import random
from typing import Any

BASES = "ACGT"
FORBIDDEN_SITES = ["GAATTC", "AAGCTT", "CTGCAG", "GGCC", "GCGC", "TCTAGA"]
MOTIF_ALPHABET = "ACGT"


def _gc(seq: str) -> float:
    return 100.0 * (seq.count("G") + seq.count("C")) / len(seq)


def _max_run(seq: str) -> int:
    best = cur = 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best


def _passes(seq: str, row: dict) -> bool:
    if len(seq) != row["length"]:
        return False
    if not (row["gc_lo"] <= _gc(seq) <= row["gc_hi"]):
        return False
    if row["motif"] not in seq:
        return False
    if any(site in seq for site in row["forbidden"]):
        return False
    if _max_run(seq) > row["max_homopolymer"]:
        return False
    return True


def _construct(rng: random.Random, row: dict, rounds: int = 60) -> str | None:
    seq = [rng.choice(BASES) for _ in range(row["length"])]
    pos = rng.randint(0, row["length"] - len(row["motif"]))
    seq[pos: pos + len(row["motif"])] = list(row["motif"])
    gc_target = (row["gc_lo"] + row["gc_hi"]) / 2
    gc_bases = {"G", "C"}
    at_bases = {"A", "T"}
    for _ in range(rounds):
        s = "".join(seq)
        if _passes(s, row):
            return s
        # fix homopolymers and forbidden sites by resampling offending windows
        s = "".join(seq)
        fixed = False
        for site in row["forbidden"]:
            idx = s.find(site)
            if idx >= 0:
                lo, hi = max(0, idx - 1), min(len(seq), idx + len(site) + 1)
                seq[lo:hi] = [rng.choice(BASES) for _ in range(hi - lo)]
                seq[pos: pos + len(row["motif"])] = list(row["motif"])
                fixed = True
                break
        if not fixed:
            for i in range(3, len(seq)):
                if seq[i] == seq[i - 1] == seq[i - 2] == seq[i - 3]:
                    repl = rng.choice([b for b in BASES if b != seq[i]])
                    seq[i] = repl
                    fixed = True
                    break
        if not fixed:
            gc = _gc("".join(seq))
            # convert positions toward the GC target
            idxs = rng.sample(range(len(seq)), len(seq))
            for i in idxs:
                if i >= pos and i < pos + len(row["motif"]):
                    continue
                if gc < gc_target and seq[i] in at_bases:
                    seq[i] = rng.choice(list(gc_bases))
                    fixed = True
                    break
                if gc > gc_target and seq[i] in gc_bases:
                    seq[i] = rng.choice(list(at_bases))
                    fixed = True
                    break
    return "".join(seq) if _passes("".join(seq), row) else None


def make_row(rng: random.Random) -> dict | None:
    length = rng.choice([60, 80, 100, 120])
    gc_mid = rng.randint(40, 60)
    row = {
        "length": length,
        "gc_lo": gc_mid - 5,
        "gc_hi": gc_mid + 5,
        "motif": "".join(rng.choice(MOTIF_ALPHABET) for _ in range(rng.randint(5, 7))),
        "forbidden": rng.sample(FORBIDDEN_SITES, rng.randint(1, 2)),
        "max_homopolymer": 3,
    }
    seq = _construct(rng, row)
    if seq is None:
        return None
    row["sequence"] = seq
    return row


def format_doc(row: dict, *, with_solution: bool, header: bool = False) -> str:
    lines = []
    if header:
        lines.append(
            "Design a DNA sequence that satisfies every constraint listed below."
        )
    lines.append("Constraints:")
    lines.append(f"1. Length exactly {row['length']} bases.")
    lines.append(f"2. GC content between {row['gc_lo']}% and {row['gc_hi']}%.")
    lines.append(f"3. Contains the motif {row['motif']}.")
    for i, site in enumerate(row["forbidden"], 4):
        lines.append(f"{i}. Does NOT contain the site {site}.")
    lines.append(
        f"{4 + len(row['forbidden'])}. No homopolymer run longer than {row['max_homopolymer']} bases."
    )
    if with_solution:
        lines.append("Solution:")
        lines.append(row["sequence"])
    return "\n".join(lines)


def score(completion: str, row: dict) -> dict[str, Any]:
    completion = completion.split("</s>")[0]
    import re

    # The answer is the single line following the "Solution:" cue; later lines
    # continue the few-shot pattern ("Constraints: ...") and are not the answer.
    first_line = completion.strip().split("\n", 1)[0]
    runs = re.findall(r"[ACGT]+", first_line.upper())
    candidate = max(runs, key=len) if runs else ""
    parsed_ok = len(candidate) >= int(row["length"] * 0.9)
    gc = _gc(candidate) if candidate else 0.0
    gc_ok = bool(candidate) and row["gc_lo"] <= gc <= row["gc_hi"]
    motif_ok = row["motif"] in candidate if candidate else False
    forbidden_ok = not any(site in candidate for site in row["forbidden"]) if candidate else False
    run_ok = _max_run(candidate) <= row["max_homopolymer"] if candidate else False
    length_ok = len(candidate) == row["length"]
    checks = [gc_ok, motif_ok, forbidden_ok, run_ok, length_ok]
    exact = parsed_ok and all(checks)
    return {
        "exact": exact,
        "parsed_ok": parsed_ok,
        # An unparsed answer scores zero instead of passing vacuous checks.
        "constraint_rate": sum(1 for c in checks if c) / len(checks) if parsed_ok else 0.0,
        "gc": round(gc, 1),
        "gc_ok": gc_ok,
        "motif_ok": motif_ok,
        "forbidden_ok": forbidden_ok,
        "run_ok": run_ok,
        "length_ok": length_ok,
    }
