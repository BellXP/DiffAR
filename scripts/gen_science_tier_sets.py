"""Generate difficulty-tiered eval sets for chem_balance / dna_design (R12 calibration).

Stratifies the existing generators by difficulty features (no new templates):
  chem: easy = max(coeff)<=2 | mid = 3<=max(coeff)<=4 | hard = max(coeff)>=5 or 4 compounds
  dna:  easy = len 60 & 1 forbidden site | mid = len 80-100 | hard = len 120 or 2 sites
Writes {task}_{tier}_264.jsonl (8 fewshot + 256 targets), gold-validated.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import probe_chem_balance as cb
import probe_dna_design as dd

OUT = Path(__file__).resolve().parents[1] / "out" / "probe_lm1b"
PER_TIER = 264  # 8 fewshot + 256 targets


def chem_tier(row):
    mx = max(row["coeffs"])
    if row["n_compounds"] == 4 and mx <= 4:
        return "easy"
    if row["n_compounds"] == 5 and mx >= 8:
        return "hard"
    return "mid"


def dna_tier(row):
    if row["length"] >= 120 or len(row["forbidden"]) >= 2:
        return "hard"
    if row["length"] <= 60:
        return "easy"
    return "mid"


def main():
    specs = [("chem_balance", cb, chem_tier), ("dna_design", dd, dna_tier)]
    for task, mod, tier_fn in specs:
        rng = random.Random(2024 + hash(task) % 997)
        buckets = {"easy": [], "mid": [], "hard": []}
        fails, rejects = 0, 0
        while any(len(v) < PER_TIER for v in buckets.values()):
            r = mod.make_row(rng)
            if r is None:
                fails += 1
                continue
            doc = mod.format_doc(r, with_solution=True).split("Solution:\n")[1]
            if not mod.score(doc, r)["exact"]:
                rejects += 1
                continue
            t = tier_fn(r)
            if len(buckets[t]) < PER_TIER:
                buckets[t].append(r)
        for t, rows in buckets.items():
            path = OUT / f"{task}_{t}_264.jsonl"
            with path.open("w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            print(f"{task}/{t}: {len(rows)} rows -> {path.name}")
        print(f"{task}: generator rejects={fails} gold-rejects={rejects}")
        if task == "chem_balance":
            for t, rows in buckets.items():
                ex = rows[8]
                print(f"  chem {t} sample: {ex['unbalanced']} => {ex['balanced']} coeffs={ex['coeffs']}")
        else:
            for t, rows in buckets.items():
                ex = rows[8]
                print(f"  dna {t} sample: len={ex['length']} gc=[{ex['gc_lo']},{ex['gc_hi']}] "
                      f"motif={ex['motif']} forb={ex['forbidden']}")


if __name__ == "__main__":
    main()
