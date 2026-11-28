"""Generate fresh eval sets for chem_balance / dna_design in-context probes (R12).

Writes out/probe_lm1b/{task}_puzzles_640.jsonl with 640 rows: rows[:k] serve as
few-shot demos (driver takes first k), rows[k:k+n] are targets. Validates gold
self-consistency for every row and reports 8-shot prompt token lengths with the
LLaMA tokenizer so prompt + max_new_tokens fits seq 2048.
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import probe_chem_balance as cb
import probe_dna_design as dd

N = 640
OUT = Path(__file__).resolve().parents[1] / "out" / "probe_lm1b"

MODULES = {"chem_balance": cb, "dna_design": dd}


def gold_text(mod, row):
    doc = mod.format_doc(row, with_solution=True)
    return doc.split("Solution:\n")[1]


def main():
    for task, mod in MODULES.items():
        rng = random.Random(1206 + hash(task) % 1000)
        rows, fails = [], 0
        while len(rows) < N:
            r = mod.make_row(rng)
            if r is None:
                fails += 1
                continue
            if not mod.score(gold_text(mod, r), r)["exact"]:
                fails += 1
                continue
            rows.append(r)
        path = OUT / f"{task}_puzzles_640.jsonl"
        with path.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"{task}: wrote {len(rows)} rows to {path} (rejected candidates: {fails})")

    # token-length audit for 8-shot prompts with the eval tokenizer
    from transformers import AutoTokenizer
    # LLaMA tokenizer snapshot for the audit: TOKENIZER_MODEL, else <HF_HOME>/hub/<snapshot>.
    tokenizer_model = os.environ.get("TOKENIZER_MODEL") or os.environ.get("HF_HOME", "")
    if not tokenizer_model:
        raise SystemExit("Set TOKENIZER_MODEL or HF_HOME to the LLaMA tokenizer location (see README Path mapping)")
    if "snapshots" not in tokenizer_model:
        tokenizer_model = os.path.join(
            tokenizer_model, "hub", "models--huggyllama--llama-7b", "snapshots", "4782ad278652c7c71b72204d462d6d01eaaf7549"
        )
    tok = AutoTokenizer.from_pretrained(tokenizer_model)
    for task, mod in MODULES.items():
        rows = [json.loads(l) for l in (OUT / f"{task}_puzzles_640.jsonl").open()]
        k = 8
        header = "\n\n".join(
            mod.format_doc(r, with_solution=True, header=(r is rows[0])) for r in rows[:k]
        ) + "\n\n"
        lens = []
        for r in rows[k:k + 64]:
            prompt = header + mod.format_doc(r, with_solution=False) + "\nSolution:"
            lens.append(len(tok(prompt).input_ids))
        lens.sort()
        print(f"{task}: 8-shot prompt tokens p50={lens[len(lens)//2]} "
              f"p95={lens[int(len(lens)*0.95)]} max={lens[-1]}")


if __name__ == "__main__":
    main()
