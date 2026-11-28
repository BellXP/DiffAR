"""Pack puzzle JSONL into a {"text": ...} corpus for Megatron preprocess_data.

Documents mirror the probe prompt format exactly (header + Puzzle + Solution),
so SFT'd models are evaluated under the distribution they were fine-tuned on.
Any puzzle whose board string appears in an eval file is excluded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gen_zebra_puzzles import format_puzzle  # noqa: E402

MODULE_TASKS = ("chem_balance", "dna_design")


def _module_doc(task: str, row: dict) -> str:
    import importlib

    mod = importlib.import_module(f"probe_{task}")
    return mod.format_doc(row, with_solution=True, header=True)


def sudoku_doc(row: dict) -> str:
    puzzle, solution = row["puzzle"], row["solution"]
    lines = [
        "Puzzle:",
        "/".join(puzzle[i:i + 9] for i in range(0, 81, 9)),
        "Solution:",
        "/".join(solution[i:i + 9] for i in range(0, 81, 9)),
    ]
    return "\n".join(lines)


def zebra_doc(row: dict) -> str:
    return format_puzzle(row, include_solution=True)


def eval_keys(task: str, paths: list[str]) -> set[str]:
    keys: set[str] = set()
    for p in paths:
        if not p:
            continue
        for line in open(p):
            if not line.strip():
                continue
            row = json.loads(line)
            if task == "sudoku":
                key = row.get("puzzle")
            elif task == "zebra":
                key = str(sorted(row.get("clues", [])))
            elif task == "chem_balance":
                key = row.get("unbalanced")
            else:
                key = str({k2: row.get(k2) for k2 in ("length", "gc_lo", "gc_hi", "motif", "forbidden")})
            if key:
                keys.add(key)
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["sudoku", "zebra", "chem_balance", "dna_design"], required=True)
    ap.add_argument("--input", required=True, help="bulk puzzle JSONL")
    ap.add_argument("--output", required=True, help="corpus JSONL with {\"text\": ...}")
    ap.add_argument("--max-docs", type=int, default=520000)
    ap.add_argument("--exclude", nargs="*", default=[], help="eval JSONLs whose puzzles must not appear")
    args = ap.parse_args()

    banned = eval_keys(args.task, args.exclude)
    fmt = sudoku_doc if args.task == "sudoku" else zebra_doc
    if args.task in MODULE_TASKS:
        fmt = lambda row: _module_doc(args.task, row)  # noqa: E731
    kept = 0
    skipped = 0
    with open(args.input) as fin, open(args.output, "w") as fout:
        for line in fin:
            if kept >= args.max_docs:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if args.task == "sudoku":
                key = row.get("puzzle")
            elif args.task == "zebra":
                key = str(sorted(row.get("clues", [])))
            elif args.task == "chem_balance":
                key = row.get("unbalanced")
            else:
                key = str({k2: row.get(k2) for k2 in ("length", "gc_lo", "gc_hi", "motif", "forbidden")})
            if key in banned:
                skipped += 1
                continue
            fout.write(json.dumps({"text": fmt(row)}) + "\n")
            kept += 1
    print(f"wrote {kept} docs to {args.output} (skipped {skipped} eval-overlapping)")


if __name__ == "__main__":
    main()
