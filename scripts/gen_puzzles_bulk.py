"""Bulk puzzle generation for task-SFT corpora (R12).

Sudoku: random complete grids, cells dropped without uniqueness verification
(matches the Kaggle-style dataset convention; solutions stay valid by
construction).  Zebra: N=4 logic grids, random 6-clue subsets kept only when a
single uniqueness check passes.

Writes JSONL with the same schema as the pilot generators so the probe driver
and corpus packer can share it.
"""

from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gen_zebra_puzzles import PuzzleIndex, NAMES, PETS  # noqa: E402


def sudoku_row(seed: int, missing_lo: int = 20, missing_hi: int = 60) -> dict:
    rng = random.Random(seed)
    board = ["0"] * 81
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9

    def bt(i: int) -> bool:
        if i == 81:
            return True
        r, c = divmod(i, 9)
        b = (r // 3) * 3 + c // 3
        cand = (~(rows[r] | cols[c] | boxes[b])) & 0x1FF
        digits = [d for d in range(9) if cand & (1 << d)]
        rng.shuffle(digits)
        for d in digits:
            bit = 1 << d
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            board[i] = chr(49 + d)
            if bt(i + 1):
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            board[i] = "0"
        return False

    bt(0)
    solution = "".join(board)
    order = list(range(81))
    rng.shuffle(order)
    missing = rng.randint(missing_lo, missing_hi)
    for idx in order[:missing]:
        board[idx] = "0"
    return {"puzzle": "".join(board), "solution": solution}


def zebra_row(seed: int, n: int = 4, n_clues: int = 6) -> dict | None:
    rng = random.Random(seed)
    names, pets = NAMES[:n], PETS[:n]
    index = _INDEX
    name_perm = list(names)
    pet_perm = list(pets)
    rng.shuffle(name_perm)
    rng.shuffle(pet_perm)
    name_pos = {x: i + 1 for i, x in enumerate(name_perm)}
    pet_pos = {x: i + 1 for i, x in enumerate(pet_perm)}
    from gen_zebra_puzzles import build_clues

    all_clues = build_clues(names, pets, name_pos, pet_pos)
    masks = [index.masks(c) for c in all_clues]
    order = list(range(len(all_clues)))
    rng.shuffle(order)
    # greedy drop while uniqueness holds, stop at the clue cap (pilot protocol)
    keep = list(range(len(all_clues)))
    for idx in order:
        if len(keep) <= n_clues:
            break
        trial = [j for j in keep if j != idx]
        if index.count_solutions([masks[j] for j in trial]) == 1:
            keep = trial
    if len(keep) != n_clues or index.count_solutions([masks[j] for j in keep]) != 1:
        return None
    active_clues = [all_clues[j] for j in keep]
    pairs = [[x, p] for x in names for p in pets if name_pos[x] == pet_pos[p]]
    by_pos = sorted(pairs, key=lambda np_: name_pos[np_[0]])
    return {
        "clues": [c[3] for c in active_clues],
        "names": names,
        "pets": pets,
        "solution_order": [x for x, _ in by_pos],
        "pets_order": [p for _, p in by_pos],
        "solution_pairs": pairs,
        "n_clues": len(active_clues),
        "n_entities": n,
        "types": sorted({c[0] for c in active_clues}),
    }


_INDEX = None
_FH = None


def _init_worker(n_entities: int):
    global _INDEX
    _INDEX = PuzzleIndex(NAMES[:n_entities], PETS[:n_entities])


def _worker(job):
    global _FH
    kind, seed, out_path, extra = job
    if kind == "sudoku":
        row = sudoku_row(seed, **extra)
    elif kind == "zebra":
        row = zebra_row(seed, **extra)
    elif kind == "chem_balance":
        import probe_chem_balance
        rng = random.Random(seed)
        row = probe_chem_balance.make_row(rng)
    else:
        import probe_dna_design
        rng = random.Random(seed)
        row = probe_dna_design.make_row(rng)
    if row is None:
        return 0
    if _FH is None:
        _FH = open(out_path, "a", buffering=1)
    _FH.write(json.dumps(row) + "\n")
    return 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["sudoku", "zebra", "chem_balance", "dna_design"], required=True)
    ap.add_argument("--n", type=int, default=520000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-entities", type=int, default=4)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    if out_path.exists():
        with out_path.open() as fh:
            done = sum(1 for line in fh if line.strip())
        print(f"resuming: {done} rows already present")

    # shard seed space so workers never collide
    def jobs():
        step = 1000000
        base = args.seed * step + done * 997
        for w in range(args.n):
            yield (args.kind, base + w * 97 + 13, str(out_path), {})

    made = 0
    with Pool(args.workers, initializer=_init_worker, initargs=(args.n_entities,)) as pool:
        for k in pool.imap_unordered(_worker, jobs(), chunksize=200):
            made += k
            if made % 50000 == 0 and made:
                print(f"{made}/{args.n}", flush=True)
    print(f"wrote {made} puzzles to {out_path}")


if __name__ == "__main__":
    main()
