"""Generate logic-grid ("zebra") puzzles with verified unique solutions (fast solver).

N friends sit in a row (positions 1..N); each owns exactly one of N pets
(two linked permutations: name->position, pet->position).  Clue kinds:
  E : "<Name> owns the <pet>."
  N : "<Name> does not own the <pet>."
  O : "The <pet1> owner sits somewhere before the <pet2> owner."
  I : "The <pet1> owner sits immediately before the <pet2> owner."

Solver: precompute, per clue, a bitmask over pet-permutation indices for every
name-permutation index; solution counting becomes popcounts of ANDed masks.

Output JSONL rows: {"clues": [...], "names": [...], "pets": [...],
"solution_order": [names by position], "pets_order": [pets by position],
"solution_pairs": [[name, pet], ...], "n_clues", "n_entities", "types"}
"""

from __future__ import annotations

import argparse
import json
import random
from itertools import permutations
from pathlib import Path

NAMES = ["Anna", "Ben", "Clara", "Dan", "Elena"]
PETS = ["cat", "dog", "fish", "hamster", "parrot"]
ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}


def clue_pred(kind, a, b):
    """Return lambda(name_pos, pet_pos) -> bool for a clue."""
    if kind == "E":
        return lambda np_, pp_, a=a, b=b: np_[a] == pp_[b]
    if kind == "N":
        return lambda np_, pp_, a=a, b=b: np_[a] != pp_[b]
    if kind == "O":
        return lambda np_, pp_, a=a, b=b: pp_[a] < pp_[b]
    if kind == "I":
        return lambda np_, pp_, a=a, b=b: pp_[a] + 1 == pp_[b]
    raise ValueError(kind)


def build_clues(names, pets, name_pos, pet_pos):
    """All (kind, a, b, text) facts consistent with the given solution."""
    clues = []
    for n in names:
        for p in pets:
            if name_pos[n] == pet_pos[p]:
                clues.append(("E", n, p, f"{n} owns the {p}."))
            else:
                clues.append(("N", n, p, f"{n} does not own the {p}."))
    for p in pets:
        for q in pets:
            if p == q:
                continue
            if pet_pos[p] + 1 == pet_pos[q]:
                clues.append(("I", p, q, f"The {p} owner sits immediately before the {q} owner."))
            elif pet_pos[p] < pet_pos[q]:
                clues.append(("O", p, q, f"The {p} owner sits somewhere before the {q} owner."))
    return clues


class PuzzleIndex:
    """Bitmask index over (name_perm, pet_perm) assignments for fast counting."""

    def __init__(self, names, pets):
        self.names, self.pets = names, pets
        self.name_perms = list(permutations(names))
        self.pet_perms = list(permutations(pets))
        self.nnp, self.npp = len(self.name_perms), len(self.pet_perms)
        self.name_pos_list = [{n_: i + 1 for i, n_ in enumerate(perm)} for perm in self.name_perms]
        self.pet_pos_list = [{p_: i + 1 for i, p_ in enumerate(perm)} for perm in self.pet_perms]

    def masks(self, clue):
        """Return list[nnp] of npp-bit masks for one (kind, a, b, text) clue."""
        kind, a, b, _ = clue
        pred = clue_pred(kind, a, b)
        out = []
        for np_ in self.name_pos_list:
            mask = 0
            for j, pp_ in enumerate(self.pet_pos_list):
                if pred(np_, pp_):
                    mask |= 1 << j
            out.append(mask)
        return out

    def count_solutions(self, mask_lists, limit=2):
        count = 0
        for i in range(self.nnp):
            acc = (1 << self.npp) - 1
            for masks in mask_lists:
                acc &= masks[i]
                if not acc:
                    break
            count += bin(acc).count("1")
            if count >= limit:
                return count
        return count


def make_puzzle(rng, index: PuzzleIndex, n, clue_min, clue_max):
    names, pets = index.names, index.pets
    for _ in range(300):
        name_perm = list(names)
        pet_perm = list(pets)
        rng.shuffle(name_perm)
        rng.shuffle(pet_perm)
        name_pos = {n_: i + 1 for i, n_ in enumerate(name_perm)}
        pet_pos = {p_: i + 1 for i, p_ in enumerate(pet_perm)}
        all_clues = build_clues(names, pets, name_pos, pet_pos)
        all_masks = [index.masks(c) for c in all_clues]
        order = list(range(len(all_clues)))
        rng.shuffle(order)
        active = list(order)
        for idx in order:
            if len(active) - 1 < clue_min:
                break
            trial = [j for j in active if j != idx]
            if index.count_solutions([all_masks[j] for j in trial]) == 1:
                active = trial
        if not (clue_min <= len(active) <= clue_max):
            continue
        masks = [all_masks[j] for j in active]
        if index.count_solutions(masks) != 1:
            continue
        pairs = [[n_, p_] for n_ in names for p_ in pets if name_pos[n_] == pet_pos[p_]]
        by_pos = sorted(pairs, key=lambda np_: name_pos[np_[0]])
        return {
            "clues": [all_clues[j][3] for j in active],
            "names": names,
            "pets": pets,
            "solution_order": [n_ for n_, _ in by_pos],
            "pets_order": [p_ for _, p_ in by_pos],
            "solution_pairs": pairs,
            "n_clues": len(active),
            "n_entities": n,
            "types": sorted({all_clues[j][0] for j in active}),
        }
    return None


def format_puzzle(row: dict, include_solution: bool = False) -> str:
    names = ", ".join(row["names"])
    pets = ", ".join(row["pets"])
    lines = [
        f"{row['n_entities']} friends - {names} - sit in a row and each own a different pet: {pets}.",
        "Clues:",
    ]
    lines += [f"{i}. {c}" for i, c in enumerate(row["clues"], 1)]
    lines.append("Deduce the seating order and each friend's pet.")
    lines.append("Solution:")
    if include_solution:
        lines.append("; ".join(
            f"{ORDINALS[i + 1]}: {n_} owns the {p_}"
            for i, (n_, p_) in enumerate(zip(row["solution_order"], row["pets_order"]))
        ))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=640)
    ap.add_argument("--n-entities", type=int, default=4)
    ap.add_argument("--clue-min", type=int, default=3)
    ap.add_argument("--clue-max", type=int, default=6)
    ap.add_argument("--out", default="out/probe_lm1b/zebra_puzzles_640.jsonl")
    ap.add_argument("--seed", type=int, default=20261123)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    index = PuzzleIndex(NAMES[:args.n_entities], PETS[:args.n_entities])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    made = 0
    attempts = 0
    with out_path.open("w") as fh:
        while made < args.n:
            attempts += 1
            row = make_puzzle(rng, index, args.n_entities, args.clue_min, args.clue_max)
            if row is None:
                continue
            fh.write(json.dumps(row) + "\n")
            made += 1
            if made % 100 == 0:
                print(f"{made}/{args.n} (attempts={attempts})", flush=True)
    print(f"wrote {made} puzzles to {out_path} after {attempts} attempts")


if __name__ == "__main__":
    main()
