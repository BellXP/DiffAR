#!/usr/bin/env python3
"""Load DiffAR evaluation task registry and subset YAML files."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path


def _parse_scalar(raw: str):
    raw = raw.strip()
    if raw == "":
        return {}
    if raw in {"{}", "[]"} or raw.startswith("[") or raw.startswith("{"):
        return ast.literal_eval(raw)
    if raw.lower() in {"true", "false"}:
        return raw.lower() == "true"
    try:
        return int(raw)
    except ValueError:
        return raw.strip("'\"")


def load_registry(path: Path) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    current_task: str | None = None
    current_nested: str | None = None

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if stripped == "tasks:":
            continue
        if indent == 2 and stripped.endswith(":"):
            current_task = stripped[:-1]
            current_nested = None
            tasks[current_task] = {}
            continue
        if current_task is None:
            raise ValueError(f"{path}:{line_no}: expected task name before {stripped!r}")
        if indent == 4:
            key, sep, value = stripped.partition(":")
            if not sep:
                raise ValueError(f"{path}:{line_no}: expected key: value")
            key = key.strip()
            value = value.strip()
            if value == "":
                current_nested = key
                tasks[current_task][key] = {}
            else:
                current_nested = None
                tasks[current_task][key] = _parse_scalar(value)
            continue
        if indent == 6 and current_nested:
            key, sep, value = stripped.partition(":")
            if not sep:
                raise ValueError(f"{path}:{line_no}: expected nested key: value")
            tasks[current_task][current_nested][key.strip()] = _parse_scalar(value)
            continue
        raise ValueError(f"{path}:{line_no}: unsupported YAML shape: {line!r}")

    return tasks


def load_subset(path: Path) -> list[dict]:
    entries: list[dict] = []
    current: dict | None = None
    in_tasks = False

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and stripped == "tasks:":
            in_tasks = True
            continue
        if not in_tasks:
            continue
        if indent == 2 and stripped.startswith("- "):
            if current:
                entries.append(current)
            current = {}
            payload = stripped[2:]
            key, sep, value = payload.partition(":")
            if not sep:
                raise ValueError(f"{path}:{line_no}: expected - key: value")
            current[key.strip()] = _parse_scalar(value)
            continue
        if indent == 4 and current is not None:
            key, sep, value = stripped.partition(":")
            if not sep:
                raise ValueError(f"{path}:{line_no}: expected key: value")
            current[key.strip()] = _parse_scalar(value)
            continue
        raise ValueError(f"{path}:{line_no}: unsupported YAML shape: {line!r}")

    if current:
        entries.append(current)
    return entries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--subset", action="append", required=True, type=Path)
    parser.add_argument("--tasks", default="")
    args = parser.parse_args()

    registry = load_registry(args.registry)
    requested = [item.strip() for item in args.tasks.split(",") if item.strip()]
    requested_set = set(requested)

    seen: set[str] = set()
    ordered_entries: list[dict] = []
    for subset_path in args.subset:
        for entry in load_subset(subset_path):
            task_name = str(entry.get("task", "")).strip()
            if not task_name:
                raise ValueError(f"{subset_path}: subset entry missing task")
            if requested and task_name not in requested_set:
                continue
            if task_name in seen:
                continue
            seen.add(task_name)
            ordered_entries.append(entry)

    missing = [task for task in requested if task not in seen]
    if missing:
        raise ValueError(f"Requested task(s) not present in selected subset(s): {', '.join(missing)}")

    for entry in ordered_entries:
        task_name = str(entry["task"])
        if task_name not in registry:
            raise ValueError(f"Task {task_name!r} is not defined in {args.registry}")
        task_cfg = registry[task_name]
        if not bool(task_cfg.get("enabled", True)):
            continue
        fewshot = int(entry.get("num_fewshot", task_cfg.get("num_fewshot", 0)))
        batch_size = int(entry.get("batch_size", task_cfg.get("batch_size", 1)))
        runner = str(entry.get("runner", task_cfg.get("runner", "diffar_inprocess")))
        request_type = str(entry.get("request_type", task_cfg.get("request_type", "loglikelihood")))
        gen_kwargs = entry.get("gen_kwargs", task_cfg.get("gen_kwargs", {}))
        display_name = str(entry.get("display_name", task_cfg.get("display_name", task_name)))
        metric = str(entry.get("metric", task_cfg.get("metric", "")))
        gen_json = json.dumps(gen_kwargs, separators=(",", ":"), ensure_ascii=False)
        print(
            "\t".join(
                [
                    task_name,
                    str(fewshot),
                    str(batch_size),
                    runner,
                    request_type,
                    gen_json,
                    display_name,
                    metric,
                ]
            )
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"load_tasks.py: ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
