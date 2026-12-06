#!/usr/bin/env python3
"""Generation-only streaming lm-eval wrapper for DiffAR HTTP servers."""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import lm_eval
import requests as req_lib
from lm_eval.evaluator_utils import (
    TaskOutput,
    consolidate_group_results,
    consolidate_results,
    get_task_list,
)
from lm_eval.models.openai_completions import LocalCompletionsAPI
from lm_eval.models.utils import Collator
from lm_eval.tasks import TaskManager, get_task_dict
from tenacity import retry, stop_after_attempt, wait_exponential


_stream_fp = None
_samples_fp = None
_sample_counter = 0
_stream_lock = threading.Lock()
_rr_urls: list[str] = []

_orig_model_call = LocalCompletionsAPI.model_call
_orig_taskoutput_init = TaskOutput.__init__


class _StreamingSamplesList(list):
    def __init__(self, task_name: str):
        super().__init__()
        self.task_name = task_name

    def append(self, item):
        record = dict(item)
        record["task"] = self.task_name
        super().append(record)
        if _samples_fp is not None:
            _samples_fp.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            _samples_fp.flush()


def _patched_taskoutput_init(self, *args, **kwargs):
    _orig_taskoutput_init(self, *args, **kwargs)
    if self.task_name and not self.is_group:
        self.logged_samples = _StreamingSamplesList(self.task_name)
    else:
        self.logged_samples = []


TaskOutput.__init__ = _patched_taskoutput_init


def _logged_model_call(self, messages, *, generate=True, gen_kwargs=None, **kwargs):
    if not generate:
        raise RuntimeError(
            "eval_streaming_diffar.py only supports generate_until tasks. "
            "Use runner=diffar_inprocess for DiffAR loglikelihood tasks."
        )

    result = _orig_model_call(self, messages, generate=generate, gen_kwargs=gen_kwargs, **kwargs)
    _log_generate_batch(result, messages if isinstance(messages, list) else [messages])
    return result


LocalCompletionsAPI.model_call = _logged_model_call


def _iter_leaf_tasks(task_dict):
    for task_name, task_obj in task_dict.items():
        if isinstance(task_obj, dict):
            yield from _iter_leaf_tasks(task_obj)
            continue
        if not task_obj:
            continue
        actual_task = task_obj[1] if isinstance(task_obj, tuple) else task_obj
        actual_name = getattr(actual_task, "task_name", task_name)
        yield actual_name, actual_task


def _target_doc_ids_by_task(task_dict, limit):
    targets = {}
    for task_name, task in _iter_leaf_tasks(task_dict):
        total_docs = len(task.eval_docs)
        upper = total_docs if limit is None else min(total_docs, int(limit))
        targets[task_name] = set(range(upper))
    return targets


def _sample_key(sample):
    return (
        sample.get("task"),
        int(sample.get("doc_id")),
        sample.get("filter", "none"),
    )


def _load_existing_samples(samples_path: Path, allowed_doc_ids):
    merged = {}
    if not samples_path.exists():
        return []

    with samples_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"[eval_streaming_diffar] Skip malformed samples.jsonl line {line_no}")
                continue
            task_name = record.get("task")
            if task_name not in allowed_doc_ids:
                continue
            try:
                doc_id = int(record["doc_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if doc_id not in allowed_doc_ids[task_name]:
                continue
            record["doc_id"] = doc_id
            merged[_sample_key(record)] = record

    return sorted(
        merged.values(),
        key=lambda item: (item["task"], item["doc_id"], str(item.get("filter", "none"))),
    )


def _write_samples(samples_path: Path, samples):
    with samples_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False, default=str) + "\n")


def _metric_names_for_sample(sample, task_output):
    metric_names = sample.get("metrics")
    if metric_names:
        return metric_names
    return [metric for metric in task_output.task.aggregation() if metric in sample]


def _build_results_from_samples(task_dict, samples, bootstrap_iters=100000):
    eval_tasks = get_task_list(task_dict)
    outputs_by_name = {
        task_output.task_name: task_output
        for task_output in eval_tasks
        if not task_output.is_group
    }

    for sample in samples:
        task_name = sample.get("task")
        task_output = outputs_by_name.get(task_name)
        if task_output is None:
            continue
        task_output.logged_samples.append(sample)
        filter_key = sample.get("filter", "none")
        for metric in _metric_names_for_sample(sample, task_output):
            if metric in sample:
                task_output.sample_metrics[(metric, filter_key)].append(sample[metric])

    for task_output in outputs_by_name.values():
        if task_output.sample_metrics:
            task_output.calculate_aggregate_metric(bootstrap_iters=bootstrap_iters)

    results, _samples, _configs, versions, _num_fewshot, _higher_is_better = consolidate_results(eval_tasks)
    if results:
        results, versions, _show_group_table, _ = consolidate_group_results(results, versions, task_dict)
    return dict(results)


def _count_existing_stream_entries(stream_path: Path) -> int:
    if not stream_path.exists():
        return 0
    with stream_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _append_stream_status(status_type: str, **payload) -> None:
    global _sample_counter
    if _stream_fp is None:
        return
    _sample_counter += 1
    entry = {
        "id": _sample_counter,
        "time": time.strftime("%H:%M:%S"),
        "type": status_type,
    }
    entry.update(payload)
    _stream_fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
    _stream_fp.flush()


def _post_to_server(model, url, messages, gen_kwargs):
    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=0.5, min=1, max=10), reraise=True)
    def _call():
        payload = model._create_payload(
            model.create_message(messages),
            generate=True,
            gen_kwargs=copy.deepcopy(gen_kwargs) if gen_kwargs else None,
            seed=model._seed,
            eos=model.eos_string,
        )
        resp = req_lib.post(url, json=payload, headers=model.header, verify=model.verify_certificate)
        resp.raise_for_status()
        return resp.json()

    return _call()


def _log_generate_batch(outputs, contexts) -> None:
    global _sample_counter
    with _stream_lock:
        if _stream_fp is None:
            return
        choices = []
        if isinstance(outputs, dict) and "choices" in outputs:
            choices = outputs["choices"]
        elif isinstance(outputs, list):
            for item in outputs:
                if isinstance(item, dict) and "choices" in item:
                    choices.extend(item["choices"])
        for i, ctx in enumerate(contexts):
            _sample_counter += 1
            _stream_fp.write(
                json.dumps(
                    {
                        "id": _sample_counter,
                        "time": time.strftime("%H:%M:%S"),
                        "type": "generate",
                        "input": str(ctx)[-800:],
                        "output": choices[i].get("text", "")[:500] if i < len(choices) else "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        _stream_fp.flush()


def _concurrent_generate_until(self, requests_list, disable_tqdm=False):
    from tqdm import tqdm

    reqs, all_gk = zip(*(req.args for req in requests_list))
    prepared = list(zip(reqs, all_gk, [None] * len(reqs)))
    re_ord = Collator(prepared, sort_fn=lambda x: -len(x[0]), group_by="gen_kwargs")
    all_chunks = list(re_ord.get_batched(n=self._batch_size, batch_fn=None))

    total_items = sum(len(chunk) for chunk in all_chunks)
    pbar = tqdm(desc="Requesting DiffAR servers", total=total_items, disable=disable_tqdm)
    results_by_idx = {}

    for grp_start in range(0, len(all_chunks), len(_rr_urls)):
        grp = all_chunks[grp_start : grp_start + len(_rr_urls)]
        with ThreadPoolExecutor(max_workers=len(grp)) as pool:
            futs = {}
            for i, chunk in enumerate(grp):
                contexts, gk_list, _ = zip(*chunk)
                url = _rr_urls[i % len(_rr_urls)]
                fut = pool.submit(_post_to_server, self, url, list(contexts), gk_list[0])
                futs[fut] = (grp_start + i, contexts, gk_list[0])

            for fut in as_completed(futs):
                idx, contexts, gk = futs[fut]
                outputs = fut.result()
                chunk_res = []
                for gen_text, ctx in zip(self.parse_generations(outputs=outputs, contexts=contexts), contexts):
                    text = gen_text if gen_text is not None else ""
                    chunk_res.append(text)
                    if gen_text is not None and ctx is not None:
                        self.cache_hook.add_partial("generate_until", (ctx, gk), gen_text)
                    pbar.update(1)
                _log_generate_batch(outputs, contexts)
                results_by_idx[idx] = chunk_res

    pbar.close()
    res = []
    for idx in range(len(all_chunks)):
        res.extend(results_by_idx[idx])
    return re_ord.get_original(res)


def _parse_limit(raw: str | None):
    if raw is None or str(raw).lower() in {"", "none", "null"}:
        return None
    return int(raw)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_fewshot", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--base_url", default="http://127.0.0.1:5016/completions")
    parser.add_argument("--num_servers", type=int, default=1)
    parser.add_argument("--tokenizer", default="deepseek-ai/DeepSeek-V3")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", default=None)
    parser.add_argument("--gen_kwargs", default=None)
    args = parser.parse_args()

    if args.num_servers < 1:
        raise ValueError("--num_servers must be positive")

    global _rr_urls
    parsed = urlparse(args.base_url)
    if parsed.port is None:
        raise ValueError("--base_url must include a port")
    for i in range(args.num_servers):
        _rr_urls.append(urlunparse(parsed._replace(netloc=f"{parsed.hostname}:{parsed.port + i}")))
    LocalCompletionsAPI.generate_until = _concurrent_generate_until
    LocalCompletionsAPI._loglikelihood_tokens = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("eval_streaming_diffar.py does not support loglikelihood requests")
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stream_path = output_dir / "stream.jsonl"
    samples_path = output_dir / "samples.jsonl"
    result_path = output_dir / "results.json"

    task_manager = TaskManager()
    task_dict = get_task_dict([args.task], task_manager)
    limit = _parse_limit(args.limit)
    target_doc_ids = _target_doc_ids_by_task(task_dict, limit)
    existing_samples = _load_existing_samples(samples_path, target_doc_ids)

    completed_doc_ids = collections.defaultdict(set)
    for sample in existing_samples:
        completed_doc_ids[sample["task"]].add(sample["doc_id"])

    remaining_samples = {}
    total_expected = 0
    total_completed = 0
    for task_name, target_ids in target_doc_ids.items():
        remaining = sorted(target_ids - completed_doc_ids[task_name])
        remaining_samples[task_name] = remaining
        total_expected += len(target_ids)
        total_completed += len(target_ids) - len(remaining)

    gen_kwargs = json.loads(args.gen_kwargs) if args.gen_kwargs and args.gen_kwargs != "{}" else None
    print(f"[eval_streaming_diffar] Task: {args.task}, {args.num_fewshot}-shot, bs={args.batch_size}")
    print(f"[eval_streaming_diffar] Servers: {', '.join(_rr_urls)}")
    print(f"[eval_streaming_diffar] Resume state: {total_completed}/{total_expected} samples already finished")

    model_args = (
        f"model={args.tokenizer},"
        f"base_url={args.base_url},"
        "num_concurrent=1,"
        "max_retries=5,"
        "tokenized_requests=False,"
        "max_length=4096"
    )

    remaining_total = sum(len(doc_ids) for doc_ids in remaining_samples.values())
    elapsed = 0.0
    global _stream_fp, _samples_fp, _sample_counter
    _sample_counter = _count_existing_stream_entries(stream_path)

    if remaining_total > 0:
        _stream_fp = stream_path.open("a", encoding="utf-8")
        _samples_fp = samples_path.open("a", encoding="utf-8")
        _append_stream_status(
            "resume_start",
            task=args.task,
            completed_samples=total_completed,
            total_samples=total_expected,
            remaining_samples=remaining_total,
        )
        t0 = time.time()
        try:
            lm_eval.simple_evaluate(
                model="local-completions",
                model_args=model_args,
                tasks=[args.task],
                num_fewshot=args.num_fewshot,
                batch_size=args.batch_size,
                gen_kwargs=gen_kwargs,
                log_samples=True,
                limit=None,
                samples={task_name: doc_ids for task_name, doc_ids in remaining_samples.items() if doc_ids},
                confirm_run_unsafe_code=os.environ.get("HF_ALLOW_CODE_EVAL") == "1",
            )
        finally:
            elapsed = time.time() - t0
            if _samples_fp is not None:
                _samples_fp.close()
                _samples_fp = None
            if _stream_fp is not None:
                _append_stream_status("resume_stop", task=args.task, elapsed_sec=round(elapsed, 2))
                _stream_fp.close()
                _stream_fp = None

    all_samples = _load_existing_samples(samples_path, target_doc_ids)
    _write_samples(samples_path, all_samples)
    results = _build_results_from_samples(task_dict, all_samples)
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)

    if remaining_total == 0:
        print(f"[eval_streaming_diffar] {args.task} already complete, skipped model calls")
    else:
        print(f"[eval_streaming_diffar] {args.task} completed in {elapsed:.0f}s")
    print(f"[eval_streaming_diffar] Results: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
