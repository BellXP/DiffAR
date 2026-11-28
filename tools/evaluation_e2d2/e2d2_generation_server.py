#!/usr/bin/env python3
"""Minimal OpenAI-style completions server for E2D2 generation tasks."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch


# <repo>/tools/evaluation_e2d2/<this file>: fall back to the checkout that holds this file.
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[2]).resolve()
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lm_eval_megatron import MegatronLMEvalModel, _add_eval_args, _build_model  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer  # noqa: E402
from megatron.training import get_args, print_rank_0  # noqa: E402
from megatron.training.initialize import initialize_megatron  # noqa: E402


def add_server_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = _add_eval_args(parser)
    group = parser.add_argument_group("E2D2 generation server")
    group.add_argument("--port", type=int, default=5016)
    group.add_argument("--host", type=str, default="0.0.0.0")
    group.add_argument("--server-batch-size", type=int, default=1)
    return parser


def _payload_prompts(payload: dict) -> list[str]:
    if "prompt" in payload:
        prompt = payload["prompt"]
        if isinstance(prompt, list):
            return [str(item) for item in prompt]
        return [str(prompt)]

    messages = payload.get("messages")
    if isinstance(messages, list):
        text_parts = []
        for message in messages:
            if isinstance(message, dict):
                text_parts.append(str(message.get("content", "")))
            else:
                text_parts.append(str(message))
        return ["\n".join(text_parts)]

    return [""]


def _gen_kwargs(payload: dict) -> dict:
    kwargs = {}
    if "max_tokens" in payload:
        kwargs["max_tokens"] = payload["max_tokens"]
    if "max_gen_toks" in payload:
        kwargs["max_gen_toks"] = payload["max_gen_toks"]
    if "temperature" in payload:
        kwargs["temperature"] = payload["temperature"]
    if "top_p" in payload:
        kwargs["top_p"] = payload["top_p"]
    if "top_k" in payload:
        kwargs["top_k"] = payload["top_k"]
    if "stop" in payload:
        kwargs["until"] = payload["stop"]
    if "until" in payload:
        kwargs["until"] = payload["until"]
    return kwargs


def make_handler(lm: MegatronLMEvalModel, model_lock: threading.Lock):
    class E2D2Handler(BaseHTTPRequestHandler):
        server_version = "E2D2GenerationServer/0.1"

        def do_GET(self):  # noqa: N802
            if self.path in {"/", "/health"}:
                self._write_json({"status": "ok"})
                return
            self.send_error(404)

        def do_POST(self):  # noqa: N802
            if self.path != "/completions":
                self.send_error(404)
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(content_length) or b"{}")
                prompts = _payload_prompts(payload)
                gen_kwargs = _gen_kwargs(payload)
                choices = []
                with model_lock:
                    for index, prompt in enumerate(prompts):
                        text = lm._generate_text(prompt, gen_kwargs)
                        choices.append(
                            {
                                "index": index,
                                "text": text,
                                "finish_reason": "stop",
                            }
                        )
                self._write_json({"choices": choices})
            except Exception as exc:  # pragma: no cover - server-side diagnostic path
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))

        def log_message(self, fmt, *args):
            print_rank_0("[e2d2-server] " + fmt % args)

        def _write_json(self, payload: dict) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return E2D2Handler


@torch.inference_mode()
def main() -> int:
    initialize_megatron(
        extra_args_provider=add_server_args,
        args_defaults={
            "tokenizer_type": "GPT2BPETokenizer",
            "no_load_rng": True,
            "no_load_optim": True,
            "exit_on_missing_checkpoint": True,
        },
    )
    args = get_args()
    if args.eval_architecture != "e2d2":
        raise ValueError("e2d2_generation_server.py requires --eval-architecture e2d2")
    if args.pipeline_model_parallel_size > 1 or args.context_parallel_size > 1:
        raise ValueError("E2D2 generation server currently expects PP=1 and CP=1")
    if parallel_state.get_data_parallel_world_size() > 1:
        raise ValueError("Launch one E2D2 generation server per GPU instead of using DP inside a server")
    args.num_layers = int(args.encoder_num_layers or args.num_layers) + int(
        args.decoder_num_layers or args.num_layers
    )

    tokenizer = build_tokenizer(args)
    model = _build_model("e2d2")
    lm = MegatronLMEvalModel(
        model=model,
        tokenizer=tokenizer,
        architecture="e2d2",
        batch_size=int(args.server_batch_size),
        data_parallel_eval=False,
    )

    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(lm, threading.Lock()))
    print_rank_0(f"E2D2 generation server listening on {args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
