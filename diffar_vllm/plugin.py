"""Zero-patch vLLM 0.21.0 plugin registration and runner/worker/scheduler hooks for DiffAR v1.2."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from .config import get_coalesce_hold_steps

logger = logging.getLogger(__name__)
_REGISTERED = False
_HOOKS_INSTALLED = False

DIFFAR_ARCH_NAME = "DiffARQwen3ForCausalLM"


UNSUPPORTED_REQ_MSG = (
    "DiffAR vLLM plugin does not support prompt_logprobs / prompt_embeds yet"
)


def _is_diffar_vllm_config(vcfg: Any) -> bool:
    mcfg = getattr(vcfg, "model_config", None) if vcfg is not None else None
    if mcfg is None:
        return False
    arch = getattr(mcfg, "architecture", None)
    if arch == DIFFAR_ARCH_NAME:
        return True
    archs = getattr(mcfg, "architectures", None) or ()
    return DIFFAR_ARCH_NAME in archs


def _is_diffar_scheduler(sched: Any) -> bool:
    return _is_diffar_vllm_config(getattr(sched, "vllm_config", None))


def _validate_diffar_request(
    *,
    sampling_params: Any = None,
    prompt_embeds: Any = None,
) -> None:
    if prompt_embeds is not None:
        raise ValueError(UNSUPPORTED_REQ_MSG)
    if sampling_params is not None and getattr(sampling_params, "prompt_logprobs", None) is not None:
        raise ValueError(UNSUPPORTED_REQ_MSG)


def is_diffar_block_boundary_request(req: Any, block_size: int = 16) -> bool:
    """Exact scheduler-side predicate matching runner's ``st.offset == S`` block commit."""
    return (
        req.num_computed_tokens > 0
        and req.num_tokens > req.num_computed_tokens
        and (req.num_tokens % block_size) == 0
    )


def install_diffar_runner_hooks() -> None:
    """Install zero-patch hooks on vLLM 0.21.0 GPUModelRunner, Worker & Scheduler (idempotent)."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
    from vllm.v1.worker.gpu_model_runner import ExecuteModelState, GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    from .runner import get_or_create_ctrl, is_diffar_runner

    orig_use_uniform = GPUModelRunner.use_uniform_kv_cache
    orig_init_kv = GPUModelRunner.initialize_kv_cache_tensors
    orig_update_states = GPUModelRunner._update_states
    orig_execute_model = GPUModelRunner.execute_model
    orig_bookkeeping_sync = GPUModelRunner._bookkeeping_sync
    orig_capture_model = GPUModelRunner.capture_model
    orig_worker_compile_warmup = Worker.compile_or_warm_up_model
    orig_schedule = Scheduler.schedule
    orig_update_from_output = Scheduler.update_from_output
    orig_add_request = Scheduler.add_request
    orig_process_inputs = InputProcessor.process_inputs

    def _fast_is_diffar_runner(runner: Any) -> bool:
        """P0-4: Cache runner._is_diffar_runner bool once model is attached."""
        cached = getattr(runner, "_is_diffar_runner", None)
        if cached is not None:
            return bool(cached)
        res = is_diffar_runner(runner)
        if getattr(runner, "model", None) is not None:
            try:
                runner._is_diffar_runner = res
            except Exception:
                pass
        return res

    def _get_dummy_hidden(runner: Any, num_reqs: int, dtype: torch.dtype) -> torch.Tensor:
        """P0-4: Persistent reusable dummy_hidden tensor avoiding per-step torch.empty."""
        buf = getattr(runner, "_diffar_dummy_hidden", None)
        if (
            buf is None
            or buf.shape[0] < num_reqs
            or buf.dtype != dtype
            or buf.device != runner.device
        ):
            cap = max(num_reqs, int(getattr(runner, "max_num_reqs", num_reqs)), 1)
            buf = torch.empty((cap, 1), dtype=dtype, device=runner.device)
            try:
                runner._diffar_dummy_hidden = buf
            except Exception:
                return buf[:num_reqs]
        return buf[:num_reqs]

    def _use_uniform_kv_cache(*args: Any, **kwargs: Any) -> bool:
        if args and (
            isinstance(args[0], GPUModelRunner)
            or hasattr(args[0], "get_model")
            or hasattr(args[0], "vllm_config")
        ):
            runner = args[0]
            if _fast_is_diffar_runner(runner):
                return False
            return orig_use_uniform(*args[1:], **kwargs)
        return orig_use_uniform(*args, **kwargs)

    def _initialize_kv_cache_tensors(self, kv_cache_config, kernel_block_sizes):
        kv_caches = orig_init_kv(self, kv_cache_config, kernel_block_sizes)
        if _fast_is_diffar_runner(self):
            get_or_create_ctrl(self).on_kv_cache_initialized(kv_caches, kernel_block_sizes)
        elif os.environ.get("DIFFAR_ADAPTER_PATH", "").strip():
            logger.warning(
                "[diffar_vllm] DIFFAR_ADAPTER_PATH=%s is set, but stock model was loaded "
                'instead of %s because --hf-overrides \'{"architectures":["%s"]}\' was omitted.',
                os.environ.get("DIFFAR_ADAPTER_PATH"),
                DIFFAR_ARCH_NAME,
                DIFFAR_ARCH_NAME,
            )
        return kv_caches

    def _update_states(self, scheduler_output):
        deferred = orig_update_states(self, scheduler_output)
        if _fast_is_diffar_runner(self):
            for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
                if (
                    getattr(new_req, "prompt_embeds", None) is not None
                    or getattr(new_req, "prompt_token_ids", None) is None
                ):
                    raise ValueError(UNSUPPORTED_REQ_MSG)
            npl = getattr(self, "num_prompt_logprobs", None)
            if npl:
                logger.warning(
                    "[diffar_vllm] Dropping unsupported prompt_logprobs for %d request(s) "
                    "to prevent EngineCore crash: %s",
                    len(npl),
                    list(npl.keys()),
                )
                npl.clear()
            get_or_create_ctrl(self).sync_states_after_update(scheduler_output)
        return deferred

    @torch.inference_mode()
    def _execute_model(self, scheduler_output, intermediate_tensors=None):
        if not _fast_is_diffar_runner(self):
            return orig_execute_model(self, scheduler_output, intermediate_tensors)

        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() must be called after execute_model() returns None."
            )

        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        with self.synchronize_input_prep():
            deferred_fn = self._update_states(scheduler_output)
            if not num_scheduled_tokens:
                return EMPTY_MODEL_RUNNER_OUTPUT

        ctrl = get_or_create_ctrl(self)
        logits = ctrl.execute_diffar_step(scheduler_output)
        num_reqs = self.input_batch.num_reqs
        dummy_hidden = _get_dummy_hidden(self, num_reqs, logits.dtype)

        self.execute_model_state = ExecuteModelState(
            scheduler_output, logits, None, None, dummy_hidden, dummy_hidden, None, None, None, {}
        )
        self.kv_connector_output = None
        if deferred_fn:
            deferred_fn()
        return None

    def _bookkeeping_sync(
        self, scheduler_output, sampler_output, logits, hidden_states, num_scheduled_tokens
    ):
        res = orig_bookkeeping_sync(
            self, scheduler_output, sampler_output, logits, hidden_states, num_scheduled_tokens
        )
        if _fast_is_diffar_runner(self):
            get_or_create_ctrl(self).on_tokens_sampled(res[4], res[2])
        return res

    def _capture_model(self) -> int:
        if not _fast_is_diffar_runner(self):
            return orig_capture_model(self)
        return get_or_create_ctrl(self).capture_decode_5l_cudagraphs()

    def _worker_compile_or_warm_up_model(self):
        if _fast_is_diffar_runner(self.model_runner):
            get_or_create_ctrl(self.model_runner).capture_decode_5l_cudagraphs()
        return orig_worker_compile_warmup(self)

    def _diffar_schedule(self):
        if not _is_diffar_scheduler(self):
            return orig_schedule(self)

        vcfg = getattr(self, "vllm_config", None)
        add_cfg = getattr(vcfg, "additional_config", None) if vcfg is not None else None
        hold_steps = get_coalesce_hold_steps(add_cfg if isinstance(add_cfg, dict) else None)
        if hold_steps <= 0 or not self.running:
            return orig_schedule(self)

        pause_state = getattr(self, "_pause_state", None)
        if pause_state is not None and getattr(pause_state, "name", "UNPAUSED") != "UNPAUSED":
            return orig_schedule(self)

        hold_age: dict[str, int] = getattr(self, "_diffar_hold_age", None)
        if hold_age is None:
            hold_age = {}
            self._diffar_hold_age = hold_age
        stats: dict[str, int] = getattr(self, "_diffar_coalesce_stats", None)
        if stats is None:
            stats = {"steps": 0, "hold_steps": 0, "held_req_steps": 0}
            self._diffar_coalesce_stats = stats
        stats["steps"] += 1

        block_size = int(getattr(self, "block_size", 16))
        boundary = []
        non_boundary = []
        for req in self.running:
            if is_diffar_block_boundary_request(req, block_size):
                boundary.append(req)
            else:
                non_boundary.append(req)

        n_run = len(self.running)
        min_coalesce = max(8, n_run // 4)
        should_hold = (
            0 < len(boundary) < min_coalesce
            and len(non_boundary) > 0
            and max(hold_age.get(r.request_id, 0) for r in boundary) < hold_steps
            and self.kv_cache_manager.block_pool.get_num_free_blocks() >= n_run * 2
        )

        if should_hold:
            held = boundary
            orig_max = self.max_num_running_reqs
            self.running = non_boundary
            self.max_num_running_reqs = max(len(non_boundary), orig_max - len(held))
            try:
                out = orig_schedule(self)
            finally:
                self.max_num_running_reqs = orig_max
                self.running = held + self.running
            stats["hold_steps"] += 1
            stats["held_req_steps"] += len(held)
            for r in held:
                hold_age[r.request_id] = hold_age.get(r.request_id, 0) + 1
        else:
            out = orig_schedule(self)

        for rid in out.num_scheduled_tokens:
            hold_age.pop(rid, None)
        active_ids = {r.request_id for r in self.running}
        for stale in [rid for rid in hold_age if rid not in active_ids]:
            hold_age.pop(stale, None)
        return out

    def _diffar_update_from_output(self, scheduler_output, model_runner_output):
        """P0-5: Decrement num_computed_tokens for held decode reqs masked via discard_request_mask."""
        if _is_diffar_scheduler(self):
            sampled = getattr(model_runner_output, "sampled_token_ids", None)
            req_id_to_idx = getattr(model_runner_output, "req_id_to_index", None)
            if sampled and req_id_to_idx:
                reqs = self.requests
                for req_id, n_sched in scheduler_output.num_scheduled_tokens.items():
                    if n_sched != 1:
                        continue
                    request = reqs.get(req_id)
                    if request is None or request.is_finished():
                        continue
                    ridx = req_id_to_idx.get(req_id)
                    if ridx is not None and not sampled[ridx]:
                        if request.num_computed_tokens > 0 and request.num_computed_tokens >= request.num_tokens:
                            request.num_computed_tokens -= 1
        return orig_update_from_output(self, scheduler_output, model_runner_output)

    def _diffar_add_request(self, request):
        if _is_diffar_scheduler(self):
            _validate_diffar_request(
                sampling_params=getattr(request, "sampling_params", None),
                prompt_embeds=getattr(request, "prompt_embeds", None),
            )
        return orig_add_request(self, request)

    def _diffar_process_inputs(self, *args, **kwargs):
        if _is_diffar_vllm_config(getattr(self, "vllm_config", None)):
            params = kwargs.get("params") if "params" in kwargs else (args[2] if len(args) > 2 else None)
            _validate_diffar_request(sampling_params=params)
        req = orig_process_inputs(self, *args, **kwargs)
        if _is_diffar_vllm_config(getattr(self, "vllm_config", None)):
            _validate_diffar_request(
                sampling_params=getattr(req, "sampling_params", None),
                prompt_embeds=getattr(req, "prompt_embeds", None),
            )
        return req

    GPUModelRunner.use_uniform_kv_cache = _use_uniform_kv_cache  # type: ignore[method-assign]
    GPUModelRunner.initialize_kv_cache_tensors = _initialize_kv_cache_tensors  # type: ignore[method-assign]
    GPUModelRunner._update_states = _update_states  # type: ignore[method-assign]
    GPUModelRunner.execute_model = _execute_model  # type: ignore[method-assign]
    GPUModelRunner._bookkeeping_sync = _bookkeeping_sync  # type: ignore[method-assign]
    GPUModelRunner.capture_model = _capture_model  # type: ignore[method-assign]
    Worker.compile_or_warm_up_model = _worker_compile_or_warm_up_model  # type: ignore[method-assign]
    Scheduler.schedule = _diffar_schedule  # type: ignore[method-assign]
    Scheduler.update_from_output = _diffar_update_from_output  # type: ignore[method-assign]
    Scheduler.add_request = _diffar_add_request  # type: ignore[method-assign]
    InputProcessor.process_inputs = _diffar_process_inputs  # type: ignore[method-assign]
    _HOOKS_INSTALLED = True
    logger.info("[diffar_vllm] Installed zero-patch GPUModelRunner, Worker & Scheduler hooks for DiffAR v1.2.")


def register() -> None:
    """Register DiffARQwen3ForCausalLM and zero-patch vLLM hooks with vLLM 0.21.0."""
    global _REGISTERED
    if _REGISTERED:
        return

    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(
        DIFFAR_ARCH_NAME,
        "diffar_vllm.model:DiffARQwen3ForCausalLM",
    )
    install_diffar_runner_hooks()
    _REGISTERED = True
    logger.info("[diffar_vllm] Registered DiffARQwen3ForCausalLM plugin.")
