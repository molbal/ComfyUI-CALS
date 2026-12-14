from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator, Mapping

from tqdm import tqdm

from ..config import CalsConfig
from ..errors import CalsUnavailableError
from ..lifecycle import QueueTicket
from ..runtime import LlamaRuntime
from .metrics import MetricsRegistry
from .native_tools import (
    native_tool_messages,
    transform_native_tool_response,
    transform_native_tool_stream,
)
from .protocol import ChatCompletionRequest, CompletionRequest, validate_active_tool_limits


logger = logging.getLogger("cals.api.service")


class GenerationProgress:
    def __init__(self, runtime: Any, alias: str, max_tokens: int) -> None:
        self.runtime = runtime
        self.prompt_bar = tqdm(
            desc=f"CALS {alias} prompt processing",
            unit="tok",
            dynamic_ncols=True,
            leave=True,
        )
        self.generation_bar = tqdm(
            total=max_tokens,
            desc=f"CALS {alias} text generation",
            unit="tok",
            dynamic_ncols=True,
            leave=True,
        )
        self.generated_tokens = 0
        self.runtime.reset_performance()

    def update(self) -> None:
        performance = self.runtime.performance()
        if performance.prompt_tokens == 0 and performance.generated_tokens == 0:
            return
        if performance.prompt_tokens > self.prompt_bar.n:
            self.prompt_bar.total = performance.prompt_tokens
            self.prompt_bar.update(performance.prompt_tokens - self.prompt_bar.n)
        self.prompt_bar.set_postfix_str(f"{performance.prompt_tokens_per_second:.2f} tok/s")
        delta = performance.generated_tokens - self.generated_tokens
        if delta > 0:
            self.generation_bar.update(delta)
            self.generated_tokens = performance.generated_tokens
        self.generation_bar.set_postfix_str(f"{performance.generation_tokens_per_second:.2f} tok/s")

    def close(self) -> None:
        self.update()
        self.prompt_bar.close()
        self.generation_bar.close()


class OpenAIService:
    def __init__(
        self,
        config: CalsConfig | None,
        paths: Mapping[str, Path] | None,
        manager: Any | None,
        startup_error: Exception | None = None,
    ) -> None:
        self.config = config
        self.paths = dict(paths or {})
        self.manager = manager
        self.startup_error = startup_error
        self.metrics = MetricsRegistry()

    @property
    def healthy(self) -> bool:
        return self.startup_error is None and self.config is not None and self.manager is not None

    def require_ready(self) -> None:
        if not self.healthy:
            detail = str(self.startup_error or "CALS did not initialize.")
            raise CalsUnavailableError(detail)

    def resolve_alias(self, alias: str | None) -> str:
        if self.config is None:
            self.require_ready()
        assert self.config is not None
        resolved = alias or self.config.server.default_model
        if resolved not in self.config.models:
            raise KeyError(f"Unknown CALS model alias {resolved!r}.")
        return resolved

    def preflight_alias(
        self,
        alias: str,
        tools: list[dict[str, Any]] | None = None,
        sampling: Mapping[str, Any] | None = None,
        for_completions: bool = False,
    ) -> None:
        assert self.config is not None
        model = self.config.models[alias]
        if for_completions and model.runner == "rusting_strata":
            raise ValueError(
                f"Text completions (/v1/completions) are not supported for CALS model {alias!r} "
                "(runner 'rusting_strata'). Use /v1/chat/completions."
            )
        if not model.native_tools:
            validate_active_tool_limits(tools, model.runner)
        self._sampling(alias, sampling or {})
        self.manager.preflight(alias)

    def health(self) -> dict[str, Any]:
        if not self.healthy:
            return {
                "status": "unhealthy",
                "error": str(self.startup_error or "CALS did not initialize."),
            }
        startup = self.manager.startup_status
        if startup is not None:
            if startup["phase"] == "failed":
                return {
                    "status": "unhealthy",
                    "error": startup["error"] or "CALS runner startup failed.",
                    "startup": startup,
                }
            return {
                "status": "starting",
                "default_model": self.config.server.default_model,
                "loaded_model": None,
                "startup": startup,
            }
        return {
            "status": "ok",
            "default_model": self.config.server.default_model,
            "loaded_model": self.manager.active_alias,
        }

    def render_metrics(self) -> str:
        loaded_model: str | None = None
        default_model: str | None = None
        if self.healthy:
            if self.manager.startup_status is None:
                loaded_model = self.manager.active_alias
            if self.config is not None:
                default_model = self.config.server.default_model
        return self.metrics.render(loaded_model=loaded_model, default_model=default_model)

    def list_models(self) -> list[dict[str, Any]]:
        if self.config is None:
            self.require_ready()
        assert self.config is not None
        return [
            {
                "id": alias,
                "object": "model",
                "created": int(self.paths[alias].stat().st_mtime) if alias in self.paths else int(self.config.path.stat().st_mtime),
                "owned_by": "cals",
                "root": alias,
                "parent": None,
            }
            for alias in self.config.models
        ]

    def retrieve_model(self, alias: str) -> dict[str, Any]:
        resolved = self.resolve_alias(alias)
        for record in self.list_models():
            if record["id"] == resolved:
                return record
        raise KeyError(f"Unknown CALS model alias {resolved!r}.")

    def _sampling(self, alias: str, overrides: Mapping[str, Any]) -> dict[str, Any]:
        assert self.config is not None
        model = self.config.models[alias]
        kwargs = model.sampling.request_kwargs()
        kwargs.update(overrides)
        if (
            model.sampling.max_output_tokens is not None
            and kwargs["max_tokens"] > model.sampling.max_output_tokens
        ):
            raise ValueError(
                f"Field 'max_tokens' must be at most {model.sampling.max_output_tokens} "
                f"for CALS model {alias!r}."
            )
        kwargs.pop("logit_bias", None)
        return kwargs

    @staticmethod
    def _normalize_response(response: Any, alias: str) -> dict[str, Any]:
        if not isinstance(response, dict):
            raise TypeError(f"llama-server returned {type(response).__name__}, expected a response object.")
        normalized = dict(response)
        normalized["model"] = alias
        return normalized

    @staticmethod
    def _token_counts(response: Mapping[str, Any]) -> dict[str, int]:
        """Token counts per kind, from upstream `usage` or llama-server `timings`.

        llama-server reports `usage` on non-streaming responses and on the final
        stream chunk. Its `timings` carry the same totals as token counts, so
        they cover responses that omit `usage`.
        """
        counts: dict[str, int] = {}
        usage = response.get("usage")
        if isinstance(usage, Mapping):
            for kind, key in (("prompt", "prompt_tokens"), ("completion", "completion_tokens")):
                value = usage.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    counts[kind] = value
            details = usage.get("prompt_tokens_details")
            if isinstance(details, Mapping) and "cached" not in counts:
                value = details.get("cached_tokens")
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    counts["cached"] = value
        timings = response.get("timings")
        if isinstance(timings, Mapping):
            for kind, key in (("prompt", "prompt_n"), ("cached", "cache_n"), ("completion", "predicted_n")):
                if kind in counts:
                    continue
                value = timings.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    counts[kind] = value
        return counts

    def _observe_usage(self, endpoint: str, alias: str, response: Mapping[str, Any]) -> None:
        for kind, count in self._token_counts(response).items():
            self.metrics.observe_tokens(endpoint=endpoint, model=alias, kind=kind, count=count)
        timings = response.get("timings")
        if isinstance(timings, Mapping):
            prompt_ms = timings.get("prompt_ms")
            predicted_ms = timings.get("predicted_ms")
            if isinstance(prompt_ms, (int, float)) and prompt_ms > 0:
                self.metrics.observe_timing(endpoint=endpoint, model=alias, phase="prompt", seconds=prompt_ms / 1000)
            if isinstance(predicted_ms, (int, float)) and predicted_ms > 0:
                self.metrics.observe_timing(endpoint=endpoint, model=alias, phase="generation", seconds=predicted_ms / 1000)

    def _chat_payload(
        self,
        request: ChatCompletionRequest,
        alias: str,
        sampling: Mapping[str, Any],
        stream: bool,
    ) -> dict[str, Any]:
        assert self.config is not None
        native_tools = self.config.models[alias].native_tools and request.tools is not None
        payload: dict[str, Any] = {
            "model": alias,
            "messages": (
                native_tool_messages(request.messages, request.tools, request.tool_choice, self.config.models[alias].native_tool_format)
                if native_tools
                else request.messages
            ),
            "stream": stream,
            **sampling,
        }
        if not native_tools and request.tool_choice != "none" and request.tools is not None:
            payload["tools"] = request.tools
        if not native_tools and request.tool_choice != "none" and request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        if request.chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = request.chat_template_kwargs
        return payload

    def _native_tool_definitions(
        self,
        alias: str,
        request: ChatCompletionRequest,
    ) -> tuple[set[str], dict[str, set[str]], str] | None:
        assert self.config is not None
        model = self.config.models[alias]
        if not model.native_tools:
            return None
        if request.tools is None:
            if model.native_tool_format == "muse_glimmer":
                return set(), {}, model.native_tool_format
            return None
        names = {tool["function"]["name"] for tool in request.tools}
        argument_names = {
            tool["function"]["name"]: set(tool["function"].get("parameters", {}).get("properties", {}))
            for tool in request.tools
        }
        return names, argument_names, model.native_tool_format

    @staticmethod
    def _completion_payload(
        request: CompletionRequest,
        alias: str,
        sampling: Mapping[str, Any],
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": alias,
            "prompt": request.prompt,
            "stream": stream,
            **sampling,
        }

    def run_chat_completion(
        self,
        request: ChatCompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> dict[str, Any]:
        self.require_ready()
        alias = self.resolve_alias(request.model)
        self.preflight_alias(alias, request.tools, request.sampling)
        sampling = self._sampling(alias, request.sampling)
        payload = self._chat_payload(request, alias, sampling, stream=False)
        with self.manager.inference(alias, queue_ticket=queue_ticket) as (runtime, request_cancel):
            progress = GenerationProgress(runtime, alias, sampling["max_tokens"])
            try:
                raw_response = (
                    runtime.complete("/v1/chat/completions", payload, cancel_event=request_cancel)
                    if isinstance(runtime, LlamaRuntime)
                    else runtime.complete("/v1/chat/completions", payload)
                )
                response = self._normalize_response(raw_response, alias)
                self._observe_usage("chat_completions", alias, response)
                native_tool_definitions = self._native_tool_definitions(alias, request)
                return (
                    transform_native_tool_response(response, *native_tool_definitions)
                    if native_tool_definitions is not None
                    else response
                )
            finally:
                progress.close()

    def run_text_completion(
        self,
        request: CompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> dict[str, Any]:
        self.require_ready()
        alias = self.resolve_alias(request.model)
        self.preflight_alias(alias, sampling=request.sampling, for_completions=True)
        sampling = self._sampling(alias, request.sampling)
        payload = self._completion_payload(request, alias, sampling, stream=False)
        with self.manager.inference(alias, queue_ticket=queue_ticket) as (runtime, request_cancel):
            progress = GenerationProgress(runtime, alias, sampling["max_tokens"])
            try:
                raw_response = (
                    runtime.complete("/v1/completions", payload, cancel_event=request_cancel)
                    if isinstance(runtime, LlamaRuntime)
                    else runtime.complete("/v1/completions", payload)
                )
                response = self._normalize_response(raw_response, alias)
                self._observe_usage("completions", alias, response)
                return response
            finally:
                progress.close()

    async def _stream(
        self,
        alias: str,
        create: Callable[[Any], Iterator[dict[str, Any]]],
        max_tokens: int,
        queue_ticket: QueueTicket | None,
        endpoint: str,
    ) -> AsyncIterator[dict[str, Any]]:
        self.require_ready()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        request_cancel = threading.Event()
        request_id = uuid.uuid4().hex[:8]
        request_started = time.monotonic()

        def worker() -> None:
            try:
                logger.info("CALS[%s] request=%s stream worker started.", alias, request_id)
                with self.manager.inference(alias, request_cancel, queue_ticket) as (runtime, active_cancel):
                    ready_at = time.monotonic()
                    logger.info(
                        "CALS[%s] request=%s queue/model ready after %.3fs.",
                        alias,
                        request_id,
                        ready_at - request_started,
                    )
                    progress = GenerationProgress(runtime, alias, max_tokens)
                    try:
                        first_chunk_at: float | None = None
                        for chunk in create(runtime, active_cancel):
                            if isinstance(chunk, Mapping):
                                self._observe_usage(endpoint, alias, chunk)
                            if first_chunk_at is None:
                                first_chunk_at = time.monotonic()
                                logger.info(
                                    "CALS[%s] request=%s first upstream SSE chunk after %.3fs "
                                    "(%.3fs after queue/model ready).",
                                    alias,
                                    request_id,
                                    first_chunk_at - request_started,
                                    first_chunk_at - ready_at,
                                )
                            progress.update()
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                ("chunk", self._normalize_response(chunk, alias)),
                            )
                    finally:
                        progress.close()
                    logger.info(
                        "CALS[%s] request=%s upstream stream completed after %.3fs.",
                        alias,
                        request_id,
                        time.monotonic() - request_started,
                    )
            except Exception as error:
                logger.exception("CALS streaming generation failed for %s: %s", alias, error)
                loop.call_soon_threadsafe(queue.put_nowait, ("error", error))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        thread = threading.Thread(target=worker, name=f"cals-{alias}", daemon=True)
        thread.start()
        try:
            while True:
                kind, value = await queue.get()
                if kind == "done":
                    break
                if kind == "error":
                    raise value
                yield value
        finally:
            if thread.is_alive():
                request_cancel.set()
                parallel = 1
                if self.config is not None and alias in self.config.models and self.config.models[alias].runtime is not None:
                    parallel = self.config.models[alias].runtime.parallel
                if parallel > 1 and hasattr(self.manager, "cancel_request"):
                    self.manager.cancel_request(request_cancel)
                else:
                    self.manager.cancel()
                if queue_ticket is not None and not queue_ticket.started.is_set():
                    self.manager.cancel_reservation(queue_ticket)
                await asyncio.to_thread(thread.join)

    def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        alias = self.resolve_alias(request.model)
        self.preflight_alias(alias, request.tools, request.sampling)
        sampling = self._sampling(alias, request.sampling)
        payload = self._chat_payload(request, alias, sampling, stream=True)
        native_tool_definitions = self._native_tool_definitions(alias, request)

        def start_stream(runtime: Any, cancel_event: threading.Event) -> Iterator[dict[str, Any]]:
            upstream = (
                runtime.stream("/v1/chat/completions", payload, cancel_event=cancel_event)
                if isinstance(runtime, LlamaRuntime)
                else runtime.stream("/v1/chat/completions", payload)
            )
            if native_tool_definitions is not None:
                return transform_native_tool_stream(upstream, *native_tool_definitions)
            return upstream

        return self._stream(
            alias,
            start_stream,
            sampling["max_tokens"],
            queue_ticket,
            "chat_completions",
        )

    def stream_text_completion(
        self,
        request: CompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        alias = self.resolve_alias(request.model)
        self.preflight_alias(alias, sampling=request.sampling, for_completions=True)
        sampling = self._sampling(alias, request.sampling)
        payload = self._completion_payload(request, alias, sampling, stream=True)

        def start_stream(runtime: Any, cancel_event: threading.Event) -> Iterator[dict[str, Any]]:
            if isinstance(runtime, LlamaRuntime):
                return runtime.stream("/v1/completions", payload, cancel_event=cancel_event)
            return runtime.stream("/v1/completions", payload)

        return self._stream(alias, start_stream, sampling["max_tokens"], queue_ticket, "completions")

    def reserve_generation(self, alias: str | None = None) -> QueueTicket | None:
        self.require_ready()
        try:
            return self.manager.reserve_generation(alias)
        except TypeError:
            return self.manager.reserve_generation()

    def cancel_reservation(self, ticket: QueueTicket | None) -> None:
        if self.manager is not None:
            self.manager.cancel_reservation(ticket)

    def unload(self) -> bool:
        if self.manager is None:
            return False
        return self.manager.unload()

    def close(self) -> bool:
        if self.manager is not None:
            return self.manager.close()
        return False
