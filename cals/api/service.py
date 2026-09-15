from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator, Mapping

from tqdm import tqdm

from ..config import CalsConfig
from ..errors import CalsUnavailableError
from ..lifecycle import QueueTicket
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
    ) -> None:
        assert self.config is not None
        model = self.config.models[alias]
        validate_active_tool_limits(tools, model.runner)
        if tools is not None and model.runner == "vllm" and model.vllm is not None and not model.vllm.tools:
            raise ValueError(f"CALS vllm model {alias!r} has tools disabled in cals.yaml.")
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
        if model.runner != "vllm":
            kwargs.pop("logit_bias", None)
            return kwargs
        assert model.vllm is not None
        if model.vllm.speculative_mode == "off":
            return kwargs
        unsupported = []
        if kwargs["min_p"] != 0:
            unsupported.append("'min_p'")
        if kwargs.get("logit_bias"):
            unsupported.append("'logit_bias'")
        if unsupported:
            raise ValueError(
                f"Field{'' if len(unsupported) == 1 else 's'} {' and '.join(unsupported)} "
                "is unsupported by vLLM speculative decoding. Set vllm.speculative_mode to off "
                "in cals.yaml to use it."
            )
        kwargs.pop("min_p", None)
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
    def _chat_payload(
        request: ChatCompletionRequest,
        alias: str,
        sampling: Mapping[str, Any],
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": alias,
            "messages": request.messages,
            "stream": stream,
            **sampling,
        }
        if request.tool_choice != "none" and request.tools is not None:
            payload["tools"] = request.tools
        if request.tool_choice != "none" and request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        return payload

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
        with self.manager.inference(alias, queue_ticket=queue_ticket) as (runtime, _):
            progress = GenerationProgress(runtime, alias, sampling["max_tokens"])
            try:
                return self._normalize_response(runtime.complete("/v1/chat/completions", payload), alias)
            finally:
                progress.close()

    def run_text_completion(
        self,
        request: CompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> dict[str, Any]:
        self.require_ready()
        alias = self.resolve_alias(request.model)
        self.preflight_alias(alias, sampling=request.sampling)
        sampling = self._sampling(alias, request.sampling)
        payload = self._completion_payload(request, alias, sampling, stream=False)
        with self.manager.inference(alias, queue_ticket=queue_ticket) as (runtime, _):
            progress = GenerationProgress(runtime, alias, sampling["max_tokens"])
            try:
                return self._normalize_response(runtime.complete("/v1/completions", payload), alias)
            finally:
                progress.close()

    async def _stream(
        self,
        alias: str,
        create: Callable[[Any], Iterator[dict[str, Any]]],
        max_tokens: int,
        queue_ticket: QueueTicket | None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.require_ready()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        request_cancel = threading.Event()

        def worker() -> None:
            try:
                with self.manager.inference(alias, request_cancel, queue_ticket) as (runtime, _):
                    progress = GenerationProgress(runtime, alias, max_tokens)
                    try:
                        for chunk in create(runtime):
                            progress.update()
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                ("chunk", self._normalize_response(chunk, alias)),
                            )
                    finally:
                        progress.close()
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
        return self._stream(alias, lambda runtime: runtime.stream("/v1/chat/completions", payload), sampling["max_tokens"], queue_ticket)

    def stream_text_completion(
        self,
        request: CompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        alias = self.resolve_alias(request.model)
        self.preflight_alias(alias, sampling=request.sampling)
        sampling = self._sampling(alias, request.sampling)
        payload = self._completion_payload(request, alias, sampling, stream=True)
        return self._stream(alias, lambda runtime: runtime.stream("/v1/completions", payload), sampling["max_tokens"], queue_ticket)

    def reserve_generation(self) -> QueueTicket | None:
        self.require_ready()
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
