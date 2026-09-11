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
from .protocol import ChatCompletionRequest, CompletionRequest


logger = logging.getLogger("cals.api.service")


class GenerationProgress:
    def __init__(self, runtime: Any, alias: str, max_tokens: int) -> None:
        self.runtime = runtime
        self.alias = alias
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

    def health(self) -> dict[str, Any]:
        if not self.healthy:
            return {
                "status": "unhealthy",
                "error": str(self.startup_error or "CALS did not initialize."),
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
        records = []
        for alias in self.config.models:
            path = self.paths[alias]
            stat = path.stat()
            records.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": int(stat.st_mtime),
                    "owned_by": "cals",
                    "root": alias,
                    "parent": None,
                }
            )
        return records

    def retrieve_model(self, alias: str) -> dict[str, Any]:
        resolved = self.resolve_alias(alias)
        for record in self.list_models():
            if record["id"] == resolved:
                return record
        raise KeyError(f"Unknown CALS model alias {resolved!r}.")

    def _sampling(self, alias: str, overrides: Mapping[str, Any]) -> dict[str, Any]:
        assert self.config is not None
        kwargs = self.config.models[alias].sampling.llama_kwargs()
        kwargs.update(overrides)
        return kwargs

    @staticmethod
    def _normalize_response(response: Any, alias: str) -> dict[str, Any]:
        if not isinstance(response, dict):
            raise TypeError(f"llama-cpp-python returned {type(response).__name__}, expected a response object.")
        normalized = dict(response)
        normalized["model"] = alias
        return normalized

    def run_chat_completion(
        self,
        request: ChatCompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> dict[str, Any]:
        self.require_ready()
        alias = self.resolve_alias(request.model)
        sampling = self._sampling(alias, request.sampling)
        with self.manager.inference(alias, queue_ticket=queue_ticket) as (runtime, cancel_event):
            progress = GenerationProgress(runtime, alias, sampling["max_tokens"])
            try:
                response = runtime.target.create_chat_completion(
                    messages=request.messages,
                    tools=request.tools,
                    tool_choice=request.tool_choice,
                    stream=False,
                    model=alias,
                    logits_processor=runtime.cancellation_logits_processor(cancel_event),
                    **sampling,
                )
                return self._normalize_response(response, alias)
            finally:
                progress.close()

    def run_text_completion(
        self,
        request: CompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> dict[str, Any]:
        self.require_ready()
        alias = self.resolve_alias(request.model)
        sampling = self._sampling(alias, request.sampling)
        with self.manager.inference(alias, queue_ticket=queue_ticket) as (runtime, cancel_event):
            progress = GenerationProgress(runtime, alias, sampling["max_tokens"])
            try:
                response = runtime.target.create_completion(
                    prompt=request.prompt,
                    stream=False,
                    model=alias,
                    logits_processor=runtime.cancellation_logits_processor(cancel_event),
                    **sampling,
                )
                return self._normalize_response(response, alias)
            finally:
                progress.close()

    async def _stream(
        self,
        alias: str,
        create: Callable[[Any, Any], Iterator[dict[str, Any]]],
        max_tokens: int,
        queue_ticket: QueueTicket | None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.require_ready()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        request_cancel = threading.Event()

        def worker() -> None:
            try:
                with self.manager.inference(alias, request_cancel, queue_ticket) as (runtime, cancel_event):
                    progress = GenerationProgress(runtime, alias, max_tokens)
                    try:
                        for chunk in create(runtime, cancel_event):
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
                if queue_ticket is not None and not queue_ticket.started.is_set():
                    self.manager.cancel_reservation(queue_ticket)
                await asyncio.to_thread(thread.join)

    def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        alias = self.resolve_alias(request.model)
        sampling = self._sampling(alias, request.sampling)

        def create(runtime: Any, cancel_event: Any) -> Iterator[dict[str, Any]]:
            return runtime.target.create_chat_completion(
                messages=request.messages,
                tools=request.tools,
                tool_choice=request.tool_choice,
                stream=True,
                model=alias,
                logits_processor=runtime.cancellation_logits_processor(cancel_event),
                **sampling,
            )

        return self._stream(alias, create, sampling["max_tokens"], queue_ticket)

    def stream_text_completion(
        self,
        request: CompletionRequest,
        queue_ticket: QueueTicket | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        alias = self.resolve_alias(request.model)
        sampling = self._sampling(alias, request.sampling)

        def create(runtime: Any, cancel_event: Any) -> Iterator[dict[str, Any]]:
            return runtime.target.create_completion(
                prompt=request.prompt,
                stream=True,
                model=alias,
                logits_processor=runtime.cancellation_logits_processor(cancel_event),
                **sampling,
            )

        return self._stream(alias, create, sampling["max_tokens"], queue_ticket)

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
