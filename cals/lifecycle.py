from __future__ import annotations

import contextlib
import heapq
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import torch

from .config import CalsConfig, dflash_path_key, projector_path_key, resolve_vllm_paths
from .errors import CalsConfigError, CalsDependencyError, CalsUnavailableError
from .runtime import LlamaRuntime, RuntimeStartup, create_runtime, validate_vllm_profile


RuntimeFactory = Callable[[CalsConfig, str, Mapping[str, Path], RuntimeStartup], LlamaRuntime]


@dataclass
class QueueTicket:
    prompt_id: str
    started: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)

    def wait(self) -> None:
        self.started.wait()
        if self.cancelled.is_set():
            raise CalsUnavailableError("CALS generation was cancelled while waiting in the ComfyUI queue.")

    def finish(self) -> None:
        self.finished.set()

    def cancel(self) -> None:
        self.cancelled.set()
        self.started.set()
        self.finished.set()


class PromptQueueCoordinator:
    _MARKER = {"cals_queue_ticket": True}

    def __init__(self, prompt_server: Any) -> None:
        self.prompt_server = prompt_server
        self.prompt_queue = prompt_server.prompt_queue
        self._tickets: dict[str, QueueTicket] = {}
        self._tickets_lock = threading.RLock()
        self._original_get = self.prompt_queue.get
        self._queue_get = self._get
        self.before_workflow: Callable[[], Any] | None = None
        self.prompt_queue.get = self._queue_get

    def reserve(self) -> QueueTicket:
        prompt_id = f"cals-{uuid.uuid4()}"
        ticket = QueueTicket(prompt_id)
        with self.prompt_queue.mutex:
            number = self.prompt_server.number
            self.prompt_server.number += 1
            with self._tickets_lock:
                self._tickets[prompt_id] = ticket
            self.prompt_queue.put((number, prompt_id, self._MARKER, {}, [], {}))
        return ticket

    def _get(self, timeout: float | None = None) -> Any:
        while True:
            queue_item = self._original_get(timeout=timeout)
            if queue_item is None:
                return None
            item, item_id = queue_item
            with self._tickets_lock:
                ticket = self._tickets.get(item[1])
            if ticket is None or item[2] != self._MARKER:
                if self.before_workflow is not None:
                    self.before_workflow()
                return queue_item

            ticket.started.set()
            ticket.finished.wait()
            with self.prompt_queue.mutex:
                self.prompt_queue.currently_running.pop(item_id, None)
                flags_pending = bool(self.prompt_queue.flags)
                self.prompt_queue.server.queue_updated()
            with self._tickets_lock:
                self._tickets.pop(ticket.prompt_id, None)
            if flags_pending:
                return None

    def workflow_next(self) -> bool:
        with self.prompt_queue.mutex:
            if not self.prompt_queue.queue:
                return False
            with self._tickets_lock:
                cals_ids = set(self._tickets)
            return self.prompt_queue.queue[0][1] not in cals_ids

    def close(self) -> None:
        with self.prompt_queue.mutex:
            with self._tickets_lock:
                tickets = list(self._tickets.values())
                ticket_ids = set(self._tickets)
                self._tickets.clear()
            for ticket in tickets:
                ticket.cancel()
            self.prompt_queue.queue = [
                item for item in self.prompt_queue.queue if item[1] not in ticket_ids
            ]
            heapq.heapify(self.prompt_queue.queue)
            if self.prompt_queue.get == self._queue_get:
                self.prompt_queue.get = self._original_get
            self.prompt_queue.server.queue_updated()


class CalsModelPatcher:
    def __init__(self, manager: "RuntimeManager", alias: str, model_management: Any) -> None:
        self.manager = manager
        self.alias = alias
        self.parent = None
        self.model = self
        self.offload_device = torch.device("cpu")
        self.load_device = model_management.get_torch_device()
        self.clone_base_uuid = uuid.uuid4()
        self._model_size = manager.runtime_size(alias)

    def model_patches_models(self) -> tuple[Any, ...]:
        return ()

    def is_dynamic(self) -> bool:
        return False

    def is_clone(self, other: Any) -> bool:
        return isinstance(other, CalsModelPatcher) and self.clone_base_uuid == other.clone_base_uuid

    def model_size(self) -> int:
        return self._model_size

    def loaded_size(self) -> int:
        return self._model_size if self.manager.runtime_for(self) is not None else 0

    def current_loaded_device(self) -> torch.device:
        return self.load_device if self.manager.runtime_for(self) is not None else self.offload_device

    def model_patches_to(self, device_or_dtype: Any) -> None:
        return None

    def model_dtype(self) -> None:
        return None

    def partially_load(
        self,
        device_to: torch.device,
        extra_memory: int,
        force_patch_weights: bool = False,
    ) -> int:
        return self.manager.load_for_patcher(self)

    def partially_unload(self, device_to: torch.device, memory_to_free: int) -> int:
        return 0

    def loaded_ram_size(self) -> int:
        return self.loaded_size()

    def lowvram_patch_counter(self) -> int:
        return 0

    def detach(self, unpatch_all: bool = True) -> "CalsModelPatcher":
        self.manager.detach(self)
        return self


class RuntimeManager:
    def __init__(
        self,
        config: CalsConfig,
        paths: Mapping[str, Path],
        runtime_factory: RuntimeFactory = create_runtime,
        model_management: Any | None = None,
        queue_coordinator: PromptQueueCoordinator | None = None,
    ) -> None:
        self.config = config
        self.paths = dict(paths)
        self.runtime_factory = runtime_factory
        if model_management is None:
            import comfy.model_management

            model_management = comfy.model_management
        self.model_management = model_management
        self.queue_coordinator = queue_coordinator
        self._inference_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._active_cancel: threading.Event | None = None
        self._cancel_epoch = 0
        self._switching_patcher: CalsModelPatcher | None = None
        self._patcher: CalsModelPatcher | None = None
        self._runtime: LlamaRuntime | None = None
        self._startup: RuntimeStartup | None = None
        if self.queue_coordinator is not None:
            self.queue_coordinator.before_workflow = self.unload

    @property
    def active_alias(self) -> str | None:
        with self._state_lock:
            return self._runtime.alias if self._runtime is not None else None

    @property
    def startup_status(self) -> dict[str, Any] | None:
        with self._state_lock:
            startup = self._startup
        return startup.snapshot() if startup is not None else None

    def runtime_size(self, alias: str) -> int:
        model = self.config.models[alias]
        if model.runner == "vllm":
            assert model.vllm is not None
            return model.vllm.resident_bytes
        assert model.multimodal is not None
        assert model.speculative is not None
        total = self.paths[alias].stat().st_size
        if model.multimodal.projector is not None:
            total += self.paths[projector_path_key(alias)].stat().st_size
        if model.speculative.mode == "draft_dflash":
            total += self.paths[dflash_path_key(alias)].stat().st_size
        elif model.speculative.model is not None:
            total += self.paths[model.speculative.model].stat().st_size
        return total

    def preflight(self, alias: str) -> None:
        model = self.config.models[alias]
        if model.runner != "vllm":
            return
        try:
            paths = resolve_vllm_paths(self.config, alias)
            validate_vllm_profile(self.config, alias, paths)
        except (CalsConfigError, CalsDependencyError, FileNotFoundError) as error:
            raise CalsUnavailableError(str(error)) from error
        with self._state_lock:
            self.paths.update(paths)

    def runtime_for(self, patcher: CalsModelPatcher) -> LlamaRuntime | None:
        with self._state_lock:
            if patcher is self._patcher:
                return self._runtime
            return None

    def load_for_patcher(self, patcher: CalsModelPatcher) -> int:
        with self._state_lock:
            if patcher is not self._patcher:
                raise RuntimeError("CALS patcher is no longer active.")
            if self._runtime is not None:
                return 0
            startup = RuntimeStartup(patcher.alias, self.config.models[patcher.alias].runner)
            self._startup = startup
        try:
            runtime = self.runtime_factory(self.config, patcher.alias, self.paths, startup)
        except Exception as error:
            startup.fail(error)
            raise
        with self._state_lock:
            if patcher is not self._patcher:
                runtime.close()
                raise RuntimeError("CALS patcher was detached while its runtime was loading.")
            self._runtime = runtime
            if self._startup is startup:
                self._startup = None
        return runtime.model_size

    def _ensure_runtime(self, alias: str) -> LlamaRuntime:
        self.preflight(alias)
        with self._state_lock:
            if self._runtime is not None and self._runtime.alias == alias:
                return self._runtime
            old_patcher = self._patcher
        if old_patcher is not None:
            self._unregister(old_patcher, switching=True)

        self.model_management.unload_all_models()
        patcher = CalsModelPatcher(self, alias, self.model_management)
        with self._state_lock:
            self._patcher = patcher
        try:
            self.model_management.load_models_gpu([patcher], force_full_load=True)
            with self._state_lock:
                if self._runtime is None:
                    raise RuntimeError("Comfy model management did not load the CALS runtime.")
                return self._runtime
        except Exception:
            self.detach(patcher)
            raise

    @contextlib.contextmanager
    def inference(
        self,
        alias: str,
        cancel_event: threading.Event | None = None,
        queue_ticket: QueueTicket | None = None,
    ) -> Iterator[tuple[LlamaRuntime, threading.Event]]:
        ticket = queue_ticket
        if ticket is None and self.queue_coordinator is not None:
            ticket = self.queue_coordinator.reserve()
        if ticket is not None:
            ticket.wait()
        try:
            with self._inference_lock:
                with self._state_lock:
                    cancel_epoch = self._cancel_epoch
                runtime = self._ensure_runtime(alias)
                request_cancel = cancel_event or threading.Event()
                with self._state_lock:
                    self._active_cancel = request_cancel
                    if self._cancel_epoch != cancel_epoch:
                        request_cancel.set()
                try:
                    yield runtime, request_cancel
                finally:
                    with self._state_lock:
                        if self._active_cancel is request_cancel:
                            self._active_cancel = None
        finally:
            if ticket is not None:
                if self.queue_coordinator is not None and self.queue_coordinator.workflow_next():
                    self.unload()
                ticket.finish()

    def reserve_generation(self) -> QueueTicket | None:
        if self.queue_coordinator is None:
            return None
        return self.queue_coordinator.reserve()

    @staticmethod
    def cancel_reservation(ticket: QueueTicket | None) -> None:
        if ticket is not None:
            ticket.cancel()

    def cancel(self) -> None:
        with self._state_lock:
            self._cancel_epoch += 1
            cancel_event = self._active_cancel
            runtime = self._runtime
            startup = self._startup
        if cancel_event is not None:
            cancel_event.set()
        if startup is not None:
            startup.cancelled.set()
        if runtime is not None:
            runtime.cancel()

    def detach(self, patcher: CalsModelPatcher) -> None:
        with self._state_lock:
            switching = patcher is self._switching_patcher
        if not switching:
            self.cancel()
        with self._inference_lock:
            with self._state_lock:
                if patcher is not self._patcher:
                    return
                runtime = self._runtime
                self._runtime = None
                self._patcher = None
            if runtime is not None:
                runtime.close()

    def _unregister(self, patcher: CalsModelPatcher, switching: bool = False) -> None:
        if switching:
            with self._state_lock:
                self._switching_patcher = patcher
        try:
            self.model_management.unload_model_and_clones(
                patcher,
                unload_additional_models=False,
                all_devices=True,
            )
            if self.runtime_for(patcher) is not None:
                self.detach(patcher)
        finally:
            if switching:
                with self._state_lock:
                    if self._switching_patcher is patcher:
                        self._switching_patcher = None

    def unload(self) -> bool:
        self.cancel()
        with self._inference_lock:
            with self._state_lock:
                patcher = self._patcher
                had_runtime = patcher is not None or self._runtime is not None
            if patcher is not None:
                self._unregister(patcher)
            else:
                with self._state_lock:
                    runtime = self._runtime
                    self._runtime = None
                if runtime is not None:
                    runtime.close()
            return had_runtime

    def close(self) -> bool:
        unloaded = self.unload()
        if self.queue_coordinator is not None:
            self.queue_coordinator.close()
        return unloaded
