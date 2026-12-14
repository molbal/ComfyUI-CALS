from __future__ import annotations

import contextlib
import heapq
import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import torch

from .config import (
    CalsConfig,
    dflash_path_key,
    model_file_size,
    mtp_path_key,
    ple_path_key,
    projector_path_key,
)
from .errors import CalsConfigError, CalsDependencyError, CalsUnavailableError
from .runtime import (
    LlamaRuntime,
    RuntimeStartup,
    create_runtime,
)


RuntimeFactory = Callable[[CalsConfig, str, Mapping[str, Path], RuntimeStartup], LlamaRuntime]
logger = logging.getLogger("cals.lifecycle")


@dataclass
class QueueTicket:
    prompt_id: str
    alias: str | None = None
    max_parallel: int = 1
    started: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    _coordinator: "PromptQueueCoordinator | None" = field(default=None, repr=False, compare=False)

    def wait(self) -> None:
        self.started.wait()
        if self.cancelled.is_set():
            raise CalsUnavailableError("CALS generation was cancelled while waiting in the ComfyUI queue.")

    def finish(self) -> None:
        self.finished.set()
        if self._coordinator is not None:
            self._coordinator._notify()

    def cancel(self) -> None:
        self.cancelled.set()
        self.started.set()
        self.finished.set()
        if self._coordinator is not None:
            self._coordinator._notify()


class PromptQueueCoordinator:
    _MARKER = {"cals_queue_ticket": True}

    def __init__(self, prompt_server: Any) -> None:
        self.prompt_server = prompt_server
        self.prompt_queue = prompt_server.prompt_queue
        self._tickets: dict[str, QueueTicket] = {}
        self._tickets_lock = threading.RLock()
        self._dispatch_cond = threading.Condition()
        self._original_get = self.prompt_queue.get
        self._queue_get = self._get
        self.before_workflow: Callable[[], Any] | None = None
        self.prompt_queue.get = self._queue_get

    def _notify(self) -> None:
        with self._dispatch_cond:
            self._dispatch_cond.notify_all()

    def reserve(self, alias: str | None = None, max_parallel: int = 1) -> QueueTicket:
        prompt_id = f"cals-{uuid.uuid4()}"
        ticket = QueueTicket(
            prompt_id,
            alias=alias,
            max_parallel=max(1, max_parallel),
            _coordinator=self,
        )
        with self.prompt_queue.mutex:
            number = self.prompt_server.number
            self.prompt_server.number += 1
            with self._tickets_lock:
                self._tickets[prompt_id] = ticket
            self.prompt_queue.put((number, prompt_id, self._MARKER, {}, [], {}))
        self._notify()
        logger.info("CALS queue ticket=%s reserved.", prompt_id)
        return ticket

    def _peek_parallel_ticket(self, alias: str, active_count: int) -> bool:
        with self.prompt_queue.mutex:
            if not self.prompt_queue.queue or self.prompt_queue.flags:
                return False
            head = self.prompt_queue.queue[0]
            if head[2] != self._MARKER:
                return False
            with self._tickets_lock:
                candidate = self._tickets.get(head[1])
            return (
                candidate is not None
                and candidate.alias == alias
                and candidate.max_parallel >= active_count + 1
            )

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
            logger.info("CALS queue ticket=%s dispatched.", ticket.prompt_id)
            batch_alias = ticket.alias
            batch_max_parallel = max(1, ticket.max_parallel)
            active: dict[str, tuple[int, QueueTicket]] = {ticket.prompt_id: (item_id, ticket)}

            while active:
                done_ids = [pid for pid, (_, active_ticket) in active.items() if active_ticket.finished.is_set()]
                if done_ids:
                    with self.prompt_queue.mutex:
                        for pid in done_ids:
                            done_item_id, _ = active.pop(pid)
                            self.prompt_queue.currently_running.pop(done_item_id, None)
                        self.prompt_queue.server.queue_updated()
                    with self._tickets_lock:
                        for pid in done_ids:
                            self._tickets.pop(pid, None)
                    if not active:
                        break

                if batch_alias is not None and len(active) < batch_max_parallel:
                    while len(active) < batch_max_parallel and self._peek_parallel_ticket(batch_alias, len(active)):
                        next_qi = self._original_get(timeout=0)
                        if next_qi is None:
                            break
                        next_item, next_item_id = next_qi
                        with self._tickets_lock:
                            next_ticket = self._tickets.get(next_item[1])
                        if next_ticket is None:
                            break
                        next_ticket.started.set()
                        logger.info("CALS queue ticket=%s dispatched (parallel).", next_ticket.prompt_id)
                        active[next_ticket.prompt_id] = (next_item_id, next_ticket)

                with self._dispatch_cond:
                    if any(t.finished.is_set() for _, t in active.values()):
                        continue
                    if (
                        batch_alias is not None
                        and len(active) < batch_max_parallel
                        and self._peek_parallel_ticket(batch_alias, len(active))
                    ):
                        continue
                    self._dispatch_cond.wait(timeout=0.1)

            with self.prompt_queue.mutex:
                flags_pending = bool(self.prompt_queue.flags)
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
        self._state_lock = threading.RLock()
        self._state_cond = threading.Condition(self._state_lock)
        self._active_count = 0
        self._loading = False
        self._draining = False
        self._active_cancels: set[threading.Event] = set()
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

    def _max_parallel(self, alias: str) -> int:
        model = self.config.models.get(alias)
        if model is None or model.runtime is None:
            return 1
        return max(1, model.runtime.parallel)

    def runtime_size(self, alias: str) -> int:
        model = self.config.models[alias]
        assert model.multimodal is not None
        assert model.speculative is not None
        total = model_file_size(self.paths[alias])
        if model.ple is not None:
            total += self.paths[ple_path_key(alias)].stat().st_size
        if model.multimodal.projector is not None:
            total += self.paths[projector_path_key(alias)].stat().st_size
        if model.speculative.mode == "draft_dflash":
            total += self.paths[dflash_path_key(alias)].stat().st_size
        elif model.speculative.mode == "draft_mtp" and model.speculative.file is not None:
            total += self.paths[mtp_path_key(alias)].stat().st_size
        elif model.speculative.model is not None:
            total += self.paths[model.speculative.model].stat().st_size
        return total

    def preflight(self, alias: str) -> None:
        return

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
        with self._state_lock:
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
            ticket = self.queue_coordinator.reserve(alias=alias, max_parallel=self._max_parallel(alias))
        if ticket is not None:
            ticket.wait()
        try:
            max_slots = self._max_parallel(alias)
            request_cancel = cancel_event or threading.Event()
            with self._state_cond:
                while True:
                    if (
                        self._runtime is not None
                        and self._runtime.alias == alias
                        and not self._draining
                        and not self._loading
                        and self._active_count < max_slots
                    ):
                        runtime = self._runtime
                        self._active_count += 1
                        self._active_cancels.add(request_cancel)
                        break
                    if (
                        self._active_count == 0
                        and not self._draining
                        and not self._loading
                    ):
                        cancel_epoch = self._cancel_epoch
                        self._loading = True
                        try:
                            runtime = self._ensure_runtime(alias)
                        finally:
                            self._loading = False
                            self._state_cond.notify_all()
                        self._active_count += 1
                        self._active_cancels.add(request_cancel)
                        if self._cancel_epoch != cancel_epoch:
                            request_cancel.set()
                        break
                    self._state_cond.wait()
            try:
                yield runtime, request_cancel
            finally:
                with self._state_cond:
                    self._active_cancels.discard(request_cancel)
                    self._active_count -= 1
                    self._state_cond.notify_all()
        finally:
            if ticket is not None:
                if self.queue_coordinator is not None and self.queue_coordinator.workflow_next():
                    with self._state_cond:
                        last_active = self._active_count == 0
                    if last_active:
                        self.unload()
                ticket.finish()

    def reserve_generation(self, alias: str | None = None) -> QueueTicket | None:
        if self.queue_coordinator is None:
            return None
        max_parallel = self._max_parallel(alias) if alias is not None else 1
        return self.queue_coordinator.reserve(alias=alias, max_parallel=max_parallel)

    @staticmethod
    def cancel_reservation(ticket: QueueTicket | None) -> None:
        if ticket is not None:
            ticket.cancel()

    def cancel(self) -> None:
        with self._state_lock:
            self._cancel_epoch += 1
            cancels = list(self._active_cancels)
            runtime = self._runtime
            startup = self._startup
        for cancel_event in cancels:
            cancel_event.set()
        if startup is not None:
            startup.cancelled.set()
        if runtime is not None:
            runtime.cancel()

    def cancel_request(self, cancel_event: threading.Event) -> None:
        cancel_event.set()
        with self._state_lock:
            runtime = self._runtime
        if runtime is not None:
            try:
                runtime.cancel(cancel_event)
            except TypeError:
                runtime.cancel()

    def detach(self, patcher: CalsModelPatcher) -> None:
        with self._state_lock:
            switching = patcher is self._switching_patcher
        if not switching:
            self.cancel()
        with self._state_cond:
            while self._active_count > 0:
                self._state_cond.wait()
            if patcher is not self._patcher:
                return
            runtime = self._runtime
            self._runtime = None
            self._patcher = None
            self._state_cond.notify_all()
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
        with self._state_cond:
            while self._active_count > 0 or self._loading:
                self._state_cond.wait()
            self._draining = True
            patcher = self._patcher
            had_runtime = patcher is not None or self._runtime is not None
        try:
            if patcher is not None:
                self._unregister(patcher)
            else:
                with self._state_cond:
                    runtime = self._runtime
                    self._runtime = None
                if runtime is not None:
                    runtime.close()
            return had_runtime
        finally:
            with self._state_cond:
                self._draining = False
                self._state_cond.notify_all()

    def close(self) -> bool:
        unloaded = self.unload()
        if self.queue_coordinator is not None:
            self.queue_coordinator.close()
        return unloaded
