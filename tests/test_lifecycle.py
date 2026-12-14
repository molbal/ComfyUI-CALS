from __future__ import annotations

import copy
import heapq
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from cals.lifecycle import CalsModelPatcher, PromptQueueCoordinator, RuntimeManager
from helpers import make_config


class FakeTarget:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeRuntime:
    def __init__(self, alias: str, size: int) -> None:
        self.alias = alias
        self.target = FakeTarget()
        self.draft = None
        self.model_size = size
        self.closed = False
        self.cancelled = False

    def close(self) -> None:
        self.closed = True
        self.target.close()

    def cancel(self) -> None:
        self.cancelled = True


class FakeModelManagement:
    def __init__(self) -> None:
        self.registered: list[CalsModelPatcher] = []
        self.load_calls = 0
        self.unload_calls = 0
        self.unload_all_calls = 0
        self.events: list[str] = []

    @staticmethod
    def get_torch_device() -> torch.device:
        return torch.device("cuda")

    def load_models_gpu(self, models: list[CalsModelPatcher], force_full_load: bool = False) -> None:
        self.load_calls += 1
        self.events.append("load")
        for model in models:
            if model not in self.registered:
                self.registered.append(model)
            model.partially_load(model.load_device, model.model_size())

    def unload_model_and_clones(
        self,
        model: CalsModelPatcher,
        unload_additional_models: bool,
        all_devices: bool,
    ) -> None:
        self.unload_calls += 1
        if model in self.registered:
            model.detach()
            self.registered.remove(model)

    def unload_all_models(self) -> None:
        self.unload_all_calls += 1
        self.events.append("unload_all")


class FakePromptQueue:
    def __init__(self) -> None:
        self.server = SimpleNamespace(queue_updated=lambda: None)
        self.mutex = threading.RLock()
        self.not_empty = threading.Condition(self.mutex)
        self.queue: list[Any] = []
        self.currently_running: dict[int, Any] = {}
        self.task_counter = 0
        self.flags: dict[str, Any] = {}

    def put(self, item: Any) -> None:
        with self.not_empty:
            heapq.heappush(self.queue, item)
            self.not_empty.notify()

    def get(self, timeout: float | None = None) -> Any:
        with self.not_empty:
            while not self.queue:
                self.not_empty.wait(timeout)
                if timeout is not None and not self.queue:
                    return None
            item = heapq.heappop(self.queue)
            item_id = self.task_counter
            self.task_counter += 1
            self.currently_running[item_id] = copy.deepcopy(item)
            return item, item_id

    def complete(self, item_id: int) -> None:
        with self.mutex:
            self.currently_running.pop(item_id)

    def set_flag(self, name: str, value: Any) -> None:
        with self.not_empty:
            self.flags[name] = value
            self.not_empty.notify()

    def get_flags(self) -> dict[str, Any]:
        with self.mutex:
            flags = self.flags
            self.flags = {}
            return flags


class FakePromptServer:
    def __init__(self) -> None:
        self.number = 0
        self.prompt_queue = FakePromptQueue()


def make_manager(
    tmp_path: Path,
    *,
    with_draft: bool = False,
    queue_coordinator: PromptQueueCoordinator | None = None,
):
    draft_alias = "draft" if with_draft else None
    mode = "draft_model" if with_draft else "off"
    config, paths = make_config(tmp_path, speculative_mode=mode, draft_alias=draft_alias)
    model_management = FakeModelManagement()
    runtimes: list[FakeRuntime] = []

    def factory(config: Any, alias: str, paths: Any, startup: Any) -> FakeRuntime:
        runtime = FakeRuntime(alias, sum(path.stat().st_size for path in paths.values()))
        runtimes.append(runtime)
        return runtime

    manager = RuntimeManager(config, paths, factory, model_management, queue_coordinator)
    return manager, model_management, runtimes


def test_reuses_runtime_and_switch_unloads_old_pair(tmp_path: Path) -> None:
    manager, model_management, runtimes = make_manager(tmp_path, with_draft=True)

    with manager.inference("target") as (first, _):
        pass
    assert model_management.events[:2] == ["unload_all", "load"]
    with manager.inference("target") as (second, _):
        pass
    assert first is second
    assert model_management.load_calls == 1
    assert model_management.unload_all_calls == 1

    with manager.inference("draft") as (replacement, cancel_event):
        assert not cancel_event.is_set()
    assert replacement.alias == "draft"
    assert first.closed
    assert model_management.unload_calls == 1
    assert model_management.unload_all_calls == 2
    assert manager.active_alias == "draft"




def test_patcher_contract_and_explicit_unload(tmp_path: Path) -> None:
    manager, model_management, runtimes = make_manager(tmp_path)
    with manager.inference("target"):
        patcher = model_management.registered[0]
        assert patcher.model is patcher
        assert patcher.parent is None
        assert patcher.model_patches_models() == ()
        assert patcher.is_dynamic() is False
        assert patcher.loaded_size() == patcher.model_size()
        assert patcher.current_loaded_device() == patcher.load_device
        assert patcher.load_device.type == "cuda"
        assert patcher.partially_unload(patcher.offload_device, 1) == 0
        assert patcher.lowvram_patch_counter() == 0

    assert manager.unload() is True
    assert runtimes[0].closed
    assert manager.active_alias is None
    assert not model_management.registered
    assert manager.unload() is False


def test_patcher_size_includes_multimodal_projector(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, projector=True, dflash=True)
    manager = RuntimeManager(config, paths, lambda *_: None, FakeModelManagement())

    assert manager.runtime_size("target") == sum(path.stat().st_size for path in paths.values())


def test_detach_cancels_inflight_generation_before_close(tmp_path: Path) -> None:
    manager, _, runtimes = make_manager(tmp_path)
    started = threading.Event()
    released = threading.Event()

    def generation() -> None:
        with manager.inference("target") as (_, cancel_event):
            started.set()
            cancel_event.wait(timeout=5)
            assert not runtimes[0].closed
        released.set()

    worker = threading.Thread(target=generation)
    worker.start()
    assert started.wait(timeout=5)

    assert manager.unload() is True
    worker.join(timeout=5)

    assert released.is_set()
    assert runtimes[0].cancelled
    assert runtimes[0].closed


def test_cals_and_workflows_share_prompt_queue_order(tmp_path: Path) -> None:
    prompt_server = FakePromptServer()
    coordinator = PromptQueueCoordinator(prompt_server)
    manager, model_management, runtimes = make_manager(tmp_path, queue_coordinator=coordinator)

    first_ticket = manager.reserve_generation()
    assert first_ticket is not None
    workflow_id = "workflow-1"
    prompt_server.prompt_queue.put(
        (prompt_server.number, workflow_id, {"1": {"class_type": "KSampler"}}, {}, ["1"], {})
    )
    prompt_server.number += 1
    second_ticket = manager.reserve_generation()
    assert second_ticket is not None

    workflow_dequeued = threading.Event()
    workflow_result: list[Any] = []
    cals_closed_before_workflow: list[bool] = []

    def queue_worker() -> None:
        item = prompt_server.prompt_queue.get(timeout=5)
        cals_closed_before_workflow.append(runtimes[0].closed)
        workflow_result.append(item)
        workflow_dequeued.set()

    queue_thread = threading.Thread(target=queue_worker)
    queue_thread.start()

    first_finished = threading.Event()

    def first_generation() -> None:
        with manager.inference("target", queue_ticket=first_ticket):
            assert not workflow_dequeued.is_set()
        first_finished.set()

    generation_thread = threading.Thread(target=first_generation)
    generation_thread.start()
    generation_thread.join(timeout=5)
    queue_thread.join(timeout=5)

    assert first_finished.is_set()
    assert workflow_dequeued.is_set()
    assert cals_closed_before_workflow == [True]
    assert workflow_result[0][0][1] == workflow_id
    assert runtimes[0].closed
    assert model_management.unload_calls == 1
    assert not second_ticket.started.is_set()

    prompt_server.prompt_queue.complete(workflow_result[0][1])
    next_queue_thread = threading.Thread(target=lambda: prompt_server.prompt_queue.get(timeout=0.01))
    next_queue_thread.start()
    assert second_ticket.started.wait(timeout=5)
    second_ticket.finish()
    next_queue_thread.join(timeout=1)
    coordinator.close()


def test_later_workflow_unloads_retained_cals_before_dequeue(tmp_path: Path) -> None:
    prompt_server = FakePromptServer()
    coordinator = PromptQueueCoordinator(prompt_server)
    manager, _, runtimes = make_manager(tmp_path, queue_coordinator=coordinator)
    ticket = manager.reserve_generation()
    assert ticket is not None

    queue_thread = threading.Thread(
        target=lambda: prompt_server.prompt_queue.get(timeout=0.01)
    )
    queue_thread.start()
    with manager.inference("target", queue_ticket=ticket):
        pass
    queue_thread.join(timeout=1)
    assert not runtimes[0].closed

    workflow_id = "workflow-after-cals"
    prompt_server.prompt_queue.put(
        (prompt_server.number, workflow_id, {"1": {"class_type": "KSampler"}}, {}, ["1"], {})
    )
    workflow_item = prompt_server.prompt_queue.get(timeout=1)

    assert workflow_item[0][1] == workflow_id
    assert runtimes[0].closed
    assert manager.active_alias is None
    coordinator.close()


def test_queue_coordinator_close_removes_pending_tickets(tmp_path: Path) -> None:
    prompt_server = FakePromptServer()
    coordinator = PromptQueueCoordinator(prompt_server)
    ticket = coordinator.reserve()

    coordinator.close()

    assert ticket.cancelled.is_set()
    assert prompt_server.prompt_queue.queue == []
    assert prompt_server.prompt_queue.get == coordinator._original_get


def test_free_flag_wakes_worker_after_active_cals_ticket(tmp_path: Path) -> None:
    prompt_server = FakePromptServer()
    coordinator = PromptQueueCoordinator(prompt_server)
    ticket = coordinator.reserve()
    result: list[Any] = []

    worker = threading.Thread(
        target=lambda: result.append(prompt_server.prompt_queue.get(timeout=1000))
    )
    worker.start()
    assert ticket.started.wait(timeout=1)

    prompt_server.prompt_queue.set_flag("unload_models", True)
    ticket.finish()
    worker.join(timeout=1)

    assert not worker.is_alive()
    assert result == [None]
    assert prompt_server.prompt_queue.get_flags() == {"unload_models": True}
    coordinator.close()


def test_parallel_two_streams_run_concurrently_before_workflow_unloads(tmp_path: Path) -> None:
    prompt_server = FakePromptServer()
    coordinator = PromptQueueCoordinator(prompt_server)
    config, paths = make_config(tmp_path, parallel=2)
    model_management = FakeModelManagement()
    runtimes: list[FakeRuntime] = []

    def factory(config: Any, alias: str, paths: Any, startup: Any) -> FakeRuntime:
        runtime = FakeRuntime(alias, sum(path.stat().st_size for path in paths.values()))
        runtimes.append(runtime)
        return runtime

    manager = RuntimeManager(config, paths, factory, model_management, coordinator)

    t1 = manager.reserve_generation("target")
    t2 = manager.reserve_generation("target")
    workflow_id = "workflow-after-parallel"
    prompt_server.prompt_queue.put(
        (prompt_server.number, workflow_id, {"1": {"class_type": "KSampler"}}, {}, ["1"], {})
    )
    prompt_server.number += 1
    assert t1 is not None and t2 is not None

    both_active = threading.Barrier(2, timeout=5)
    workflow_dequeued = threading.Event()
    workflow_items: list[Any] = []

    def queue_worker() -> None:
        item = prompt_server.prompt_queue.get(timeout=5)
        workflow_items.append(item)
        workflow_dequeued.set()

    def stream_worker(ticket: Any) -> None:
        with manager.inference("target", queue_ticket=ticket):
            both_active.wait()
            assert not workflow_dequeued.is_set()

    qt = threading.Thread(target=queue_worker)
    w1 = threading.Thread(target=stream_worker, args=(t1,))
    w2 = threading.Thread(target=stream_worker, args=(t2,))
    qt.start()
    w1.start()
    w2.start()
    w1.join(timeout=5)
    w2.join(timeout=5)
    qt.join(timeout=5)

    assert workflow_dequeued.is_set()
    assert workflow_items[0][0][1] == workflow_id
    assert len(runtimes) == 1
    assert runtimes[0].closed
    coordinator.close()
