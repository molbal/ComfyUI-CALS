from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch
import pytest

from cals.lifecycle import CalsModelPatcher, RuntimeManager
from cals.errors import CalsUnavailableError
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

    def close(self) -> None:
        self.closed = True
        self.target.close()


class FakeModelManagement:
    def __init__(self) -> None:
        self.registered: list[CalsModelPatcher] = []
        self.load_calls = 0
        self.unload_calls = 0

    @staticmethod
    def get_torch_device() -> torch.device:
        return torch.device("cuda")

    def load_models_gpu(self, models: list[CalsModelPatcher], force_full_load: bool = False) -> None:
        self.load_calls += 1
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


def make_manager(tmp_path: Path, *, with_draft: bool = False):
    draft_alias = "draft" if with_draft else None
    mode = "draft_model" if with_draft else "off"
    config, paths = make_config(tmp_path, speculative_mode=mode, draft_alias=draft_alias)
    model_management = FakeModelManagement()
    runtimes: list[FakeRuntime] = []

    def factory(config: Any, alias: str, paths: Any) -> FakeRuntime:
        runtime = FakeRuntime(alias, sum(path.stat().st_size for path in paths.values()))
        runtimes.append(runtime)
        return runtime

    manager = RuntimeManager(config, paths, factory, model_management)
    return manager, model_management, runtimes


def test_reuses_runtime_and_switch_unloads_old_pair(tmp_path: Path) -> None:
    manager, model_management, runtimes = make_manager(tmp_path, with_draft=True)

    with manager.inference("target") as (first, _):
        pass
    with manager.inference("target") as (second, _):
        pass
    assert first is second
    assert model_management.load_calls == 1

    with manager.inference("draft") as (replacement, cancel_event):
        assert not cancel_event.is_set()
    assert replacement.alias == "draft"
    assert first.closed
    assert model_management.unload_calls == 1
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
    assert runtimes[0].closed


def test_refuses_model_manager_load_while_workflow_is_active(tmp_path: Path) -> None:
    manager, model_management, _ = make_manager(tmp_path)
    manager.busy_check = lambda: True

    with pytest.raises(CalsUnavailableError, match="workflow is queued or running"):
        with manager.inference("target"):
            pass

    assert model_management.load_calls == 0


def test_workflow_preemption_reserves_model_manager_until_queue_is_seen(tmp_path: Path) -> None:
    manager, _, _ = make_manager(tmp_path)
    busy = [False]
    manager.busy_check = lambda: busy[0]
    manager.preempt_for_workflow()

    with pytest.raises(CalsUnavailableError):
        with manager.inference("target"):
            pass

    busy[0] = True
    with pytest.raises(CalsUnavailableError):
        with manager.inference("target"):
            pass

    busy[0] = False
    with manager.inference("target") as (_, cancel_event):
        assert not cancel_event.is_set()
