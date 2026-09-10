from __future__ import annotations

import contextlib
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import torch

from .config import CalsConfig
from .errors import CalsUnavailableError
from .runtime import LlamaRuntime, create_runtime


RuntimeFactory = Callable[[CalsConfig, str, Mapping[str, Path]], LlamaRuntime]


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
        busy_check: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.paths = dict(paths)
        self.runtime_factory = runtime_factory
        if model_management is None:
            import comfy.model_management

            model_management = comfy.model_management
        self.model_management = model_management
        self.busy_check = busy_check
        self._inference_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._active_cancel: threading.Event | None = None
        self._cancel_epoch = 0
        self._switching_patcher: CalsModelPatcher | None = None
        self._workflow_reserved_until = 0.0
        self._workflow_seen_busy = False
        self._patcher: CalsModelPatcher | None = None
        self._runtime: LlamaRuntime | None = None

    @property
    def active_alias(self) -> str | None:
        with self._state_lock:
            return self._runtime.alias if self._runtime is not None else None

    def runtime_size(self, alias: str) -> int:
        model = self.config.models[alias]
        total = self.paths[alias].stat().st_size
        if model.speculative.model is not None:
            total += self.paths[model.speculative.model].stat().st_size
        return total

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
        runtime = self.runtime_factory(self.config, patcher.alias, self.paths)
        with self._state_lock:
            if patcher is not self._patcher:
                runtime.close()
                raise RuntimeError("CALS patcher was detached while its runtime was loading.")
            self._runtime = runtime
        return runtime.model_size

    def _ensure_runtime(self, alias: str) -> LlamaRuntime:
        if self._workflow_is_busy():
            raise CalsUnavailableError("CALS cannot load a model while a ComfyUI workflow is queued or running.")
        with self._state_lock:
            if self._runtime is not None and self._runtime.alias == alias:
                return self._runtime
            old_patcher = self._patcher
        if old_patcher is not None:
            self._unregister(old_patcher, switching=True)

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
    ) -> Iterator[tuple[LlamaRuntime, threading.Event]]:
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

    def cancel(self) -> None:
        with self._state_lock:
            self._cancel_epoch += 1
            cancel_event = self._active_cancel
        if cancel_event is not None:
            cancel_event.set()

    def _workflow_is_busy(self) -> bool:
        externally_busy = self.busy_check is not None and self.busy_check()
        with self._state_lock:
            if externally_busy:
                self._workflow_seen_busy = True
                return True
            if self._workflow_seen_busy:
                self._workflow_seen_busy = False
                self._workflow_reserved_until = 0.0
                return False
            if time.monotonic() < self._workflow_reserved_until:
                return True
            self._workflow_reserved_until = 0.0
            return False

    def preempt_for_workflow(self) -> bool:
        with self._state_lock:
            self._workflow_reserved_until = time.monotonic() + 1.0
            self._workflow_seen_busy = False
        return self.unload()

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
