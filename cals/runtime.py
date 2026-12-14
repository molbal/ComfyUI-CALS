from __future__ import annotations

import http.client
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

from .config import (
    CalsConfig,
    ModelConfig,
    dflash_path_key,
    mtp_path_key,
    model_file_size,
    ple_path_key,
    projector_path_key,
)
from .errors import CalsDependencyError, CalsRuntimeError


logger = logging.getLogger("cals.runtime")

# Head-room a GPU-resident vision projector needs *inside* the ``--vram-margin`` floor:
# the projector itself plus its activation/encode scratch, which rusting_strata allocates
# after the expert budget has already been committed.
_STRATA_VISION_VRAM_HEADROOM_MIB = 1536

_BASE_CAPABILITIES = (
    "--model",
    "--offline",
    "--no-webui",
    "--parallel",
    "--cache-prompt",
    "--no-context-shift",
    "--jinja",
    "--api-key",
    "--host",
    "--port",
    "--load-mode",
)
_NATIVE_TOOLS_TEMPLATES = {
    "qwen": Path(__file__).parent / "templates" / "qwen-native-tools.jinja",
    "muse_glimmer": Path(__file__).parent / "templates" / "muse-glimmer-native-tools.jinja",
}


@dataclass
class RuntimeStartup:
    alias: str
    runner: str
    started_at: float = field(default_factory=time.monotonic)
    phase: str = "launching"
    last_output_at: float | None = None
    latest_output: str | None = None
    error: str | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def note_output(self, line: str, phase: str) -> None:
        with self._lock:
            self.last_output_at = time.monotonic()
            self.latest_output = line[-512:]
            self.phase = phase

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase

    def fail(self, error: Exception) -> None:
        with self._lock:
            self.phase = "failed"
            self.error = str(error)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            return {
                "alias": self.alias,
                "runner": self.runner,
                "phase": self.phase,
                "elapsed_seconds": int(now - self.started_at),
                "last_output_seconds_ago": (
                    int(now - self.last_output_at) if self.last_output_at is not None else None
                ),
                "error": self.error,
            }


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: Path, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = str(socket_path)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def _tail_text(lines: deque[str]) -> str:
    return "\n".join(lines) or "no server output captured"


def _gpu_layers(value: int) -> str:
    return "all" if value == -1 else str(value)


def _path_is_executable(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def _required_capabilities(config: CalsConfig) -> set[str]:
    required = set(_BASE_CAPABILITIES)
    for model in config.models.values():
        if model.runner != "llama_server":
            continue
        assert model.runtime is not None
        assert model.speculative is not None
        required.add("--no-cont-batching" if model.runtime.parallel == 1 else "--cont-batching")
        if model.runtime.kv_unified:
            required.add("--kv-unified")
        if model.runtime.n_cpu_moe:
            required.add("--n-cpu-moe")
        if model.runtime.moe_cache_mib:
            required.add("--moe-cache-mib")
        if model.runtime.moe_cache_cpu_share is not None:
            required.add("--moe-cache-cpu-share")
        if model.runtime.lazy_mode is not None:
            required.add("--lazy-mode")
        if model.runtime.tensor_overrides:
            required.add("--override-tensor")
        if model.runtime.reasoning_effort is not None:
            required.add("--reasoning-effort")
        if model.runtime.reasoning_preserve is not None:
            required.add("--reasoning-preserve" if model.runtime.reasoning_preserve else "--no-reasoning-preserve")
        if model.ple is not None:
            required.add("--ple")
        if model.chat_format is not None:
            required.add("--chat-template")
        if model.native_tools and model.native_tool_format in {"qwen", "muse_glimmer"}:
            required.add("--chat-template-file")
            if model.native_tool_format == "muse_glimmer":
                required.add("--special")
        if model.multimodal.projector is not None:
            required.add("--mmproj")
        speculative = model.speculative
        if speculative.mode == "prompt_lookup":
            required.update(("--spec-type", "--spec-ngram-simple-size-n", "--spec-ngram-simple-size-m"))
        elif speculative.mode == "draft_model":
            required.update(("--spec-type", "--model-draft", "--spec-draft-n-max"))
        elif speculative.mode == "draft_dflash":
            required.update(
                (
                    "--spec-type",
                    "draft-dflash",
                    "--model-draft",
                    "--spec-draft-n-max",
                    "--spec-draft-n-min",
                    "--spec-draft-p-min",
                )
            )
        elif speculative.mode == "draft_mtp":
            required.update(("--spec-type", "draft-mtp"))
            if speculative.file is not None:
                required.update(("--model-draft", "--spec-draft-n-max", "--gpu-layers-draft"))
            elif speculative.explicit_num_pred_tokens:
                required.add("--spec-draft-n-max")
    return required


_STRATA_KV_MAP = {
    "f16": "f16",
    "q8": "q8",
    "q8_0": "q8",
    "q4": "q4",
    "q4_0": "q4",
    "q2": "q2",
    "q2_k": "q2",
    "turbo4": "turbo4",
    "turbo4-3": "turbo4-3",
    "turbo4-2": "turbo4-2",
    "turbo3": "turbo3",
    "turbo2": "turbo2",
    "turbo3-2": "turbo3-2",
}


def _strata_kv_type(value: str | None) -> str | None:
    if value is None:
        return None
    mapped = _STRATA_KV_MAP.get(value.lower())
    if mapped is None:
        raise CalsDependencyError(f"Unsupported rusting_strata KV cache type {value!r}.")
    return mapped


def _required_strata_capabilities(config: CalsConfig) -> set[str]:
    required = {"--model", "--alias", "--addr", "--api-key", "--no-webui", "--ctx", "--parallel"}
    for model in config.models.values():
        if model.runner != "rusting_strata":
            continue
        assert model.runtime is not None
        assert model.speculative is not None
        assert model.multimodal is not None
        if model.runtime.n_gpu_layers != 0:
            required.update(("--gpu", "--backend"))
        if model.runtime.n_batch:
            required.add("--chunk")
        if model.runtime.n_threads is not None:
            required.add("--threads")
        if not model.runtime.use_mmap:
            required.add("--arena")
        if model.runtime.type_k is not None or model.runtime.type_v is not None:
            if model.runtime.type_k == model.runtime.type_v:
                required.add("--kv")
            else:
                required.update(("--k", "--v"))
        if model.runtime.reasoning_effort is not None:
            required.add("--reasoning-effort")
        if model.runtime.reasoning_preserve is not None:
            required.add("--preserve-thinking")
        if config.rusting_strata is not None and config.rusting_strata.vram_margin_mib is not None:
            required.add("--vram-margin")
        if model.ple is not None:
            required.add("--ple")
        if model.multimodal.projector is not None:
            required.add("--mmproj")
        if model.speculative.mode == "draft_mtp":
            required.add("--mtp")
            if model.speculative.file is not None:
                required.add("--mtp-model")
        elif model.speculative.mode == "prompt_lookup":
            required.update(("--spec-type", "--spec-ngram-size-n", "--spec-ngram-size-m"))
        elif model.speculative.mode in {"draft_model", "draft_dflash"}:
            required.update(("--draft-model", "--mtp"))
    return required


def _validate_rusting_strata_install(config: CalsConfig) -> str:
    if config.rusting_strata is None:
        raise CalsDependencyError("CALS rusting_strata configuration is missing.")
    executable = config.rusting_strata.executable
    if not _path_is_executable(executable):
        raise CalsDependencyError(f"CALS rusting_strata executable does not exist or is not executable: {executable}.")
    try:
        version = subprocess.run(
            [str(executable), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        help_result = subprocess.run(
            [str(executable), "serve", "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except OSError as error:
        raise CalsDependencyError(f"Unable to execute CALS rusting_strata {executable}: {error}") from error
    except subprocess.TimeoutExpired as error:
        raise CalsDependencyError(f"CALS rusting_strata {executable} timed out during capability validation.") from error

    version_text = (version.stdout or version.stderr).strip() or "unknown version"
    if version.returncode != 0:
        raise CalsDependencyError(
            f"CALS rusting_strata {executable} failed '--version' capability validation: {version_text}"
        )
    output = f"{help_result.stdout}\n{help_result.stderr}"
    if help_result.returncode != 0:
        raise CalsDependencyError(
            f"CALS rusting_strata {version_text} failed 'serve --help' capability validation: {output.strip()}"
        )
    missing = sorted(capability for capability in _required_strata_capabilities(config) if capability not in output)
    if missing:
        raise CalsDependencyError(
            f"CALS rusting_strata {version_text} lacks required capability "
            f"{', '.join(repr(capability) for capability in missing)}."
        )
    return version_text


def validate_llama_server_install(config: CalsConfig) -> str:
    uses_llama = any(model.runner == "llama_server" for model in config.models.values())
    uses_strata = any(model.runner == "rusting_strata" for model in config.models.values())
    versions: list[str] = []

    if uses_llama:
        if config.llama_server is None:
            raise CalsDependencyError("CALS llama_server configuration is missing.")
        executable = config.llama_server.executable
        if not _path_is_executable(executable):
            raise CalsDependencyError(f"CALS llama-server executable does not exist or is not executable: {executable}.")
        try:
            version = subprocess.run(
                [str(executable), "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            help_result = subprocess.run(
                [str(executable), "--help"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except OSError as error:
            raise CalsDependencyError(f"Unable to execute CALS llama-server {executable}: {error}") from error
        except subprocess.TimeoutExpired as error:
            raise CalsDependencyError(f"CALS llama-server {executable} timed out during capability validation.") from error

        version_text = (version.stdout or version.stderr).strip() or "unknown version"
        if version.returncode != 0:
            raise CalsDependencyError(
                f"CALS llama-server {executable} failed '--version' capability validation: {version_text}"
            )
        output = f"{help_result.stdout}\n{help_result.stderr}"
        if help_result.returncode != 0:
            raise CalsDependencyError(
                f"CALS llama-server {version_text} failed '--help' capability validation: {output.strip()}"
            )
        missing = sorted(capability for capability in _required_capabilities(config) if capability not in output)
        if missing:
            raise CalsDependencyError(
                f"CALS llama-server {version_text} lacks required capability "
                f"{', '.join(repr(capability) for capability in missing)}."
            )
        versions.append(version_text)

    if uses_strata:
        versions.append(_validate_rusting_strata_install(config))

    if any(
        model.runtime is not None and model.runtime.numa_node is not None
        for model in config.models.values()
    ) and shutil.which("numactl") is None:
        raise CalsDependencyError("CALS requires 'numactl' in PATH when runtime.numa_node is configured.")
    return "; ".join(versions) if versions else "unknown version"


def _runtime_args(model: ModelConfig) -> list[str]:
    assert model.runtime is not None
    runtime = model.runtime
    args = [
        "--ctx-size",
        str(runtime.n_ctx),
        "--gpu-layers",
        _gpu_layers(runtime.n_gpu_layers),
        "--main-gpu",
        str(runtime.main_gpu),
        "--batch-size",
        str(runtime.n_batch),
        "--ubatch-size",
        str(runtime.n_ubatch),
        "--flash-attn",
        "on" if runtime.flash_attn else "off",
        "--kv-offload" if runtime.offload_kqv else "--no-kv-offload",
        "--load-mode",
        "mmap+mlock" if runtime.use_mmap and runtime.use_mlock else (
            "mmap" if runtime.use_mmap else "mlock" if runtime.use_mlock else "none"
        ),
    ]
    if runtime.kv_unified:
        args.append("--kv-unified")
    if runtime.n_cpu_moe:
        args.extend(("--n-cpu-moe", str(runtime.n_cpu_moe)))
    if runtime.moe_cache_mib:
        args.extend(("--moe-cache-mib", str(runtime.moe_cache_mib)))
    if runtime.moe_cache_cpu_share is not None:
        args.extend(("--moe-cache-cpu-share", str(runtime.moe_cache_cpu_share)))
    if runtime.lazy_mode is not None:
        args.extend(("--lazy-mode", runtime.lazy_mode))
    for override in runtime.tensor_overrides:
        args.extend(("--override-tensor", override))
    if runtime.n_threads is not None:
        args.extend(("--threads", str(runtime.n_threads)))
    if runtime.n_threads_batch is not None:
        args.extend(("--threads-batch", str(runtime.n_threads_batch)))
    if runtime.type_k is not None:
        args.extend(("--cache-type-k", runtime.type_k))
    if runtime.type_v is not None:
        args.extend(("--cache-type-v", runtime.type_v))
    if runtime.reasoning_effort is not None:
        args.extend(("--reasoning-effort", runtime.reasoning_effort))
    if runtime.reasoning_preserve is not None:
        args.append("--reasoning-preserve" if runtime.reasoning_preserve else "--no-reasoning-preserve")
    if model.chat_format is not None:
        args.extend(("--chat-template", model.chat_format))
    if model.native_tools and model.native_tool_format in _NATIVE_TOOLS_TEMPLATES:
        args.extend(("--chat-template-file", str(_NATIVE_TOOLS_TEMPLATES[model.native_tool_format])))
        if model.native_tool_format == "muse_glimmer":
            args.append("--special")
    if model.runtime.verbose:
        args.extend(("--verbosity", "4"))
    return args


def _strata_vram_margin_mib(
    config: CalsConfig, model: ModelConfig, paths: Mapping[str, Path], alias: str
) -> int | None:
    """Resolve ``--vram-margin`` for a rusting_strata profile.

    The engine treats the margin as a hard floor: the expert budget is sized as
    ``free - margin`` and any later allocation that would dip under it is refused.
    Everything allocated *after* that budget commit has to fit inside the margin,
    so it must cover the vision projector plus its encode scratch when ``mmproj``
    runs on the GPU, and the prefill scratch a long prompt needs (the engine's own
    arena sizing assumes 1536 MiB). A profile-level ``runtime.vram_margin_mib``
    overrides the global value; ``0`` disables the floor entirely.    """
    assert config.rusting_strata is not None
    assert model.runtime is not None
    margin = model.runtime.vram_margin_mib
    if margin is None:
        margin = config.rusting_strata.vram_margin_mib
    if margin is None or margin == 0:
        return margin
    if model.multimodal is not None and model.multimodal.projector is not None and model.multimodal.use_gpu:
        try:
            projector_mib = paths[projector_path_key(alias)].stat().st_size >> 20
        except (KeyError, OSError):
            projector_mib = 0
        margin = max(margin, projector_mib + _STRATA_VISION_VRAM_HEADROOM_MIB)
    return margin


def _build_rusting_strata_command(
    config: CalsConfig,
    alias: str,
    model: ModelConfig,
    model_path: Path,
    paths: Mapping[str, Path],
    endpoint: str,
    api_key: str,
) -> list[str]:
    if config.rusting_strata is None:
        raise CalsRuntimeError("CALS rusting_strata configuration is missing.")
    assert model.runtime is not None
    assert model.multimodal is not None
    assert model.speculative is not None
    runtime = model.runtime
    sampling = model.sampling
    speculative = model.speculative

    args: list[str] = []
    if runtime.numa_node is not None:
        args.extend(
            (
                "numactl",
                f"--cpunodebind={runtime.numa_node}",
                f"--membind={runtime.numa_node}",
            )
        )
    addr = endpoint if ":" in endpoint else f"127.0.0.1:{endpoint}"
    args.extend(
        (
            str(config.rusting_strata.executable),
            "serve",
            "--no-webui",
            "--model",
            str(model_path),
            "--alias",
            alias,
            "--addr",
            addr,
            "--api-key",
            api_key,
            "--ctx",
            str(runtime.n_ctx),
            "--parallel",
            str(runtime.parallel),
            "--chunk",
            str(runtime.n_batch),
        )
    )
    if runtime.n_gpu_layers != 0:
        args.extend(("--gpu", "--backend", "cuda"))
    if runtime.n_threads is not None:
        args.extend(("--threads", str(runtime.n_threads)))
    if not runtime.use_mmap:
        args.append("--arena")
    margin_mib = _strata_vram_margin_mib(config, model, paths, alias)
    if margin_mib is not None:
        args.extend(("--vram-margin", str(margin_mib)))
    if runtime.type_k is not None or runtime.type_v is not None:
        mapped_k = _strata_kv_type(runtime.type_k)
        mapped_v = _strata_kv_type(runtime.type_v)
        if mapped_k is not None and mapped_k == mapped_v:
            args.extend(("--kv", mapped_k))
        else:
            if mapped_k is not None:
                args.extend(("--k", mapped_k))
            if mapped_v is not None:
                args.extend(("--v", mapped_v))
    if runtime.reasoning_effort is not None:
        args.extend(("--reasoning-effort", runtime.reasoning_effort))
    if runtime.reasoning_preserve is not None:
        args.extend(("--preserve-thinking", "true" if runtime.reasoning_preserve else "false"))
    if model.ple is not None:
        args.extend(("--ple", str(paths[ple_path_key(alias)])))
    if model.multimodal.projector is not None:
        args.extend(("--mmproj", str(paths[projector_path_key(alias)])))
    else:
        args.extend(("--mmproj", "none"))

    if speculative.mode == "off":
        args.extend(("--mtp", "0"))
    elif speculative.mode == "draft_mtp":
        args.extend(("--mtp", str(speculative.num_pred_tokens)))
        if speculative.file is not None:
            args.extend(("--mtp-model", str(paths[mtp_path_key(alias)])))
    elif speculative.mode == "prompt_lookup":
        args.extend(
            (
                "--spec-type",
                "ngram-simple",
                "--spec-ngram-size-n",
                str(speculative.max_ngram_size),
                "--spec-ngram-size-m",
                str(speculative.num_pred_tokens),
            )
        )
    else:
        if speculative.mode == "draft_dflash":
            draft_path = paths[dflash_path_key(alias)]
        else:
            if speculative.model is None:
                raise CalsRuntimeError(f"Draft model for {alias!r} is not configured.")
            try:
                draft_path = paths[speculative.model]
            except KeyError as error:
                raise CalsRuntimeError(f"Draft model for {alias!r} is not resolved.") from error
        args.extend(("--draft-model", str(draft_path), "--mtp", str(speculative.num_pred_tokens)))

    args.extend(
        (
            "--temp",
            str(sampling.temperature),
            "--top-k",
            str(sampling.top_k),
            "--top-p",
            str(sampling.top_p),
            "--min-p",
            str(sampling.min_p),
            "--presence-penalty",
            str(sampling.presence_penalty),
            "--frequency-penalty",
            str(sampling.frequency_penalty),
            "--repeat-penalty",
            str(sampling.repeat_penalty),
            "--penalty-last-n",
            str(sampling.repeat_last_n),
            "--max-tokens",
            str(sampling.max_output_tokens or sampling.max_tokens),
        )
    )
    if sampling.seed is not None:
        args.extend(("--seed", str(sampling.seed)))
    return args


def build_server_command(
    config: CalsConfig,
    alias: str,
    paths: Mapping[str, Path],
    endpoint: str,
    api_key: str,
) -> list[str]:
    try:
        model = config.models[alias]
        model_path = paths[alias]
    except KeyError as error:
        raise CalsRuntimeError(f"Unknown CALS model alias {alias!r}.") from error
    if model.runner == "rusting_strata":
        return _build_rusting_strata_command(config, alias, model, model_path, paths, endpoint, api_key)
    if config.llama_server is None:
        raise CalsRuntimeError("CALS llama_server configuration is missing.")
    assert model.runtime is not None
    args = []
    if model.runtime.numa_node is not None:
        args.extend(
            (
                "numactl",
                f"--cpunodebind={model.runtime.numa_node}",
                f"--membind={model.runtime.numa_node}",
            )
        )
    args.extend(
        (
            str(config.llama_server.executable),
            "--offline",
            "--no-webui",
            "--parallel",
            str(model.runtime.parallel),
            "--no-cont-batching" if model.runtime.parallel == 1 else "--cont-batching",
            "--cache-prompt",
            "--no-context-shift",
            "--jinja",
            "--api-key",
            api_key,
            "--model",
            str(model_path),
            "--alias",
            alias,
            "--host",
            endpoint,
            *_runtime_args(model),
        )
    )
    if os.name != "nt":
        args.extend(("--port", "0"))
    if model.ple is not None:
        args.extend(("--ple", str(paths[ple_path_key(alias)])))
    if model.multimodal.projector is not None:
        args.extend(("--mmproj", str(paths[projector_path_key(alias)])))
        if model.multimodal.use_gpu:
            args.append("--mmproj-offload")
        else:
            args.append("--no-mmproj-offload")

    speculative = model.speculative
    if speculative.mode == "off":
        args.extend(("--spec-type", "none"))
    elif speculative.mode == "prompt_lookup":
        args.extend(
            (
                "--spec-type",
                "ngram-simple",
                "--spec-ngram-simple-size-n",
                str(speculative.max_ngram_size),
                "--spec-ngram-simple-size-m",
                str(speculative.num_pred_tokens),
            )
        )
    elif speculative.mode == "draft_mtp":
        args.extend(("--spec-type", "draft-mtp"))
        if speculative.file is not None:
            args.extend((
                "--model-draft",
                str(paths[mtp_path_key(alias)]),
                "--spec-draft-n-max",
                str(speculative.num_pred_tokens),
                "--gpu-layers-draft",
                _gpu_layers(speculative.n_gpu_layers),
            ))
        elif speculative.explicit_num_pred_tokens:
            args.extend(("--spec-draft-n-max", str(speculative.num_pred_tokens)))
    else:
        if speculative.mode == "draft_dflash":
            draft_path = paths[dflash_path_key(alias)]
            spec_type = "draft-dflash"
        else:
            if speculative.model is None:
                raise CalsRuntimeError(f"Draft model for {alias!r} is not configured.")
            try:
                draft_path = paths[speculative.model]
            except KeyError as error:
                raise CalsRuntimeError(f"Draft model for {alias!r} is not resolved.") from error
            spec_type = "draft-simple"
        args.extend(
            (
                "--spec-type",
                spec_type,
                "--model-draft",
                str(draft_path),
                "--spec-draft-n-max",
                str(speculative.num_pred_tokens),
                "--spec-draft-n-min",
                str(speculative.min_pred_tokens),
                "--spec-draft-p-min",
                str(speculative.min_probability),
                "--gpu-layers-draft",
                _gpu_layers(speculative.n_gpu_layers),
            )
        )
        if speculative.device is not None:
            args.extend(("--device-draft", speculative.device))
        if speculative.type_k is not None:
            args.extend(("--cache-type-k-draft", speculative.type_k))
        if speculative.type_v is not None:
            args.extend(("--cache-type-v-draft", speculative.type_v))
    return args


@dataclass
class LlamaPerformance:
    prompt_tokens: int = 0
    prompt_seconds: float = 0.0
    generated_tokens: int = 0
    generation_seconds: float = 0.0

    @property
    def prompt_tokens_per_second(self) -> float:
        return self.prompt_tokens / self.prompt_seconds if self.prompt_seconds > 0 else 0.0

    @property
    def generation_tokens_per_second(self) -> float:
        return self.generated_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


@dataclass
class LlamaRuntime:
    alias: str
    config: CalsConfig
    paths: Mapping[str, Path]
    model_size: int
    endpoint: str
    api_key: str
    socket_path: Path | None
    process: subprocess.Popen[str]
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=100))
    closed: bool = False
    startup: RuntimeStartup | None = None
    _active_connections: dict[http.client.HTTPConnection, threading.Event | None] = field(default_factory=dict, init=False, repr=False)
    _connection_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _performance: LlamaPerformance = field(default_factory=LlamaPerformance, init=False, repr=False)
    _log_thread: threading.Thread | None = field(default=None, init=False, repr=False)

    @property
    def startup_timeout(self) -> int:
        model = self.config.models[self.alias]
        if model.runner == "rusting_strata" and self.config.rusting_strata is not None:
            return self.config.rusting_strata.startup_timeout
        assert self.config.llama_server is not None
        return self.config.llama_server.startup_timeout

    @property
    def shutdown_timeout(self) -> int:
        model = self.config.models[self.alias]
        if model.runner == "rusting_strata" and self.config.rusting_strata is not None:
            return self.config.rusting_strata.shutdown_timeout
        assert self.config.llama_server is not None
        return self.config.llama_server.shutdown_timeout

    @property
    def upstream_model_id(self) -> str:
        return self.alias

    def start_log_drain(self) -> None:
        def drain() -> None:
            if self.process.stdout is None:
                return
            for line in self.process.stdout:
                text = line.rstrip()
                self._record_log_line(text)

        self._log_thread = threading.Thread(target=drain, name=f"cals-log-{self.alias}", daemon=True)
        self._log_thread.start()

    def _record_log_line(self, text: str) -> None:
        self.logs.append(text)
        if self.startup is not None:
            self.startup.note_output(text, self._startup_phase(text))
        logger.info("CALS[%s] %s", self.alias, text)

    def _startup_phase(self, text: str) -> str:
        if "load" in text.lower():
            return "loading_model"
        return "starting_server"

    def _startup_watchdog(self) -> None:
        return None

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.socket_path is not None:
            return _UnixHTTPConnection(self.socket_path, timeout)
        return http.client.HTTPConnection("127.0.0.1", int(self.endpoint), timeout=timeout)

    def _redact_text(self, value: str) -> str:
        return value.replace(self.api_key, "[redacted]")

    def _response_detail(self, response: http.client.HTTPResponse) -> str:
        reason = getattr(response, "reason", "")
        detail = f"HTTP {response.status}{f' {reason}' if reason else ''}"
        try:
            body = response.read().decode("utf-8", errors="replace").strip()
        except OSError as error:
            return f"{detail}; unable to read response body: {self._redact_text(str(error))}"
        if body:
            detail = f"{detail}: {self._redact_text(body[:512])}"
        return detail

    def _health_ready(self, response: http.client.HTTPResponse) -> tuple[bool, str]:
        if response.status != 200:
            return False, self._response_detail(response)
        try:
            body = json.loads(response.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False, "HTTP 200 with an invalid health response"
        if isinstance(body, Mapping) and body.get("status") == "ok" and not body.get("unloaded", False):
            return True, "HTTP 200"
        return False, "HTTP 200 with a health response that did not report status 'ok'"

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        timeout: float = 30,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        connection = self._connection(timeout)
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        request_started = time.monotonic()
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
        except OSError as error:
            connection.close()
            raise CalsRuntimeError(f"CALS llama-server request failed for {self.alias!r}: {error}") from error
        if method == "POST":
            logger.info(
                "CALS[%s] %s upstream response headers received after %.3fs (HTTP %s).",
                self.alias,
                self.runner_name,
                time.monotonic() - request_started,
                response.status,
            )
        return connection, response

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        last_health_failure = "no health response received"
        while time.monotonic() < deadline:
            if self.startup is not None and self.startup.cancelled.is_set():
                raise CalsRuntimeError(f"CALS {self.runner_name} startup for {self.alias!r} was cancelled.")
            if self.process.poll() is not None:
                raise CalsRuntimeError(
                    f"CALS {self.runner_name} for {self.alias!r} exited during startup with code "
                    f"{self.process.returncode}: {_tail_text(self.logs)}"
                )
            self._startup_watchdog()
            try:
                connection, response = self._request("GET", "/health", timeout=1)
            except CalsRuntimeError as error:
                last_health_failure = str(error)
                time.sleep(0.25)
                continue
            try:
                healthy, health_detail = self._health_ready(response)
            finally:
                connection.close()
            if healthy:
                connection, response = self._request("GET", "/v1/models", timeout=2)
                try:
                    if response.status != 200:
                        raise CalsRuntimeError(
                            f"CALS {self.runner_name} readiness check for {self.alias!r} failed at "
                            f"/v1/models: {self._response_detail(response)}"
                        )
                    data = json.loads(response.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise CalsRuntimeError(
                        f"CALS {self.runner_name} readiness check for {self.alias!r} received invalid JSON from "
                        "/v1/models."
                    ) from error
                finally:
                    connection.close()
                models = data.get("data") if isinstance(data, Mapping) else None
                if not isinstance(models, list):
                    raise CalsRuntimeError(
                        f"CALS {self.runner_name} readiness check for {self.alias!r} received an invalid "
                        "/v1/models response shape."
                    )
                if any(isinstance(model, Mapping) and model.get("id") == self.upstream_model_id for model in models):
                    if self.startup is not None:
                        self.startup.set_phase("ready")
                    return
                raise CalsRuntimeError(f"{self.runner_name} did not expose configured model alias {self.alias!r}.")
            last_health_failure = health_detail
            time.sleep(0.25)
        raise CalsRuntimeError(
            f"CALS {self.runner_name} for {self.alias!r} did not become healthy within "
            f"{self.startup_timeout} seconds; last /health result: {last_health_failure}; "
            f"server output: {_tail_text(self.logs)}"
        )

    @property
    def runner_name(self) -> str:
        model = self.config.models.get(self.alias)
        if model is not None and model.runner == "rusting_strata":
            return "rustingstrata"
        return "llama-server"

    def reset_performance(self) -> None:
        self._performance = LlamaPerformance()

    def performance(self) -> LlamaPerformance:
        return self._performance

    def _set_timings(self, data: Mapping[str, Any]) -> None:
        timings = data.get("timings")
        if not isinstance(timings, Mapping):
            return
        self._performance = LlamaPerformance(
            prompt_tokens=int(timings.get("prompt_n", 0)),
            prompt_seconds=float(timings.get("prompt_ms", 0.0)) / 1000,
            generated_tokens=int(timings.get("predicted_n", 0)),
            generation_seconds=float(timings.get("predicted_ms", 0.0)) / 1000,
        )

    def complete(
        self,
        path: str,
        payload: Mapping[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        connection, response = self._request("POST", path, payload, timeout=self.startup_timeout)
        with self._connection_lock:
            self._active_connections[connection] = cancel_event
            if cancel_event is not None and cancel_event.is_set():
                connection.close()
        try:
            raw = response.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CalsRuntimeError(f"CALS llama-server returned invalid JSON for {self.alias!r}.") from error
            if response.status >= 400:
                message = self._redact_text(str(data.get("error", {}).get("message", data)))
                raise CalsRuntimeError(f"CALS llama-server request failed for {self.alias!r}: {message}")
            if not isinstance(data, dict):
                raise CalsRuntimeError("CALS llama-server returned a non-object completion response.")
            self._set_timings(data)
            return data
        finally:
            with self._connection_lock:
                self._active_connections.pop(connection, None)
            connection.close()

    def stream(
        self,
        path: str,
        payload: Mapping[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        connection, response = self._request("POST", path, payload, timeout=self.startup_timeout)
        with self._connection_lock:
            self._active_connections[connection] = cancel_event
            if cancel_event is not None and cancel_event.is_set():
                connection.close()
        try:
            if response.status >= 400:
                raw = response.read()
                try:
                    data = json.loads(raw.decode("utf-8"))
                    message = self._redact_text(str(data.get("error", {}).get("message", data)))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    message = self._redact_text(raw.decode("utf-8", errors="replace"))
                raise CalsRuntimeError(f"CALS llama-server request failed for {self.alias!r}: {message}")
            while True:
                line = response.fp.readline() if response.fp is not None else b""
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                payload_text = line[5:].strip()
                if payload_text == b"[DONE]":
                    break
                try:
                    data = json.loads(payload_text.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise CalsRuntimeError(f"CALS llama-server emitted invalid SSE JSON for {self.alias!r}.") from error
                if not isinstance(data, dict):
                    raise CalsRuntimeError("CALS llama-server emitted a non-object SSE response.")
                self._set_timings(data)
                yield data
        finally:
            with self._connection_lock:
                self._active_connections.pop(connection, None)
            connection.close()

    def cancel(self, cancel_event: threading.Event | None = None) -> None:
        with self._connection_lock:
            connections = [
                conn for conn, ev in self._active_connections.items()
                if cancel_event is None or ev is cancel_event
            ]
        for connection in connections:
            connection.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.cancel()
        if self.process.poll() is None:
            self._terminate_process()
            try:
                self.process.wait(timeout=self.shutdown_timeout)
            except subprocess.TimeoutExpired:
                logger.error(
                    "CALS could not stop llama-server for %s within %s seconds; terminating the owned process.",
                    self.alias,
                    self.shutdown_timeout,
                )
                self._kill_process()
                self.process.wait()
        if self._log_thread is not None:
            self._log_thread.join(timeout=5)
        if self.socket_path is not None:
            try:
                self.socket_path.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Failed to remove CALS socket %s: %s", self.socket_path, error)

    def _terminate_process(self) -> None:
        self.process.terminate()

    def _kill_process(self) -> None:
        self.process.kill()


def _transport(alias: str, runner: str = "llama_server") -> tuple[str, Path | None]:
    if os.name != "nt" and runner == "llama_server":
        socket_path = Path(tempfile.gettempdir()) / f"cals-{os.getpid()}-{secrets.token_hex(8)}.sock"
        return str(socket_path), socket_path
    return _loopback_transport()


def _loopback_transport() -> tuple[str, None]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return str(probe.getsockname()[1]), None


def create_runtime(
    config: CalsConfig,
    alias: str,
    paths: Mapping[str, Path],
    startup: RuntimeStartup | None = None,
) -> LlamaRuntime:
    validate_llama_server_install(config)
    model = config.models[alias]
    endpoint, socket_path = _transport(alias, model.runner)
    api_key = secrets.token_urlsafe(32)
    command = build_server_command(config, alias, paths, endpoint, api_key)
    model_size = model_file_size(paths[alias])
    assert model.multimodal is not None
    assert model.speculative is not None
    if model.ple is not None:
        model_size += paths[ple_path_key(alias)].stat().st_size
    if model.multimodal.projector is not None:
        model_size += paths[projector_path_key(alias)].stat().st_size
    if model.speculative.mode == "draft_dflash":
        model_size += paths[dflash_path_key(alias)].stat().st_size
    elif model.speculative.mode == "draft_mtp" and model.speculative.file is not None:
        model_size += paths[mtp_path_key(alias)].stat().st_size
    elif model.speculative.model is not None:
        model_size += paths[model.speculative.model].stat().st_size
    env: dict[str, str] | None = None
    if model.runner == "rusting_strata":
        env = dict(os.environ)
        env["STRATA_NO_UPDATE_CHECK"] = "1"
        if model.multimodal.projector is not None and not model.multimodal.use_gpu:
            env["STRATA_VISION_CPU"] = "1"
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
    except OSError as error:
        raise CalsRuntimeError(f"Failed to start CALS llama-server for {alias!r}: {error}") from error
    runtime = LlamaRuntime(alias, config, paths, model_size, endpoint, api_key, socket_path, process, startup=startup)
    runtime.start_log_drain()
    try:
        runtime.wait_ready()
        return runtime
    except Exception as error:
        runtime.close()
        if model.speculative.mode == "draft_dflash":
            raise CalsRuntimeError(
                f"CALS DFlash startup failed for {alias!r}; no non-speculative fallback was attempted: {error}"
            ) from error
        raise
