from __future__ import annotations

import http.client
import json
import logging
import os
import platform
import re
import secrets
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
    VllmConfig,
    dflash_path_key,
    projector_path_key,
    vllm_dflash_path_key,
    vllm_launcher_path_key,
)
from .errors import CalsDependencyError, CalsRuntimeError


logger = logging.getLogger("cals.runtime")

_BASE_CAPABILITIES = (
    "--model",
    "--offline",
    "--no-webui",
    "--parallel",
    "--no-cont-batching",
    "--cache-prompt",
    "--jinja",
    "--api-key",
    "--host",
    "--port",
    "--load-mode",
)
_VLLM_BASE_CAPABILITIES = (
    "--served-model-name",
    "--host",
    "--port",
    "--api-key",
    "--gpu-memory-utilization",
    "--max-model-len",
    "--max-num-seqs",
)
_VLLM_STARTUP_HEARTBEAT_SECONDS = 30.0
_VLLM_STARTUP_NO_OUTPUT_WARNING_SECONDS = 120.0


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
        assert model.speculative is not None
        if model.chat_format is not None:
            required.add("--chat-template")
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
    return required


def validate_llama_server_install(config: CalsConfig) -> str:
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
    return version_text


def _vllm_model(config: CalsConfig, alias: str) -> tuple[ModelConfig, VllmConfig]:
    try:
        model = config.models[alias]
    except KeyError as error:
        raise CalsRuntimeError(f"Unknown CALS model alias {alias!r}.") from error
    if model.runner != "vllm" or model.vllm is None:
        raise CalsRuntimeError(f"CALS model {alias!r} is not configured for the vllm runner.")
    return model, model.vllm


def _vllm_executable(profile: VllmConfig) -> Path:
    return profile.profile_root / "venv" / "bin" / "vllm"


def _run_profile_command(command: list[str], description: str, timeout: int = 10) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except OSError as error:
        raise CalsDependencyError(f"Unable to run CALS vllm {description}: {error}") from error
    except subprocess.TimeoutExpired as error:
        raise CalsDependencyError(f"CALS vllm {description} timed out during validation.") from error
    output = f"{result.stdout}\n{result.stderr}".strip()
    if result.returncode != 0:
        raise CalsDependencyError(f"CALS vllm {description} failed: {output or 'no output'}.")
    return output


def validate_vllm_profile(config: CalsConfig, alias: str, paths: Mapping[str, Path]) -> str:
    if os.name == "nt":
        raise CalsDependencyError("CALS vllm runner requires native Linux or WSL2; Windows-native vllm is unsupported.")
    _, profile = _vllm_model(config, alias)
    launcher = paths.get(vllm_launcher_path_key(alias))
    model_path = paths.get(alias)
    if launcher is None or not _path_is_executable(launcher):
        raise CalsDependencyError(f"CALS vllm launcher for {alias!r} does not exist or is not executable.")
    if model_path is None or not model_path.is_dir():
        raise CalsDependencyError(f"CALS vllm model directory for {alias!r} does not exist.")
    missing_model_files = [
        name for name in ("config.json", "tokenizer.json") if not (model_path / name).is_file()
    ]
    if missing_model_files or not any(model_path.glob("*.safetensors")):
        missing = ", ".join([*missing_model_files, "model .safetensors weights"])
        raise CalsDependencyError(
            f"CALS vllm model directory for {alias!r} is not a prepared syv_qwen38_single model: missing {missing}."
        )
    if profile.dflash_dir is not None:
        dflash_path = paths.get(vllm_dflash_path_key(alias))
        if dflash_path is None or not (dflash_path / "config.json").is_file() or not any(dflash_path.glob("*.safetensors")):
            raise CalsDependencyError(
                f"CALS vllm DFlash2 drafter for {alias!r} is not a prepared syv_qwen38_single model."
            )
    revision = _run_profile_command(
        ["git", "-C", str(profile.profile_root), "rev-parse", "HEAD"],
        f"profile revision check for {alias!r}",
    ).strip()
    if revision != profile.profile_revision:
        raise CalsDependencyError(
            f"CALS vllm profile for {alias!r} is at {revision!r}; expected pinned revision "
            f"{profile.profile_revision!r}."
        )
    status = _run_profile_command(
        ["git", "-C", str(profile.profile_root), "status", "--porcelain", "--untracked-files=no"],
        f"profile cleanliness check for {alias!r}",
    )
    if status:
        raise CalsDependencyError(f"CALS vllm profile for {alias!r} has tracked local modifications.")
    executable = _vllm_executable(profile)
    if not _path_is_executable(executable):
        raise CalsDependencyError(f"CALS vllm executable does not exist or is not executable: {executable}.")
    version = _run_profile_command([str(executable), "--version"], f"version check for {alias!r}", timeout=60)
    if re.search(r"\b0\.28(?:\.\d+)?\b", version) is None:
        raise CalsDependencyError(f"CALS vllm profile for {alias!r} requires vLLM 0.28.x, got: {version}.")
    help_text = _run_profile_command(
        [str(executable), "serve", "--help=all"],
        f"capability check for {alias!r}",
        timeout=60,
    )
    required = set(_VLLM_BASE_CAPABILITIES)
    if profile.prefix_cache:
        required.add("--enable-prefix-caching")
    if profile.tools:
        required.update(("--enable-auto-tool-choice", "--tool-call-parser"))
    if profile.vision:
        required.update(("--limit-mm-per-prompt", "--mm-processor-kwargs"))
    else:
        required.add("--language-model-only")
    if profile.speculative_mode != "off":
        required.add("--speculative-config")
    missing = sorted(capability for capability in required if capability not in help_text)
    if missing:
        raise CalsDependencyError(
            f"CALS vllm profile for {alias!r} lacks required capability "
            f"{', '.join(repr(capability) for capability in missing)}."
        )
    return version


def build_vllm_environment(
    config: CalsConfig,
    alias: str,
    paths: Mapping[str, Path],
    endpoint: str,
    api_key: str,
) -> dict[str, str]:
    _, profile = _vllm_model(config, alias)
    model_path = paths[alias]
    allowed_parent_environment = (
        "HOME",
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "XDG_CACHE_HOME",
        "HF_HOME",
    )
    environment = {
        key: os.environ[key]
        for key in allowed_parent_environment
        if key in os.environ
    }
    environment.update(
        {
            "HOST": "127.0.0.1",
            "PORT": endpoint,
            "VLLM_API_KEY": api_key,
            "MODEL": str(model_path),
            "SPEC": profile.speculative_mode,
            "CTX": profile.context_profile,
            "PREFIX_CACHE": "1" if profile.prefix_cache else "0",
            "TOOLS": "1" if profile.tools else "0",
            "VISION": "1" if profile.vision else "0",
            "VISION_OFFLOAD": "1",
            "GPU_UTIL": str(profile.gpu_memory_utilization),
            "MAX_SEQS": str(profile.max_sequences),
        }
    )
    if profile.dflash_dir is not None:
        environment["DRAFT"] = str(paths[vllm_dflash_path_key(alias)])
    if os.environ.get("WSL_DISTRO_NAME") or "microsoft" in platform.release().lower():
        environment["VLLM_WSL2_ENABLE_PIN_MEMORY"] = "1"
    return environment


def build_vllm_command(config: CalsConfig, alias: str, paths: Mapping[str, Path]) -> list[str]:
    _vllm_model(config, alias)
    return [str(paths[vllm_launcher_path_key(alias)])]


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
    if runtime.n_threads is not None:
        args.extend(("--threads", str(runtime.n_threads)))
    if runtime.n_threads_batch is not None:
        args.extend(("--threads-batch", str(runtime.n_threads_batch)))
    if runtime.type_k is not None:
        args.extend(("--cache-type-k", runtime.type_k))
    if runtime.type_v is not None:
        args.extend(("--cache-type-v", runtime.type_v))
    if model.chat_format is not None:
        args.extend(("--chat-template", model.chat_format))
    if model.runtime.verbose:
        args.extend(("--verbosity", "4"))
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
    args = [
        str(config.llama_server.executable),
        "--offline",
        "--no-webui",
        "--parallel",
        "1",
        "--no-cont-batching",
        "--cache-prompt",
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
    ]
    if os.name != "nt":
        args.extend(("--port", "0"))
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
    _active_connection: http.client.HTTPConnection | None = field(default=None, init=False, repr=False)
    _connection_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _performance: LlamaPerformance = field(default_factory=LlamaPerformance, init=False, repr=False)
    _log_thread: threading.Thread | None = field(default=None, init=False, repr=False)

    @property
    def startup_timeout(self) -> int:
        return self.config.llama_server.startup_timeout

    @property
    def shutdown_timeout(self) -> int:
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

    def _startup_heartbeat(self, last_heartbeat: float) -> float:
        if not isinstance(self, VllmRuntime) or self.startup is None:
            return last_heartbeat
        now = time.monotonic()
        if now - last_heartbeat < _VLLM_STARTUP_HEARTBEAT_SECONDS:
            return last_heartbeat
        snapshot = self.startup.snapshot()
        latest = self.startup.latest_output or "no vLLM output captured yet"
        logger.info(
            "CALS[%s] vLLM startup phase=%s elapsed=%ss output_idle=%ss latest=%s",
            self.alias,
            snapshot["phase"],
            snapshot["elapsed_seconds"],
            snapshot["last_output_seconds_ago"],
            latest,
        )
        if (
            snapshot["last_output_seconds_ago"] is not None
            and snapshot["last_output_seconds_ago"] >= _VLLM_STARTUP_NO_OUTPUT_WARNING_SECONDS
        ):
            logger.warning(
                "CALS[%s] vLLM startup has produced no output for %ss during %s; "
                "continuing while the owned process remains alive.",
                self.alias,
                snapshot["last_output_seconds_ago"],
                snapshot["phase"],
            )
        return now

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
        if isinstance(body, Mapping) and body.get("status") == "ok":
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
        if body is not None:
            headers["Content-Type"] = "application/json"
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
        except OSError as error:
            connection.close()
            raise CalsRuntimeError(f"CALS llama-server request failed for {self.alias!r}: {error}") from error
        return connection, response

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        last_heartbeat = time.monotonic()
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
            last_heartbeat = self._startup_heartbeat(last_heartbeat)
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

    def complete(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        connection, response = self._request("POST", path, payload, timeout=self.startup_timeout)
        with self._connection_lock:
            self._active_connection = connection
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
                if self._active_connection is connection:
                    self._active_connection = None
            connection.close()

    def stream(self, path: str, payload: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        connection, response = self._request("POST", path, payload, timeout=self.startup_timeout)
        with self._connection_lock:
            self._active_connection = connection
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
                if self._active_connection is connection:
                    self._active_connection = None
            connection.close()

    def cancel(self) -> None:
        with self._connection_lock:
            connection = self._active_connection
        if connection is not None:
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


@dataclass
class VllmRuntime(LlamaRuntime):
    runner_config: VllmConfig | None = None
    _engine_pid: int | None = field(default=None, init=False, repr=False)

    @property
    def upstream_model_id(self) -> str:
        return "qwen3.8-27b"

    @property
    def startup_timeout(self) -> int:
        assert self.runner_config is not None
        return self.runner_config.startup_timeout

    @property
    def shutdown_timeout(self) -> int:
        assert self.runner_config is not None
        return self.runner_config.shutdown_timeout

    @property
    def runner_name(self) -> str:
        return "vLLM"

    def _record_log_line(self, text: str) -> None:
        match = re.search(r"\(EngineCore pid=(\d+)\)", text)
        if match is not None:
            self._engine_pid = int(match.group(1))
        super()._record_log_line(text)

    def _startup_phase(self, text: str) -> str:
        lower = text.lower()
        if "loading safetensors checkpoint shards" in lower or "loading model from scratch" in lower:
            return "loading_weights"
        if "torch.compile" in lower or "dynamo bytecode" in lower or "compiling a graph" in lower:
            return "compiling"
        if "saved aot compiled function" in lower or "initial profiling/warmup" in lower:
            return "warming_up"
        if "enginecore" in lower:
            return "starting_engine"
        if "api server" in lower:
            return "starting_api"
        return "initializing"

    def _startup_watchdog(self) -> None:
        if self._engine_pid is None:
            return
        try:
            os.kill(self._engine_pid, 0)
        except ProcessLookupError as error:
            raise CalsRuntimeError(
                f"CALS vLLM engine process {self._engine_pid} for {self.alias!r} exited during startup."
            ) from error
        except PermissionError:
            return

    def _health_ready(self, response: http.client.HTTPResponse) -> tuple[bool, str]:
        if response.status == 200:
            response.read()
            return True, "HTTP 200"
        return False, self._response_detail(response)

    def _terminate_process(self) -> None:
        if self.process.pid is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

    def _kill_process(self) -> None:
        if self.process.pid is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return

    def _private_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        private_payload = dict(payload)
        private_payload["model"] = self.upstream_model_id
        return private_payload

    def complete(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return super().complete(path, self._private_payload(payload))

    def stream(self, path: str, payload: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        yield from super().stream(path, self._private_payload(payload))


def _transport(alias: str) -> tuple[str, Path | None]:
    if os.name != "nt":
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
    if config.models[alias].runner == "vllm":
        return create_vllm_runtime(config, alias, paths, startup)
    validate_llama_server_install(config)
    endpoint, socket_path = _transport(alias)
    api_key = secrets.token_urlsafe(32)
    command = build_server_command(config, alias, paths, endpoint, api_key)
    model = config.models[alias]
    model_size = paths[alias].stat().st_size
    assert model.multimodal is not None
    assert model.speculative is not None
    if model.multimodal.projector is not None:
        model_size += paths[projector_path_key(alias)].stat().st_size
    if model.speculative.mode == "draft_dflash":
        model_size += paths[dflash_path_key(alias)].stat().st_size
    elif model.speculative.model is not None:
        model_size += paths[model.speculative.model].stat().st_size
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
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


def create_vllm_runtime(
    config: CalsConfig,
    alias: str,
    paths: Mapping[str, Path],
    startup: RuntimeStartup | None = None,
) -> VllmRuntime:
    _, profile = _vllm_model(config, alias)
    validate_vllm_profile(config, alias, paths)
    endpoint, socket_path = _loopback_transport()
    api_key = secrets.token_urlsafe(32)
    command = build_vllm_command(config, alias, paths)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=build_vllm_environment(config, alias, paths, endpoint, api_key),
            start_new_session=True,
        )
    except OSError as error:
        raise CalsRuntimeError(f"Failed to start CALS vllm profile for {alias!r}: {error}") from error
    runtime = VllmRuntime(
        alias,
        config,
        paths,
        profile.resident_bytes,
        endpoint,
        api_key,
        None,
        process,
        runner_config=profile,
        startup=startup,
    )
    logger.info(
        "CALS[%s] starting vLLM; first launch can take several minutes for torch.compile, "
        "CUDA graph capture, and initial profiling/warmup (timeout: %ss).",
        alias,
        profile.startup_timeout,
    )
    runtime.start_log_drain()
    try:
        runtime.wait_ready()
        return runtime
    except Exception:
        runtime.close()
        raise
