from __future__ import annotations

import http.client
import json
import logging
import os
import secrets
import socket
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

from .config import CalsConfig, ModelConfig, dflash_path_key, projector_path_key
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


def _runtime_args(model: ModelConfig) -> list[str]:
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
    _active_connection: http.client.HTTPConnection | None = field(default=None, init=False, repr=False)
    _connection_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _performance: LlamaPerformance = field(default_factory=LlamaPerformance, init=False, repr=False)
    _log_thread: threading.Thread | None = field(default=None, init=False, repr=False)

    def start_log_drain(self) -> None:
        def drain() -> None:
            if self.process.stdout is None:
                return
            for line in self.process.stdout:
                text = line.rstrip()
                self.logs.append(text)
                logger.info("CALS[%s] %s", self.alias, text)

        self._log_thread = threading.Thread(target=drain, name=f"cals-log-{self.alias}", daemon=True)
        self._log_thread.start()

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.socket_path is not None:
            return _UnixHTTPConnection(self.socket_path, timeout)
        return http.client.HTTPConnection("127.0.0.1", int(self.endpoint), timeout=timeout)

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
        deadline = time.monotonic() + self.config.llama_server.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise CalsRuntimeError(
                    f"CALS llama-server for {self.alias!r} exited during startup with code "
                    f"{self.process.returncode}: {_tail_text(self.logs)}"
                )
            try:
                connection, response = self._request("GET", "/health", timeout=1)
            except CalsRuntimeError:
                time.sleep(0.25)
                continue
            try:
                healthy = response.status == 200 and json.loads(response.read().decode("utf-8")).get("status") == "ok"
            except (UnicodeDecodeError, json.JSONDecodeError):
                healthy = False
            finally:
                connection.close()
            if healthy:
                connection, response = self._request("GET", "/v1/models", timeout=2)
                try:
                    if response.status != 200:
                        raise CalsRuntimeError(f"llama-server returned HTTP {response.status} for /v1/models.")
                    data = json.loads(response.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise CalsRuntimeError("llama-server returned invalid JSON for /v1/models.") from error
                finally:
                    connection.close()
                if any(model.get("id") == self.alias for model in data.get("data", [])):
                    return
                raise CalsRuntimeError(f"llama-server did not expose configured model alias {self.alias!r}.")
            time.sleep(0.25)
        raise CalsRuntimeError(
            f"CALS llama-server for {self.alias!r} did not become healthy within "
            f"{self.config.llama_server.startup_timeout} seconds: {_tail_text(self.logs)}"
        )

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
        connection, response = self._request("POST", path, payload, timeout=self.config.llama_server.startup_timeout)
        with self._connection_lock:
            self._active_connection = connection
        try:
            raw = response.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CalsRuntimeError(f"CALS llama-server returned invalid JSON for {self.alias!r}.") from error
            if response.status >= 400:
                message = data.get("error", {}).get("message", data)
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
        connection, response = self._request("POST", path, payload, timeout=self.config.llama_server.startup_timeout)
        with self._connection_lock:
            self._active_connection = connection
        try:
            if response.status >= 400:
                raw = response.read()
                try:
                    data = json.loads(raw.decode("utf-8"))
                    message = data.get("error", {}).get("message", data)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    message = raw.decode("utf-8", errors="replace")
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
            self.process.terminate()
            try:
                self.process.wait(timeout=self.config.llama_server.shutdown_timeout)
            except subprocess.TimeoutExpired:
                logger.error(
                    "CALS could not stop llama-server for %s within %s seconds; terminating the owned process.",
                    self.alias,
                    self.config.llama_server.shutdown_timeout,
                )
                self.process.kill()
                self.process.wait()
        if self._log_thread is not None:
            self._log_thread.join(timeout=5)
        if self.socket_path is not None:
            try:
                self.socket_path.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Failed to remove CALS socket %s: %s", self.socket_path, error)


def _transport(alias: str) -> tuple[str, Path | None]:
    if os.name != "nt":
        socket_path = Path(tempfile.gettempdir()) / f"cals-{os.getpid()}-{secrets.token_hex(8)}.sock"
        return str(socket_path), socket_path
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return str(probe.getsockname()[1]), None


def create_runtime(config: CalsConfig, alias: str, paths: Mapping[str, Path]) -> LlamaRuntime:
    validate_llama_server_install(config)
    endpoint, socket_path = _transport(alias)
    api_key = secrets.token_urlsafe(32)
    command = build_server_command(config, alias, paths, endpoint, api_key)
    model = config.models[alias]
    model_size = paths[alias].stat().st_size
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
    runtime = LlamaRuntime(alias, config, paths, model_size, endpoint, api_key, socket_path, process)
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
