from __future__ import annotations

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import signal
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from cals.errors import CalsDependencyError, CalsRuntimeError
from cals.runtime import (
    LlamaRuntime,
    RuntimeStartup,
    VllmRuntime,
    build_server_command,
    build_vllm_command,
    build_vllm_environment,
    create_runtime,
    create_vllm_runtime,
    validate_llama_server_install,
    validate_vllm_profile,
)
from helpers import make_config, make_vllm_config


class FakeProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self.pid = 123
        self.returncode = returncode
        self.stdout = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class FakeResponse:
    def __init__(self, status: int, data: bytes, reason: str = "") -> None:
        self.status = status
        self._data = data
        self.reason = reason

    def read(self) -> bytes:
        return self._data


class FakeConnection:
    @staticmethod
    def close() -> None:
        return None


def _command_options(command: list[str]) -> dict[str, str | None]:
    options: dict[str, str | None] = {}
    index = 0
    while index < len(command):
        item = command[index]
        if item.startswith("--"):
            value = command[index + 1] if index + 1 < len(command) and not command[index + 1].startswith("--") else None
            options[item] = value
        index += 1
    return options


def test_build_server_command_for_non_speculative_model(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path)

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert command[:10] == [
        str(config.llama_server.executable),
        "--offline",
        "--no-webui",
        "--parallel",
        "1",
        "--no-cont-batching",
        "--cache-prompt",
        "--jinja",
        "--api-key",
        "secret",
    ]
    assert options["--model"] == str(paths["target"])
    assert options["--alias"] == "target"
    assert options["--host"] == "49152"
    assert options["--spec-type"] == "none"
    assert options["--gpu-layers"] == "0"
    assert options["--load-mode"] == "mmap"
    assert "--model-draft" not in options


def test_build_server_command_for_ordinary_draft_model(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, speculative_mode="draft_model", draft_alias="draft")

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert options["--spec-type"] == "draft-simple"
    assert options["--model-draft"] == str(paths["draft"])
    assert options["--spec-draft-n-max"] == "4"
    assert options["--spec-draft-n-min"] == "1"
    assert options["--spec-draft-p-min"] == "0.2"
    assert options["--gpu-layers-draft"] == "all"


def test_build_server_command_for_dflash_multimodal_model(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, projector=True, dflash=True)

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert options["--mmproj"] == str(paths["target:projector"])
    assert "--mmproj-offload" in options
    assert options["--spec-type"] == "draft-dflash"
    assert options["--model-draft"] == str(paths["target:dflash"])
    assert options["--spec-draft-n-max"] == "4"


def test_executable_validation_requires_all_configured_capabilities(tmp_path: Path) -> None:
    config, _ = make_config(tmp_path, projector=True, dflash=True)
    executable = config.llama_server.executable
    executable.write_text("fake", encoding="utf-8")
    executable.chmod(0o755)
    capability_text = " ".join(
        [
            "--model", "--offline", "--no-webui", "--parallel", "--no-cont-batching",
            "--cache-prompt", "--jinja", "--api-key", "--host", "--port", "--load-mode", "--mmproj",
            "--spec-type", "draft-dflash", "--model-draft", "--spec-draft-n-max",
            "--spec-draft-n-min", "--spec-draft-p-min",
        ]
    )
    results = [
        SimpleNamespace(returncode=0, stdout="llama-server fake 1", stderr=""),
        SimpleNamespace(returncode=0, stdout=capability_text, stderr=""),
    ]

    with patch("cals.runtime.subprocess.run", side_effect=results) as run:
        assert validate_llama_server_install(config) == "llama-server fake 1"

    assert [call.args[0] for call in run.call_args_list] == [
        [str(executable), "--version"],
        [str(executable), "--help"],
    ]


def test_executable_validation_reports_missing_dflash_support(tmp_path: Path) -> None:
    config, _ = make_config(tmp_path, dflash=True)
    config.llama_server.executable.write_text("fake", encoding="utf-8")
    config.llama_server.executable.chmod(0o755)
    results = [
        SimpleNamespace(returncode=0, stdout="version 123", stderr=""),
        SimpleNamespace(returncode=0, stdout=" ".join(["--model", "--offline"]), stderr=""),
    ]

    with patch("cals.runtime.subprocess.run", side_effect=results):
        with pytest.raises(CalsDependencyError, match="lacks required capability"):
            validate_llama_server_install(config)


def test_startup_exit_includes_bounded_server_diagnostics(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path)
    runtime = LlamaRuntime(
        "target",
        config,
        paths,
        1,
        "49152",
        "secret",
        None,
        FakeProcess(returncode=17),
        logs=deque(["load failed", "unsupported architecture"], maxlen=2),
    )

    with pytest.raises(CalsRuntimeError, match=r"exited during startup with code 17: load failed\nunsupported architecture"):
        runtime.wait_ready()


def test_dflash_startup_failure_never_retries_without_dflash(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, dflash=True)
    process = FakeProcess(returncode=1)

    with (
        patch("cals.runtime.validate_llama_server_install"),
        patch("cals.runtime.subprocess.Popen", return_value=process) as popen,
        patch.object(LlamaRuntime, "start_log_drain"),
        patch.object(LlamaRuntime, "wait_ready", side_effect=CalsRuntimeError("native DFlash failure")),
    ):
        with pytest.raises(CalsRuntimeError, match="no non-speculative fallback was attempted"):
            create_runtime(config, "target", paths)

    command = popen.call_args.args[0]
    assert _command_options(command)["--spec-type"] == "draft-dflash"
    assert process.terminated is False


def test_vllm_profile_validation_and_sanitized_launcher_environment(tmp_path: Path) -> None:
    config, paths = make_vllm_config(tmp_path)
    capability_text = " ".join(
        [
            "--served-model-name", "--host", "--port", "--api-key",
            "--gpu-memory-utilization", "--max-model-len", "--max-num-seqs",
            "--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser",
            "--language-model-only", "--speculative-config",
        ]
    )
    results = [
        SimpleNamespace(returncode=0, stdout="8d09ec58eb8d7093b1b52591600e90df7f557b7c\n", stderr=""),
        SimpleNamespace(returncode=0, stdout="", stderr=""),
        SimpleNamespace(returncode=0, stdout="vLLM 0.28.0", stderr=""),
        SimpleNamespace(returncode=0, stdout=capability_text, stderr=""),
    ]

    with (
        patch("cals.runtime.os.name", "posix"),
        patch("cals.runtime.subprocess.run", side_effect=results),
    ):
        assert validate_vllm_profile(config, "qwen38", paths) == "vLLM 0.28.0"

    environment = build_vllm_environment(config, "qwen38", paths, "49152", "secret")
    assert build_vllm_command(config, "qwen38", paths) == [str(paths["qwen38:vllm_launcher"])]
    assert environment["HOST"] == "127.0.0.1"
    assert environment["PORT"] == "49152"
    assert environment["VLLM_API_KEY"] == "secret"
    assert environment["MODEL"] == str(paths["qwen38"])
    assert environment["DRAFT"] == str(paths["qwen38:vllm_dflash"])
    assert environment["SPEC"] == "dflash2"
    assert environment["CTX"] == "fast"
    assert environment["MAX_SEQS"] == "8"
    assert "EXTRA_ARGS" not in environment


def test_vllm_profile_rejects_revision_mismatch(tmp_path: Path) -> None:
    config, paths = make_vllm_config(tmp_path)
    results = [SimpleNamespace(returncode=0, stdout="not-the-pinned-revision\n", stderr="")]

    with (
        patch("cals.runtime.os.name", "posix"),
        patch("cals.runtime.subprocess.run", side_effect=results),
        pytest.raises(CalsDependencyError, match="expected pinned revision"),
    ):
        validate_vllm_profile(config, "qwen38", paths)


def test_vllm_runtime_owns_process_group(tmp_path: Path) -> None:
    config, paths = make_vllm_config(tmp_path)
    process = FakeProcess()

    with (
        patch("cals.runtime.validate_vllm_profile"),
        patch("cals.runtime.subprocess.Popen", return_value=process) as popen,
        patch.object(VllmRuntime, "start_log_drain"),
        patch.object(VllmRuntime, "wait_ready"),
    ):
        runtime = create_vllm_runtime(config, "qwen38", paths)

    assert popen.call_args.kwargs["start_new_session"] is True
    assert popen.call_args.kwargs["env"]["HOST"] == "127.0.0.1"
    assert runtime.upstream_model_id == "qwen3.8-27b"
    with patch.object(LlamaRuntime, "complete", return_value={}) as complete:
        runtime.complete("/v1/chat/completions", {"model": "qwen38"})
    assert complete.call_args.args == (
        "/v1/chat/completions",
        {"model": "qwen3.8-27b"},
    )
    with patch("cals.runtime.os.killpg", create=True) as killpg:
        runtime.close()
    killpg.assert_called_once_with(process.pid, signal.SIGTERM)


def test_vllm_startup_reports_compile_heartbeat_and_normal_readiness(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config, paths = make_vllm_config(tmp_path)
    startup = RuntimeStartup("qwen38", "vllm", started_at=0)
    startup.last_output_at = 0
    startup.latest_output = "Compiling a graph for compile range (1, 2048)"
    startup.phase = "compiling"
    runtime = VllmRuntime(
        "qwen38",
        config,
        paths,
        1,
        "49152",
        "secret",
        None,
        FakeProcess(),
        runner_config=config.models["qwen38"].vllm,
        startup=startup,
    )

    caplog.set_level(logging.INFO, logger="cals.runtime")
    with patch("cals.runtime.time.monotonic", return_value=130):
        assert runtime._startup_heartbeat(0) == 130
    assert "phase=compiling elapsed=130s output_idle=130s" in caplog.text
    assert "no output for 130s" in caplog.text

    responses = [
        (FakeConnection(), FakeResponse(200, b"")),
        (FakeConnection(), FakeResponse(200, b'{"data":[{"id":"qwen3.8-27b"}]}')),
    ]
    with patch.object(runtime, "_request", side_effect=responses):
        runtime.wait_ready()
    assert startup.snapshot()["phase"] == "ready"


def test_vllm_readiness_uses_bearer_key_with_empty_health_response(tmp_path: Path) -> None:
    requests: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append((self.path, self.headers.get("Authorization", "")))
            if self.headers.get("Authorization") != "Bearer generated-private-key":
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = b'{"object":"list","data":[{"id":"qwen3.8-27b","object":"model"}]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config, paths = make_vllm_config(tmp_path)
        runtime = VllmRuntime(
            "qwen38",
            config,
            paths,
            1,
            str(server.server_port),
            "generated-private-key",
            None,
            FakeProcess(),
            runner_config=config.models["qwen38"].vllm,
        )
        runtime.wait_ready()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

    assert requests == [
        ("/health", "Bearer generated-private-key"),
        ("/v1/models", "Bearer generated-private-key"),
    ]


def test_vllm_models_readiness_failure_redacts_private_key(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config, paths = make_vllm_config(tmp_path)
    runtime = VllmRuntime(
        "qwen38",
        config,
        paths,
        1,
        "49152",
        "generated-private-key",
        None,
        FakeProcess(),
        runner_config=config.models["qwen38"].vllm,
    )
    responses = [
        (FakeConnection(), FakeResponse(200, b"")),
        (
            FakeConnection(),
            FakeResponse(
                401,
                b'{"error":"expected Bearer generated-private-key"}',
                "Unauthorized",
            ),
        ),
    ]

    with (
        patch.object(runtime, "_request", side_effect=responses),
        pytest.raises(CalsRuntimeError, match=r"HTTP 401 Unauthorized.*Bearer \[redacted\]") as error,
    ):
        runtime.wait_ready()

    assert "generated-private-key" not in str(error.value)
    assert "generated-private-key" not in caplog.text


def test_vllm_startup_detects_dead_engine_and_cancellation_closes_process_group(tmp_path: Path) -> None:
    config, paths = make_vllm_config(tmp_path)
    startup = RuntimeStartup("qwen38", "vllm")
    process = FakeProcess()
    runtime = VllmRuntime(
        "qwen38",
        config,
        paths,
        1,
        "49152",
        "secret",
        None,
        process,
        runner_config=config.models["qwen38"].vllm,
        startup=startup,
    )
    runtime._engine_pid = 456

    with (
        patch("cals.runtime.os.kill", side_effect=ProcessLookupError),
        pytest.raises(CalsRuntimeError, match="engine process 456"),
    ):
        runtime.wait_ready()

    startup.cancelled.set()
    runtime._engine_pid = None
    with pytest.raises(CalsRuntimeError, match="startup for 'qwen38' was cancelled"):
        runtime.wait_ready()
    with patch("cals.runtime.os.killpg", create=True) as killpg:
        runtime.close()
    killpg.assert_called_once_with(process.pid, signal.SIGTERM)


def test_vllm_startup_timeout_includes_bounded_diagnostics(tmp_path: Path) -> None:
    config, paths = make_vllm_config(tmp_path)
    runtime = VllmRuntime(
        "qwen38",
        config,
        paths,
        1,
        "49152",
        "secret",
        None,
        FakeProcess(),
        logs=deque(["still compiling"], maxlen=1),
        runner_config=config.models["qwen38"].vllm,
    )

    with (
        patch("cals.runtime.time.monotonic", side_effect=(0, 0, config.models["qwen38"].vllm.startup_timeout)),
        pytest.raises(
            CalsRuntimeError,
            match=r"did not become healthy within 9 seconds; last /health result: no health response received; "
            r"server output: still compiling",
        ),
    ):
        runtime.wait_ready()
