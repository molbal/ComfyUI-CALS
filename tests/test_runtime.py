from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from cals.errors import CalsDependencyError, CalsRuntimeError
from cals.runtime import LlamaRuntime, build_server_command, create_runtime, validate_llama_server_install
from helpers import make_config


class FakeProcess:
    def __init__(self, returncode: int | None = None) -> None:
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
