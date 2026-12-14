from __future__ import annotations

from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import signal
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from cals.config import load_config
from cals.errors import CalsDependencyError, CalsRuntimeError
from cals.runtime import (
    LlamaRuntime,
    RuntimeStartup,
    _STRATA_VISION_VRAM_HEADROOM_MIB,
    _strata_vram_margin_mib,
    build_server_command,
    create_runtime,
    validate_llama_server_install,
)
from helpers import make_config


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

    assert command[:11] == [
        str(config.llama_server.executable),
        "--offline",
        "--no-webui",
        "--parallel",
        "1",
        "--no-cont-batching",
        "--cache-prompt",
        "--no-context-shift",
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


def test_native_tools_use_the_bundled_qwen_jinja_template(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, native_tools=True)

    command = build_server_command(config, "target", paths, "49152", "secret")

    assert _command_options(command)["--chat-template-file"].endswith("qwen-native-tools.jinja")


def test_native_qwen_gguf_format_keeps_embedded_template(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, native_tools=True, native_tool_format="qwen_gguf")

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert "--chat-template-file" not in options
    assert "--special" not in options


def test_qwen4_profiles_build_parallel_engram_mtp_commands() -> None:
    config = load_config(Path(__file__).parents[1] / "cals.yaml")

    for alias, expected_ctx in (
        ("qwen4-35b-a3b", "262144"),
        ("qwen4-35b-a3b-fastvision", "196608"),
    ):
        model = config.models[alias]
        paths = {
            alias: Path(model.file),
            f"{alias}:ple": Path(model.ple),
            f"{alias}:projector": Path(model.multimodal.projector),
        }
        command = build_server_command(config, alias, paths, "49152", "secret")
        assert command[:5] == [
            "numactl",
            "--cpunodebind=1",
            "--membind=1",
            str(config.rusting_strata.executable),
            "serve",
        ]
        options = _command_options(command[5:])
        assert "--no-webui" in options
        assert options["--model"] == str(Path(model.file))
        assert options["--alias"] == alias
        assert options["--addr"] == "127.0.0.1:49152"
        assert options["--api-key"] == "secret"
        assert options["--ctx"] == expected_ctx
        assert options["--parallel"] == "1"
        assert options["--chunk"] == "2048"
        assert "--gpu" in options
        assert options["--backend"] == "cuda"
        assert options["--threads"] == "10"
        assert "--arena" in options
        assert options["--vram-margin"] == str(_strata_vram_margin_mib(config, model, paths, alias))
        assert options["--kv"] == "q8"
        assert options["--ple"] == str(Path(model.ple))
        assert options["--mmproj"] == str(Path(model.multimodal.projector))
        assert options["--mtp"] == "2"

    maxctx = config.models["qwen4-35b-a3b-maxctx"]
    paths = {
        "qwen4-35b-a3b-maxctx": Path(maxctx.file),
        "qwen4-35b-a3b-maxctx:ple": Path(maxctx.ple),
        "qwen4-35b-a3b-maxctx:projector": Path(maxctx.multimodal.projector),
    }
    command = build_server_command(config, "qwen4-35b-a3b-maxctx", paths, "49152", "secret")
    assert command[:4] == [
        "numactl",
        "--cpunodebind=1",
        "--membind=1",
        str(config.llama_server.executable),
    ]
    options = _command_options(command[3:])
    assert options["--parallel"] == "2"
    assert "--cont-batching" in options
    assert "--kv-unified" in options
    assert "--no-context-shift" in options
    assert options["--ctx-size"] == "512000"
    assert options["--gpu-layers"] == "all"
    assert options["--n-cpu-moe"] == "28"
    assert options["--moe-cache-mib"] == "1536"
    assert options["--moe-cache-cpu-share"] == "0.7"
    assert options["--threads"] == "10"
    assert options["--threads-batch"] == "10"
    assert options["--load-mode"] == "none"
    assert options["--lazy-mode"] == "off"
    assert options["--override-tensor"] == "per_layer_token_embd=CPU"
    assert options["--ple"] == str(Path(maxctx.ple))
    assert options["--model"] == str(Path(maxctx.file))
    assert options["--mmproj"] == str(Path(maxctx.multimodal.projector))
    assert "--no-mmproj-offload" in options
    assert options["--spec-type"] == "draft-mtp"
    assert options["--spec-draft-n-max"] == "2"
    assert "--model-draft" not in options
    assert "--chat-template-file" not in options


def test_native_muse_tools_use_the_bundled_atem_template(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, native_tools=True, native_tool_format="muse_glimmer")

    command = build_server_command(config, "target", paths, "49152", "secret")

    options = _command_options(command)
    assert options["--chat-template-file"].endswith("muse-glimmer-native-tools.jinja")
    assert "--special" in options


def test_strata_vram_margin_covers_gpu_vision_and_profile_override(tmp_path: Path) -> None:
    config = load_config(Path(__file__).parents[1] / "cals.yaml")
    assert config.rusting_strata is not None
    alias = "qwen4-35b-a3b"
    model = config.models[alias]
    assert model.multimodal is not None and model.runtime is not None

    projector = tmp_path / "mmproj.gguf"
    projector.write_bytes(b"\0" * (32 << 20))
    paths = {f"{alias}:projector": projector}
    global_margin = config.rusting_strata.vram_margin_mib

    # A CPU projector does not consume VRAM, so the global floor stands.
    cpu_vision = replace(model, multimodal=replace(model.multimodal, use_gpu=False))
    assert _strata_vram_margin_mib(config, cpu_vision, paths, alias) == global_margin

    # A GPU-resident projector is allocated after the expert budget commits, so it must
    # be covered by the floor together with its encode scratch.
    gpu_vision = replace(model, multimodal=replace(model.multimodal, use_gpu=True))
    assert (
        _strata_vram_margin_mib(config, gpu_vision, paths, alias)
        == 32 + _STRATA_VISION_VRAM_HEADROOM_MIB
    )

    # A profile-level value wins over the global one, and disables the floor when 0.
    overridden = replace(model, runtime=replace(model.runtime, vram_margin_mib=2048))
    assert _strata_vram_margin_mib(config, overridden, paths, alias) == 2048
    disabled = replace(model, runtime=replace(model.runtime, vram_margin_mib=0))
    assert _strata_vram_margin_mib(config, disabled, paths, alias) == 0


def test_build_server_command_for_native_mtp_model(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, speculative_mode="draft_mtp")

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert options["--spec-type"] == "draft-mtp"
    assert "--model-draft" not in options
    assert "--spec-draft-n-max" not in options


def test_build_server_command_for_external_shared_mtp_model(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, speculative_mode="draft_mtp", external_mtp=True)

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert options["--spec-type"] == "draft-mtp"
    assert options["--model-draft"] == str(paths["target:mtp"])
    assert options["--spec-draft-n-max"] == "4"
    assert options["--gpu-layers-draft"] == "all"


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




def test_build_server_command_keeps_projector_on_cpu_when_configured(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, projector=True, projector_use_gpu=False)

    command = build_server_command(config, "target", paths, "49152", "secret")
    options = _command_options(command)

    assert options["--mmproj"] == str(paths["target:projector"])
    assert "--no-mmproj-offload" in options
    assert "--mmproj-offload" not in options
def test_executable_validation_requires_all_configured_capabilities(tmp_path: Path) -> None:
    config, _ = make_config(tmp_path, projector=True, dflash=True)
    executable = config.llama_server.executable
    executable.write_text("fake", encoding="utf-8")
    executable.chmod(0o755)
    capability_text = " ".join(
        [
            "--model", "--offline", "--no-webui", "--parallel", "--no-cont-batching",
            "--cache-prompt", "--no-context-shift", "--jinja", "--api-key", "--host", "--port", "--load-mode", "--mmproj",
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


def test_executable_validation_requires_native_mtp_support(tmp_path: Path) -> None:
    config, _ = make_config(tmp_path, speculative_mode="draft_mtp")
    executable = config.llama_server.executable
    executable.write_text("fake", encoding="utf-8")
    executable.chmod(0o755)
    capabilities = [
        "--model", "--offline", "--no-webui", "--parallel", "--no-cont-batching",
        "--cache-prompt", "--no-context-shift", "--jinja", "--api-key", "--host", "--port",
        "--load-mode", "--spec-type",
    ]
    results = [
        SimpleNamespace(returncode=0, stdout="llama-server fake 1", stderr=""),
        SimpleNamespace(returncode=0, stdout=" ".join(capabilities), stderr=""),
    ]

    with patch("cals.runtime.subprocess.run", side_effect=results):
        with pytest.raises(CalsDependencyError, match="draft-mtp"):
            validate_llama_server_install(config)


def test_executable_validation_requires_external_mtp_capabilities(tmp_path: Path) -> None:
    config, _ = make_config(tmp_path, speculative_mode="draft_mtp", external_mtp=True)
    executable = config.llama_server.executable
    executable.write_text("fake", encoding="utf-8")
    executable.chmod(0o755)
    results = [
        SimpleNamespace(returncode=0, stdout="llama-server fake 1", stderr=""),
        SimpleNamespace(returncode=0, stdout="--model --spec-type draft-mtp", stderr=""),
    ]

    with patch("cals.runtime.subprocess.run", side_effect=results):
        with pytest.raises(CalsDependencyError, match="--gpu-layers-draft"):
            validate_llama_server_install(config)


def test_executable_validation_requires_numactl_when_numa_node_set(tmp_path: Path) -> None:
    cfg_path = tmp_path / "numa.yaml"
    cfg_path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: target
llama_server:
  executable: {tmp_path / 'llama-server.exe'}
models:
  target:
    file: target.gguf
    runtime:
      numa_node: 1
""",
        encoding="utf-8",
    )
    config = load_config(cfg_path)
    executable = config.llama_server.executable
    executable.write_text("fake", encoding="utf-8")
    executable.chmod(0o755)
    caps = "--model --offline --no-webui --parallel --no-cont-batching --cache-prompt --no-context-shift --jinja --api-key --host --port --load-mode"
    results = [
        SimpleNamespace(returncode=0, stdout="llama-server fake 1", stderr=""),
        SimpleNamespace(returncode=0, stdout=caps, stderr=""),
    ]
    with (
        patch("cals.runtime.subprocess.run", side_effect=results),
        patch("cals.runtime.shutil.which", return_value=None),
    ):
        with pytest.raises(CalsDependencyError, match="numactl"):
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
