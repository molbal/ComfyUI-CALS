from __future__ import annotations

from pathlib import Path

import pytest

from cals.config import (
    dflash_path_key,
    load_config,
    projector_path_key,
    resolve_model_path,
    resolve_model_paths,
    resolve_vllm_paths,
    vllm_dflash_path_key,
    vllm_launcher_path_key,
)
from cals.errors import CalsConfigError


def write_config(path: Path, model_file: str = "target.gguf", extra: str = "") -> None:
    path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: target
llama_server:
  executable: C:\\llama-server.exe
  startup_timeout: 30
  shutdown_timeout: 5
models:
  target:
    file: {model_file}
    runtime:
      n_ctx: 1024
      n_gpu_layers: 0
    speculative: {{mode: off}}
{extra}
""",
        encoding="utf-8",
    )


def test_loads_strict_config_and_environment_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "custom.yaml"
    write_config(path)
    monkeypatch.setenv("CALS_CONFIG", str(path))

    config = load_config()

    assert config.server.default_model == "target"
    assert config.models["target"].runtime.n_ctx == 1024
    assert config.models["target"].sampling.max_tokens == 512
    assert config.llama_server.executable == Path(r"C:\llama-server.exe")


@pytest.mark.parametrize(
    "model_file",
    [
        "../target.gguf",
        "nested/../../target.gguf",
        "C:\\models\\target.gguf",
        "/models/target.gguf",
        "target.bin",
    ],
)
def test_rejects_unsafe_model_paths(tmp_path: Path, model_file: str) -> None:
    path = tmp_path / "cals.yaml"
    write_config(path, model_file=model_file)

    with pytest.raises(CalsConfigError):
        load_config(path)


def test_rejects_unknown_keys_and_draft_aliases(tmp_path: Path) -> None:
    unknown = tmp_path / "unknown.yaml"
    write_config(unknown, extra="    unexpected: true")
    with pytest.raises(CalsConfigError, match="unknown keys"):
        load_config(unknown)

    missing_draft = tmp_path / "draft.yaml"
    missing_draft.write_text(
        """
version: 2
server:
  prefix: /cals
  default_model: target
llama_server:
  executable: C:\\llama-server.exe
models:
  target:
    file: target.gguf
    speculative:
      mode: draft_model
      model: missing
""",
        encoding="utf-8",
    )
    with pytest.raises(CalsConfigError, match="unknown alias"):
        load_config(missing_draft)


def test_alias_whitelist_and_exact_resolution(tmp_path: Path) -> None:
    config_path = tmp_path / "cals.yaml"
    write_config(config_path)
    config = load_config(config_path)
    root = tmp_path / "models"
    root.mkdir()
    target = root / "target.gguf"
    target.write_bytes(b"GGUF")
    (root / "target-extra.gguf").write_bytes(b"GGUF")

    assert resolve_model_path(config, "target", [root]) == target.resolve()
    assert resolve_model_paths(config, [root]) == {"target": target.resolve()}
    with pytest.raises(KeyError, match="Unknown CALS model alias"):
        resolve_model_path(config, "target.gguf", [root])

    target.unlink()
    with pytest.raises(FileNotFoundError, match="exact path"):
        resolve_model_path(config, "target", [root])


def test_multimodal_projector_uses_strict_exact_resolution(tmp_path: Path) -> None:
    config_path = tmp_path / "cals.yaml"
    write_config(
        config_path,
        extra="""    multimodal:
      projector: mmproj.gguf
      use_gpu: true""",
    )
    config = load_config(config_path)
    root = tmp_path / "models"
    root.mkdir()
    target = root / "target.gguf"
    projector = root / "mmproj.gguf"
    target.write_bytes(b"GGUF")
    projector.write_bytes(b"GGUF")

    assert config.models["target"].multimodal.use_gpu is True
    assert resolve_model_paths(config, [root]) == {
        "target": target.resolve(),
        projector_path_key("target"): projector.resolve(),
    }

    projector.unlink()
    with pytest.raises(FileNotFoundError, match="projector.*exact path"):
        resolve_model_paths(config, [root])


def test_dflash_sidecar_requires_a_strict_exact_path_and_is_accounted_for(tmp_path: Path) -> None:
    config_path = tmp_path / "cals.yaml"
    write_config(
        config_path,
        extra="""    speculative:
      mode: draft_dflash
      file: dflash.gguf""",
    )
    config = load_config(config_path)
    root = tmp_path / "models"
    root.mkdir()
    target = root / "target.gguf"
    sidecar = root / "dflash.gguf"
    target.write_bytes(b"target")
    sidecar.write_bytes(b"dflash")

    assert resolve_model_paths(config, [root]) == {
        "target": target.resolve(),
        dflash_path_key("target"): sidecar.resolve(),
    }

    sidecar.unlink()
    with pytest.raises(FileNotFoundError, match="DFlash sidecar.*exact path"):
        resolve_model_paths(config, [root])


@pytest.mark.parametrize(
    "document, error",
    [
        ("version: 1", "expected 2"),
        ("llama_server: {}", "executable"),
        ("llama_server:\n  executable: llama-server", "absolute executable"),
        ("llama_server:\n  executable: C:\\\\llama-server.exe\n  unexpected: true", "unknown keys"),
        ("models:\n  target:\n    file: target.gguf\n    speculative:\n      mode: draft_dflash", "file is required"),
    ],
)
def test_schema_v2_rejects_legacy_or_incomplete_server_configuration(
    tmp_path: Path,
    document: str,
    error: str,
) -> None:
    path = tmp_path / "invalid.yaml"
    baseline = """
version: 2
server:
  prefix: /cals
  default_model: target
llama_server:
  executable: C:\\llama-server.exe
models:
  target:
    file: target.gguf
"""
    if document.startswith("version:"):
        baseline = baseline.replace("version: 2", document)
    elif document.startswith("llama_server:"):
        start = baseline.index("llama_server:")
        end = baseline.index("models:", start)
        baseline = baseline[:start] + document + "\n" + baseline[end:]
    else:
        start = baseline.index("models:")
        baseline = baseline[:start] + document + "\n"
    path.write_text(baseline, encoding="utf-8")

    with pytest.raises(CalsConfigError, match=error):
        load_config(path)


@pytest.mark.parametrize("projector", ["../mmproj.gguf", "C:\\models\\mmproj.gguf", "/models/mmproj.gguf", "mmproj.bin"])
def test_rejects_unsafe_projector_paths(tmp_path: Path, projector: str) -> None:
    path = tmp_path / "cals.yaml"
    write_config(
        path,
        extra=f"""    multimodal:
      projector: {projector}""",
    )

    with pytest.raises(CalsConfigError):
        load_config(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", "-0.1"),
        ("top_p", "1.1"),
        ("top_k", "-1"),
        ("min_p", "1.1"),
        ("typical_p", "-0.1"),
        ("repeat_penalty", "0"),
        ("presence_penalty", "2.1"),
        ("frequency_penalty", "-2.1"),
    ],
)
def test_rejects_out_of_range_sampling_defaults(tmp_path: Path, field: str, value: str) -> None:
    path = tmp_path / "cals.yaml"
    write_config(
        path,
        extra=f"""    sampling:
      {field}: {value}""",
    )

    with pytest.raises(CalsConfigError, match=field):
        load_config(path)


def test_vllm_runner_uses_strict_generic_profile_and_delayed_resolution(tmp_path: Path) -> None:
    profile_root = tmp_path / "qwen38-profile"
    launcher = profile_root / "single-user" / "start_qwen.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    model_dir = profile_root / "models" / "prepared"
    model_dir.mkdir(parents=True)
    path = tmp_path / "cals.yaml"
    path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: qwen38
llama_server:
  executable: C:\\llama-server.exe
models:
  qwen38:
    runner: vllm
    vllm:
      profile: syv_qwen38_single
      profile_root: {profile_root.as_posix()}
      launcher: single-user/start_qwen.sh
      model_dir: models/prepared
      profile_revision: 8d09ec58eb8d7093b1b52591600e90df7f557b7c
    sampling:
      min_p: 0
""",
        encoding="utf-8",
    )

    config = load_config(path)
    assert config.models["qwen38"].runner == "vllm"
    assert config.models["qwen38"].vllm is not None
    assert resolve_model_paths(config, [tmp_path / "text_encoders"]) == {}
    assert resolve_vllm_paths(config, "qwen38") == {
        "qwen38": model_dir.resolve(),
        vllm_launcher_path_key("qwen38"): launcher.resolve(),
    }


def test_vllm_runner_allows_only_an_explicit_external_model_root(tmp_path: Path) -> None:
    profile_root = tmp_path / "qwen38-profile"
    launcher = profile_root / "single-user" / "start_qwen.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    model_root = tmp_path / "llama-models"
    model_dir = model_root / "Qwen3.8-27B-W4A16-AutoRound-fast"
    model_dir.mkdir(parents=True)
    path = tmp_path / "cals.yaml"
    path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: qwen38
llama_server:
  executable: C:\\llama-server.exe
models:
  qwen38:
    runner: vllm
    vllm:
      profile: syv_qwen38_single
      profile_root: {profile_root.as_posix()}
      launcher: single-user/start_qwen.sh
      model_root: {model_root.as_posix()}
      model_dir: Qwen3.8-27B-W4A16-AutoRound-fast
      profile_revision: 8d09ec58eb8d7093b1b52591600e90df7f557b7c
    sampling:
      min_p: 0
""",
        encoding="utf-8",
    )

    config = load_config(path)

    assert resolve_vllm_paths(config, "qwen38") == {
        "qwen38": model_dir.resolve(),
        vllm_launcher_path_key("qwen38"): launcher.resolve(),
    }


def test_vllm_runner_resolves_explicit_dflash_beneath_model_root(tmp_path: Path) -> None:
    profile_root = tmp_path / "qwen38-profile"
    launcher = profile_root / "single-user" / "start_qwen.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    model_root = tmp_path / "llama-models"
    model_dir = model_root / "Qwen3.8-27B-W4A16-AutoRound-fast"
    dflash_dir = model_root / "Qwen3.8-27B-DFlash2-W4A16"
    model_dir.mkdir(parents=True)
    dflash_dir.mkdir()
    path = tmp_path / "cals.yaml"
    path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: qwen38
llama_server:
  executable: C:\\llama-server.exe
models:
  qwen38:
    runner: vllm
    vllm:
      profile: syv_qwen38_single
      profile_root: {profile_root.as_posix()}
      launcher: single-user/start_qwen.sh
      model_root: {model_root.as_posix()}
      model_dir: Qwen3.8-27B-W4A16-AutoRound-fast
      dflash_dir: Qwen3.8-27B-DFlash2-W4A16
      profile_revision: 8d09ec58eb8d7093b1b52591600e90df7f557b7c
      speculative_mode: dflash2
    sampling:
      min_p: 0
""",
        encoding="utf-8",
    )

    config = load_config(path)

    assert resolve_vllm_paths(config, "qwen38") == {
        "qwen38": model_dir.resolve(),
        vllm_launcher_path_key("qwen38"): launcher.resolve(),
        vllm_dflash_path_key("qwen38"): dflash_dir.resolve(),
    }


@pytest.mark.parametrize(
    "model_body",
    [
        """runner: vllm
    file: target.gguf
    vllm:
      profile: syv_qwen38_single
      profile_root: /opt/qwen
      launcher: single-user/start_qwen.sh
      model_dir: models/prepared
      profile_revision: 8d09ec58eb8d7093b1b52591600e90df7f557b7c""",
        """runner: vllm
    vllm:
      profile: other
      profile_root: /opt/qwen
      launcher: ../start_qwen.sh
      model_dir: models/prepared
      profile_revision: invalid""",
    ],
)
def test_vllm_runner_rejects_non_profile_fields_and_unsafe_config(tmp_path: Path, model_body: str) -> None:
    path = tmp_path / "invalid-vllm.yaml"
    path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: target
llama_server:
  executable: C:\\llama-server.exe
models:
  target:
    {model_body}
""",
        encoding="utf-8",
    )

    with pytest.raises(CalsConfigError):
        load_config(path)


@pytest.mark.parametrize("sampling", ["", "    sampling:\n      min_p: 0.05\n"])
def test_speculative_vllm_requires_zero_min_p_default(tmp_path: Path, sampling: str) -> None:
    path = tmp_path / "invalid-vllm-min-p.yaml"
    path.write_text(
        f"""
version: 2
server:
  prefix: /cals
  default_model: qwen38
llama_server:
  executable: C:\\llama-server.exe
models:
  qwen38:
    runner: vllm
    vllm:
      profile: syv_qwen38_single
      profile_root: {tmp_path.as_posix()}
      launcher: start_qwen.sh
      model_dir: prepared
      profile_revision: 8d09ec58eb8d7093b1b52591600e90df7f557b7c
      speculative_mode: dflash2
{sampling}""",
        encoding="utf-8",
    )

    with pytest.raises(CalsConfigError, match="sampling.min_p must be 0"):
        load_config(path)
