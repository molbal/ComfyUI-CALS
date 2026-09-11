from __future__ import annotations

from pathlib import Path

import pytest

from cals.config import dflash_path_key, load_config, projector_path_key, resolve_model_path, resolve_model_paths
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
