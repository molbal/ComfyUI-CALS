from __future__ import annotations

from pathlib import Path

import pytest

from cals.config import load_config, projector_path_key, resolve_model_path, resolve_model_paths
from cals.errors import CalsConfigError


def write_config(path: Path, model_file: str = "target.gguf", extra: str = "") -> None:
    path.write_text(
        f"""
version: 1
server:
  prefix: /cals
  default_model: target
models:
  target:
    file: {model_file}
    runtime:
      n_ctx: 1024
      n_gpu_layers: 0
    speculative:
      mode: off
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
version: 1
server:
  prefix: /cals
  default_model: target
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
