from __future__ import annotations

from pathlib import Path

import pytest

from cals.config import (
    dflash_path_key,
    load_config,
    projector_path_key,
    mtp_path_key,
    resolve_model_path,
    resolve_model_paths,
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
    assert config.allow_external_models is False
    assert config.models["target"].runtime.n_ctx == 1024
    assert config.models["target"].sampling.max_tokens == 512
    assert config.llama_server.executable == Path(r"C:\llama-server.exe")


def test_native_tools_is_an_opt_in_llama_model_setting(tmp_path: Path) -> None:
    path = tmp_path / "native-tools.yaml"
    write_config(path, extra="    native_tools: true")

    assert load_config(path).models["target"].native_tools is True

    write_config(path, extra="    native_tools: enabled")
    with pytest.raises(CalsConfigError, match="native_tools"):
        load_config(path)


def test_native_mtp_does_not_require_a_draft_file(tmp_path: Path) -> None:
    path = tmp_path / "native-mtp.yaml"
    write_config(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("speculative: {mode: off}", "speculative: {mode: draft_mtp}"),
        encoding="utf-8",
    )

    assert load_config(path).models["target"].speculative.mode == "draft_mtp"


@pytest.mark.parametrize("allow_external_models", [None, "false"])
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
def test_rejects_unsafe_model_paths(
    tmp_path: Path, model_file: str, allow_external_models: str | None
) -> None:
    path = tmp_path / "cals.yaml"
    write_config(path, model_file=model_file)
    if allow_external_models is not None:
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "version: 2", f"version: 2\nallow_external_models: {allow_external_models}", 1
            ),
            encoding="utf-8",
        )

    with pytest.raises(CalsConfigError):
        load_config(path)


@pytest.mark.parametrize("value", ["yes", "1", "null", "[]"])
def test_allow_external_models_requires_a_boolean(tmp_path: Path, value: str) -> None:
    path = tmp_path / "cals.yaml"
    write_config(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "version: 2", f"version: 2\nallow_external_models: {value}", 1
        ),
        encoding="utf-8",
    )

    with pytest.raises(CalsConfigError, match="allow_external_models must be true or false"):
        load_config(path)


def test_external_gguf_paths_resolve_for_model_projector_and_dflash(tmp_path: Path) -> None:
    config_path = tmp_path / "cals.yaml"
    external = tmp_path / "external"
    external.mkdir()
    primary = external / "target.gguf"
    projector = external / "mmproj.gguf"
    sidecar = external / "dflash.gguf"
    for artifact in (primary, projector, sidecar):
        artifact.write_bytes(b"GGUF")
    write_config(
        config_path,
        model_file=str(primary),
        extra=f"""    multimodal:
      projector: {projector}
      use_gpu: true
    speculative:
      mode: draft_dflash
      file: ../external/dflash.gguf""",
    )
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "version: 2", "version: 2\nallow_external_models: true", 1
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    root = tmp_path / "text_encoders"
    root.mkdir()

    assert config.allow_external_models is True
    assert resolve_model_paths(config, [root]) == {
        "target": primary.resolve(),
        projector_path_key("target"): projector.resolve(),
        dflash_path_key("target"): sidecar.resolve(),
    }

    primary.unlink()
    (external / "target-extra.gguf").write_bytes(b"GGUF")
    with pytest.raises(FileNotFoundError, match="exact path"):
        resolve_model_path(config, "target", [root])


@pytest.mark.parametrize(
    ("field", "extra"),
    [
        ("model", ""),
        ("projector", "    multimodal:\n      projector: ../external/mmproj.bin"),
        ("dflash", "    speculative:\n      mode: draft_dflash\n      file: ../external/dflash.bin"),
    ],
)
def test_allow_external_models_still_requires_gguf_files(
    tmp_path: Path, field: str, extra: str
) -> None:
    path = tmp_path / "cals.yaml"
    model_file = "../external/target.bin" if field == "model" else "target.gguf"
    write_config(path, model_file=model_file, extra=extra)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "version: 2", "version: 2\nallow_external_models: true", 1
        ),
        encoding="utf-8",
    )

    with pytest.raises(CalsConfigError, match="must name a .gguf file"):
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


def test_shared_mtp_sidecar_resolves_and_requires_draft_mtp_mode(tmp_path: Path) -> None:
    config_path = tmp_path / "cals.yaml"
    write_config(
        config_path,
        extra="""    speculative:
      mode: draft_mtp
      file: mtp.gguf""",
    )
    config = load_config(config_path)
    root = tmp_path / "models"
    root.mkdir()
    (root / "target.gguf").write_bytes(b"target")
    mtp = root / "mtp.gguf"
    mtp.write_bytes(b"mtp")

    assert resolve_model_paths(config, [root]) == {
        "target": (root / "target.gguf").resolve(),
        mtp_path_key("target"): mtp.resolve(),
    }

    mtp.unlink()
    with pytest.raises(FileNotFoundError, match="MTP sidecar.*exact path"):
        resolve_model_paths(config, [root])


def test_split_gguf_model_requires_and_accounts_for_all_shards(tmp_path: Path) -> None:
    path = tmp_path / "split.yaml"
    write_config(path, model_file="model-00001-of-00002.gguf")
    config = load_config(path)
    root = tmp_path / "models"
    root.mkdir()
    first = root / "model-00001-of-00002.gguf"
    second = root / "model-00002-of-00002.gguf"
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    assert resolve_model_path(config, "target", [root]) == first.resolve()

    second.unlink()
    with pytest.raises(FileNotFoundError, match="Missing GGUF shard"):
        resolve_model_path(config, "target", [root])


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


def test_sampling_output_ceiling_is_optional_and_bounds_the_default(tmp_path: Path) -> None:
    path = tmp_path / "cals.yaml"
    write_config(
        path,
        extra="""    sampling:
      max_tokens: 32
      max_output_tokens: 64""",
    )

    assert load_config(path).models["target"].sampling.max_output_tokens == 64

    write_config(
        path,
        extra="""    sampling:
      max_tokens: 65
      max_output_tokens: 64""",
    )
    with pytest.raises(CalsConfigError, match="max_tokens must not exceed"):
        load_config(path)


def test_shipped_muse_profiles_enable_native_tools() -> None:
    config = load_config(Path(__file__).parents[1] / "cals.yaml")

    assert config.server.default_model == "qwen4-35b-a3b"
    assert "qwen38-27b" not in config.models

    qwen4 = config.models["qwen4-35b-a3b"]
    assert qwen4.runner == "rusting_strata"
    assert qwen4.file.endswith("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
    assert qwen4.ple is not None and qwen4.ple.endswith("Qwen4-35B-A3B-engram-Q8_0.gguf_file")
    assert qwen4.runtime.n_ctx == 262144
    assert qwen4.runtime.parallel == 1
    assert qwen4.runtime.kv_unified is True
    assert qwen4.runtime.numa_node == 1
    assert qwen4.runtime.n_threads == 10
    assert qwen4.runtime.n_threads_batch == 10
    assert qwen4.runtime.n_gpu_layers == -1
    assert qwen4.runtime.use_mmap is False
    assert qwen4.runtime.lazy_mode == "off"
    assert qwen4.runtime.tensor_overrides == ("per_layer_token_embd=CPU",)
    assert qwen4.native_tools is True
    assert qwen4.native_tool_format == "qwen_gguf"
    assert qwen4.multimodal.projector.endswith("mmproj-BF16.gguf")
    assert qwen4.multimodal.use_gpu is False
    assert qwen4.speculative.mode == "draft_mtp"
    assert qwen4.speculative.file is None
    assert qwen4.speculative.num_pred_tokens == 2

    qwen4_max = config.models["qwen4-35b-a3b-maxctx"]
    assert qwen4_max.runner == "llama_server"
    assert qwen4_max.runtime.n_ctx == 512000
    assert qwen4_max.runtime.parallel == 2
    assert qwen4_max.runtime.numa_node == 1
    assert qwen4_max.runtime.n_threads == 10
    assert qwen4_max.runtime.n_threads_batch == 10
    assert qwen4_max.runtime.n_cpu_moe == 28
    assert qwen4_max.runtime.moe_cache_mib == 1536
    assert qwen4_max.runtime.moe_cache_cpu_share == 0.70
    assert qwen4_max.speculative.mode == "draft_mtp"
    assert qwen4_max.speculative.num_pred_tokens == 2

    qwen4_vision = config.models["qwen4-35b-a3b-fastvision"]
    assert qwen4_vision.runner == "rusting_strata"
    assert qwen4_vision.runtime.n_ctx == 196608
    assert qwen4_vision.runtime.parallel == 1
    assert qwen4_vision.runtime.numa_node == 1
    assert qwen4_vision.runtime.n_threads == 10
    assert qwen4_vision.runtime.n_threads_batch == 10
    assert qwen4_vision.multimodal.projector.endswith("mmproj-BF16.gguf")
    assert qwen4_vision.multimodal.use_gpu is True
    assert qwen4_vision.speculative.mode == "draft_mtp"
    assert qwen4_vision.speculative.num_pred_tokens == 2


def test_ple_gguf_file_resolves_and_validates_runtime_fields(tmp_path: Path) -> None:
    path = tmp_path / "ple.yaml"
    write_config(
        path,
        extra="""    ple: engram.gguf_file
    runtime:
      n_ctx: 4096
      parallel: 2
      kv_unified: true
      numa_node: 1
      moe_cache_mib: 512
      lazy_mode: off
      tensor_overrides:
        - per_layer_token_embd=CPU""",
    )
    config = load_config(path)
    root = tmp_path / "models"
    root.mkdir()
    (root / "target.gguf").write_bytes(b"target")
    (root / "engram.gguf_file").write_bytes(b"ple")

    resolved = resolve_model_paths(config, [root])
    assert resolved["target:ple"] == (root / "engram.gguf_file").resolve()
    assert config.models["target"].runtime.parallel == 2
    assert config.models["target"].runtime.kv_unified is True
    assert config.models["target"].runtime.numa_node == 1
    assert config.models["target"].runtime.moe_cache_mib == 512
    assert config.models["target"].runtime.lazy_mode == "off"
    assert config.models["target"].runtime.tensor_overrides == ("per_layer_token_embd=CPU",)
