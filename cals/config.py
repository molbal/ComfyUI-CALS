from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping

import yaml

from .errors import CalsConfigError


_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RUNTIME_DEFAULTS = {
    "n_ctx": 32768,
    "n_gpu_layers": -1,
    "main_gpu": 0,
    "n_batch": 2048,
    "n_ubatch": 512,
    "n_threads": None,
    "n_threads_batch": None,
    "flash_attn": True,
    "offload_kqv": True,
    "use_mmap": True,
    "use_mlock": False,
    "type_k": None,
    "type_v": None,
    "verbose": False,
}
_SAMPLING_DEFAULTS = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "typical_p": 1.0,
    "repeat_penalty": 1.05,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": None,
    "max_tokens": 512,
    "stop": [],
}
_SPECULATIVE_DEFAULTS = {
    "mode": "off",
    "model": None,
    "file": None,
    "num_pred_tokens": 8,
    "min_pred_tokens": 0,
    "min_probability": 0.0,
    "max_ngram_size": 2,
    "top_k": 1,
    "n_gpu_layers": -1,
    "device": None,
    "type_k": None,
    "type_v": None,
}
_MULTIMODAL_DEFAULTS = {
    "projector": None,
    "use_gpu": True,
}
_LLAMA_SERVER_DEFAULTS = {
    "startup_timeout": 300,
    "shutdown_timeout": 30,
}
_VLLM_PROFILE = "syv_qwen38_single"
_VLLM_DEFAULTS = {
    "speculative_mode": "mtp",
    "context_profile": "fast",
    "prefix_cache": True,
    "tools": True,
    "vision": False,
    "gpu_memory_utilization": 0.93,
    "max_sequences": 8,
    "resident_bytes": 25769803776,
    "startup_timeout": 900,
    "shutdown_timeout": 60,
}


class _CalsLoader(yaml.SafeLoader):
    pass


_CalsLoader.yaml_implicit_resolvers = {
    key: [resolver for resolver in resolvers if resolver[0] != "tag:yaml.org,2002:bool"]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_CalsLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|false)$", re.IGNORECASE),
    list("tTfF"),
)


@dataclass(frozen=True)
class ServerConfig:
    prefix: str
    default_model: str


@dataclass(frozen=True)
class LlamaServerConfig:
    executable: Path
    startup_timeout: int
    shutdown_timeout: int


@dataclass(frozen=True)
class VllmConfig:
    profile: str
    profile_root: Path
    launcher: str
    model_root: Path
    model_dir: str
    dflash_dir: str | None
    profile_revision: str
    speculative_mode: str
    context_profile: str
    prefix_cache: bool
    tools: bool
    vision: bool
    gpu_memory_utilization: float
    max_sequences: int
    resident_bytes: int
    startup_timeout: int
    shutdown_timeout: int


@dataclass(frozen=True)
class RuntimeConfig:
    n_ctx: int
    n_gpu_layers: int
    main_gpu: int
    n_batch: int
    n_ubatch: int
    n_threads: int | None
    n_threads_batch: int | None
    flash_attn: bool
    offload_kqv: bool
    use_mmap: bool
    use_mlock: bool
    type_k: str | None
    type_v: str | None
    verbose: bool


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    typical_p: float
    repeat_penalty: float
    repeat_last_n: int
    presence_penalty: float
    frequency_penalty: float
    seed: int | None
    max_tokens: int
    stop: tuple[str, ...] = field(default_factory=tuple)

    def request_kwargs(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "typical_p": self.typical_p,
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "stop": list(self.stop),
        }


@dataclass(frozen=True)
class SpeculativeConfig:
    mode: str
    model: str | None
    file: str | None
    num_pred_tokens: int
    min_pred_tokens: int
    min_probability: float
    max_ngram_size: int
    top_k: int
    n_gpu_layers: int
    device: str | None
    type_k: str | None
    type_v: str | None


@dataclass(frozen=True)
class MultimodalConfig:
    projector: str | None
    use_gpu: bool


@dataclass(frozen=True)
class ModelConfig:
    runner: str
    file: str | None
    chat_format: str | None
    runtime: RuntimeConfig | None
    sampling: SamplingConfig
    speculative: SpeculativeConfig | None
    multimodal: MultimodalConfig | None
    vllm: VllmConfig | None


@dataclass(frozen=True)
class CalsConfig:
    version: int
    server: ServerConfig
    llama_server: LlamaServerConfig
    models: Mapping[str, ModelConfig]
    path: Path

    def model(self, alias: str | None) -> tuple[str, ModelConfig]:
        model_alias = alias or self.server.default_model
        try:
            return model_alias, self.models[model_alias]
        except KeyError as error:
            raise KeyError(f"Unknown CALS model alias {model_alias!r}.") from error


def _mapping(value: Any, name: str, allowed: set[str]) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise CalsConfigError(f"{name} must be a mapping.")
    unknown = set(value) - allowed
    if unknown:
        raise CalsConfigError(f"{name} contains unknown keys: {', '.join(sorted(unknown))}.")
    return value


def _integer(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CalsConfigError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise CalsConfigError(f"{name} must be at least {minimum}.")
    return value


def _optional_integer(value: Any, name: str, minimum: int | None = None) -> int | None:
    if value is None:
        return None
    return _integer(value, name, minimum)


def _number(
    value: Any,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalsConfigError(f"{name} must be a number.")
    result = float(value)
    if not math.isfinite(result):
        raise CalsConfigError(f"{name} must be finite.")
    if minimum is not None and result < minimum:
        raise CalsConfigError(f"{name} must be at least {minimum}.")
    if maximum is not None and result > maximum:
        raise CalsConfigError(f"{name} must be at most {maximum}.")
    return result


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise CalsConfigError(f"{name} must be true or false.")
    return value


def _ggml_type(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise CalsConfigError(f"{name} must be a GGML type name or null.")
    return value


def _parse_runtime(value: Any, name: str) -> RuntimeConfig:
    raw = _mapping(value, name, set(_RUNTIME_DEFAULTS))
    values = {**_RUNTIME_DEFAULTS, **raw}
    return RuntimeConfig(
        n_ctx=_integer(values["n_ctx"], f"{name}.n_ctx", 1),
        n_gpu_layers=_integer(values["n_gpu_layers"], f"{name}.n_gpu_layers", -1),
        main_gpu=_integer(values["main_gpu"], f"{name}.main_gpu", 0),
        n_batch=_integer(values["n_batch"], f"{name}.n_batch", 1),
        n_ubatch=_integer(values["n_ubatch"], f"{name}.n_ubatch", 1),
        n_threads=_optional_integer(values["n_threads"], f"{name}.n_threads", 1),
        n_threads_batch=_optional_integer(values["n_threads_batch"], f"{name}.n_threads_batch", 1),
        flash_attn=_boolean(values["flash_attn"], f"{name}.flash_attn"),
        offload_kqv=_boolean(values["offload_kqv"], f"{name}.offload_kqv"),
        use_mmap=_boolean(values["use_mmap"], f"{name}.use_mmap"),
        use_mlock=_boolean(values["use_mlock"], f"{name}.use_mlock"),
        type_k=_ggml_type(values["type_k"], f"{name}.type_k"),
        type_v=_ggml_type(values["type_v"], f"{name}.type_v"),
        verbose=_boolean(values["verbose"], f"{name}.verbose"),
    )


def _parse_sampling(value: Any, name: str) -> SamplingConfig:
    raw = _mapping(value, name, set(_SAMPLING_DEFAULTS))
    values = {**_SAMPLING_DEFAULTS, **raw}
    stop = values["stop"]
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or any(not isinstance(item, str) for item in stop):
        raise CalsConfigError(f"{name}.stop must be a string or list of strings.")
    repeat_penalty = _number(values["repeat_penalty"], f"{name}.repeat_penalty")
    if repeat_penalty <= 0:
        raise CalsConfigError(f"{name}.repeat_penalty must be greater than 0.")
    return SamplingConfig(
        temperature=_number(values["temperature"], f"{name}.temperature", 0.0),
        top_p=_number(values["top_p"], f"{name}.top_p", 0.0, 1.0),
        top_k=_integer(values["top_k"], f"{name}.top_k", 0),
        min_p=_number(values["min_p"], f"{name}.min_p", 0.0, 1.0),
        typical_p=_number(values["typical_p"], f"{name}.typical_p", 0.0, 1.0),
        repeat_penalty=repeat_penalty,
        repeat_last_n=_integer(values["repeat_last_n"], f"{name}.repeat_last_n", 0),
        presence_penalty=_number(values["presence_penalty"], f"{name}.presence_penalty", -2.0, 2.0),
        frequency_penalty=_number(values["frequency_penalty"], f"{name}.frequency_penalty", -2.0, 2.0),
        seed=_optional_integer(values["seed"], f"{name}.seed"),
        max_tokens=_integer(values["max_tokens"], f"{name}.max_tokens", 1),
        stop=tuple(stop),
    )


def _parse_speculative(value: Any, name: str) -> SpeculativeConfig:
    raw = _mapping(value, name, set(_SPECULATIVE_DEFAULTS))
    values = {**_SPECULATIVE_DEFAULTS, **raw}
    mode = values["mode"]
    if mode not in {"off", "prompt_lookup", "draft_model", "draft_dflash"}:
        raise CalsConfigError(f"{name}.mode must be off, prompt_lookup, draft_model, or draft_dflash.")
    model = values["model"]
    file = values["file"]
    if model is not None and not isinstance(model, str):
        raise CalsConfigError(f"{name}.model must be an alias or null.")
    if file is not None:
        file = _validate_model_file(file, f"{name}.file")
    if mode == "draft_model" and not model:
        raise CalsConfigError(f"{name}.model is required for draft_model mode.")
    if mode == "draft_dflash" and file is None:
        raise CalsConfigError(f"{name}.file is required for draft_dflash mode.")
    if mode != "draft_model" and model is not None:
        raise CalsConfigError(f"{name}.model is only valid for draft_model mode.")
    if mode != "draft_dflash" and file is not None:
        raise CalsConfigError(f"{name}.file is only valid for draft_dflash mode.")
    device = values["device"]
    if device is not None and (not isinstance(device, str) or not device):
        raise CalsConfigError(f"{name}.device must be a non-empty device list or null.")
    return SpeculativeConfig(
        mode=mode,
        model=model,
        file=file,
        num_pred_tokens=_integer(values["num_pred_tokens"], f"{name}.num_pred_tokens", 1),
        min_pred_tokens=_integer(values["min_pred_tokens"], f"{name}.min_pred_tokens", 0),
        min_probability=_number(values["min_probability"], f"{name}.min_probability", 0.0, 1.0),
        max_ngram_size=_integer(values["max_ngram_size"], f"{name}.max_ngram_size", 1),
        top_k=_integer(values["top_k"], f"{name}.top_k", 1),
        n_gpu_layers=_integer(values["n_gpu_layers"], f"{name}.n_gpu_layers", -1),
        device=device,
        type_k=_ggml_type(values["type_k"], f"{name}.type_k"),
        type_v=_ggml_type(values["type_v"], f"{name}.type_v"),
    )


def _parse_multimodal(value: Any, name: str) -> MultimodalConfig:
    raw = _mapping(value, name, set(_MULTIMODAL_DEFAULTS))
    values = {**_MULTIMODAL_DEFAULTS, **raw}
    projector = values["projector"]
    if projector is not None:
        projector = _validate_model_file(projector, f"{name}.projector")
    return MultimodalConfig(
        projector=projector,
        use_gpu=_boolean(values["use_gpu"], f"{name}.use_gpu"),
    )


def _validate_model_file(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CalsConfigError(f"{name} must be a non-empty relative GGUF path.")
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {".", ".."} for part in (*posix_path.parts, *windows_path.parts))
    ):
        raise CalsConfigError(f"{name} must stay beneath a ComfyUI text_encoders root.")
    if posix_path.suffix.lower() != ".gguf":
        raise CalsConfigError(f"{name} must name a .gguf file.")
    return value


def _parse_llama_server(value: Any) -> LlamaServerConfig:
    raw = _mapping(value, "llama_server", {"executable", *set(_LLAMA_SERVER_DEFAULTS)})
    values = {**_LLAMA_SERVER_DEFAULTS, **raw}
    executable = values.get("executable")
    if not isinstance(executable, str) or not executable:
        raise CalsConfigError("llama_server.executable must be an absolute executable path.")
    posix_path = PurePosixPath(executable)
    windows_path = PureWindowsPath(executable)
    if not posix_path.is_absolute() and not windows_path.is_absolute():
        raise CalsConfigError("llama_server.executable must be an absolute executable path.")
    return LlamaServerConfig(
        executable=Path(executable),
        startup_timeout=_integer(values["startup_timeout"], "llama_server.startup_timeout", 1),
        shutdown_timeout=_integer(values["shutdown_timeout"], "llama_server.shutdown_timeout", 1),
    )


def _parse_profile_relative_path(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CalsConfigError(f"{name} must be a non-empty relative path.")
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or any(part in {".", ".."} for part in (*posix_path.parts, *windows_path.parts))
    ):
        raise CalsConfigError(f"{name} must be a relative path without traversal.")
    return value


def _parse_absolute_directory_path(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise CalsConfigError(f"{name} must be an absolute directory path.")
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if not posix_path.is_absolute() and not windows_path.is_absolute():
        raise CalsConfigError(f"{name} must be an absolute directory path.")
    return Path(value)


def _parse_vllm(value: Any, name: str) -> VllmConfig:
    raw = _mapping(
        value,
        name,
        {
            "profile",
            "profile_root",
            "launcher",
            "model_root",
            "model_dir",
            "dflash_dir",
            "profile_revision",
            *set(_VLLM_DEFAULTS),
        },
    )
    missing = {"profile", "profile_root", "launcher", "model_dir", "profile_revision"} - set(raw)
    if missing:
        raise CalsConfigError(f"{name} is missing required keys: {', '.join(sorted(missing))}.")
    values = {**_VLLM_DEFAULTS, **raw}
    if values["profile"] != _VLLM_PROFILE:
        raise CalsConfigError(f"{name}.profile must be {_VLLM_PROFILE!r}.")
    profile_root = _parse_absolute_directory_path(values["profile_root"], f"{name}.profile_root")
    model_root = _parse_absolute_directory_path(values.get("model_root", str(profile_root)), f"{name}.model_root")
    revision = values["profile_revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise CalsConfigError(f"{name}.profile_revision must be a 40-character lowercase git commit.")
    speculative_mode = values["speculative_mode"]
    if speculative_mode not in {"mtp", "dflash2", "off"}:
        raise CalsConfigError(f"{name}.speculative_mode must be mtp, dflash2, or off.")
    context_profile = values["context_profile"]
    if context_profile not in {"fast", "long", "huge"}:
        raise CalsConfigError(f"{name}.context_profile must be fast, long, or huge.")
    dflash_dir = values.get("dflash_dir")
    if dflash_dir is not None:
        if speculative_mode != "dflash2":
            raise CalsConfigError(f"{name}.dflash_dir is only valid when speculative_mode is dflash2.")
        dflash_dir = _parse_profile_relative_path(dflash_dir, f"{name}.dflash_dir")
    return VllmConfig(
        profile=values["profile"],
        profile_root=profile_root,
        launcher=_parse_profile_relative_path(values["launcher"], f"{name}.launcher"),
        model_root=model_root,
        model_dir=_parse_profile_relative_path(values["model_dir"], f"{name}.model_dir"),
        dflash_dir=dflash_dir,
        profile_revision=revision,
        speculative_mode=speculative_mode,
        context_profile=context_profile,
        prefix_cache=_boolean(values["prefix_cache"], f"{name}.prefix_cache"),
        tools=_boolean(values["tools"], f"{name}.tools"),
        vision=_boolean(values["vision"], f"{name}.vision"),
        gpu_memory_utilization=_number(
            values["gpu_memory_utilization"],
            f"{name}.gpu_memory_utilization",
            0.01,
            1.0,
        ),
        max_sequences=_integer(values["max_sequences"], f"{name}.max_sequences", 1),
        resident_bytes=_integer(values["resident_bytes"], f"{name}.resident_bytes", 1),
        startup_timeout=_integer(values["startup_timeout"], f"{name}.startup_timeout", 1),
        shutdown_timeout=_integer(values["shutdown_timeout"], f"{name}.shutdown_timeout", 1),
    )


def load_config(path: str | os.PathLike[str] | None = None) -> CalsConfig:
    config_path = Path(path or os.environ.get("CALS_CONFIG") or Path(__file__).parents[1] / "cals.yaml").resolve()
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            document = yaml.load(config_file, Loader=_CalsLoader)
    except OSError as error:
        raise CalsConfigError(f"Unable to read CALS config {config_path}: {error}") from error
    except yaml.YAMLError as error:
        raise CalsConfigError(f"Invalid YAML in {config_path}: {error}") from error

    root = _mapping(document, "config", {"version", "server", "llama_server", "models"})
    version = _integer(root.get("version"), "version")
    if version != 2:
        raise CalsConfigError(f"Unsupported CALS config version {version}; expected 2.")

    server_raw = _mapping(root.get("server"), "server", {"prefix", "default_model"})
    prefix = server_raw.get("prefix", "/cals")
    default_model = server_raw.get("default_model")
    if not isinstance(prefix, str) or not prefix.startswith("/") or prefix == "/" or prefix.endswith("/"):
        raise CalsConfigError("server.prefix must start with '/', must not be '/', and must not end with '/'.")
    if not isinstance(default_model, str) or not default_model:
        raise CalsConfigError("server.default_model must be a model alias.")

    models_raw = root.get("models")
    if not isinstance(models_raw, dict) or not models_raw:
        raise CalsConfigError("models must be a non-empty mapping of aliases.")
    models: dict[str, ModelConfig] = {}
    for alias, value in models_raw.items():
        if not isinstance(alias, str) or not _ALIAS_RE.fullmatch(alias):
            raise CalsConfigError(f"Invalid model alias {alias!r}.")
        model_raw = _mapping(
            value,
            f"models.{alias}",
            {"runner", "file", "chat_format", "runtime", "sampling", "speculative", "multimodal", "vllm"},
        )
        runner = model_raw.get("runner", "llama_server")
        if runner not in {"llama_server", "vllm"}:
            raise CalsConfigError(f"models.{alias}.runner must be llama_server or vllm.")
        if runner == "vllm":
            if any(key in model_raw for key in ("file", "chat_format", "runtime", "speculative", "multimodal")):
                raise CalsConfigError(
                    f"models.{alias} vllm runner only accepts runner, vllm, and sampling settings."
                )
            sampling = _parse_sampling(model_raw.get("sampling"), f"models.{alias}.sampling")
            vllm = _parse_vllm(model_raw.get("vllm"), f"models.{alias}.vllm")
            if vllm.speculative_mode != "off" and sampling.min_p != 0:
                raise CalsConfigError(
                    f"models.{alias}.sampling.min_p must be 0 when vllm.speculative_mode is {vllm.speculative_mode!r}."
                )
            models[alias] = ModelConfig(
                runner=runner,
                file=None,
                chat_format=None,
                runtime=None,
                sampling=sampling,
                speculative=None,
                multimodal=None,
                vllm=vllm,
            )
            continue
        if model_raw.get("vllm") is not None:
            raise CalsConfigError(f"models.{alias}.vllm is only valid for the vllm runner.")
        chat_format = model_raw.get("chat_format")
        if chat_format is not None and not isinstance(chat_format, str):
            raise CalsConfigError(f"models.{alias}.chat_format must be a string or null.")
        models[alias] = ModelConfig(
            runner=runner,
            file=_validate_model_file(model_raw.get("file"), f"models.{alias}.file"),
            chat_format=chat_format,
            runtime=_parse_runtime(model_raw.get("runtime"), f"models.{alias}.runtime"),
            sampling=_parse_sampling(model_raw.get("sampling"), f"models.{alias}.sampling"),
            speculative=_parse_speculative(model_raw.get("speculative"), f"models.{alias}.speculative"),
            multimodal=_parse_multimodal(model_raw.get("multimodal"), f"models.{alias}.multimodal"),
            vllm=None,
        )

    if default_model not in models:
        raise CalsConfigError(f"server.default_model references unknown alias {default_model!r}.")
    for alias, model in models.items():
        if model.runner != "llama_server":
            continue
        assert model.speculative is not None
        draft_alias = model.speculative.model
        if draft_alias is not None:
            if draft_alias not in models:
                raise CalsConfigError(f"models.{alias}.speculative.model references unknown alias {draft_alias!r}.")
            if draft_alias == alias:
                raise CalsConfigError(f"models.{alias}.speculative.model cannot reference itself.")

    return CalsConfig(
        version=version,
        server=ServerConfig(prefix=prefix, default_model=default_model),
        llama_server=_parse_llama_server(root.get("llama_server")),
        models=models,
        path=config_path,
    )


def get_text_encoder_roots() -> list[Path]:
    try:
        import folder_paths
    except ImportError as error:
        raise CalsConfigError("ComfyUI folder_paths is unavailable.") from error
    roots = [Path(root).resolve() for root in folder_paths.get_folder_paths("text_encoders")]
    if not roots:
        raise CalsConfigError("ComfyUI has no configured text_encoders roots.")
    return roots


def _resolve_relative_path(relative_file: str, description: str, roots: Iterable[Path]) -> Path:
    relative = Path(relative_file)
    model_roots = [Path(root).resolve() for root in roots]
    for root in model_roots:
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise CalsConfigError(f"{description} resolves outside text_encoders root {root}.") from error
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(root / relative) for root in model_roots)
    raise FileNotFoundError(f"Configured {description} was not found at its exact path: {searched}.")


def resolve_model_path(config: CalsConfig, alias: str, roots: Iterable[Path] | None = None) -> Path:
    try:
        model = config.models[alias]
    except KeyError as error:
        raise KeyError(f"Unknown CALS model alias {alias!r}.") from error
    if model.runner != "llama_server" or model.file is None:
        raise CalsConfigError(f"CALS model {alias!r} is not a llama_server GGUF model.")
    relative_file = model.file
    return _resolve_relative_path(
        relative_file,
        f"CALS model {alias!r}",
        list(roots) if roots is not None else get_text_encoder_roots(),
    )


def projector_path_key(alias: str) -> str:
    return f"{alias}:projector"


def dflash_path_key(alias: str) -> str:
    return f"{alias}:dflash"


def vllm_launcher_path_key(alias: str) -> str:
    return f"{alias}:vllm_launcher"


def vllm_dflash_path_key(alias: str) -> str:
    return f"{alias}:vllm_dflash"


def _resolve_profile_path(relative_path: str, description: str, root_path: Path, directory: bool) -> Path:
    root = root_path.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise CalsConfigError(f"{description} resolves outside vllm profile root {root}.") from error
    if directory:
        if not candidate.is_dir():
            raise FileNotFoundError(f"Configured {description} is not an existing directory: {candidate}.")
    elif not candidate.is_file():
        raise FileNotFoundError(f"Configured {description} is not an existing file: {candidate}.")
    return candidate


def resolve_vllm_paths(config: CalsConfig, alias: str) -> dict[str, Path]:
    try:
        model = config.models[alias]
    except KeyError as error:
        raise KeyError(f"Unknown CALS model alias {alias!r}.") from error
    if model.runner != "vllm" or model.vllm is None:
        raise CalsConfigError(f"CALS model {alias!r} is not a vllm model.")
    profile = model.vllm
    profile_root = profile.profile_root.resolve()
    if not profile_root.is_dir():
        raise FileNotFoundError(f"Configured vllm profile root is not an existing directory: {profile_root}.")
    model_root = profile.model_root.resolve()
    if not model_root.is_dir():
        raise FileNotFoundError(f"Configured vllm model root is not an existing directory: {model_root}.")
    paths = {
        alias: _resolve_profile_path(profile.model_dir, f"CALS vllm model {alias!r}", model_root, directory=True),
        vllm_launcher_path_key(alias): _resolve_profile_path(
            profile.launcher,
            f"CALS vllm launcher for {alias!r}",
            profile_root,
            directory=False,
        ),
    }
    if profile.dflash_dir is not None:
        paths[vllm_dflash_path_key(alias)] = _resolve_profile_path(
            profile.dflash_dir,
            f"CALS vllm DFlash2 drafter for {alias!r}",
            model_root,
            directory=True,
        )
    return paths


def resolve_model_paths(config: CalsConfig, roots: Iterable[Path] | None = None) -> dict[str, Path]:
    model_roots = list(roots) if roots is not None else get_text_encoder_roots()
    paths = {
        alias: resolve_model_path(config, alias, model_roots)
        for alias, model in config.models.items()
        if model.runner == "llama_server"
    }
    for alias, model in config.models.items():
        if model.runner != "llama_server":
            continue
        assert model.multimodal is not None
        assert model.speculative is not None
        if model.multimodal.projector is not None:
            paths[projector_path_key(alias)] = _resolve_relative_path(
                model.multimodal.projector,
                f"CALS projector for {alias!r}",
                model_roots,
            )
        if model.speculative.file is not None:
            paths[dflash_path_key(alias)] = _resolve_relative_path(
                model.speculative.file,
                f"CALS DFlash sidecar for {alias!r}",
                model_roots,
            )
    return paths
