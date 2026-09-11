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
    file: str
    chat_format: str | None
    runtime: RuntimeConfig
    sampling: SamplingConfig
    speculative: SpeculativeConfig
    multimodal: MultimodalConfig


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
            {"file", "chat_format", "runtime", "sampling", "speculative", "multimodal"},
        )
        chat_format = model_raw.get("chat_format")
        if chat_format is not None and not isinstance(chat_format, str):
            raise CalsConfigError(f"models.{alias}.chat_format must be a string or null.")
        models[alias] = ModelConfig(
            file=_validate_model_file(model_raw.get("file"), f"models.{alias}.file"),
            chat_format=chat_format,
            runtime=_parse_runtime(model_raw.get("runtime"), f"models.{alias}.runtime"),
            sampling=_parse_sampling(model_raw.get("sampling"), f"models.{alias}.sampling"),
            speculative=_parse_speculative(model_raw.get("speculative"), f"models.{alias}.speculative"),
            multimodal=_parse_multimodal(model_raw.get("multimodal"), f"models.{alias}.multimodal"),
        )

    if default_model not in models:
        raise CalsConfigError(f"server.default_model references unknown alias {default_model!r}.")
    for alias, model in models.items():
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
        relative_file = config.models[alias].file
    except KeyError as error:
        raise KeyError(f"Unknown CALS model alias {alias!r}.") from error
    return _resolve_relative_path(
        relative_file,
        f"CALS model {alias!r}",
        list(roots) if roots is not None else get_text_encoder_roots(),
    )


def projector_path_key(alias: str) -> str:
    return f"{alias}:projector"


def dflash_path_key(alias: str) -> str:
    return f"{alias}:dflash"


def resolve_model_paths(config: CalsConfig, roots: Iterable[Path] | None = None) -> dict[str, Path]:
    model_roots = list(roots) if roots is not None else get_text_encoder_roots()
    paths = {alias: resolve_model_path(config, alias, model_roots) for alias in config.models}
    for alias, model in config.models.items():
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
