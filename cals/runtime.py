from __future__ import annotations

import importlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import CalsConfig, ModelConfig, projector_path_key
from .draft import create_secondary_draft_model
from .errors import CalsDependencyError, CalsRuntimeError


logger = logging.getLogger("cals.runtime")


def _install_hint() -> str:
    cuda_tag = None
    try:
        import torch

        if torch.version.cuda:
            cuda_tag = f"cu{torch.version.cuda.replace('.', '')}"
    except ImportError:
        pass
    command = f'"{sys.executable}" -m pip install --upgrade "llama-cpp-python>=0.3.16,<0.4"'
    if cuda_tag is not None:
        command += f" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/{cuda_tag}"
    return command


def import_llama_cpp() -> Any:
    try:
        return importlib.import_module("llama_cpp")
    except ImportError as error:
        raise CalsDependencyError(
            "llama-cpp-python is not installed in ComfyUI's Python environment. "
            f"Install a CUDA-enabled binding, then restart ComfyUI. Suggested command: {_install_hint()}"
        ) from error


def validate_llama_cpp_install(config: CalsConfig, llama_cpp: Any | None = None) -> Any:
    module = llama_cpp or import_llama_cpp()
    required = ("Llama", "LlamaDraftModel", "LogitsProcessorList")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise CalsDependencyError(
            f"llama-cpp-python is missing required APIs: {', '.join(missing)}. "
            "Install a supported 0.3.x release."
        )
    if any(model.runtime.n_gpu_layers != 0 for model in config.models.values()):
        supports_gpu = getattr(module, "llama_supports_gpu_offload", None)
        if not callable(supports_gpu) or not supports_gpu():
            raise CalsDependencyError(
                "cals.yaml requests GPU layers, but llama-cpp-python reports no GPU offload support. "
                "On Windows, reinstall llama-cpp-python from a CUDA wheel index matching the installed "
                "CUDA toolkit, or build it with CMAKE_ARGS=-DGGML_CUDA=on. Set n_gpu_layers: 0 only "
                "when CPU inference is intentional."
            )
    if any(model.speculative.mode == "prompt_lookup" for model in config.models.values()):
        _prompt_lookup_class(module)
    if any(model.multimodal.projector is not None for model in config.models.values()):
        _mtmd_chat_handler_class(module)
    return module


def _prompt_lookup_class(llama_cpp: Any) -> Any:
    prompt_lookup = getattr(llama_cpp, "LlamaPromptLookupDecoding", None)
    if prompt_lookup is not None:
        return prompt_lookup
    module_name = getattr(llama_cpp, "__name__", "llama_cpp")
    try:
        speculative = importlib.import_module(f"{module_name}.llama_speculative")
        return speculative.LlamaPromptLookupDecoding
    except (ImportError, AttributeError) as error:
        raise CalsDependencyError(
            "llama-cpp-python is missing LlamaPromptLookupDecoding in llama_cpp.llama_speculative."
        ) from error


def _mtmd_chat_handler_class(llama_cpp: Any) -> Any:
    module_name = getattr(llama_cpp, "__name__", "llama_cpp")
    try:
        chat_format = importlib.import_module(f"{module_name}.llama_chat_format")
        importlib.import_module(f"{module_name}.mtmd_cpp")
        return chat_format.MTMDChatHandler
    except (ImportError, AttributeError) as error:
        raise CalsDependencyError(
            "llama-cpp-python is missing MTMDChatHandler multimodal projector support."
        ) from error


def _kv_type(llama_cpp: Any, value: str | int | None, name: str) -> int | None:
    if value is None or isinstance(value, int):
        return value
    constant = f"GGML_TYPE_{value.upper()}"
    try:
        return int(getattr(llama_cpp, constant))
    except AttributeError as error:
        raise CalsRuntimeError(f"Unknown {name} value {value!r}; llama-cpp-python has no {constant}.") from error


def _runtime_kwargs(llama_cpp: Any, model: ModelConfig) -> dict[str, Any]:
    runtime = model.runtime
    kwargs = {
        "n_ctx": runtime.n_ctx,
        "n_gpu_layers": runtime.n_gpu_layers,
        "main_gpu": runtime.main_gpu,
        "n_batch": runtime.n_batch,
        "n_ubatch": runtime.n_ubatch,
        "n_threads": runtime.n_threads,
        "n_threads_batch": runtime.n_threads_batch,
        "flash_attn": runtime.flash_attn,
        "offload_kqv": runtime.offload_kqv,
        "use_mmap": runtime.use_mmap,
        "use_mlock": runtime.use_mlock,
        "type_k": _kv_type(llama_cpp, runtime.type_k, "type_k"),
        "type_v": _kv_type(llama_cpp, runtime.type_v, "type_v"),
        "verbose": runtime.verbose,
        "chat_format": model.chat_format,
        "last_n_tokens_size": model.sampling.repeat_last_n,
    }
    return {key: value for key, value in kwargs.items() if value is not None}


def _call_int(model: Any, method_name: str) -> int:
    method = getattr(model, method_name, None)
    if not callable(method):
        raise CalsRuntimeError(f"llama-cpp-python model has no {method_name}() compatibility API.")
    return int(method())


def _validate_draft_compatibility(target: Any, draft: Any) -> None:
    target_vocab = _call_int(target, "n_vocab")
    draft_vocab = _call_int(draft, "n_vocab")
    if target_vocab != draft_vocab:
        raise CalsRuntimeError(
            f"Draft vocabulary mismatch: target has {target_vocab} tokens, draft has {draft_vocab}."
        )
    target_ctx = _call_int(target, "n_ctx")
    draft_ctx = _call_int(draft, "n_ctx")
    if draft_ctx < target_ctx:
        raise CalsRuntimeError(
            f"Draft context is too small: target uses {target_ctx} tokens, draft uses {draft_ctx}."
        )
    for token_method in ("token_bos", "token_eos"):
        target_token = _call_int(target, token_method)
        draft_token = _call_int(draft, token_method)
        if target_token != draft_token:
            raise CalsRuntimeError(
                f"Draft tokenizer mismatch: target {token_method} is {target_token}, "
                f"draft {token_method} is {draft_token}."
            )


@dataclass
class LlamaPerformance:
    prompt_tokens: int
    prompt_seconds: float
    generated_tokens: int
    generation_seconds: float

    @property
    def prompt_tokens_per_second(self) -> float:
        return self.prompt_tokens / self.prompt_seconds if self.prompt_seconds > 0 else 0.0

    @property
    def generation_tokens_per_second(self) -> float:
        return self.generated_tokens / self.generation_seconds if self.generation_seconds > 0 else 0.0


@dataclass
class LlamaRuntime:
    alias: str
    target: Any
    draft: Any | None
    llama_cpp: Any
    model_size: int
    closed: bool = False

    def reset_performance(self) -> None:
        self.llama_cpp.llama_cpp.llama_perf_context_reset(self.target._ctx.ctx)

    def performance(self) -> LlamaPerformance:
        performance = self.llama_cpp.llama_cpp.llama_perf_context(self.target._ctx.ctx)
        return LlamaPerformance(
            prompt_tokens=int(performance.n_p_eval),
            prompt_seconds=float(performance.t_p_eval_ms) / 1000.0,
            generated_tokens=int(performance.n_eval),
            generation_seconds=float(performance.t_eval_ms) / 1000.0,
        )

    def cancellation_logits_processor(self, cancel_event: Any) -> Any:
        eos_token = _call_int(self.target, "token_eos")

        def force_eos(input_ids: Any, scores: Any) -> Any:
            if cancel_event.is_set():
                scores.fill(-np.inf)
                scores[eos_token] = 0.0
            return scores

        return self.llama_cpp.LogitsProcessorList([force_eos])

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        failures: list[Exception] = []
        for name, model in (("target", self.target), ("draft", self.draft)):
            if model is None:
                continue
            try:
                model.close()
            except Exception as error:
                logger.exception("Failed to close CALS %s context for %s: %s", name, self.alias, error)
                failures.append(error)
        if failures:
            raise CalsRuntimeError(f"Failed to close {len(failures)} llama.cpp context(s) for {self.alias}.")


def create_runtime(
    config: CalsConfig,
    alias: str,
    paths: Mapping[str, Path],
    llama_cpp: Any | None = None,
) -> LlamaRuntime:
    module = validate_llama_cpp_install(config, llama_cpp)
    try:
        model = config.models[alias]
        model_path = paths[alias]
    except KeyError as error:
        raise CalsRuntimeError(f"Unknown CALS model alias {alias!r}.") from error

    target = None
    draft = None
    draft_provider = None
    try:
        speculative = model.speculative
        projector_key = projector_path_key(alias)
        if model.multimodal.projector is not None:
            try:
                projector_path = paths[projector_key]
            except KeyError as error:
                raise CalsRuntimeError(f"Multimodal projector for {alias!r} is not resolved.") from error
            chat_handler = _mtmd_chat_handler_class(module)(
                clip_model_path=str(projector_path),
                verbose=model.runtime.verbose,
                use_gpu=model.multimodal.use_gpu,
            )
        else:
            chat_handler = None
        if speculative.mode == "prompt_lookup":
            draft_provider = _prompt_lookup_class(module)(
                max_ngram_size=speculative.max_ngram_size,
                num_pred_tokens=speculative.num_pred_tokens,
            )
        elif speculative.mode == "draft_model":
            draft_alias = speculative.model
            if draft_alias is None or draft_alias not in config.models or draft_alias not in paths:
                raise CalsRuntimeError(f"Draft model for {alias!r} is not configured and resolved.")
            draft_config = config.models[draft_alias]
            draft = module.Llama(
                model_path=str(paths[draft_alias]),
                **_runtime_kwargs(module, draft_config),
            )
            draft_provider = create_secondary_draft_model(
                module,
                draft,
                num_pred_tokens=speculative.num_pred_tokens,
                top_k=speculative.top_k,
            )

        target_kwargs = _runtime_kwargs(module, model)
        if chat_handler is not None:
            target_kwargs["chat_handler"] = chat_handler
        if draft_provider is not None:
            target_kwargs["draft_model"] = draft_provider
            target_kwargs["logits_all"] = True
        target = module.Llama(model_path=str(model_path), **target_kwargs)
        if draft is not None:
            _validate_draft_compatibility(target, draft)

        total_size = model_path.stat().st_size
        if speculative.mode == "draft_model" and speculative.model is not None:
            total_size += paths[speculative.model].stat().st_size
        if model.multimodal.projector is not None:
            total_size += paths[projector_key].stat().st_size
        return LlamaRuntime(
            alias=alias,
            target=target,
            draft=draft,
            llama_cpp=module,
            model_size=total_size,
        )
    except Exception as error:
        logger.exception("Failed to create CALS runtime for %s: %s", alias, error)
        for loaded in (target, draft):
            if loaded is not None:
                try:
                    loaded.close()
                except Exception:
                    logger.exception("Failed to close partially loaded CALS runtime for %s.", alias)
        if isinstance(error, (CalsDependencyError, CalsRuntimeError)):
            raise
        raise CalsRuntimeError(f"Failed to create CALS runtime for {alias!r}: {error}") from error
