from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from cals.draft import create_secondary_draft_model
from cals.errors import CalsDependencyError, CalsRuntimeError
from cals.runtime import LlamaRuntime, _install_hint, _mtmd_chat_handler_class, _prompt_lookup_class, create_runtime, validate_llama_cpp_install
from helpers import make_config


class FakeDraftBase:
    pass


class FakePromptLookup(FakeDraftBase):
    def __init__(self, max_ngram_size: int, num_pred_tokens: int) -> None:
        self.max_ngram_size = max_ngram_size
        self.num_pred_tokens = num_pred_tokens


class FakeLlama:
    vocab_by_name = {"target.gguf": 100, "draft.gguf": 100}
    ctx_by_name = {"target.gguf": 128, "draft.gguf": 128}
    instances: list["FakeLlama"] = []

    def __init__(self, model_path: str, **kwargs: Any) -> None:
        self.path = Path(model_path)
        self.kwargs = kwargs
        self.closed = False
        self.generate_calls: list[list[int]] = []
        self.instances.append(self)

    def n_vocab(self) -> int:
        return self.vocab_by_name[self.path.name]

    def n_ctx(self) -> int:
        return self.ctx_by_name[self.path.name]

    def token_bos(self) -> int:
        return 1

    def token_eos(self) -> int:
        return 2

    def generate(self, tokens: list[int], **kwargs: Any):
        self.generate_calls.append(tokens)
        yield from (7, 8, 2)

    def close(self) -> None:
        self.closed = True


class FakeLlamaCpp:
    Llama = FakeLlama
    LlamaDraftModel = FakeDraftBase
    LlamaPromptLookupDecoding = FakePromptLookup
    LogitsProcessorList = list

    @staticmethod
    def llama_supports_gpu_offload() -> bool:
        return True


def test_prompt_lookup_runtime(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, speculative_mode="prompt_lookup")
    FakeLlama.instances.clear()

    runtime = create_runtime(config, "target", paths, FakeLlamaCpp)

    provider = runtime.target.kwargs["draft_model"]
    assert isinstance(provider, FakePromptLookup)
    assert provider.num_pred_tokens == 4
    assert runtime.target.kwargs["logits_all"] is True
    runtime.close()
    assert runtime.target.closed


def test_secondary_draft_runtime_and_compatibility(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, speculative_mode="draft_model", draft_alias="draft")
    FakeLlama.instances.clear()

    runtime = create_runtime(config, "target", paths, FakeLlamaCpp)

    assert runtime.draft is FakeLlama.instances[0]
    provider = runtime.target.kwargs["draft_model"]
    assert runtime.target.kwargs["logits_all"] is True
    proposed = provider(np.asarray([1, 5, 6], dtype=np.intc))
    assert proposed.tolist() == [7, 8]
    assert runtime.draft.generate_calls == [[1, 5, 6]]
    runtime.close()
    assert runtime.target.closed
    assert runtime.draft.closed


def test_multimodal_projector_wires_chat_handler_and_size(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, projector=True)
    handlers: list[Any] = []

    class FakeMTMDChatHandler:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            handlers.append(self)

    FakeLlama.instances.clear()
    with patch("cals.runtime._mtmd_chat_handler_class", return_value=FakeMTMDChatHandler):
        runtime = create_runtime(config, "target", paths, FakeLlamaCpp)

    assert runtime.target.kwargs["chat_handler"] is handlers[0]
    assert handlers[0].kwargs == {
        "clip_model_path": str(paths["target:projector"]),
        "verbose": False,
        "use_gpu": True,
    }
    assert runtime.model_size == sum(path.stat().st_size for path in paths.values())


def test_incompatible_draft_fails_without_fallback(tmp_path: Path) -> None:
    config, paths = make_config(tmp_path, speculative_mode="draft_model", draft_alias="draft")
    FakeLlama.instances.clear()
    original = dict(FakeLlama.vocab_by_name)
    FakeLlama.vocab_by_name["draft.gguf"] = 99
    try:
        with pytest.raises(CalsRuntimeError, match="vocabulary mismatch"):
            create_runtime(config, "target", paths, FakeLlamaCpp)
    finally:
        FakeLlama.vocab_by_name = original
    assert all(instance.closed for instance in FakeLlama.instances)


def test_gpu_configuration_rejects_cpu_only_binding(tmp_path: Path) -> None:
    config, _ = make_config(tmp_path, n_gpu_layers=-1)

    class CpuOnly(FakeLlamaCpp):
        @staticmethod
        def llama_supports_gpu_offload() -> bool:
            return False

    with pytest.raises(CalsDependencyError, match="no GPU offload support"):
        validate_llama_cpp_install(config, CpuOnly)


def test_install_hint_uses_comfy_python_and_cuda_channel() -> None:
    hint = _install_hint()
    assert "python" in hint.lower()
    assert "llama-cpp-python" in hint
    assert "whl/cu" in hint


def test_prompt_lookup_resolves_from_llama_speculative_submodule() -> None:
    package = SimpleNamespace(__name__="llama_cpp")
    speculative = SimpleNamespace(LlamaPromptLookupDecoding=FakePromptLookup)
    with patch("cals.runtime.importlib.import_module", return_value=speculative) as import_module:
        assert _prompt_lookup_class(package) is FakePromptLookup
    import_module.assert_called_once_with("llama_cpp.llama_speculative")


def test_mtmd_handler_requires_chat_handler_and_native_module() -> None:
    package = SimpleNamespace(__name__="llama_cpp")
    chat_format = SimpleNamespace(MTMDChatHandler=object)
    with patch("cals.runtime.importlib.import_module", side_effect=[chat_format, SimpleNamespace()]) as import_module:
        assert _mtmd_chat_handler_class(package) is object
    assert [call.args[0] for call in import_module.call_args_list] == [
        "llama_cpp.llama_chat_format",
        "llama_cpp.mtmd_cpp",
    ]


def test_cancellation_logits_processor_forces_eos() -> None:
    target = FakeLlama("target.gguf")
    runtime = LlamaRuntime(
        alias="target",
        target=target,
        draft=None,
        llama_cpp=FakeLlamaCpp,
        model_size=1,
    )
    cancel_event = threading.Event()
    processor = runtime.cancellation_logits_processor(cancel_event)[0]
    scores = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    assert processor([], scores.copy()).tolist() == scores.tolist()
    cancel_event.set()
    cancelled = processor([], scores.copy())
    assert cancelled[2] == 0.0
    assert np.isneginf(cancelled[[0, 1, 3]]).all()
