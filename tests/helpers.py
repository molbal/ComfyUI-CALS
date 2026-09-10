from __future__ import annotations

from pathlib import Path

from cals.config import CalsConfig, ModelConfig, RuntimeConfig, SamplingConfig, ServerConfig, SpeculativeConfig


def make_config(
    tmp_path: Path,
    *,
    speculative_mode: str = "off",
    draft_alias: str | None = None,
    n_gpu_layers: int = 0,
) -> tuple[CalsConfig, dict[str, Path]]:
    runtime = RuntimeConfig(
        n_ctx=128,
        n_gpu_layers=n_gpu_layers,
        main_gpu=0,
        n_batch=64,
        n_ubatch=32,
        n_threads=None,
        n_threads_batch=None,
        flash_attn=True,
        offload_kqv=True,
        use_mmap=True,
        use_mlock=False,
        type_k=None,
        type_v=None,
        verbose=False,
    )
    sampling = SamplingConfig(
        temperature=0.7,
        top_p=0.95,
        top_k=40,
        min_p=0.05,
        typical_p=1.0,
        repeat_penalty=1.05,
        repeat_last_n=64,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=None,
        max_tokens=32,
        stop=(),
    )
    models = {
        "target": ModelConfig(
            file="target.gguf",
            chat_format=None,
            runtime=runtime,
            sampling=sampling,
            speculative=SpeculativeConfig(
                mode=speculative_mode,
                model=draft_alias,
                num_pred_tokens=4,
                max_ngram_size=2,
                top_k=1,
            ),
        )
    }
    if draft_alias is not None:
        models[draft_alias] = ModelConfig(
            file="draft.gguf",
            chat_format=None,
            runtime=runtime,
            sampling=sampling,
            speculative=SpeculativeConfig(
                mode="off",
                model=None,
                num_pred_tokens=4,
                max_ngram_size=2,
                top_k=1,
            ),
        )
    paths: dict[str, Path] = {}
    for alias, model in models.items():
        path = tmp_path / model.file
        path.write_bytes(alias.encode("ascii"))
        paths[alias] = path
    config = CalsConfig(
        version=1,
        server=ServerConfig(prefix="/cals", default_model="target"),
        models=models,
        path=tmp_path / "cals.yaml",
    )
    return config, paths
