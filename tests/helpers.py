from __future__ import annotations

from pathlib import Path

from cals.config import (
    CalsConfig,
    LlamaServerConfig,
    ModelConfig,
    MultimodalConfig,
    RuntimeConfig,
    SamplingConfig,
    ServerConfig,
    SpeculativeConfig,
    VllmConfig,
    dflash_path_key,
    projector_path_key,
    vllm_dflash_path_key,
    vllm_launcher_path_key,
)


def make_config(
    tmp_path: Path,
    *,
    speculative_mode: str = "off",
    draft_alias: str | None = None,
    n_gpu_layers: int = 0,
    projector: bool = False,
    dflash: bool = False,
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
            runner="llama_server",
            file="target.gguf",
            chat_format=None,
            runtime=runtime,
            sampling=sampling,
            speculative=SpeculativeConfig(
                mode="draft_dflash" if dflash else speculative_mode,
                model=draft_alias,
                file="dflash.gguf" if dflash else None,
                num_pred_tokens=4,
                min_pred_tokens=1,
                min_probability=0.2,
                max_ngram_size=2,
                top_k=1,
                n_gpu_layers=-1,
                device=None,
                type_k=None,
                type_v=None,
            ),
            multimodal=MultimodalConfig(
                projector="mmproj.gguf" if projector else None,
                use_gpu=True,
            ),
            vllm=None,
        )
    }
    if draft_alias is not None:
        models[draft_alias] = ModelConfig(
            runner="llama_server",
            file="draft.gguf",
            chat_format=None,
            runtime=runtime,
            sampling=sampling,
            speculative=SpeculativeConfig(
                mode="off",
                model=None,
                file=None,
                num_pred_tokens=4,
                min_pred_tokens=0,
                min_probability=0.0,
                max_ngram_size=2,
                top_k=1,
                n_gpu_layers=-1,
                device=None,
                type_k=None,
                type_v=None,
            ),
            multimodal=MultimodalConfig(projector=None, use_gpu=True),
            vllm=None,
        )
    paths: dict[str, Path] = {}
    for alias, model in models.items():
        path = tmp_path / model.file
        path.write_bytes(alias.encode("ascii"))
        paths[alias] = path
    if projector:
        projector_path = tmp_path / "mmproj.gguf"
        projector_path.write_bytes(b"projector")
        paths[projector_path_key("target")] = projector_path
    if dflash:
        sidecar = tmp_path / "dflash.gguf"
        sidecar.write_bytes(b"dflash")
        paths[dflash_path_key("target")] = sidecar
    config = CalsConfig(
        version=2,
        server=ServerConfig(prefix="/cals", default_model="target"),
        llama_server=LlamaServerConfig(
            executable=tmp_path / "llama-server.exe",
            startup_timeout=3,
            shutdown_timeout=1,
        ),
        models=models,
        path=tmp_path / "cals.yaml",
    )
    return config, paths


def make_vllm_config(
    tmp_path: Path,
    *,
    tools: bool = True,
    speculative_mode: str = "dflash2",
    min_p: float = 0.0,
) -> tuple[CalsConfig, dict[str, Path]]:
    profile_root = tmp_path / "qwen38-profile"
    launcher = profile_root / "single-user" / "start_qwen.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    launcher.chmod(0o755)
    executable = profile_root / "venv" / "bin" / "vllm"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    model_dir = profile_root / "models" / "Qwen3.8-27B-W4A16-AutoRound-fast"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    dflash_dir = profile_root / "models" / "Qwen3.8-27B-DFlash2-W4A16"
    dflash_dir.mkdir(parents=True)
    (dflash_dir / "config.json").write_text("{}", encoding="utf-8")
    (dflash_dir / "model.safetensors").write_bytes(b"draft")
    config = CalsConfig(
        version=2,
        server=ServerConfig(prefix="/cals", default_model="qwen38"),
        llama_server=LlamaServerConfig(
            executable=tmp_path / "llama-server.exe",
            startup_timeout=3,
            shutdown_timeout=1,
        ),
        models={
            "qwen38": ModelConfig(
                runner="vllm",
                file=None,
                chat_format=None,
                runtime=None,
                sampling=SamplingConfig(
                    temperature=0.7,
                    top_p=0.95,
                    top_k=40,
                    min_p=min_p,
                    typical_p=1.0,
                    repeat_penalty=1.05,
                    repeat_last_n=64,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    seed=None,
                    max_tokens=32,
                    stop=(),
                ),
                speculative=None,
                multimodal=None,
                vllm=VllmConfig(
                    profile="syv_qwen38_single",
                    profile_root=profile_root,
                    launcher="single-user/start_qwen.sh",
                    model_root=profile_root,
                    model_dir="models/Qwen3.8-27B-W4A16-AutoRound-fast",
                    dflash_dir="models/Qwen3.8-27B-DFlash2-W4A16" if speculative_mode == "dflash2" else None,
                    profile_revision="8d09ec58eb8d7093b1b52591600e90df7f557b7c",
                    speculative_mode=speculative_mode,
                    context_profile="fast",
                    prefix_cache=True,
                    tools=tools,
                    vision=False,
                    gpu_memory_utilization=0.93,
                    max_sequences=8,
                    resident_bytes=25769803776,
                    startup_timeout=9,
                    shutdown_timeout=2,
                ),
            ),
        },
        path=tmp_path / "cals.yaml",
    )
    return config, {
        "qwen38": model_dir,
        vllm_launcher_path_key("qwen38"): launcher,
        **({vllm_dflash_path_key("qwen38"): dflash_dir} if speculative_mode == "dflash2" else {}),
    }
