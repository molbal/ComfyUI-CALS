# ComfyUI-CALS contributor guide

## Scope

CALS is an API-only ComfyUI startup plugin. Do not add loader, generation, cache, or model-management workflow nodes. Do not add CALS behavior to ComfyUI core. Ordinary llama.cpp-compatible GGUFs are the only model format.

The ownership boundaries are:

- `cals/config.py`: strict YAML parsing, alias whitelist, and exact `text_encoders` path resolution.
- `cals/draft.py`: secondary llama.cpp `LlamaDraftModel` adapter.
- `cals/runtime.py`: llama-cpp-python diagnostics and target/draft construction.
- `cals/lifecycle.py`: serialized residency, cancellation, and Comfy model-manager adapter.
- `cals/api/protocol.py`: accepted OpenAI request fields and error shape.
- `cals/api/service.py`: delegation to `create_chat_completion` and `create_completion`.
- `cals/api/routes.py`: aiohttp, CORS, SSE, aliases, health, and explicit free.
- `cals/api/server.py`: startup config validation and PromptServer lifecycle hooks.

## Invariants

1. Model aliases are the only accepted API IDs. Never accept a filename, path, stem, partial match, or implicit default other than `server.default_model`.
2. Resolve a configured relative path only beneath roots from `folder_paths.get_folder_paths("text_encoders")`. Never scan for GGUFs or add fallback directories.
3. Keep runtime, context, GPU, KV, chat-format, and speculative settings in YAML. Requests may override only sampling arguments supported by both CALS and llama-cpp-python's per-call `create_*` APIs.
4. Keep one active target/draft pair. Serialize all llama.cpp access.
5. Retain the same target context for repeated requests so llama.cpp can reuse matching KV prefixes.
6. A model switch, workflow submission, `/free`, explicit CALS free, or shutdown closes the entire target/draft pair.
7. Never close a context while native generation is running. Signal cancellation through a llama.cpp stopping criterion, wait for the inference lock, then detach.
8. Draft-model errors are fatal for that request. Log the underlying cause and never retry without speculation.
9. Validate target/draft vocabulary size, BOS/EOS IDs, and context coverage before serving.
10. Never silently use a CPU-only llama-cpp-python binding when `n_gpu_layers` requests GPU offload.
11. Log startup and request-time service-unavailable failures. Include an actionable install command tied to ComfyUI's Python and CUDA version when available.
12. Do not fall back to `llama-cli` or `llama-server`; an external process cannot satisfy CALS's in-process lifecycle, cancellation, and retained-context contract.

## Configuration changes

The schema is versioned. Reject unknown keys, wrong types, non-finite values, and invalid sampling ranges. If a new key changes model construction, it belongs in `runtime` or `speculative` and requires startup validation, documentation, and tests. Sampling request overrides currently include `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`/`repetition_penalty`, presence/frequency penalties, `seed`, `stop`, and the max-token aliases. Keep `repeat_last_n` YAML-only because llama-cpp-python 0.3.x has no per-call repeat-window parameter; never forward unsupported keyword arguments.

Path validation is a security boundary. Test absolute Windows and POSIX paths, traversal, alias rejection, missing exact files, and similar filenames that must not match.

## llama-cpp-python integration

Depend on the high-level `Llama` API for chat templates, tokenization, EOS behavior, sampling, usage, finish reasons, streaming chunks, and KV-prefix reuse. Do not recreate ChatML or write a custom target decode loop.

The secondary draft adapter may call the draft context's high-level `generate` method greedily. It must return a NumPy `intc` array as required by `LlamaDraftModel`, stay within the draft context, stop before EOS, and remain locked.

Close both contexts on partial construction failures. Keep the dependency import lazy enough that ComfyUI can register unhealthy endpoints with a useful diagnostic when the package is absent.

## Comfy lifecycle

The patcher adapter exists only to make the whole external allocation visible to normal Comfy model residency. It must keep the minimal `ModelPatcher` duck-type contract needed by `LoadedModel`. It must not claim that Comfy can partially offload llama.cpp layers.

Workflow preemption uses `PromptServer.add_on_prompt_handler`. The handler must return the incoming prompt unchanged after CALS is safely unloaded.

Do not add callback registries or CALS imports to `main.py`, `server.py`, `execution.py`, or `comfy.model_management`.

## API behavior

Preserve versioned and short routes, CORS, JSON responses, SSE chunks, and `[DONE]`. Model list and retrieval return aliases, not physical paths. Health must expose startup failure text without pretending the service is ready.

Streaming runs in a worker thread because llama.cpp is synchronous. On client cancellation, signal the active stopping criterion and join the worker before releasing the stream.

## Tests

Default tests must not load real GGUFs or require llama-cpp-python. Use fakes for llama.cpp and Comfy model management. Cover:

- strict config and `CALS_CONFIG`;
- exact path containment and aliases;
- CPU-only GPU diagnostics;
- prompt lookup and secondary draft behavior;
- compatibility failures without fallback;
- single-runtime reuse and model switching;
- patcher detach and Comfy eviction;
- workflow cancellation ordering;
- request sampling merge, aliases, bounds, and YAML-only fields;
- non-streaming and SSE response passthrough;
- health, model retrieval, free, errors, CORS, and `[DONE]`.

Keep the real-GGUF smoke/throughput test opt-in through `CALS_REAL_GGUF=1`. Report prompt-processing and decode rates separately, but do not assert a hardware-specific threshold.

Run before handing off:

```powershell
python -m pytest custom_nodes\ComfyUI-CALS\tests -q
python -m compileall -q custom_nodes\ComfyUI-CALS
git diff --check
```

Remove `__pycache__`, `.pytest_cache`, native build directories, compiled extensions, and generated test caches afterward. Never delete model data.
