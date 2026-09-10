# ComfyUI-CALS

ComfyUI-CALS is an API-only ComfyUI startup plugin that serves ordinary llama.cpp GGUF models through OpenAI-compatible HTTP endpoints. It does not add workflow nodes. `llama-cpp-python` owns model execution, CUDA allocations, chat templates, speculative decoding, and KV state; CALS owns configuration, model aliases, request serialization, and ComfyUI lifecycle integration.

## Install

Install the Python dependency into the same environment that starts ComfyUI:

```powershell
python -m pip install -r custom_nodes\ComfyUI-CALS\requirements.txt
```

The dependency range is `llama-cpp-python>=0.3.16,<0.4`. CALS does not pin a platform-specific wheel because CUDA wheels must match the local Python and CUDA versions.

### Windows CUDA

The normal PyPI package may be CPU-only. Use a CUDA wheel source published by `llama-cpp-python` that matches the installed CUDA version, or build locally:

```powershell
$cuda = (& python -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))")
python -m pip install --upgrade "llama-cpp-python>=0.3.16,<0.4" `
  --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/$cuda"
```

For example, the official CUDA 13.0 wheel channel is:

```powershell
python -m pip install --upgrade "llama-cpp-python>=0.3.16,<0.4" `
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130
```

If no compatible wheel exists, or a wheel crashes with Windows error `0xc000001d` on a CPU without AVX-512, build locally from an x64 Visual Studio developer shell. The explicit CPU flags keep the CUDA build compatible with AVX2 hosts:

```powershell
$env:CMAKE_ARGS = "-DGGML_CUDA=on -DGGML_AVX512=off -DGGML_AVX2=on -DGGML_AVX=on -DGGML_FMA=on -DGGML_F16C=on"
$env:FORCE_CMAKE = "1"
python -m pip install --upgrade --force-reinstall --no-cache-dir `
  --no-binary llama-cpp-python "llama-cpp-python>=0.3.16,<0.4"
```

When any configured model has `n_gpu_layers` other than `0`, CALS calls `llama_supports_gpu_offload()` at startup. A CPU-only binding leaves `/cals/health` unhealthy and generation returns a clear error instead of silently running on CPU.

CALS logs startup failures, unhealthy health checks, and request-time service-unavailable errors through ComfyUI's logging. The dependency error includes the current Comfy Python executable and a CUDA wheel-channel command when PyTorch reports a CUDA version.

An installed `llama-cli` or `llama-server` executable is not used as a fallback. CALS requires the in-process Python binding to retain one context for KV-prefix reuse and to coordinate cancellation, model switching, Comfy `/free`, workflow preemption, and shutdown without an unmanaged subprocess.

## Configuration

CALS loads `cals.yaml` once during custom-node initialization. Set `CALS_CONFIG` to an absolute YAML file path before starting ComfyUI to use another config:

```powershell
$env:CALS_CONFIG = "D:\configs\cals.yaml"
python main.py
```

Configuration is strict. Unknown keys, invalid types, missing aliases, unsafe paths, missing files, and unsupported speculative settings make the service unhealthy. There is no discovery or fallback model.

```yaml
version: 1

server:
  prefix: /cals
  default_model: qwen3-8b

models:
  qwen3-8b:
    file: Qwen3-8B-Q4_K_M.gguf
    chat_format: null
    runtime:
      n_ctx: 4096
      n_gpu_layers: -1
      main_gpu: 0
      n_batch: 2048
      n_ubatch: 512
      n_threads: null
      n_threads_batch: null
      flash_attn: true
      offload_kqv: true
      use_mmap: true
      use_mlock: false
      type_k: null
      type_v: null
      verbose: false
    sampling:
      temperature: 0.7
      top_p: 0.95
      top_k: 40
      min_p: 0.05
      typical_p: 1.0
      repeat_penalty: 1.05
      repeat_last_n: 64
      presence_penalty: 0.0
      frequency_penalty: 0.0
      seed: null
      max_tokens: 512
      stop: []
    speculative:
      mode: draft_model
      model: qwen3-0.6b
      num_pred_tokens: 8
      max_ngram_size: 2
      top_k: 1

  qwen3-0.6b:
    file: Qwen3-0.6B-BF16.gguf
    runtime:
      n_ctx: 4096
      n_gpu_layers: -1
    speculative:
      mode: off
```

The shipped config targets `Qwen3-8B-Q4_K_M.gguf` and `Qwen3-0.6B-BF16.gguf`.

### Model whitelist and paths

Keys beneath `models` are the complete API whitelist. Only aliases such as `qwen3-8b` are accepted as OpenAI `model` values. Filenames, filesystem paths, stems, and partial names are rejected as API IDs.

Each `file` is a relative path resolved against the roots returned by `folder_paths.get_folder_paths("text_encoders")`. CALS checks only that exact relative path. Absolute paths, `..`, symlink escapes, recursive scanning, case-insensitive matching, and first-model fallback are rejected. Add external model directories through ComfyUI's normal extra model paths so they become `text_encoders` roots.

### Runtime settings

| Key | Meaning |
|---|---|
| `n_ctx` | llama.cpp context size |
| `n_gpu_layers` | GPU-offloaded layers; `-1` means all and `0` means CPU |
| `main_gpu` | Main GPU index passed to llama.cpp |
| `n_batch` / `n_ubatch` | Logical and physical prompt batches |
| `n_threads` / `n_threads_batch` | Decode and prompt-processing CPU threads; `null` uses llama.cpp defaults |
| `flash_attn` | Enable llama.cpp flash attention |
| `offload_kqv` | Offload K/Q/V operations when supported |
| `use_mmap` / `use_mlock` | GGUF mapping and memory-lock policy |
| `type_k` / `type_v` | KV cache GGML type name such as `q8_0`, an integer enum, or `null` |
| `verbose` | Enable llama.cpp diagnostic output |
| `chat_format` | Optional explicit llama.cpp chat format; `null` uses GGUF metadata |

Runtime and speculative settings are load-time configuration. Requests cannot change context size, GPU placement, KV types, batching, flash attention, or draft selection.

### Sampling

The `sampling` mapping supplies model defaults. Requests may override `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty` (or the `repetition_penalty` alias), `presence_penalty`, `frequency_penalty`, `seed`, `stop`, and `max_tokens`/`max_completion_tokens`.

Runtime, context, GPU, KV, chat-format, and speculative settings remain configuration-only. `repeat_last_n` is also YAML-only: llama-cpp-python 0.3.x sets the repeat window when constructing `Llama` and exposes no corresponding `create_chat_completion` or `create_completion` request parameter. CALS rejects a per-request `repeat_last_n` instead of silently ignoring or forwarding an unsupported argument.

Sampling probabilities must be between 0 and 1, temperature and `top_k` must be non-negative, `repeat_penalty` must be greater than 0, and presence/frequency penalties must be between -2 and 2.

### Speculative decoding

`speculative.mode` accepts:

- `off`: no speculative provider.
- `prompt_lookup`: uses `LlamaPromptLookupDecoding` with `num_pred_tokens` and `max_ngram_size`.
- `draft_model`: loads the whitelisted alias in `model` as a second llama.cpp context. The adapter greedily proposes up to `num_pred_tokens` tokens with `top_k`.

Target and draft vocabularies, BOS/EOS token IDs, and context sizes are validated. The draft context must cover the target context. A missing, incompatible, or failed draft model logs the underlying error and fails the request; CALS never falls back to non-speculative generation.

llama-cpp-python requires a full `n_ctx × vocabulary` score buffer for speculative decoding. This can consume several GiB of host RAM for large vocabularies, so the shipped speculative configuration uses a 4096-token context. Increase it only after accounting for that buffer as well as both models and KV caches.

## API

With the default prefix:

| Method | Versioned endpoint | Short alias |
|---|---|---|
| GET | `/cals/v1/health` | `/cals/health` |
| GET | `/cals/v1/models` | `/cals/models` |
| GET | `/cals/v1/models/{alias}` | `/cals/models/{alias}` |
| POST | `/cals/v1/models/free` | `/cals/models/free` |
| POST | `/cals/v1/chat/completions` | `/cals/chat/completions` |
| POST | `/cals/v1/completions` | `/cals/completions` |

Chat and text completions support normal JSON responses and SSE streaming. Streams contain OpenAI-compatible chunks followed by `data: [DONE]`. CORS preflight is registered for every endpoint.

```powershell
curl.exe http://127.0.0.1:8188/cals/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

Omit `model` to use `server.default_model`.

## Residency and cancellation

CALS keeps one target runtime and its optional draft runtime active. Requests are serialized. Repeated requests for the same alias reuse the same `Llama` context, allowing llama.cpp to reuse matching KV prefixes. Switching aliases closes both old contexts before loading the replacement.

The active runtime is represented by a small Comfy model-patcher adapter registered with `comfy.model_management.load_models_gpu`. Consequently:

- ComfyUI's normal `/free` path unloads CALS.
- `POST /cals/v1/models/free` unloads CALS directly.
- submitting a Comfy workflow sets the CALS stopping criterion, waits for the in-flight worker to release inference, then unloads CALS before queueing the workflow;
- ComfyUI shutdown closes the active target and draft contexts.

llama.cpp owns its CUDA allocations as a whole. ComfyUI can evict the entire runtime but cannot stream individual llama.cpp layers through Comfy's low-VRAM patching.

CALS refuses to load through Comfy's model manager while a workflow is queued or running. This prevents the API worker and Comfy executor from mutating shared residency state concurrently.

## Testing

The default suite uses fakes and does not load GGUF data:

```powershell
python -m pytest custom_nodes\ComfyUI-CALS\tests -q
python -m compileall -q custom_nodes\ComfyUI-CALS
```

An opt-in smoke test loads configured GGUFs and reports prompt and decode throughput without enforcing a fixed speed:

```powershell
$env:CALS_REAL_GGUF = "1"
python -m pytest custom_nodes\ComfyUI-CALS\tests\test_real_gguf.py -s
```

## Troubleshooting

- **Unhealthy: `llama_cpp` missing**: install `requirements.txt` in ComfyUI's Python environment.
- **Unhealthy: no GPU offload support**: reinstall a CUDA-enabled binding or intentionally set every `n_gpu_layers` to `0`.
- **Configured model not found**: place the exact relative file under a configured `text_encoders` root. Do not use a full path in YAML.
- **Draft mismatch**: use target and draft GGUFs with the same tokenizer vocabulary and BOS/EOS IDs, and configure the draft with at least the target context size.
- **Workflow waits briefly**: CALS first signals the llama.cpp stopping criterion, then waits for the generation call to leave native code before closing CUDA contexts safely.
