# ComfyUI-CALS

ComfyUI-CALS is an API-only startup plugin. It keeps a strict CALS OpenAI API
inside ComfyUI while a configured stock `llama-server` process owns GGUF loading,
CUDA, multimodal input, native speculative decoding, chat templates, tool calls,
and generation. It does not install workflow nodes or modify ComfyUI core.

## Install

Build or install a stock CUDA-enabled llama.cpp with `llama-server`. CALS has no
Python runtime dependency and never downloads models or executables.

Set `llama_server.executable` in `custom_nodes\ComfyUI-CALS\cals.yaml` to the
absolute path of that exact executable. On Linux:

```yaml
llama_server:
  executable: /workspace/llama.cpp/build/bin/llama-server
  startup_timeout: 300
  shutdown_timeout: 30
```

On Windows:

```yaml
llama_server:
  executable: 'D:\llama.cpp\build\bin\llama-server.exe'
```

The selected server must support `--model`, `--parallel`,
`--no-cont-batching`, `--cache-prompt`, `--jinja`, and `--api-key`. CALS probes
the executable at startup and leaves its endpoints unhealthy with a precise
diagnostic if it is missing or incompatible. A configured model requiring
multimodal input, ordinary draft decoding, prompt lookup, or DFlash also
requires the matching stock server flags.

For Muse Glimmer with native DFlash, llama.cpp build **10358**
(`030ebb558`) is a verified baseline. Muse support requires the
`62bf73d25` / b10349 lineage or later. CALS uses actual help-capability probing
instead of trusting a version number alone.

## Configuration

CALS reads strict `cals.yaml` once during startup. Set `CALS_CONFIG` to an
absolute alternative YAML path before starting ComfyUI. Schema version 2 rejects
unknown keys, invalid types, unsafe paths, and unsupported server capability.

```yaml
version: 2
server:
  prefix: /cals
  default_model: muse-glimmer

llama_server:
  executable: /workspace/llama.cpp/build/bin/llama-server
  startup_timeout: 300
  shutdown_timeout: 30

models:
  muse-glimmer:
    file: muse-glimmer-30B-kquant-17gb.gguf
    chat_format: null
    multimodal:
      projector: mmproj-kquant.gguf
      use_gpu: true
    runtime:
      n_ctx: 8192
      n_gpu_layers: -1
      main_gpu: 0
      n_batch: 1024
      n_ubatch: 512
      flash_attn: true
      offload_kqv: true
      use_mmap: true
      use_mlock: false
      type_k: null
      type_v: null
      verbose: false
    speculative:
      mode: draft_dflash
      file: dflash-kquant.gguf
      num_pred_tokens: 8
      min_pred_tokens: 0
      min_probability: 0.0
      n_gpu_layers: -1
      device: null
      type_k: null
      type_v: null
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
      max_tokens: 2048
      stop: []
```

Model aliases are the complete API whitelist. `file`, projector, ordinary draft,
and DFlash sidecar values must be exact relative `.gguf` paths beneath a
configured ComfyUI `text_encoders` root. CALS rejects absolute paths, traversal,
symlink escapes, partial matches, and model scans. Register external model
directories through ComfyUI's normal `extra_model_paths.yaml`.

`runtime`, `chat_format`, projector, GPU, KV, and speculative settings are
load-time YAML settings only. `sampling` supplies request defaults; OpenAI
requests may override `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`,
`repeat_penalty`/`repetition_penalty`, presence/frequency penalties, `seed`,
`stop`, and `max_tokens`/`max_completion_tokens`. `repeat_last_n` remains
YAML-only and is forwarded to the managed server.

`speculative.mode` supports:

- `off`
- `prompt_lookup`, mapped to stock `ngram-simple`
- `draft_model`, whose `model` is another configured alias
- `draft_dflash`, whose `file` is an exact DFlash GGUF sidecar

DFlash failure is fatal. CALS never silently falls back to non-speculative
generation.

## API

The default prefix provides both short and `/v1` forms:

| Method | Endpoint |
|---|---|
| GET | `/cals/health`, `/cals/v1/health` |
| GET | `/cals/models`, `/cals/v1/models` |
| GET | `/cals/models/{alias}`, `/cals/v1/models/{alias}` |
| POST | `/cals/models/free`, `/cals/v1/models/free` |
| POST | `/cals/chat/completions`, `/cals/v1/chat/completions` |
| POST | `/cals/completions`, `/cals/v1/completions` |

Chat and text completion responses retain OpenAI JSON shapes, SSE chunks, usage,
finish reasons, stop strings, tool calls, and final `data: [DONE]`. CALS
validates requests and model aliases before forwarding only the accepted request
shape over an authenticated private loopback or Unix-socket connection. The
private port/socket, API key, model paths, and upstream model discovery are not
public API.

Configured multimodal models accept typed OpenAI `image_url` content, including
data URIs. The stock server owns MTMD projector attachment and template/tool
handling.

### Tool request limits

For ordinary chat, omit `tools` entirely. CALS also accepts a source-compatible
`tools` array with `tool_choice: "none"`; it removes both fields before the
private llama-server request because tools are semantically disabled.

Active tool requests (`auto`, `required`, a named function, or omitted
`tool_choice` with tools) are admitted before queueing or model loading. To
stay below llama.cpp grammar complexity limits, CALS accepts at most **32**
functions, **12,288 UTF-8 bytes** across compact JSON schemas, schema depth
**8**, **96** schema values per function, **32** entries per schema container,
and **1,024 UTF-8 bytes** per schema/name/description string. Schema
`minItems`, `maxItems`, `minLength`, and `maxLength` are each limited to
**16**. Over-limit requests return OpenAI `400 invalid_request_error` naming
`tools`; CALS does not reserve a queue ticket or load a runtime.

When tool calls are needed, send only the minimal relevant function subset with
small schemas, not a full Copilot host tool catalog. Clients that do not need
tools should omit `tools` as the preferred form; `tool_choice: "none"` remains
safe when a shared client cannot omit it.

## Queueing and lifecycle

CALS tickets enter ComfyUI's `PromptQueue`, so workflows and generations execute
FIFO. Before CALS starts its private server, ComfyUI-managed models are evicted.
Before a regular workflow starts, CALS cancels any active upstream stream,
waits for native generation to stop, then terminates its process and releases
its GPU allocations.

The active same-alias server remains alive between CALS requests with
`--cache-prompt`, retaining matching KV prefixes. A client disconnect cancels
only that request and retains the process; an alias switch, workflow handoff,
core `/free`, CALS free endpoint, or shutdown terminates it. CALS reports
whole-process residency through Comfy's normal model-manager interface; partial
layer offload is intentionally unsupported.

The server's stdout/stderr is logged with the CALS alias. Final native timings
drive `tqdm` prompt-processing and generation-rate output; DFlash acceptance
diagnostics remain visible in the Comfy console.
