# ComfyUI-CALS

ComfyUI-CALS is an API-only startup plugin. It keeps a strict CALS OpenAI API
inside ComfyUI while a configured external runner owns model loading, CUDA, chat
templates, tool calls, and generation. The default runner is stock
`llama-server`; an optional Linux/WSL2 `vllm` runner supports the external
`syv_qwen38_single` profile. It does not install workflow nodes or modify
ComfyUI core.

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

Chat completions and completions stream as SSE by default when `stream` is
omitted. Send `"stream": false` to receive the normal non-streaming JSON
response.

`speculative.mode` supports:

- `off`
- `prompt_lookup`, mapped to stock `ngram-simple`
- `draft_model`, whose `model` is another configured alias
- `draft_dflash`, whose `file` is an exact DFlash GGUF sidecar

DFlash failure is fatal. CALS never silently falls back to non-speculative
generation.

### Optional vLLM profile

`runner: vllm` is optional and does not affect existing `llama_server` models.
The first supported profile is exactly `vllm.profile: syv_qwen38_single`, for
the external [`syv-ai/qwen38-27b-rtx3090`](https://github.com/syv-ai/qwen38-27b-rtx3090)
single-user setup at commit
`8d09ec58eb8d7093b1b52591600e90df7f557b7c`.

Install, prepare, and verify that profile separately on native Linux or WSL2.
It uses an isolated vLLM 0.28.x / Torch 2.13 / CUDA 13 environment with its
own patch set. The pinned upstream profile supports Python 3.12 and Python
3.14. CALS does not install it, pull its OCI image, invoke Docker Compose,
download its Qwen weights, create its DFlash2 sidecar, or modify its files.
The target and optional DFlash2 artifacts remain separate user-provided
downloads. Do not install this vLLM stack into ComfyUI's Python environment.

The profile targets a dedicated 24 GiB RTX 3090 with a CUDA 13-capable NVIDIA
driver (580 or later). CALS evicts Comfy-managed models before startup, but no
other GPU workload may remain. Windows-native vLLM is unsupported. On WSL2,
the profile requires `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; CALS sets it for the
managed child.

Add an alias such as this after the external profile is fully prepared. Keep
the existing `llama_server` block and models unchanged:

```yaml
models:
  qwen38-27b:
    runner: vllm
    vllm:
      profile: syv_qwen38_single
      profile_root: /opt/qwen38-27b-rtx3090
      launcher: single-user/start_qwen.sh
      model_root: /workspace/storage-tmp/llama-models
      model_dir: Qwen3.8-27B-W4A16-AutoRound-fast
      dflash_dir: Qwen3.8-27B-DFlash2-W4A16
      profile_revision: 8d09ec58eb8d7093b1b52591600e90df7f557b7c
      speculative_mode: dflash2 # mtp, dflash2, or off
      context_profile: fast     # fast, long, or huge
      prefix_cache: true
      tools: true
      vision: false
      gpu_memory_utilization: 0.93
      max_sequences: 8
      resident_bytes: 25769803776
      startup_timeout: 900
      shutdown_timeout: 60
    sampling:
      min_p: 0
      max_tokens: 2048
```

`profile_root` and optional `model_root` are absolute external roots.
`launcher` is an exact relative path beneath `profile_root`; `model_dir` is an
exact relative path beneath `model_root`, which defaults to `profile_root`.
`max_sequences` preserves the upstream profile's CUDA-graph and resident-state
planning. CALS still serializes public requests, so this does not permit
concurrent CALS generations.
For `speculative_mode: dflash2`, optional `dflash_dir` is likewise an exact
relative prepared-drafter path beneath `model_root`; CALS forwards it as the
profile's fixed `DRAFT` environment variable.
CALS rejects traversal, symlink escapes, arbitrary commands, unrecognized
profiles, profile revisions other than the pinned commit, tracked profile
modifications, unsupported vLLM versions/capabilities, and incomplete model
directories. `resident_bytes` is the whole-runtime reservation used by Comfy
model management; it is not a per-layer offload setting.

The managed child always uses private `127.0.0.1` transport, a fresh internal
API key, and a fixed allowlist of profile settings. The upstream profile's
fixed private served-model ID is mapped from and back to the public CALS alias;
it is never exposed by CALS. CALS starts the installed launcher directly,
never the profile's Docker Compose or systemd service. A configured but unavailable
nondefault vLLM alias fails with a CALS `503` before it reserves a queue ticket;
existing llama-server aliases and health remain available.

#### vLLM cold startup

The first vLLM launch is intentionally slow. The pinned profile documents a
multi-minute first run for `torch.compile`, CUDA graph capture, and initial
profiling/warmup; compiled artifacts are retained in the profile user's vLLM
compile cache, so a matching warm launch is normally shorter. CALS preserves
the profile's intended `CTX=fast` DFlash2 settings: **65,536** context and a
**1–2,048** compile range (`--max-num-batched-tokens 2048`). It does not reduce
those settings or disable compilation.

While a selected runner starts, `GET /cals/health` returns HTTP `503` with
`status: "starting"` rather than reporting a false healthy result. Its
`startup` object includes the public alias, runner, phase, elapsed seconds,
and seconds since the latest runner output. vLLM phases include
`loading_weights`, `compiling`, `warming_up`, and `starting_api`. The original
completion request waits only up to its configured `vllm.startup_timeout`
(900 seconds in the example). CALS logs a bounded-output startup heartbeat
every 30 seconds, and emits a no-output warning after 120 seconds while the
owned process remains alive; compilation/warmup silence alone is not treated
as a failure. A dead API process, an observed dead EngineCore process, or the
configured startup timeout fails the request and retains a diagnostic log tail.
vLLM's `/health` readiness probe is a successful empty `200` response; CALS
then verifies the authenticated `/v1/models` response contains its private
served-model ID. A non-200 or malformed model response fails immediately with
its bounded status/body reason instead of polling opaquely to the startup
timeout. The generated private Bearer key is never logged; any occurrence in
an upstream error body is redacted.

For the verified RTX 3090 setup, an interrupted first run showed roughly 46
seconds for weight loading, 104 seconds for backbone compilation, 107 seconds
for the initial profiling/warmup run, and 34 seconds for DFlash-head
compilation before its final startup work. Allow the full configured timeout on
a cold cache. A PyTorch `expandable_segments ... memory mapping failed with
OOM` warning followed by successful weight loading is an allocator fallback,
not a completed vLLM OOM; it does not by itself make CALS fail. A subsequent
CUDA OOM or dead EngineCore is a capacity failure. Keep the pinned `GPU_UTIL`
of `0.93`, let CALS evict Comfy-managed models, and do not run another GPU
workload during startup.

The profile supports OpenAI JSON/SSE chat and text completion. With `tools:
true`, CALS enables its `qwen3_coder` tool parser. With `vision: true`, it
accepts one typed OpenAI image per prompt and enables the profile's CPU
vision-tower offload, which is required for DFlash2 on a 24 GiB GPU. The
profile's MTP/DFlash2, context, GPU, vision, tool, and cache settings are
YAML-only; request sampling behavior remains the same as llama-server.

For `speculative_mode: mtp` or `dflash2`, the pinned vLLM profile does not
support `min_p` or `logit_bias`. Set the model's YAML
`sampling.min_p: 0` explicitly. CALS omits an effective `min_p: 0` and a null
or empty `logit_bias` from JSON and SSE upstream payloads. It rejects a
nonzero `min_p` or non-empty `logit_bias` with OpenAI `400
invalid_request_error` before queueing/loading; select
`speculative_mode: off` in YAML to use either setting. A non-speculative vLLM
alias forwards both supported request fields unchanged. llama-server sampling
behavior is unchanged and does not receive `logit_bias` from CALS.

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
`tool_choice` with tools) are structurally validated before queueing or model
loading. For `runner: llama_server`, CALS additionally applies llama.cpp
grammar limits: at most **32** functions, **12,288 UTF-8 bytes** across compact
JSON schemas, schema depth **8**, **96** schema values per function, **32**
entries per schema container, and **1,024 UTF-8 bytes** per
schema/name/description string. Schema `minItems`, `maxItems`, `minLength`,
and `maxLength` are each limited to **16**. Over-limit llama-server requests
return OpenAI `400 invalid_request_error` naming `tools`; CALS does not reserve
a queue ticket or load a runtime. `runner: vllm` has no CALS tool catalog size
or schema-complexity limits; structurally valid OpenAI tools are forwarded to
the selected profile unchanged.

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

The active same-alias runner remains alive between CALS requests, retaining
matching KV prefixes (`--cache-prompt` for llama-server or profile prefix
caching for vLLM). A client disconnect cancels only that request and retains
the process; an alias switch, workflow handoff, core `/free`, CALS free
endpoint, or shutdown terminates it. vLLM is terminated as its owned POSIX
process group so API and engine workers cannot survive an unload. CALS reports
whole-process residency through Comfy's normal model-manager interface; partial
layer offload is intentionally unsupported.

The server's stdout/stderr is logged with the CALS alias. Final native timings
drive `tqdm` prompt-processing and generation-rate output; DFlash acceptance
diagnostics remain visible in the Comfy console.
