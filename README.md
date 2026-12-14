# ComfyUI-CALS

ComfyUI-CALS provides an OpenAI-compatible HTTP API inside ComfyUI. An external
`llama-server` or `rustingstrata` process loads GGUF models and runs generation.
Requests enter ComfyUI's `PromptQueue`, unload ComfyUI models before starting an
LLM, and stop the runner process when a ComfyUI workflow starts or `/free` is
called. It installs no workflow nodes.

## Setup

Install `llama-server` (from llama.cpp) and/or `rustingstrata` (from
RustingStrata), then set their paths in `cals.yaml` (or set `CALS_CONFIG` to
another YAML path before starting ComfyUI):

```yaml
version: 2
allow_external_models: true

server:
  prefix: /cals
  default_model: qwen4-35b-a3b

llama_server:
  executable: /workspace/llama.cpp/build/bin/llama-server
  startup_timeout: 300
  shutdown_timeout: 30

rusting_strata:
  executable: /workspace/RustingStrata/target/release/rustingstrata
  startup_timeout: 300
  shutdown_timeout: 30
  vram_margin_mib: 512
```

If any profile sets `runtime.numa_node`, `numactl` must be in `PATH`.

At startup, CALS probes `--version` and `--help` (or `serve --help` for
`rustingstrata`) for the flags used by the configured profiles. If a binary or
required flag is missing, `/cals/health` reports `unhealthy` with the error.

## Model paths

- When `allow_external_models` is `false` (the default), model, projector, PLE,
  and speculative sidecar paths must stay inside ComfyUI's `text_encoders`
  directories.
- When `allow_external_models` is `true`, paths may be absolute or outside
  `text_encoders` (relative paths still resolve from `text_encoders`).
- Primary models, projectors, and draft sidecars must be `.gguf` files (sharded
  `*-00001-of-NNNNN.gguf` files are supported). `ple` accepts `.gguf` or
  `.gguf_file`.

## Use cases and profile examples

### Single-user coding and chat (`rusting_strata`)

For 24 GiB GPUs with host-RAM MoE and engram offloading, CPU vision projector,
and embedded MTP speculative decoding:

```yaml
models:
  qwen4-35b-a3b:
    runner: rusting_strata
    file: llama-models/qwen4/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
    ple: llama-models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file
    chat_format: null
    native_tools: true
    native_tool_format: qwen_gguf
    multimodal:
      projector: llama-models/qwen4/mmproj-BF16.gguf
      use_gpu: false
    runtime:
      n_ctx: 262144
      parallel: 1
      kv_unified: true
      numa_node: 1
      n_gpu_layers: -1
      n_cpu_moe: 15
      moe_cache_mib: 1536
      moe_cache_cpu_share: 0.70
      n_batch: 2048
      n_ubatch: 512
      n_threads: 10
      n_threads_batch: 10
      flash_attn: true
      offload_kqv: true
      use_mmap: false
      lazy_mode: off
      tensor_overrides:
        - per_layer_token_embd=CPU
      type_k: q8_0
      type_v: q8_0
    sampling:
      temperature: 1.0
      top_p: 0.95
      top_k: 20
      min_p: 0.0
      repeat_penalty: 1.0
      max_tokens: 32768
      max_output_tokens: 262144
    speculative:
      mode: draft_mtp
      num_pred_tokens: 2
```

When `use_gpu: false` is set on `rusting_strata`, CALS sets
`STRATA_VISION_CPU=1` so image encoding runs on the CPU.

### Image-heavy vision (`rusting_strata`)

To run the multimodal projector in VRAM, set `multimodal.use_gpu: true` and
lower `n_ctx` (for example `196608` on `qwen4-35b-a3b-fastvision` or `128000` on
`qwen4-35b-a3b-ub-fastvision`). When `use_gpu: true` and `vram_margin_mib` is
non-zero, CALS sets `--vram-margin` to at least the projector file size plus
1536 MiB.

### Long context (`rusting_strata` or `llama_server`)

- **512k single-slot (`qwen4-35b-a3b-ub-longctx`, `rusting_strata`)**: sets
  `n_ctx: 512000`, `parallel: 1`, `vram_margin_mib: 2560`, CPU `mmproj`, and
  `max_output_tokens: 393216`. Profile `runtime.vram_margin_mib` overrides
  `rusting_strata.vram_margin_mib` (`0` disables `--vram-margin`).
- **512k two-slot batching (`qwen4-35b-a3b-maxctx`, `llama_server`)**: sets
  `n_ctx: 512000`, `parallel: 2`, `kv_unified: true`, `n_cpu_moe: 28`,
  `moe_cache_mib: 1536`, `moe_cache_cpu_share: 0.70`, and
  `max_output_tokens: 393216`. Consecutive requests for the same alias run
  together up to `parallel`.

In `llama_server`, `use_mmap: false` and `use_mlock: false` map to
`--load-mode none`. In `rusting_strata`, `use_mmap: false` maps to `--arena`.

### Speculative decoding modes

`speculative.mode` options:

- `off`: disables speculation.
- `prompt_lookup`: n-gram lookup (`ngram-simple`) using `max_ngram_size` and
  `num_pred_tokens`.
- `draft_model`: another configured alias via `speculative.model`.
- `draft_dflash`: DFlash GGUF sidecar via `speculative.file`. Startup fails if
  DFlash fails to load.
- `draft_mtp`: embedded MTP head (`num_pred_tokens`) or an external MTP GGUF
  sidecar via `speculative.file`.

Example `draft_dflash` configuration:

```yaml
speculative:
  mode: draft_dflash
  file: dflash-kquant.gguf
  num_pred_tokens: 8
  min_pred_tokens: 0
  min_probability: 0.0
  n_gpu_layers: -1
```

## Native tools

Setting `native_tools: true` avoids `llama-server` GBNF grammar generation.
CALS validates the OpenAI `tools` payload, prepends a tool catalog to the
messages, removes `tools` and `tool_choice` before calling the runner, and
parses the model output into OpenAI `tool_calls`.

`native_tool_format` options:

- `qwen_gguf`: uses the GGUF-embedded chat template and parses Qwen XML
  `<tool_call><function=NAME><parameter=ARG>VALUE</parameter></function></tool_call>`
  (including the `function=NAME>` variant without `<`).
- `qwen`: passes `cals/templates/qwen-native-tools.jinja` via
  `--chat-template-file` with the same XML parser.
- `muse_glimmer`: passes `cals/templates/muse-glimmer-native-tools.jinja` and
  `--special`, and parses one ATEM `<atem:function_calls>` block addressed to a
  tool recipient while ignoring `to=self` and `to=user` blocks.

Malformed XML/ATEM blocks, unknown tool names, repeated argument keys, or
undeclared argument names return HTTP `400`.

When `native_tools: false` on `llama_server`, `tools` is forwarded to
`llama-server` and checked against grammar limits: at most 32 functions,
12,288 UTF-8 bytes across schemas, depth 8, 96 values per schema, 32 entries per
container, 1,024 UTF-8 bytes per string, and `minItems`/`maxItems`/`minLength`/`maxLength`
up to 16.

Sending `"tool_choice": "none"` removes both `tools` and `tool_choice` so
clients can pass a tool list without enabling tool calls.

## API endpoints and examples

Both `/cals/...` and `/cals/v1/...` routes are registered, with CORS headers and
`OPTIONS` preflight support:

| Method | Endpoints | Purpose |
|---|---|---|
| GET | `/cals/health`, `/cals/v1/health` | Status (`ok`, `starting`, `unhealthy`) |
| GET | `/cals/models`, `/cals/v1/models` | List configured model aliases |
| GET | `/cals/models/{alias}`, `/cals/v1/models/{alias}` | Retrieve alias metadata |
| POST | `/cals/models/free`, `/cals/v1/models/free` | Unload runner |
| POST | `/cals/chat/completions`, `/cals/v1/chat/completions` | Chat completions (JSON or SSE) |
| POST | `/cals/completions`, `/cals/v1/completions` | Text completions (`llama_server` only) |

### Health check

While a runner is starting, `GET /cals/health` returns HTTP `503`:

```json
{
  "status": "starting",
  "default_model": "qwen4-35b-a3b",
  "loaded_model": null,
  "startup": {
    "alias": "qwen4-35b-a3b",
    "runner": "rusting_strata",
    "phase": "loading_model",
    "elapsed_seconds": 12,
    "last_output_seconds_ago": 1,
    "error": null
  }
}
```

### Chat completion

`stream` defaults to `true` (SSE). Set `"stream": false` for a JSON response.
Request `max_tokens` (or `max_completion_tokens`) must not exceed the model's
`sampling.max_output_tokens`. `reasoning_effort` and `chat_template_kwargs` are
forwarded when provided.

```bash
curl -s http://127.0.0.1:8188/cals/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": false,
    "reasoning_effort": "medium",
    "messages": [
      {"role": "user", "content": "List three prime numbers."}
    ]
  }'
```

### Multimodal chat request

Models with `multimodal.projector` accept OpenAI `image_url` content parts:

```bash
curl -s http://127.0.0.1:8188/cals/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-fastvision",
    "stream": false,
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe the image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
      ]
    }]
  }'
```

### Tool calling request

```bash
curl -s http://127.0.0.1:8188/cals/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": false,
    "messages": [
      {"role": "user", "content": "What is the weather in Berlin?"}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string"}
          },
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

### Unloading the runner

To release GPU memory before running another tool outside ComfyUI:

```bash
curl -s -X POST http://127.0.0.1:8188/cals/models/free
```

## Metrics

`GET /cals/metrics` returns Prometheus text-format metrics for scraping by
Prometheus, Grafana Agent, or similar collectors.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `cals_uptime_seconds` | gauge | | Process uptime since CALS initialized |
| `cals_model_loaded` | gauge | `alias` | 1 when the alias is the loaded runner, else 0 |
| `cals_requests_total` | counter | `endpoint`, `model`, `status` | HTTP requests by endpoint, alias, and status |
| `cals_request_seconds_request` | summary | `endpoint`, `model` | Request duration quantiles (0.5, 0.9, 0.99) |
| `cals_tokens_total` | counter | `endpoint`, `model`, `kind` | Token counts per alias; `kind` is `prompt`, `completion`, or `cached` |
| `cals_request_timing_seconds` | summary | `endpoint`, `model`, `phase` | Prompt and generation phase durations from upstream `timings` |
| `cals_failures_total` | counter | `endpoint`, `model`, `error_type` | Exceptions raised while handling chat/completions |

Token counts come from `usage` on non-streaming responses and from the final
chunk of streaming responses, so both `stream: false` and `stream: true`
requests are counted. When `usage` is absent, counts fall back to the
llama-server `timings` block. Both runners are covered: `llama_server` and
`rusting_strata`.

Scrape example:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: cals
    static_configs:
      - targets: ['127.0.0.1:8188']
    metrics_path: /cals/metrics
```

Example queries:

```promql
rate(cals_requests_total[5m])
cals_request_seconds_request{quantile="0.9"}
rate(cals_tokens_total{kind="completion"}[5m])
sum by (model) (rate(cals_tokens_total{kind="prompt"}[5m]))
sum by (model) (rate(cals_tokens_total{kind="completion"}[5m]))
cals_model_loaded
```

## Queueing and lifecycle

- CALS requests enter ComfyUI's `PromptQueue` alongside workflows.
- Before starting a runner, CALS unloads ComfyUI-managed models.
- Requests for the loaded alias reuse the runner and its prompt cache. When
  `runtime.parallel > 1`, queued requests for the same alias run concurrently
  up to `parallel`.
- Switching aliases, starting a ComfyUI workflow, calling `/cals/models/free`
  (or ComfyUI `/free`), or shutting down stops the runner process and frees
  VRAM.
- `llama_server` connects over a Unix domain socket on Linux/macOS and loopback
  TCP on Windows. `rusting_strata` connects over loopback TCP (`127.0.0.1`).

## Restarting after changes

CALS loads `cals.yaml` once at ComfyUI startup. Restart `comfyui.service` (or
ComfyUI) after changing `cals.yaml` or plugin files.
