# ComfyUI-CALS contributor guide

## Scope and ownership

CALS is an API-only ComfyUI startup plugin. Do not add workflow nodes or CALS
imports to ComfyUI core. CALS manages one external runner subprocess for the
active alias. `llama_server` owns GGUF execution, CUDA, KV state, MTMD, chat
templates, tool parsing, native speculation, usage, and SSE generation.
`runner: vllm` is optional; its first strict profile is
`vllm.profile: syv_qwen38_single`.

- `cals/config.py`: strict v2 YAML and exact path resolution.
- `cals/runtime.py`: executable validation, private process/transport,
  capability checks, logging, request I/O, cancellation, and cleanup.
- `cals/lifecycle.py`: PromptQueue admission, serialized residency, model
  manager adapter, eviction, and safe process handoff.
- `cals/api/protocol.py`: accepted OpenAI request fields and validation.
- `cals/api/service.py`: constructed upstream JSON/SSE proxy and progress.
- `cals/api/routes.py`: aiohttp, CORS, public routes, errors, and `[DONE]`.

Never use llama-cpp-python, `llama-cli`, shell command strings, router mode,
model downloading, fallback executable discovery, or outbound requests.

## Invariants

1. API model IDs are aliases only. Never accept filenames, paths, stems,
   partial matches, or model discovery.
2. Target, projector, ordinary draft, and DFlash sidecar paths must resolve as
   exact files within ComfyUI `text_encoders` roots. Preserve symlink containment.
3. The llama-server executable is one configured absolute executable path,
   invoked by argument vector with `shell=False`. A vLLM launcher is an exact
   relative executable contained beneath its configured external profile root;
   `model_dir` and optional DFlash2 `dflash_dir` are exact relative paths
   contained beneath the explicit vLLM model root (the profile root by
   default);
   never accept an arbitrary command, `EXTRA_ARGS`, inherited arbitrary
   environment, Docker Compose, or an independently managed service.
4. Capability probes gate each configured feature. DFlash, multimodal, and
   speculative failures log and fail closed without fallback.
5. One active process and one inference lock exist at a time. Reuse it only for
   consecutive requests to the same alias so `--cache-prompt` can retain KV.
6. Before CALS loads, call `unload_all_models()`. Before a regular workflow,
   free, switch, or shutdown completes, cancel native I/O, wait for generation,
   then terminate the owned process.
7. Client cancellation closes only the active upstream connection. Keep the
   process for later CALS work unless a lifecycle boundary requires unload.
8. Do not expose a private socket/port, API key, physical path, or upstream
   model list through CALS responses or logs.
9. Preserve short/versioned routes, CORS, OpenAI response shapes, tools,
   multimodal content, incremental SSE, timings, and `[DONE]`. Omitted
   `stream` defaults to SSE for both chat and text completions; only explicit
   `stream: false` selects the JSON proxy path.
10. Treat `tool_choice: "none"` as semantically disabled: do not forward it or
    `tools` to the private server. After resolving the model runner and before
    queueing, apply the active-tool grammar limits only to `llama_server`: at
    most 32 functions, 12,288 compact schema bytes, depth 8, 96 values/schema,
    32 entries/container, 1,024 UTF-8 bytes/string, and
    `minItems`/`maxItems`/`minLength`/`maxLength` no greater than 16. Never
    truncate a llama-server request; reject it as an OpenAI invalid request
    instead. Forward structurally valid vLLM tool catalogs unchanged.
11. Preserve existing llama-server config/API/runtime behavior exactly. An
    unavailable nondefault vLLM alias must fail before queue reservation and
    must not make a valid llama-server default unhealthy.
12. The vLLM profile is Linux/WSL2-only and profile-local. Require the pinned
    `syv_qwen38_single` revision, vLLM 0.28.x, clean tracked profile checkout,
    prepared model directory, and requested CLI capabilities. Its pinned
    upstream documentation supports Python 3.12 and 3.14. Never download,
    vendor, install, prepare, or modify the profile, its image, models,
    weights, DFlash2 sidecar, or vLLM environment without explicit user
    authorization.
13. Start vLLM in its own POSIX session. Request cancellation closes only the
    upstream connection; lifecycle unload/switch/free/shutdown waits on the
    inference lock, then terminates the entire owned API/engine process group.
    Do not attach CALS to Docker Compose or systemd-owned profile instances.
14. For vLLM `speculative_mode: mtp` or `dflash2`, require
    `sampling.min_p: 0` in YAML. Before manager preflight/queueing, reject a
    nonzero effective `min_p` or non-empty request `logit_bias` as unsupported
    by speculative decoding. Omit only inert `min_p: 0` and null/empty
    `logit_bias` from vLLM speculative JSON/SSE payloads. With
    `speculative_mode: off`, forward both request fields unchanged. Do not
    change llama-server sampling behavior or introduce a YAML logit-bias
    setting.

## Configuration and API

Schema version 2 rejects unknown keys, non-finite values, invalid sampling
ranges, invalid aliases, and unsafe paths. Runtime/context/GPU/KV/chat/projector
and speculative choices remain YAML-only. Sampling defaults merge with validated
per-request fields: temperature, top_p, top_k, min_p, typical_p,
repeat_penalty/repetition_penalty, presence/frequency penalties, seed, stop, and
max-token aliases. Keep `repeat_last_n` YAML-only and forward it from config.

Map `prompt_lookup` only to advertised stock ngram flags. Map ordinary
`draft_model` to `draft-simple`; map `draft_dflash` only to `draft-dflash` plus an
explicit DFlash sidecar. Do not imitate native speculative scheduling in Python.

## Runtime implementation

Use Unix sockets for llama-server on POSIX and loopback-only ephemeral TCP on
Windows. The Linux/WSL2 vLLM runner uses private loopback TCP. Generate a random
API key per process. Drain merged child output on a
dedicated thread and retain a bounded diagnostic tail. Poll `/health`, then
verify `/v1/models` contains the configured alias before marking the runtime
loaded.
vLLM's `/health` succeeds with an empty HTTP 200 body, unlike llama-server's
JSON `status: ok` response. Its successful health probe must therefore be
followed by an authenticated `/v1/models` shape/ID check. Fail a non-200 or
malformed model response immediately with a bounded, API-key-redacted reason;
do not retry a healthy API to the full startup timeout. Private Bearer keys
must be sent only as `Authorization: Bearer <generated key>` and never appear
in logs or error output.

The only acceptable forced termination follows the configured shutdown timeout.
Never terminate a child still executing a request without first closing the
upstream connection and waiting on the inference lock. Preserve the PromptQueue
flag behavior that makes core `/free` wake promptly after a CALS ticket ends.
While a runner starts, retain a manager-owned startup state so `/cals/health`
returns `starting` rather than `ok`, including only its public alias, runner,
phase, elapsed time, and output-idle time. The vLLM runner logs a bounded
heartbeat every 30 seconds; it may spend several minutes in `compiling` or
`warming_up` on a cold compile cache. Do not fail a live owned process merely
because it has not emitted output; fail only for a dead API/observed EngineCore,
explicit cancellation, or the configured startup timeout. Startup cancellation
must reach a child created before readiness returns so free, workflow handoff,
and shutdown still terminate the entire owned process group.

## Tests

Default tests use fake processes/executables and fake private HTTP servers; they
must never load a GGUF. Cover strict config, executable/capability failures,
path containment, process arguments, readiness, log diagnostics, proxy JSON/SSE,
timings, cancellation, same-alias retention, switching, free, shutdown, and
workflow/CALS VRAM handoff.

The opt-in llama-server smoke must prove CUDA target/projector/DFlash loading,
nonzero drafted and accepted counts, text/image/tool/SSE behavior, prefix reuse,
disconnect cancellation, queue handoff, free, and cleanup. The opt-in vLLM
smoke additionally requires the externally installed pinned profile and must
prove its CUDA allocation, process-group cleanup, MTP/DFlash2, tools, optional
vision, prefix reuse, and the same lifecycle boundaries. Run:

```powershell
python -m pytest custom_nodes\ComfyUI-CALS\tests -q
python -m compileall -q custom_nodes\ComfyUI-CALS
git diff --check
```

Remove generated caches and build artifacts afterward. Never delete model data.
