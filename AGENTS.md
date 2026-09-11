# ComfyUI-CALS contributor guide

## Scope and ownership

CALS is an API-only ComfyUI startup plugin. Do not add workflow nodes or CALS
imports to ComfyUI core. CALS manages one stock `llama-server` subprocess for
the active alias; llama.cpp owns GGUF execution, CUDA, KV state, MTMD, chat
templates, tool parsing, native speculation, usage, and SSE generation.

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
3. The server executable is one configured absolute executable path, invoked by
   argument vector with `shell=False`.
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
   multimodal content, incremental SSE, timings, and `[DONE]`.
10. Treat `tool_choice: "none"` as semantically disabled: do not forward it or
    `tools` to the private server. Admit active tool grammars in `protocol.py`
    before queueing: at most 32 functions, 12,288 compact schema bytes, depth
    8, 96 values/schema, 32 entries/container, 1,024 UTF-8 bytes/string, and
    `minItems`/`maxItems`/`minLength`/`maxLength` no greater than 16. Never
    truncate a request; reject it as an OpenAI invalid request instead.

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

Use Unix sockets on POSIX when supported and loopback-only ephemeral TCP on
Windows. Generate a random API key per process. Drain merged child output on a
dedicated thread and retain a bounded diagnostic tail. Poll `/health`, then
verify `/v1/models` contains the configured alias before marking the runtime
loaded.

The only acceptable forced termination follows the configured shutdown timeout.
Never terminate a child still executing a request without first closing the
upstream connection and waiting on the inference lock. Preserve the PromptQueue
flag behavior that makes core `/free` wake promptly after a CALS ticket ends.

## Tests

Default tests use fake processes/executables and fake private HTTP servers; they
must never load a GGUF. Cover strict config, executable/capability failures,
path containment, process arguments, readiness, log diagnostics, proxy JSON/SSE,
timings, cancellation, same-alias retention, switching, free, shutdown, and
workflow/CALS VRAM handoff.

The opt-in real smoke must prove CUDA target/projector/DFlash loading,
nonzero drafted and accepted counts, text/image/tool/SSE behavior, prefix reuse,
disconnect cancellation, queue handoff, free, and cleanup. Run:

```powershell
python -m pytest custom_nodes\ComfyUI-CALS\tests -q
python -m compileall -q custom_nodes\ComfyUI-CALS
git diff --check
```

Remove generated caches and build artifacts afterward. Never delete model data.
