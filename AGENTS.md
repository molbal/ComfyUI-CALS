# CALS invariants

CALS supports `llama_server` and `rusting_strata` GGUF models. It owns one authenticated
loopback runner process at a time and uses ComfyUI model management to
account for the active model. Switching models or calling `/free` must close
that process; do not add background runner retention or alternate runners.

`qwen4-35b-a3b` (262144-token context, `runner: rusting_strata`, `parallel: 1`, `--mtp 2`, CPU `mmproj`),
`qwen4-35b-a3b-fastvision` (196608-token context, `runner: rusting_strata`, `parallel: 1`, `--mtp 2`, GPU `mmproj`),
`qwen4-35b-a3b-maxctx` (512000-token context, `runner: llama_server`, `parallel: 2`, `n_cpu_moe: 28`, `moe_cache_mib: 1536`, `moe_cache_cpu_share: 0.70`, CPU `mmproj`),
`qwen4-35b-a3b-ub-fastvision` (128000-token context, `runner: rusting_strata`, `parallel: 1`, `--mtp 2`, GPU `mmproj`), and
`qwen4-35b-a3b-ub-longctx` (512000-token context, `runner: rusting_strata`, `parallel: 1`, `--mtp 2`, `vram_margin_mib: 2560`, CPU `mmproj`)
are the Qwen4-35B-A3B profiles. All pin the runner to GPU NUMA node 1 (`numa_node: 1`, `n_threads: 10`),
use RAM-resident Q8_0 engram via `--ple`, embedded `draft-mtp` (depth 2),
and strict context limits (context overflow is an API error, never an implicit
history truncation).

Native tools are enabled only by `native_tools: true`. Validate the supplied
OpenAI tool structure, inject its catalog as text, and do not pass `tools` or
`tool_choice` to llama-server. This prevents expensive GBNF grammar creation.
Parse native XML tool output strictly and return a clear request error for
malformed, repeated, or unknown calls. Do not log prompt content, tool
schemas, API keys, or private paths.

Keep tests runnable with:

```bash
/workspace/comfyui/venv/bin/python -m pytest -q
/workspace/comfyui/venv/bin/python -m compileall -q cals tests
git diff --check
```
