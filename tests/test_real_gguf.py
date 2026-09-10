from __future__ import annotations

import os
import threading
import time

import pytest

from cals.config import load_config, resolve_model_paths
from cals.runtime import create_runtime


pytestmark = pytest.mark.skipif(
    os.environ.get("CALS_REAL_GGUF") != "1",
    reason="Set CALS_REAL_GGUF=1 to load configured GGUFs.",
)


def test_real_gguf_smoke_and_throughput() -> None:
    config = load_config()
    paths = resolve_model_paths(config)
    alias = config.server.default_model
    runtime = create_runtime(config, alias, paths)
    prompt = "Write one short sentence about efficient inference."
    try:
        tokens = runtime.target.tokenize(prompt.encode("utf-8"))
        runtime.target.reset()
        prompt_start = time.perf_counter()
        runtime.target.eval(tokens)
        prompt_elapsed = time.perf_counter() - prompt_start

        decode_start = time.perf_counter()
        response = runtime.target.create_completion(
            prompt=prompt,
            max_tokens=32,
            temperature=0.0,
        )
        decode_elapsed = time.perf_counter() - decode_start
        completion_tokens = response["usage"]["completion_tokens"]
        chat_response = runtime.target.create_chat_completion(
            messages=[{"role": "user", "content": "Reply with one word."}],
            max_tokens=8,
            temperature=0.0,
            logits_processor=runtime.cancellation_logits_processor(threading.Event()),
        )

        assert response["choices"][0]["text"]
        assert chat_response["choices"][0]["message"]["content"]
        print(
            f"prompt: {len(tokens) / prompt_elapsed:.2f} tok/s; "
            f"decode: {completion_tokens / decode_elapsed:.2f} tok/s"
        )
    finally:
        runtime.close()
