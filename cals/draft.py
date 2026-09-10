from __future__ import annotations

import threading
from typing import Any

import numpy as np


def create_secondary_draft_model(
    llama_cpp: Any,
    llama: Any,
    num_pred_tokens: int,
    top_k: int,
) -> Any:
    class SecondaryLlamaDraftModel(llama_cpp.LlamaDraftModel):
        def __init__(self) -> None:
            self.llama = llama
            self.num_pred_tokens = num_pred_tokens
            self.top_k = top_k
            self._lock = threading.Lock()

        def __call__(self, input_ids: Any, /, **kwargs: Any) -> Any:
            tokens = [int(token) for token in input_ids.tolist()]
            available = max(0, self.llama.n_ctx() - len(tokens))
            proposal_count = min(self.num_pred_tokens, available)
            if proposal_count == 0:
                return np.asarray([], dtype=np.intc)

            proposed: list[int] = []
            with self._lock:
                generator = self.llama.generate(tokens, top_k=self.top_k, temp=0.0, reset=True)
                eos_token = self.llama.token_eos()
                for _ in range(proposal_count):
                    try:
                        token = int(next(generator))
                    except StopIteration:
                        break
                    if token == eos_token:
                        break
                    proposed.append(token)
            return np.asarray(proposed, dtype=np.intc)

    return SecondaryLlamaDraftModel()
