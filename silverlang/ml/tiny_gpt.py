"""Tiny deterministic GPT-style model for education and traceability.

This is intentionally small. It is not a competitive LLM. It gives Silver a
from-scratch transformer-like artifact that can be inspected and replayed.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from silverlang.core.trace import TraceLog
from silverlang.ml.tensor import softmax


@dataclass(slots=True)
class TinyGPT:
    vocab: int = 256
    hidden: int = 32
    layers: int = 2
    seed: str = "silver"

    def logits(
        self, tokens: tuple[int, ...], trace: TraceLog | None = None
    ) -> tuple[float, ...]:
        state = [0.0 for _ in range(self.hidden)]
        for layer in range(self.layers):
            for position, token in enumerate(tokens[-16:]):
                for index in range(self.hidden):
                    state[index] += math.sin(
                        (token + 1) * (index + 1) * (layer + 1)
                    ) / (position + 1)
            if trace is not None:
                trace.append("ml", "tiny_gpt.layer", layer=layer, state=sum(state))
        values = []
        for token in range(self.vocab):
            digest = hashlib.sha256(
                f"{self.seed}:{token}:{sum(state):.8f}".encode()
            ).digest()
            values.append((digest[0] / 255.0) + math.cos(token + sum(state)) * 0.05)
        return tuple(values)

    def generate(self, prompt: str, *, steps: int = 8) -> dict[str, object]:
        trace = TraceLog()
        tokens = tuple(ord(char) % self.vocab for char in prompt)
        output = list(tokens)
        trace.append("ml", "tiny_gpt.start", prompt=prompt, tokens=tokens)
        for step in range(steps):
            distribution = softmax(self.logits(tuple(output), trace))
            next_token = max(
                range(len(distribution)),
                key=lambda index: (distribution[index], -index),
            )
            output.append(next_token)
            trace.append(
                "ml",
                "tiny_gpt.token",
                step=step,
                token=next_token,
                probability=distribution[next_token],
            )
        text = "".join(chr(32 + token % 95) for token in output)
        return {"text": text, "tokens": tuple(output), "trace": trace.to_dict()}
