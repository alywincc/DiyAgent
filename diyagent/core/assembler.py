"""Context assembly -- what the model is allowed to see, this turn.

S1 keeps it honest and dumb: identity + full history, plus a token estimate so
the number is visible from the first run. S3 replaces the *body* of `build()`
with sectioned assembly (identity / project memory / task / history /
observation) under a hard budget. The signature does not change, which is the
whole point of the seam.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AssembledContext:
    messages: list[dict[str, Any]]
    budget: dict[str, int] = field(default_factory=dict)


def estimate_tokens(value: Any) -> int:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return max(1, len(text) // 4)


class ContextAssembler:
    def __init__(
        self,
        identity: str,
        tool_specs: list[dict[str, Any]] | None = None,
        max_history_tokens: int | None = None,
    ) -> None:
        self.identity = identity
        self.tool_specs = tool_specs or []
        self.max_history_tokens = max_history_tokens

    def build(self, history: list[dict[str, Any]]) -> AssembledContext:
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.identity}]
        messages.extend(history)

        system_tokens = estimate_tokens(self.identity)
        history_tokens = sum(estimate_tokens(message) for message in history)
        tool_tokens = sum(estimate_tokens(spec) for spec in self.tool_specs)

        return AssembledContext(
            messages=messages,
            budget={
                "system_tokens": system_tokens,
                "tool_schema_tokens": tool_tokens,
                "history_tokens": history_tokens,
                "total_tokens": system_tokens + tool_tokens + history_tokens,
            },
        )
