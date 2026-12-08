"""The single output channel of the agent.

Nothing in the loop prints. Everything that happens becomes an Event, and every
consumer -- CLI today, tracing/eval/sub-agent hand-off later -- reads that
stream. This is the seam that makes the whole thing growable: adding a
capability means adding an event type and a consumer, not rewriting the loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

EVENT_TYPES: tuple[str, ...] = (
    "llm_delta",        # {"text": str}                     流式正文
    "llm_reasoning",    # {"text": str}                     思维链，可选
    "llm_usage",        # {"in": int, "out": int}           token 计量
    "tool_call",        # {"id", "name", "arguments": str}  模型要求的调用
    "tool_result",      # {"id", "name", "ok", "content", "duration_ms"}
    "approval_request", # {"id", "tool", "arguments"}       需要人点头
    "verify_start",     # {"retry", "max", "artifacts"}     S5 审查开始
    "verify_delta",     # {"text": str}                     审查员的流式输出
    "verify_result",    # {"passed", "problems", "fix", "degraded", "exhausted"}
    "lesson_recorded",  # {"lesson": str}                    教训入库
    "plan_update",      # {"steps": [...]}                  S6 之前不会出现
    "turn_end",         # {"reason", "answer", "state", "usage"}
    "turn_abort",       # {"reason", "resume_point"}
)


@dataclass(slots=True)
class Event:
    type: str
    turn: int
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "turn": self.turn, "ts": round(self.ts, 3), **self.payload}


EventSink = Callable[[Event], None]
