"""Tools are the agent's hands.

Two rules everything else leans on:

1. `handler` never raises. A failure is an observation, not a crash -- the
   model needs to see it to recover from it.
2. `ToolResult.render()` is the ONLY text a tool ever puts in front of the
   model. One pipe means S2's error-as-observation, S5's reflection notes and
   S7's sub-agent hand-off all reuse it instead of each inventing a channel.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass(slots=True)
class ToolResult:
    ok: bool
    content: str = ""
    error_kind: str = ""
    hint: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        """What the model reads. Failures must be actionable, not decorative."""
        if self.ok:
            return self.content.strip() or "(无输出)"
        body = self.content.strip() or "工具执行失败，且没有给出原因。"
        text = f"ERROR[{self.error_kind or 'tool_error'}] {body}"
        if self.hint.strip():
            text += f"\nHINT: {self.hint.strip()}"
        return text

    @classmethod
    def success(cls, content: str, **meta: Any) -> "ToolResult":
        return cls(True, str(content), meta=meta)

    @classmethod
    def failure(cls, kind: str, message: str, hint: str = "") -> "ToolResult":
        return cls(False, message, error_kind=kind, hint=hint)


@dataclass(slots=True)
class ToolContext:
    """Everything a tool is allowed to know about its surroundings."""

    cwd: Path
    session_id: str = ""
    turn: int = 0


ToolHandler = Callable[[dict[str, Any], ToolContext], ToolResult]


@dataclass(slots=True)
class Tool:
    name: str
    description: str          # the model chooses tools by reading this
    schema: dict[str, Any]
    handler: ToolHandler
    mutation: bool | Callable[[dict[str, Any]], bool] = False
    """Does this call need a human? A bool is a blanket answer; a callable
    decides per call (a read-only shell command should not stop the run).
    A raising callable is treated as True -- the gate fails closed."""
    timeout_s: int = 30

    def requires_approval(self, args: dict[str, Any]) -> bool:
        if callable(self.mutation):
            try:
                return bool(self.mutation(args))
            except Exception:  # noqa: BLE001 - policy bugs must not open the gate
                return True
        return bool(self.mutation)

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def call(
        self, name: str, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[ToolResult, float]:
        """Never raises. Returns (result, seconds)."""
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return (
                ToolResult.failure(
                    "unknown_tool",
                    f"没有名为 {name!r} 的工具。",
                    f"可用工具：{', '.join(self.names())}",
                ),
                0.0,
            )
        if not isinstance(args, dict):
            return ToolResult.failure("bad_arguments", "arguments 必须是一个 JSON 对象。"), 0.0

        required = tool.schema.get("required", [])
        missing = [key for key in required if key not in args]
        if missing:
            return (
                ToolResult.failure(
                    "missing_arguments",
                    f"缺少必填参数：{', '.join(missing)}。",
                    f"参数定义：{json.dumps(tool.schema.get('properties', {}), ensure_ascii=False)}",
                ),
                0.0,
            )

        try:
            result = tool.handler(args, ctx)
        except Exception as exc:  # rule 1: a crash is still an observation
            result = ToolResult.failure(
                "tool_exception",
                f"{type(exc).__name__}: {exc}",
                "工具内部出错，换一种做法，不要原样重试。",
            )
            return result, time.perf_counter() - started

        if not isinstance(result, ToolResult):
            result = ToolResult.success(str(result))
        return result, time.perf_counter() - started
