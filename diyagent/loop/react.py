"""The ReAct loop: think -> act -> observe -> think ... until a final answer.

The shape here is what makes S2-S9 additive instead of a rewrite:

  * every observable thing leaves through `_emit`        -> S8 tracing, S9 UI
  * tool failures re-enter the conversation as text      -> S5 reflection
  * messages come from the assembler, not from the loop  -> S3 context, S6 step scope
  * one turn == one model call + zero or more tool calls -> S6 can wrap this in plan steps
  * the loop owns every state transition                 -> one place to audit

What it deliberately does NOT do yet: parallel tool execution (S2), context
budgets (S3), persistence (S4), self-verification (S5).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..core.assembler import ContextAssembler
from ..core.client import LLMClient
from ..core.events import Event, EventSink
from ..core.state import AgentState, StateMachine
from ..core.tool import Tool, ToolContext, ToolRegistry, ToolResult
from ..core.trajectory import Trajectory
from ..prompts import LOOP_BREAK_FINAL, loop_break_prompt, revision_prompt
from .reflect import LessonStore, ReflectionLimits, Verdict, Verifier, collect_artifacts


@dataclass(slots=True)
class LoopLimits:
    max_turns: int = 15
    max_seconds: float = 120.0
    max_tool_result_chars: int = 6000
    max_identical_failures: int = 2   # same call failing this often = a strike
    max_strikes: int = 3              # strikes before the run is declared stuck


Approver = Callable[[Tool, dict[str, Any]], bool]


class ReActLoop:
    def __init__(
        self,
        *,
        client: LLMClient,
        tools: ToolRegistry,
        assembler: ContextAssembler,
        trajectory: Trajectory,
        limits: LoopLimits | None = None,
        emit: EventSink | None = None,
        approve: Approver | None = None,
        cwd: Path | None = None,
        verifier: Verifier | None = None,
        reflect: ReflectionLimits | None = None,
        lessons: LessonStore | None = None,
    ) -> None:
        self.client = client
        self.tools = tools
        self.assembler = assembler
        self.traj = trajectory
        self.limits = limits or LoopLimits()
        self.sm = StateMachine()
        self.cwd = (cwd or Path.cwd()).resolve()
        self._sink = emit
        self._approve = approve
        self.verifier = verifier
        self.reflect = reflect or ReflectionLimits()
        self.lessons = lessons
        if verifier is not None:
            verifier.bind(self._emit)

    # -- public ------------------------------------------------------------
    def run(self, task: str) -> str:
        self.traj.task = task
        history: list[dict[str, Any]] = [{"role": "user", "content": task}]
        failure_streaks: dict[str, int] = {}
        strikes = 0
        revisions = 0
        started = time.monotonic()

        self.sm.to(AgentState.THINKING)

        for turn in range(1, self.limits.max_turns + 1):
            if time.monotonic() - started > self.limits.max_seconds:
                return self._finish(
                    "time_budget",
                    "已超过本次运行的时间预算，任务中止。",
                    AgentState.FAILED,
                )

            self.traj.begin_turn(turn)
            context = self.assembler.build(history)

            # ---- think ---------------------------------------------------
            chunks: list[str] = []
            calls: list[dict[str, Any]] = []
            try:
                for event in self.client.stream(context.messages, self.tools.specs(), turn):
                    self._emit(event)
                    if event.type == "llm_delta":
                        chunks.append(str(event.payload.get("text", "")))
                    elif event.type == "tool_call":
                        calls.append(event.payload)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                return self._finish(
                    "llm_error",
                    f"模型调用失败：{type(exc).__name__}: {exc}",
                    AgentState.FAILED,
                )

            content = "".join(chunks).strip()
            assistant: dict[str, Any] = {"role": "assistant", "content": content or None}
            call_ids: list[str] = []
            if calls:
                assistant["tool_calls"] = [
                    {
                        "id": call.get("id") or f"call_{turn}_{index}",
                        "type": "function",
                        "function": {
                            "name": call.get("name", ""),
                            "arguments": call.get("arguments") or "{}",
                        },
                    }
                    for index, call in enumerate(calls)
                ]
                call_ids = [entry["id"] for entry in assistant["tool_calls"]]
            history.append(assistant)

            self.traj.add_usage(context.budget.get("total_tokens", 0), self.client.count_tokens(content))

            if not calls:
                verdict = self._verify(task, content, turn, revisions)
                if verdict is None or verdict.passed:
                    return self._finish("final", content, AgentState.DONE)

                lesson = self._record_lesson(task, verdict)
                if revisions >= self.reflect.max_reflections:
                    # Out of rework budget: hand the answer over as-is, flagged, not hidden.
                    return self._finish("verify_exhausted", content, AgentState.DONE)

                revisions += 1
                self._ensure(AgentState.THINKING)
                history.append(
                    {
                        "role": "user",
                        "content": revision_prompt(verdict, revisions, self.reflect.max_reflections, lesson),
                    }
                )
                continue

            # ---- act -----------------------------------------------------
            triggered: list[str] = []
            self._ensure(AgentState.ACTING)
            for index, call in enumerate(calls):
                self._ensure(AgentState.ACTING)
                result, seconds = self._execute(call, turn)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_ids[index] if index < len(call_ids) else f"call_{turn}_{index}",
                        "content": self._truncate(result.render()),
                    }
                )
                key = f"{call.get('name')}:{call.get('arguments') or '{}'}"
                if result.ok:
                    failure_streaks.pop(key, None)
                else:
                    failure_streaks[key] = failure_streaks.get(key, 0) + 1
                    if failure_streaks[key] >= self.limits.max_identical_failures:
                        triggered.append(key)

            # ---- observe ------------------------------------------------
            self._ensure(AgentState.THINKING)
            if triggered:
                strikes += 1
                history.append(
                    {"role": "user", "content": loop_break_prompt(strikes, self.limits.max_strikes)}
                )
                if strikes >= self.limits.max_strikes:
                    return self._finish("loop_detected", LOOP_BREAK_FINAL, AgentState.FAILED)

        return self._finish(
            "max_turns",
            f"已经用完 {self.limits.max_turns} 轮，仍未得出结论。",
            AgentState.FAILED,
        )

    def abort(self, reason: str = "user_interrupt") -> None:
        """Called by the CLI when the user interrupts. Keeps the record intact."""
        self.sm.try_to(AgentState.ABORTED)
        self.traj.finish(reason, "")
        self._emit(Event("turn_abort", self._turn_number(), {"reason": reason, "state": self.sm.state.value}))

    # -- internals ---------------------------------------------------------
    def _execute(self, call: dict[str, Any], turn: int) -> tuple[ToolResult, float]:
        name = str(call.get("name") or "")
        raw = str(call.get("arguments") or "{}")

        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            result = ToolResult.failure(
                "bad_arguments_json",
                f"arguments 不是合法 JSON：{exc}",
                "arguments 必须是一个 JSON 对象字符串。",
            )
            self._emit_result(call, result, 0.0, turn)
            return result, 0.0

        if not isinstance(args, dict):
            result = ToolResult.failure("bad_arguments", "arguments 必须是 JSON 对象。")
            self._emit_result(call, result, 0.0, turn)
            return result, 0.0

        tool = self.tools.get(name)
        if tool is not None and tool.requires_approval(args) and self._approve is not None:
            self.sm.to(AgentState.WAITING_APPROVAL)
            self._emit(Event("approval_request", turn, {"id": call.get("id"), "tool": name, "arguments": args}))
            if not self._approve(tool, args):
                self.sm.to(AgentState.THINKING)
                result = ToolResult.failure(
                    "denied_by_user",
                    f"用户拒绝了 {name} 的这次调用。",
                    "不要原样重试。换一种做法，或者直接问用户想要什么。",
                )
                self._emit_result(call, result, 0.0, turn)
                return result, 0.0
            self.sm.to(AgentState.ACTING)

        result, seconds = self.tools.call(
            name, args, ToolContext(cwd=self.cwd, session_id=self.traj.session_id, turn=turn)
        )
        self.traj.add_files(list(result.meta.get("touched") or []))
        self._emit_result(call, result, seconds, turn)
        return result, seconds

    def _emit_result(self, call: dict[str, Any], result: ToolResult, seconds: float, turn: int) -> None:
        self._emit(
            Event(
                "tool_result",
                turn,
                {
                    "id": call.get("id"),
                    "name": call.get("name"),
                    "ok": result.ok,
                    "content": self._truncate(result.render()),
                    "duration_ms": int(seconds * 1000),
                },
            )
        )

    def _verify(self, task: str, answer: str, turn: int, retry: int) -> Verdict | None:
        """None means "no verification happened" (disabled or no verifier wired)."""
        if self.verifier is None or not self.reflect.enabled:
            return None

        artifacts = collect_artifacts(self.traj, self.cwd, self.reflect)
        self.sm.to(AgentState.REFLECTING)
        self._emit(
            Event(
                "verify_start",
                turn,
                {"retry": retry + 1, "max": self.reflect.max_reflections + 1, "artifacts": len(artifacts)},
            )
        )
        verdict = self.verifier.check(task=task, answer=answer, artifacts=artifacts, turn=turn)
        self.traj.add_usage(verdict.tokens_in, verdict.tokens_out)
        self._emit(
            Event(
                "verify_result",
                turn,
                {
                    "passed": verdict.passed,
                    "problems": list(verdict.problems),
                    "fix": verdict.fix_instructions,
                    "degraded": verdict.degraded,
                    "artifacts": len(artifacts),
                    "retry": retry,
                    "exhausted": (not verdict.passed) and retry >= self.reflect.max_reflections,
                },
            )
        )
        return verdict

    def _record_lesson(self, task: str, verdict: Verdict) -> str:
        if self.lessons is None:
            return ""
        lesson = self.lessons.add(task, verdict)
        if lesson:
            self._emit(Event("lesson_recorded", self._turn_number(), {"lesson": lesson}))
        return lesson

    def _finish(self, reason: str, answer: str, final_state: AgentState) -> str:
        self.sm.try_to(final_state)
        self.traj.finish(reason, answer)
        self.traj.add_usage(0, self.client.count_tokens(answer))
        self._emit(
            Event(
                "turn_end",
                self._turn_number(),
                {
                    "reason": reason,
                    "answer": answer,
                    "state": self.sm.state.value,
                    "usage": self.traj.total_usage(),
                },
            )
        )
        return answer

    def _ensure(self, target: AgentState) -> None:
        if self.sm.state != target:
            self.sm.to(target)

    def _emit(self, event: Event) -> None:
        self.traj.record(event)
        if self._sink is not None:
            self._sink(event)

    def _turn_number(self) -> int:
        return self.traj.turns[-1].turn if self.traj.turns else 0

    def _truncate(self, text: str) -> str:
        limit = self.limits.max_tool_result_chars
        if len(text) <= limit:
            return text
        half = limit // 2
        return f"{text[:half]}\n... [中间省略 {len(text) - limit} 字符] ...\n{text[-half:]}"
