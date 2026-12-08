"""EventStream -> terminal.

The only place in the project that prints. S9 replaces this file wholesale with
a TUI; because the loop never prints, nothing else has to move.
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from ..core.events import Event


def _one_line(text: str, width: int = 100) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _preview(payload: dict[str, Any]) -> str:
    name = str(payload.get("name") or "")
    try:
        args = json.loads(payload.get("arguments") or "{}")
    except (json.JSONDecodeError, TypeError):
        return _one_line(str(payload.get("arguments") or ""), 70)
    if not isinstance(args, dict):
        return _one_line(str(args), 70)
    if name == "bash":
        return _one_line(args.get("command", ""), 70)
    if name == "write_file":
        return f"{args.get('path', '?')}，{len(str(args.get('content', '')))} 字符"
    if name == "read_file":
        offset = args.get("offset")
        suffix = f"，从第 {offset} 行" if offset else ""
        return f"{args.get('path', '?')}{suffix}"
    if name == "edit_file":
        old = str(args.get("old_string", ""))
        new = str(args.get("new_string", ""))
        return f"{args.get('path', '?')}，{len(old)} 字符 → {len(new)} 字符"
    if name in {"grep", "glob", "web_fetch"}:
        return _one_line(str(args.get("pattern") or args.get("url") or ""), 70)
    return _one_line(json.dumps(args, ensure_ascii=False), 70)


class ConsoleRenderer:
    """A stateful printer: it remembers whether a line is still open."""

    def __init__(
        self,
        stream: TextIO | None = None,
        color: bool | None = None,
        show_reasoning: bool = False,
        show_verifier: bool = False,
    ) -> None:
        self.stream = stream or sys.stdout
        self.color = self.stream.isatty() if color is None else color
        self.show_reasoning = show_reasoning
        self.show_verifier = show_verifier
        self._line_open = False

    # -- painting ----------------------------------------------------------
    def _paint(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _write(self, text: str = "", end: str = "\n") -> None:
        self.stream.write(text + end)
        self.stream.flush()
        self._line_open = end == ""

    def _close_line(self) -> None:
        if self._line_open:
            self._write()

    # -- chrome ------------------------------------------------------------
    def banner(self, task: str, model: str, cwd: str) -> None:
        self._write(self._paint("1", f"DiyAgent · {model}"))
        self._write(self._paint("2", f"cwd: {cwd}"))
        self._write(self._paint("2", f"task: {_one_line(task, 160)}"))
        self._write()

    def summary(self, traj: Any, state: str) -> None:
        usage = traj.total_usage()
        touched = traj.files_touched()
        self._write()
        self._write(self._paint("1", f"状态：{state}   轮次：{len(traj.turns)}   tokens：in {usage['in']} / out {usage['out']}"))
        if touched:
            self._write(self._paint("2", f"改动文件：{', '.join(touched)}"))
        passed = failed = 0
        for record in traj.turns:
            for event in getattr(record, "events", []):
                data = event if isinstance(event, dict) else event.to_dict()
                if data.get("type") == "verify_result":
                    if data.get("passed"):
                        passed += 1
                    else:
                        failed += 1
        if passed or failed:
            self._write(self._paint("2", f"审查：通过 {passed} 次，未通过 {failed} 次"))
        if traj.final_answer:
            self._write()
            self._write(self._paint("1", "最终回答："))
            self._write(traj.final_answer)

    # -- socket ------------------------------------------------------------
    def __call__(self, event: Event) -> None:
        kind = event.type
        payload = event.payload

        if kind == "llm_delta":
            self._write(str(payload.get("text", "")), end="")
            return

        if kind == "llm_reasoning":
            if self.show_reasoning:
                self._close_line()
                self._write(self._paint("2", "  · " + _one_line(str(payload.get("text", "")), 120)))
            return

        if kind == "tool_call":
            self._close_line()
            self._write(self._paint("36", f"  → {payload.get('name')}({_preview(payload)})"))
            return

        if kind == "tool_result":
            self._close_line()
            mark = "✓" if payload.get("ok") else "✗"
            code = "32" if payload.get("ok") else "31"
            body = _one_line(str(payload.get("content", "")), 110)
            self._write(self._paint(code, f"  {mark} {body}") + self._paint("2", f"  {payload.get('duration_ms', 0)}ms"))
            return

        if kind == "approval_request":
            self._close_line()
            tool = payload.get("tool")
            args = payload.get("arguments") or {}
            detail = _one_line(args.get("path") or args.get("command") or json.dumps(args, ensure_ascii=False), 90)
            self._write(self._paint("33", f"  ⚠ 需要确认：{tool}  {detail}"))
            return

        if kind == "verify_start":
            self._close_line()
            self._write(
                self._paint(
                    "35",
                    f"  ⌕ 审查 · 第 {payload.get('retry', 1)} 次 · 核对产物 {payload.get('artifacts', 0)} 项",
                )
            )
            return

        if kind == "verify_delta":
            if self.show_verifier:
                self._write(self._paint("2", str(payload.get("text", ""))), end="")
            return

        if kind == "verify_result":
            self._close_line()
            passed = bool(payload.get("passed"))
            degraded = bool(payload.get("degraded"))
            artifacts = payload.get("artifacts", 0)
            if degraded:
                self._write(self._paint("33", "  ⌕ ! 审查器不可用，按通过放行（fail-open）"))
            elif passed:
                self._write(self._paint("32", f"  ⌕ ✓ 审查通过 · 核对产物 {artifacts} 项"))
            else:
                self._write(self._paint("31", f"  ⌕ ✗ 审查未通过 · 核对产物 {artifacts} 项"))
            for problem in payload.get("problems") or []:
                self._write(self._paint("31", f"      · {_one_line(str(problem), 130)}"))
            fix = str(payload.get("fix") or "")
            if not passed and fix:
                self._write(self._paint("33", f"      ↻ 返工要求：{_one_line(fix, 140)}"))
            if payload.get("exhausted") and not passed:
                self._write(self._paint("31", "      ! 返工额度用完，答案按原样交付，上面这些没修"))
            return

        if kind == "lesson_recorded":
            self._close_line()
            self._write(self._paint("35", f"  ✎ 教训入库：{_one_line(str(payload.get('lesson', '')), 120)}"))
            return

        if kind == "turn_end":
            self._close_line()
            usage = payload.get("usage") or {}
            self._write(
                self._paint(
                    "2",
                    f"  ── {payload.get('state')} / {payload.get('reason')} / "
                    f"in {usage.get('in', 0)} out {usage.get('out', 0)}",
                )
            )
            return

        if kind == "turn_abort":
            self._close_line()
            self._write(self._paint("33", f"  ── 已中断：{payload.get('reason')}"))
            return

        # unknown event types are ignored on purpose: new stages add events
        # before they add consumers
