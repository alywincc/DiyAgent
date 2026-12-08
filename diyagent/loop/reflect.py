"""S5 -- reflection: verify the artifact, not the story.

Two questions decide whether self-review is worth anything:

  * what does the verifier look at?  -> the artifact, never the self-report.
  * what does a failure change?      -> one bounded rework instruction.

So the verifier runs in its own context (task, candidate answer, real artifacts),
answers in strict JSON, and at most `max_reflections` rework rounds are allowed.
If the verifier itself breaks, the run passes: availability beats purity, and the
event says `degraded` so the degradation is never silent.

The loop keeps owning state and history; this module owns judgement and memory.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..core.client import LLMClient
from ..core.events import Event, EventSink
from ..core.trajectory import Trajectory
from ..prompts import VERIFIER_IDENTITY, lessons_section, verifier_payload


@dataclass(slots=True)
class ReflectionLimits:
    enabled: bool = True
    max_reflections: int = 1        # rework rounds, not verification attempts
    max_verify_chars: int = 8000    # artifact budget handed to the verifier
    max_lessons: int = 3            # how many past lessons reach the prompt
    fail_open: bool = True          # verifier broken -> let the answer through
    max_files: int = 6
    max_commands: int = 3
    file_snippet_chars: int = 1600
    command_tail_chars: int = 700


@dataclass(slots=True)
class Artifact:
    """Something the run actually produced. Not a claim — a thing you can open."""

    source: str
    content: str
    ok: bool = True


@dataclass(slots=True)
class Verdict:
    passed: bool
    problems: list[str] = field(default_factory=list)
    fix_instructions: str = ""
    raw: str = ""
    degraded: bool = False
    tokens_in: int = 0
    tokens_out: int = 0


def _one_line(text: str, width: int = 120) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def collect_artifacts(trajectory: Trajectory, cwd: Path, limits: ReflectionLimits) -> list[Artifact]:
    """Files that changed (current content on disk) + the tail of real command output.

    Deliberately reads the file *now* instead of trusting the tool result: the
    point is to see the state of the world after the run, not what the model
    believed it did.
    """
    artifacts: list[Artifact] = []

    touched = list(dict.fromkeys(trajectory.files_touched()))[-limits.max_files :]
    for relative in touched:
        path = (cwd / relative).resolve()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            artifacts.append(Artifact(f"文件：{relative}", f"（读不出来：{exc}，可能已被删除）", ok=False))
            continue
        snippet = text
        if len(text) > limits.file_snippet_chars:
            snippet = text[: limits.file_snippet_chars] + f"\n……（共 {len(text)} 字符，此处截断）"
        artifacts.append(Artifact(f"文件：{relative}（改动后的当前内容）", snippet or "（空文件）"))

    # TurnRecord stores already-serialized events, so read dicts here.
    commands: list[tuple[int, dict[str, Any]]] = []
    for record in trajectory.turns:
        for event in record.events:
            data = event if isinstance(event, dict) else event.to_dict()
            if data.get("type") == "tool_result" and str(data.get("name")) == "bash":
                commands.append((record.turn, data))

    for turn, payload in commands[-limits.max_commands :]:
        output = str(payload.get("content") or "")
        tail = output[-limits.command_tail_chars :] if len(output) > limits.command_tail_chars else output
        artifacts.append(Artifact(f"命令输出（第 {turn} 轮的末尾）", tail, ok=bool(payload.get("ok"))))

    return artifacts


# -- verdict parsing -------------------------------------------------------
_FENCE = re.compile(r"```[a-zA-Z0-9_-]*")


def parse_verdict(text: str) -> Verdict | None:
    """Be liberal about packaging, strict about content. None == nothing usable."""
    raw = (text or "").strip()
    if not raw:
        return None
    cleaned = _FENCE.sub("", raw).replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    marker = data.get("verdict", data.get("pass", data.get("passed")))
    if isinstance(marker, bool):
        passed = marker
    else:
        passed = str(marker or "").strip().lower() in {"pass", "passed", "true", "ok", "通过"}

    raw_problems = data.get("problems")
    if isinstance(raw_problems, str):
        raw_problems = [raw_problems]
    problems = [str(item).strip() for item in (raw_problems or []) if str(item).strip()][:3]
    fix = str(data.get("fix") or data.get("fix_instructions") or "").strip()

    if not passed and not problems:
        problems = ["审查判为不通过，但没有列出具体问题"]

    return Verdict(passed=passed, problems=problems, fix_instructions=fix, raw=raw)


class Verifier:
    """One extra model call, its own context, no tools, JSON out."""

    def __init__(self, client: LLMClient, limits: ReflectionLimits | None = None) -> None:
        self.client = client
        self.limits = limits or ReflectionLimits()
        self._emit: EventSink | None = None

    def bind(self, emit: EventSink | None) -> None:
        """The loop hands over its own emit so verifier output lands in the same stream."""
        self._emit = emit

    def check(
        self,
        *,
        task: str,
        answer: str,
        artifacts: list[Artifact],
        turn: int = 0,
    ) -> Verdict:
        payload = verifier_payload(
            task=task, answer=answer, artifacts=artifacts, limit=self.limits.max_verify_chars
        )
        messages = [
            {"role": "system", "content": VERIFIER_IDENTITY},
            {"role": "user", "content": payload},
        ]
        tokens_in = self.client.count_tokens(VERIFIER_IDENTITY) + self.client.count_tokens(payload)

        chunks: list[str] = []
        try:
            for event in self.client.stream(messages, [], turn):
                if event.type == "llm_delta":
                    text = str(event.payload.get("text", ""))
                    chunks.append(text)
                    self._send(Event("verify_delta", turn, {"text": text}))
        except Exception as exc:  # noqa: BLE001 - verifier is advisory, never fatal
            return self._degraded(f"{type(exc).__name__}: {exc}", tokens_in)

        raw = "".join(chunks).strip()
        tokens_out = self.client.count_tokens(raw)

        verdict = parse_verdict(raw)
        if verdict is None:
            broken = self._degraded(f"审查输出无法解析：{_one_line(raw, 160) or '(空)'}", tokens_in)
            broken.raw = raw
            broken.tokens_out = tokens_out
            return broken

        verdict.tokens_in = tokens_in
        verdict.tokens_out = tokens_out
        return verdict

    def _degraded(self, why: str, tokens_in: int) -> Verdict:
        passed = self.limits.fail_open
        return Verdict(
            passed=passed,
            problems=[] if passed else [f"审查器不可用：{_one_line(why, 140)}"],
            fix_instructions="" if passed else "自己核对一遍产物，再给最终答案。",
            raw=why,
            degraded=True,
            tokens_in=tokens_in,
        )

    def _send(self, event: Event) -> None:
        if self._emit is not None:
            self._emit(event)


class LessonStore:
    """Reflexion in its cheapest useful form: one line per failed delivery.

    JSONL on disk so it survives the process, deduped so the same mistake cannot
    fill the prompt, and capped so it never grows into a novel.
    """

    def __init__(self, path: Path | None, max_lessons: int = 3) -> None:
        self.path = Path(path) if path else None
        self.max_lessons = max_lessons

    def load(self) -> list[dict[str, Any]]:
        if self.path is None or not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for raw in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("lesson"):
                rows.append(row)
        return rows

    def add(self, task: str, verdict: Verdict) -> str:
        """Record one lesson. Returns "" when passed or already known."""
        lesson = self._compose(task, verdict)
        if not lesson:
            return ""
        rows = self.load()
        if any(row.get("lesson") == lesson for row in rows):
            return ""
        rows.append({"lesson": lesson, "task": _one_line(task, 120), "problems": verdict.problems[:3]})
        rows = rows[-max(self.max_lessons * 4, 20) :]
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
            )
        return lesson

    @staticmethod
    def _compose(task: str, verdict: Verdict) -> str:
        if verdict.passed:
            return ""
        problem = verdict.problems[0] if verdict.problems else "交付没通过审查"
        return f"{_one_line(task, 40)} → {_one_line(problem, 90)}"

    def for_prompt(self) -> str:
        rows = self.load()[-self.max_lessons :]
        return lessons_section([str(row["lesson"]) for row in rows])


VerifierFactory = Callable[[LLMClient], Verifier]
