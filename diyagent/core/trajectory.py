"""The serialisable record of a session.

Everything later reads this: S4 resumes from it, S5 reflects over it, S7 hands
fragments of it to sub-agents, S8 replays it in eval. So it is written as plain
JSON from day one, not as a vendor message log.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .events import Event


@dataclass
class TurnRecord:
    turn: int
    reason: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    files_touched: list[str] = field(default_factory=list)


@dataclass
class Trajectory:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    task: str = ""
    cwd: str = ""
    model: str = ""
    created_at: float = field(default_factory=time.time)
    turns: list[TurnRecord] = field(default_factory=list)
    final_answer: str = ""

    # ---- lifecycle -------------------------------------------------------
    @classmethod
    def new(cls, cwd: Path, model: str = "") -> "Trajectory":
        return cls(cwd=str(Path(cwd).resolve()), model=model)

    @property
    def current(self) -> TurnRecord:
        if not self.turns:
            self.begin_turn(1)
        return self.turns[-1]

    def begin_turn(self, turn: int) -> TurnRecord:
        record = TurnRecord(turn=turn)
        self.turns.append(record)
        return record

    def record(self, event: Event) -> None:
        if self.turns:
            self.turns[-1].events.append(event.to_dict())

    def add_usage(self, tokens_in: int, tokens_out: int) -> None:
        if not self.turns:
            return
        record = self.turns[-1]
        record.usage["in"] += max(0, tokens_in)
        record.usage["out"] += max(0, tokens_out)

    def add_files(self, paths: list[str]) -> None:
        if not self.turns or not paths:
            return
        existing = self.turns[-1].files_touched
        for path in paths:
            if path and path not in existing:
                existing.append(path)

    def finish(self, reason: str, answer: str = "") -> None:
        if self.turns:
            self.turns[-1].reason = reason
        if answer:
            self.final_answer = answer

    @property
    def final_reason(self) -> str:
        """Why the run ended: final / max_turns / loop_detected / llm_error / ..."""
        return self.turns[-1].reason if self.turns else ""

    # ---- reporting -------------------------------------------------------
    def total_usage(self) -> dict[str, int]:
        return {
            "in": sum(turn.usage["in"] for turn in self.turns),
            "out": sum(turn.usage["out"] for turn in self.turns),
        }

    def files_touched(self) -> list[str]:
        seen: list[str] = []
        for turn in self.turns:
            for path in turn.files_touched:
                if path not in seen:
                    seen.append(path)
        return seen

    def tool_calls(self) -> list[dict[str, Any]]:
        return [
            event
            for turn in self.turns
            for event in turn.events
            if event.get("type") == "tool_call"
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "task": self.task,
            "cwd": self.cwd,
            "model": self.model,
            "created_at": self.created_at,
            "final_answer": self.final_answer,
            "usage": self.total_usage(),
            "files_touched": self.files_touched(),
            "turns": [
                {
                    "turn": turn.turn,
                    "reason": turn.reason,
                    "usage": turn.usage,
                    "files_touched": turn.files_touched,
                    "events": turn.events,
                }
                for turn in self.turns
            ],
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "Trajectory":
        data = json.loads(path.read_text(encoding="utf-8"))
        traj = cls(
            session_id=data.get("session_id", ""),
            task=data.get("task", ""),
            cwd=data.get("cwd", ""),
            model=data.get("model", ""),
            created_at=data.get("created_at", time.time()),
            final_answer=data.get("final_answer", ""),
        )
        for raw in data.get("turns", []):
            traj.turns.append(
                TurnRecord(
                    turn=raw.get("turn", 0),
                    reason=raw.get("reason", ""),
                    events=raw.get("events", []),
                    usage=raw.get("usage", {"in": 0, "out": 0}),
                    files_touched=raw.get("files_touched", []),
                )
            )
        return traj
