"""Turn-level state machine.

The table is the design. A later stage that needs a new state (planning,
reflecting) adds it here first and then wires the transition -- no layer gets
to invent an ad-hoc flag instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AgentState(str, Enum):
    IDLE = "idle"
    PLANNING = "planning"
    THINKING = "thinking"
    ACTING = "acting"
    WAITING_APPROVAL = "waiting_approval"
    REFLECTING = "reflecting"
    DONE = "done"
    FAILED = "failed"
    ABORTED = "aborted"


TRANSITIONS: dict[AgentState, frozenset[AgentState]] = {
    AgentState.IDLE: frozenset({AgentState.PLANNING, AgentState.THINKING, AgentState.ABORTED}),
    AgentState.PLANNING: frozenset({AgentState.ACTING, AgentState.THINKING, AgentState.ABORTED}),
    AgentState.THINKING: frozenset({
        AgentState.ACTING, AgentState.REFLECTING, AgentState.DONE,
        AgentState.FAILED, AgentState.ABORTED,
    }),
    AgentState.ACTING: frozenset({
        AgentState.THINKING, AgentState.WAITING_APPROVAL,
        AgentState.FAILED, AgentState.ABORTED,
    }),
    AgentState.WAITING_APPROVAL: frozenset({
        AgentState.ACTING, AgentState.THINKING, AgentState.ABORTED,
    }),
    AgentState.REFLECTING: frozenset({
        AgentState.PLANNING, AgentState.THINKING, AgentState.DONE,
        AgentState.FAILED, AgentState.ABORTED,
    }),
    AgentState.DONE: frozenset({AgentState.IDLE}),
    AgentState.FAILED: frozenset({AgentState.IDLE}),
    AgentState.ABORTED: frozenset({AgentState.IDLE}),
}


class InvalidTransition(RuntimeError):
    """Raised when something tries to move the agent along an illegal edge."""


@dataclass
class StateMachine:
    state: AgentState = AgentState.IDLE
    history: list[tuple[str, str]] = field(default_factory=list)

    def can(self, target: AgentState) -> bool:
        return target in TRANSITIONS[self.state]

    def to(self, target: AgentState) -> AgentState:
        if not self.can(target):
            raise InvalidTransition(f"{self.state.value} -> {target.value}")
        self.history.append((self.state.value, target.value))
        self.state = target
        return target

    def try_to(self, target: AgentState) -> bool:
        if not self.can(target):
            return False
        self.to(target)
        return True

    @property
    def terminal(self) -> bool:
        return self.state in (AgentState.DONE, AgentState.FAILED, AgentState.ABORTED)
