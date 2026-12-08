"""S0 seams. Signatures here are frozen after S1:

  events      -- the single output channel
  state       -- the only legal state graph
  tool        -- the only way the model touches the world
  client      -- the only way the model is called
  assembler   -- the only way context is built
  trajectory  -- the only serialisable record of what happened
"""

from .assembler import AssembledContext, ContextAssembler
from .client import FakeLLM, LLMClient, LLMError, LangChainChatClient
from .events import EVENT_TYPES, Event, EventSink
from .state import TRANSITIONS, AgentState, InvalidTransition, StateMachine
from .tool import Tool, ToolContext, ToolRegistry, ToolResult
from .trajectory import Trajectory, TurnRecord

__all__ = [
    "EVENT_TYPES",
    "AgentState",
    "AssembledContext",
    "ContextAssembler",
    "Event",
    "EventSink",
    "FakeLLM",
    "InvalidTransition",
    "LLMClient",
    "LLMError",
    "LangChainChatClient",
    "StateMachine",
    "TRANSITIONS",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "Trajectory",
    "TurnRecord",
]
