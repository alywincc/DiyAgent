"""The tool belt.

S1 shipped three tools and one rule: a loop that cannot survive three tools
does not deserve ten. S2 adds the three that pay for themselves immediately --
surgical editing, real search, and the network. Everything else waits until
these are boring.
"""

from ..core.tool import ToolRegistry
from .fs import EDIT_FILE, READ_FILE, WRITE_FILE
from .search import GLOB, GREP
from .shell import BASH
from .web import WEB_FETCH


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (READ_FILE, EDIT_FILE, WRITE_FILE, GLOB, GREP, WEB_FETCH, BASH):
        registry.add(tool)
    return registry


__all__ = [
    "build_registry",
    "READ_FILE",
    "EDIT_FILE",
    "WRITE_FILE",
    "GLOB",
    "GREP",
    "WEB_FETCH",
    "BASH",
]
