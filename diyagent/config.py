"""Runtime configuration.

Zero dependencies on purpose: reads the environment and, if present, a `.env`
next to the working directory. Anything a later stage wants to make
configurable (models per role, budgets, hook paths) lands here.

Variable names: `DIYAGENT_*` wins, then the plain names (`API_KEY` / `MODEL` /
`BASE_URL` / `CITY`) so an existing shell profile keeps working.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_CITY = "未设置"


def load_dotenv(path: Path) -> None:
    """Minimal .env reader. Existing environment variables win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _pick(names: tuple[str, ...], default: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _flag(names: tuple[str, ...], default: bool) -> bool:
    raw = _pick(names, "")
    if not raw:
        return default
    return raw.strip().lower() not in {"0", "false", "off", "no", "n", "关"}


def _count(names: tuple[str, ...], default: int) -> int:
    raw = _pick(names, "")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return default


@dataclass(slots=True)
class Config:
    api_key: str = ""
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    city: str = DEFAULT_CITY
    temperature: float = 0.0
    max_turns: int = 15
    max_seconds: float = 120.0
    max_tool_result_chars: int = 6000
    reflect: bool = True
    max_reflections: int = 1

    @classmethod
    def load(cls, cwd: Path | None = None, **overrides: object) -> "Config":
        load_dotenv((cwd or Path.cwd()) / ".env")
        cfg = cls(
            api_key=_pick(("DIYAGENT_API_KEY", "API_KEY", "OPENAI_API_KEY"), ""),
            base_url=_pick(("DIYAGENT_BASE_URL", "BASE_URL"), DEFAULT_BASE_URL),
            model=_pick(("DIYAGENT_MODEL", "MODEL"), DEFAULT_MODEL),
            city=_pick(("DIYAGENT_CITY", "CITY"), DEFAULT_CITY),
            reflect=_flag(("DIYAGENT_REFLECT",), True),
            max_reflections=_count(("DIYAGENT_MAX_REFLECTIONS",), 1),
        )
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg
