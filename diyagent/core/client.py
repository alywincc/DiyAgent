"""The model seam: one protocol, two implementations.

The loop only ever sees `LLMClient.stream(...)` and a stream of events. It has
no idea whether the tokens come from DeepSeek over HTTP or from a script on
disk — which is exactly why `--fake` can exercise the whole machine offline and
why swapping providers later is a one-file job.

Transport is LangChain's `ChatOpenAI`, so the same client also reaches any
OpenAI-compatible endpoint (DeepSeek, Moonshot, Qwen, vLLM, Ollama...).
"""

from __future__ import annotations

import json
from typing import Any, Iterator, Protocol

from .events import Event


class LLMError(RuntimeError):
    """Anything that stops the model call: no key, no package, HTTP, parse."""


class LLMClient(Protocol):
    model: str

    def count_tokens(self, text: str) -> int: ...

    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int = 0
    ) -> Iterator[Event]: ...


def _pseudo_tokens(text: str) -> int:
    """Cheap estimate. S3 replaces this with a real per-segment budget."""
    return max(1, len(text or "") // 4) if text else 0


def _text_of(content: Any) -> str:
    """LangChain content is either a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


def _to_lc_messages(messages: list[dict[str, Any]]) -> list[Any]:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    converted: list[Any] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "assistant":
            calls: list[dict[str, Any]] = []
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                raw = function.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                except json.JSONDecodeError:
                    args = {"_raw": raw}
                calls.append(
                    {
                        "name": function.get("name", ""),
                        "args": args if isinstance(args, dict) else {"_raw": args},
                        "id": call.get("id") or "",
                        "type": "tool_call",
                    }
                )
            converted.append(AIMessage(content=content, tool_calls=calls))
        elif role == "tool":
            converted.append(
                ToolMessage(
                    content=content,
                    tool_call_id=str(message.get("tool_call_id") or ""),
                )
            )
        else:  # unknown roles degrade to a user turn instead of blowing up
            converted.append(HumanMessage(content=content))
    return converted


class LangChainChatClient:
    """`ChatOpenAI` behind the seam. Streams, binds tools, reports usage-free events."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
    ) -> None:
        if not api_key:
            raise LLMError(
                "没有 API key：在 .env 里设置 API_KEY，或者用 --fake 跑离线演示。"
            )
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover
            raise LLMError("缺少依赖：pip install langchain-openai") from exc

        self.model = model
        self.temperature = temperature
        self._llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            streaming=True,
        )

    def count_tokens(self, text: str) -> int:
        return _pseudo_tokens(text)

    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int = 0
    ) -> Iterator[Event]:
        llm = self._llm.bind_tools(tools) if tools else self._llm
        try:
            prepared = _to_lc_messages(messages)
        except ImportError as exc:  # pragma: no cover
            raise LLMError("缺少依赖：pip install langchain-openai") from exc

        accumulated: Any = None
        try:
            for chunk in llm.stream(prepared):
                text = _text_of(getattr(chunk, "content", None))
                if text:
                    yield Event("llm_delta", turn, {"text": text})

                reasoning = (getattr(chunk, "additional_kwargs", None) or {}).get(
                    "reasoning_content"
                )
                if reasoning:
                    yield Event("llm_reasoning", turn, {"text": str(reasoning)})

                accumulated = chunk if accumulated is None else accumulated + chunk
        except Exception as exc:  # noqa: BLE001 - transport, auth, rate limit, parse
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

        if accumulated is None:
            return

        for index, call in enumerate(getattr(accumulated, "tool_calls", None) or []):
            yield Event(
                "tool_call",
                turn,
                {
                    "id": call.get("id") or f"call_{turn}_{index}",
                    "name": call.get("name", ""),
                    "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False),
                },
            )


class FakeLLM:
    """Scripted model: one step per turn. Offline, deterministic, free.

    Step shapes:
      {"content": "final answer"}                      -> text only, ends the run
      {"tool_calls": [{"name": ..., "arguments": {...}}]} -> calls, loop continues
      {"reasoning": "...", "content": "..."}            -> emits reasoning first
      {"error": "boom"}                                 -> raises LLMError
    """

    def __init__(self, script: list[dict[str, Any]], model: str = "fake") -> None:
        self.script = list(script)
        self.model = model
        self.requests: list[list[dict[str, Any]]] = []

    def count_tokens(self, text: str) -> int:
        return _pseudo_tokens(text)

    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int = 0
    ) -> Iterator[Event]:
        self.requests.append(messages)
        if not self.script:
            yield Event("llm_delta", turn, {"text": "(脚本已耗尽，没有更多输出)"})
            return

        step = self.script.pop(0)
        if step.get("error"):
            raise LLMError(str(step["error"]))

        reasoning = step.get("reasoning")
        if reasoning:
            yield Event("llm_reasoning", turn, {"text": reasoning})

        content = step.get("content")
        if content:
            for piece in _chunk(content, 40):
                yield Event("llm_delta", turn, {"text": piece})

        for index, call in enumerate(step.get("tool_calls") or []):
            yield Event(
                "tool_call",
                turn,
                {
                    "id": f"fake_{turn}_{index}",
                    "name": call["name"],
                    "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
                },
            )


def _chunk(text: str, size: int) -> Iterator[str]:
    for start in range(0, len(text), size):
        yield text[start : start + size]
