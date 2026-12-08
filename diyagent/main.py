"""Entry point: wire the pieces together, run one task, return a useful exit code.

Everything the loop needs is constructed here and nowhere else. That is the
whole point of this file: when S2-S9 add knobs, they get added here, and the
loop stays untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config
from .core.assembler import ContextAssembler
from .core.client import FakeLLM, LLMClient, LangChainChatClient
from .core.state import AgentState
from .core.trajectory import Trajectory
from .loop.react import Approver, LoopLimits, ReActLoop
from .loop.reflect import LessonStore, ReflectionLimits, Verifier
from .prompts import SYSTEM_IDENTITY
from .tools import build_registry
from .ui.cli import ConsoleRenderer

EXIT_OK = 0
EXIT_STUCK = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

# Offline demo: a failure, a recovery, then a conclusion. No network, no writes.
FAKE_SCRIPT: list[dict[str, object]] = [
    {
        "reasoning": "先看看 prompts.py 长什么样。",
        "tool_calls": [{"name": "read_file", "arguments": {"path": "diyagent/prompt.py"}}],
    },
    {
        "reasoning": "路径写错了，换个名字试。",
        "tool_calls": [{"name": "read_file", "arguments": {"path": "diyagent/prompts.py", "limit": 12}}],
    },
    {
        "content": "prompts.py 里是系统身份声明和循环打断提示。一共三段："
        "SYSTEM_IDENTITY 规定角色和工具纪律，loop_break_prompt 生成打断语，"
        "LOOP_BREAK_FINAL 是判定死循环后的收尾语。"
    },
    # 这一步是审查员的回答，不是执行者的。脚本按顺序消费，所以它的位置就是调用顺序。
    {"content": '{"verdict": "pass", "problems": [], "fix": ""}'},
]


def _configure_stdio() -> None:
    """Piped output is UTF-8; a real console keeps its own code page."""
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty():
            try:
                stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
            except (AttributeError, ValueError):
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diyagent",
        description="一个仿 Claude Code 的编码 Agent（当前阶段：S1 ReAct 循环）",
    )
    parser.add_argument("task", nargs="*", help="要它做的事，直接写自然语言")
    parser.add_argument("--cwd", default=None, help="工作目录，默认当前目录")
    parser.add_argument("-y", "--yes", action="store_true", help="写操作不再逐次确认")
    parser.add_argument("--fake", action="store_true", help="用脚本化假模型离线跑一遍")
    parser.add_argument("--max-turns", type=int, default=None, help="最多几轮")
    parser.add_argument("--max-seconds", type=float, default=None, help="时间预算（秒）")
    parser.add_argument("--model", default=None, help="模型名，默认读 DIYAGENT_MODEL")
    parser.add_argument("--city", default=None, help="用户所在城市，默认读 DIYAGENT_CITY")
    parser.add_argument("--base-url", default=None, help="OpenAI 兼容端点")
    parser.add_argument("--api-key", default=None, help="API key，默认读 DIYAGENT_API_KEY")
    parser.add_argument("--trace", default=None, help="把完整轨迹写成 JSON 到这个路径")
    parser.add_argument("--show-reasoning", action="store_true", help="把模型的思考片段也打出来")
    parser.add_argument("--no-reflect", action="store_true", help="关掉独立审查，第一个答案直接交付")
    parser.add_argument(
        "--reflect", dest="reflect_rounds", type=int, default=None, help="最多返工几轮，默认 1"
    )
    parser.add_argument("--lessons", default=None, help="教训文件路径，默认 traces/lessons.jsonl")
    parser.add_argument("--show-verifier", action="store_true", help="把审查员的原始输出也打出来")
    return parser


def _make_approver(assume_yes: bool) -> Approver | None:
    if assume_yes:
        return None

    granted = {"all": False}

    def approve(_tool: object, _args: dict[str, object]) -> bool:
        if granted["all"]:
            return True
        try:
            answer = input("    执行？[y] 是   [n] 否   [a] 本次会话全部允许  > ").strip().lower()
        except EOFError:
            return False
        if answer in {"a", "all", "always"}:
            granted["all"] = True
            return True
        return answer in {"y", "yes", "是"}

    return approve


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = _build_parser().parse_args(argv)

    cwd = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd().resolve()
    if not cwd.is_dir():
        print(f"工作目录不存在：{cwd}", file=sys.stderr)
        return EXIT_USAGE

    task = " ".join(args.task).strip()
    renderer = ConsoleRenderer(show_reasoning=args.show_reasoning, show_verifier=args.show_verifier)

    cfg = Config.load(cwd, api_key=args.api_key, base_url=args.base_url, model=args.model, city=args.city)
    city = cfg.city

    client: LLMClient
    if args.fake:
        client = FakeLLM(list(FAKE_SCRIPT))
        task = task or "看看 prompts.py 里写了什么（离线演示）"
        model = client.model
    else:
        if not task:
            print('缺少任务描述。例如：python -m diyagent "把 README 里的错别字改掉"', file=sys.stderr)
            return EXIT_USAGE
        if not cfg.api_key:
            print(
                "没有 API key：在 .env 里写 API_KEY=sk-…（或导出同名环境变量），"
                "也可以加 --fake 先离线看看流程。",
                file=sys.stderr,
            )
            return EXIT_USAGE
        try:
            client = LangChainChatClient(cfg.model, cfg.api_key, cfg.base_url, cfg.temperature)
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_USAGE
        model = cfg.model
        if args.max_turns is None:
            args.max_turns = cfg.max_turns
        if args.max_seconds is None:
            args.max_seconds = cfg.max_seconds

    limits = LoopLimits(
        max_turns=args.max_turns if args.max_turns is not None else 15,
        max_seconds=args.max_seconds if args.max_seconds is not None else 120.0,
    )
    rounds = args.reflect_rounds if args.reflect_rounds is not None else cfg.max_reflections
    reflect_limits = ReflectionLimits(
        enabled=(not args.no_reflect) and cfg.reflect,
        max_reflections=max(0, int(rounds)),
    )
    lessons_path = Path(args.lessons) if args.lessons else cwd / "traces" / "lessons.jsonl"
    lessons = LessonStore(lessons_path, max_lessons=reflect_limits.max_lessons)

    tools = build_registry()
    identity = SYSTEM_IDENTITY.format(cwd=cwd, platform=sys.platform, city=city)
    identity += lessons.for_prompt()
    assembler = ContextAssembler(identity=identity, tool_specs=tools.specs())
    verifier = Verifier(client, reflect_limits) if reflect_limits.enabled else None

    trajectory = Trajectory.new(cwd, model=model)
    loop = ReActLoop(
        client=client,
        tools=tools,
        assembler=assembler,
        trajectory=trajectory,
        limits=limits,
        emit=renderer,
        approve=_make_approver(args.yes),
        cwd=cwd,
        verifier=verifier,
        reflect=reflect_limits,
        lessons=lessons,
    )

    renderer.banner(task, model, str(cwd))
    try:
        loop.run(task)
    except KeyboardInterrupt:
        loop.abort("user_interrupt")
        renderer.summary(trajectory, AgentState.ABORTED.value)
        return EXIT_INTERRUPTED

    state = loop.sm.state.value
    renderer.summary(trajectory, state)

    if args.trace:
        path = trajectory.save(Path(args.trace))
        print(f"\n轨迹已保存：{path}", file=sys.stderr)

    return EXIT_OK if loop.sm.state is AgentState.DONE else EXIT_STUCK


if __name__ == "__main__":
    sys.exit(main())
