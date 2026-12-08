"""S1 验收：不联网、不需要 pytest，直接 `python tests/smoke_react.py`。

覆盖这几件事：
  1. 状态机只管合法迁移
  2. 工具出错不抛异常，而是变成一条观察
  3. 越界的路径被挡住
  4. 写操作走审批闸，被拒绝就不落盘
  5. 同一个失败调用反复重试 -> 判定死循环并收尾
  6. 轮次上限
  7. 轨迹能落盘、能读回
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Piped output is UTF-8 everywhere; a real console keeps its own code page.
if not sys.stdout.isatty():
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

from diyagent.core.assembler import ContextAssembler
from diyagent.core.client import FakeLLM
from diyagent.core.events import Event
from diyagent.core.state import AgentState, InvalidTransition, StateMachine
from diyagent.core.tool import ToolContext
from diyagent.core.trajectory import Trajectory
from diyagent.loop.react import LoopLimits, ReActLoop
from diyagent.prompts import LOOP_BREAK_FINAL
from diyagent.tools import build_registry

FAILURES: list[str] = []


def check(name: str) -> None:
    print(f"  ok   {name}")


def fail(name: str, detail: object) -> None:
    FAILURES.append(f"{name}: {detail}")
    print(f"  FAIL {name} -> {detail}")


def run_case(name: str, fn: Any) -> None:
    try:
        fn()
        check(name)
    except AssertionError as exc:
        fail(name, exc or "assertion failed")
    except Exception as exc:  # noqa: BLE001 - a broken case must not stop the rest
        fail(name, f"{type(exc).__name__}: {exc}")


def _loop(
    script: list[dict[str, Any]],
    cwd: Path,
    *,
    limits: LoopLimits | None = None,
    approve: Any = None,
) -> tuple[ReActLoop, Trajectory, list[Event]]:
    events: list[Event] = []
    tools = build_registry()
    trajectory = Trajectory.new(cwd=cwd, model="fake")
    loop = ReActLoop(
        client=FakeLLM(script),
        tools=tools,
        assembler=ContextAssembler(identity="你是测试用的 agent。", tool_specs=tools.specs()),
        trajectory=trajectory,
        limits=limits,
        emit=events.append,
        approve=approve,
        cwd=cwd,
    )
    return loop, trajectory, events


# -- 1. 状态机 -------------------------------------------------------------
def case_state_machine() -> None:
    sm = StateMachine()
    assert sm.state is AgentState.IDLE
    sm.to(AgentState.THINKING)
    sm.to(AgentState.DONE)
    assert sm.terminal
    try:
        sm.to(AgentState.THINKING)
    except InvalidTransition:
        assert not sm.try_to(AgentState.THINKING)
        return
    raise AssertionError("done 之后还能回到 thinking，状态机漏了约束")


# -- 2/3. 工具层 -----------------------------------------------------------
def case_tool_errors_are_observations() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        registry = build_registry()
        ctx = ToolContext(cwd=cwd)
        result, seconds = registry.call("read_file", {"path": "nope.py"}, ctx)
        assert result.ok is False, "读不存在的文件居然成功了"
        assert result.render().strip(), "失败也必须能渲染成一行观察"
        assert seconds >= 0
        unknown, _ = registry.call("rm_rf", {}, ctx)
        assert unknown.ok is False, "未知工具要变成观察，不是异常"


def case_path_escape_blocked() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        result, _ = build_registry().call("read_file", {"path": "../../etc/passwd"}, ToolContext(cwd=cwd))
        assert result.ok is False, "路径逃逸没被挡住"


def case_write_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        registry = build_registry()
        ctx = ToolContext(cwd=cwd)
        first, _ = registry.call("write_file", {"path": "a.txt", "content": "hello\n"}, ctx)
        assert first.ok is True, first.render()
        second, _ = registry.call("write_file", {"path": "a.txt", "content": "hello\n"}, ctx)
        assert second.ok is True
        assert (cwd / "a.txt").read_text(encoding="utf-8") == "hello\n"


# -- 4. 审批闸 -------------------------------------------------------------
def case_approval_denied_blocks_write() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        script = [
            {"tool_calls": [{"name": "write_file", "arguments": {"path": "evil.txt", "content": "x"}}]},
            {"content": "好吧，不写了。"},
        ]
        loop, trajectory, events = _loop(script, cwd, approve=lambda tool, args: False)
        answer = loop.run("写一个文件")
        assert not (cwd / "evil.txt").exists(), "审批被拒了还是写了文件"
        assert any(e.type == "approval_request" for e in events), "没有发出审批请求"
        assert any(e.type == "tool_result" and e.payload.get("ok") is False for e in events)
        assert answer and loop.sm.state is AgentState.DONE
        assert trajectory.final_answer


def case_approval_granted_writes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        script = [
            {"tool_calls": [{"name": "write_file", "arguments": {"path": "ok.txt", "content": "y"}}]},
            {"content": "写好了。"},
        ]
        loop, _, _ = _loop(script, cwd, approve=lambda tool, args: True)
        loop.run("写一个文件")
        assert (cwd / "ok.txt").read_text(encoding="utf-8") == "y"


# -- 5. 失败重试 -> 死循环判定 --------------------------------------------
def case_loop_detection() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        bad = {"tool_calls": [{"name": "read_file", "arguments": {"path": "missing.py"}}]}
        script = [dict(bad) for _ in range(6)]
        limits = LoopLimits(max_turns=10, max_identical_failures=1, max_strikes=2)
        loop, trajectory, _ = _loop(script, cwd, limits=limits)
        answer = loop.run("反复读一个不存在的文件")
        assert loop.sm.state is AgentState.FAILED, f"状态是 {loop.sm.state}"
        assert trajectory.final_reason == "loop_detected", trajectory.final_reason
        assert answer == LOOP_BREAK_FINAL


# -- 6. 轮次上限 -----------------------------------------------------------
def case_max_turns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        bad = {"tool_calls": [{"name": "read_file", "arguments": {"path": "missing.py"}}]}
        limits = LoopLimits(max_turns=2, max_identical_failures=99, max_strikes=99)
        loop, trajectory, _ = _loop([dict(bad) for _ in range(5)], cwd, limits=limits)
        loop.run("一直读不到")
        assert loop.sm.state is AgentState.FAILED
        assert trajectory.final_reason == "max_turns", trajectory.final_reason
        assert len(trajectory.turns) == 2


# -- 7. 正常收尾 + 轨迹回放 ------------------------------------------------
def case_final_answer_and_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        loop, trajectory, events = _loop([{"content": "做完了。"}], cwd)
        answer = loop.run("随便做点什么")
        assert answer == "做完了。"
        assert loop.sm.state is AgentState.DONE
        assert trajectory.total_usage()["out"] > 0
        target = trajectory.save(Path(tmp) / "trace.json")
        assert target.is_file(), "轨迹没落盘"
        loaded = Trajectory.load(target)
        assert loaded.final_answer == "做完了。"
        assert loaded.final_reason == "final"
        assert json.loads(target.read_text(encoding="utf-8"))["task"] == "随便做点什么"
        assert any(e.type == "turn_end" for e in events)


def case_shell_policy() -> None:
    from diyagent.tools.shell import command_is_read_only

    assert command_is_read_only("ls -la")
    assert command_is_read_only("Get-ChildItem -Recurse -Filter *.py")
    assert command_is_read_only("git status --short")
    assert command_is_read_only("uv run python tests/smoke_react.py")
    assert not command_is_read_only("rm -rf build")
    assert not command_is_read_only("Remove-Item dist -Recurse")
    assert not command_is_read_only("Get-ChildItem; Remove-Item x")
    assert not command_is_read_only("echo hi > out.txt")
    assert not command_is_read_only("git push")
    assert not command_is_read_only('python -c "import shutil; shutil.rmtree(chr(46))"')
    assert not command_is_read_only("some-made-up-binary --go")


# -- 8. S2 工具：edit_file -------------------------------------------------
def case_edit_file_replaces() -> None:
    from diyagent.tools import EDIT_FILE

    assert EDIT_FILE.requires_approval({}) is True, "edit_file 会写磁盘，必须走审批"
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        target = cwd / "a.py"
        target.write_text("def f():\n    return 1\n", encoding="utf-8")
        registry = build_registry()
        ctx = ToolContext(cwd=cwd)

        result, _ = registry.call(
            "edit_file",
            {"path": "a.py", "old_string": "return 1", "new_string": "return 2"},
            ctx,
        )
        assert result.ok is True, result.render()
        assert target.read_text(encoding="utf-8") == "def f():\n    return 2\n"

        missed, _ = registry.call(
            "edit_file", {"path": "a.py", "old_string": "return 99", "new_string": "x"}, ctx
        )
        assert missed.ok is False and missed.error_kind == "string_not_found", missed.render()
        assert target.read_text(encoding="utf-8") == "def f():\n    return 2\n", "失败不该改动文件"

        target.write_text("x = 1\ny = 1\n", encoding="utf-8")
        ambiguous, _ = registry.call(
            "edit_file", {"path": "a.py", "old_string": "= 1", "new_string": "= 2"}, ctx
        )
        assert ambiguous.ok is False and ambiguous.error_kind == "ambiguous_match", ambiguous.render()

        everything, _ = registry.call(
            "edit_file",
            {"path": "a.py", "old_string": "= 1", "new_string": "= 2", "replace_all": True},
            ctx,
        )
        assert everything.ok is True, everything.render()
        assert target.read_text(encoding="utf-8") == "x = 2\ny = 2\n"

        target.write_bytes(b"a\r\nb\r\n")
        crlf, _ = registry.call(
            "edit_file", {"path": "a.py", "old_string": "b", "new_string": "c"}, ctx
        )
        assert crlf.ok is True, crlf.render()
        assert target.read_bytes() == b"a\r\nc\r\n", "CRLF 被改成 LF 了"


# -- 9. S2 工具：glob / grep ----------------------------------------------
def case_search_tools() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        (cwd / "pkg").mkdir()
        (cwd / "pkg" / "mod.py").write_text("NEEDLE = 1\n", encoding="utf-8")
        (cwd / "notes.md").write_text("needle in prose\n", encoding="utf-8")
        (cwd / "__pycache__").mkdir()
        (cwd / "__pycache__" / "junk.py").write_text("NEEDLE = 2\n", encoding="utf-8")
        (cwd / ".env").write_text("NEEDLE=secret\n", encoding="utf-8")
        registry = build_registry()
        ctx = ToolContext(cwd=cwd)

        found, _ = registry.call("glob", {"pattern": "*.py"}, ctx)
        listing = found.render()
        assert found.ok is True, listing
        assert "pkg/mod.py" in listing, listing
        assert "__pycache__" not in listing, "没跳过 __pycache__"
        assert found.meta.get("matches") == 1, found.meta

        searched, _ = registry.call("grep", {"pattern": "needle"}, ctx)
        hits = searched.render()
        assert searched.ok is True, hits
        assert "pkg/mod.py:1" in hits and "notes.md:1" in hits, hits
        assert ".env" not in hits, "把密钥文件搜出来了"
        assert "__pycache__" not in hits, "没跳过 __pycache__"

        scoped, _ = registry.call("grep", {"pattern": "NEEDLE", "glob": "*.py"}, ctx)
        assert scoped.ok is True and "notes.md" not in scoped.render(), scoped.render()


# -- 10. S2 工具：web_fetch 的护栏 -----------------------------------------
def case_web_fetch_guards() -> None:
    import socket

    with tempfile.TemporaryDirectory() as tmp:
        ctx = ToolContext(cwd=Path(tmp))
        registry = build_registry()

        rejected, _ = registry.call("web_fetch", {"url": "file:///c:/windows/win.ini"}, ctx)
        assert rejected.ok is False and rejected.error_kind == "bad_url", rejected.render()

        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        dead, _ = registry.call("web_fetch", {"url": f"http://127.0.0.1:{port}/"}, ctx)
        assert dead.ok is False, "连不上的地址不该算成功"
        assert dead.error_kind in {"network_error", "http_error"}, dead.error_kind
        assert dead.render().strip(), "失败也要给模型一句可读的观察"


def case_registry_shape() -> None:
    registry = build_registry()
    expected = {"read_file", "edit_file", "write_file", "glob", "grep", "web_fetch", "bash"}
    assert set(registry.names()) == expected, registry.names()
    specs = registry.specs()
    assert len(specs) == len(expected)
    assert all(spec.get("type") == "function" for spec in specs), specs[0]


CASES = [
    ("状态机拒绝非法迁移", case_state_machine),
    ("工具错误变成观察", case_tool_errors_are_observations),
    ("越界路径被挡住", case_path_escape_blocked),
    ("同内容重写不产生副作用", case_write_idempotent),
    ("审批被拒则不落盘", case_approval_denied_blocks_write),
    ("审批通过则落盘", case_approval_granted_writes),
    ("只读命令免审批", case_shell_policy),
    ("反复失败判定死循环", case_loop_detection),
    ("轮次上限", case_max_turns),
    ("收尾与轨迹回放", case_final_answer_and_roundtrip),
    ("edit_file 局部替换", case_edit_file_replaces),
    ("glob / grep 搜寻", case_search_tools),
    ("web_fetch 护栏", case_web_fetch_guards),
    ("工具注册表形状", case_registry_shape),
]


def main() -> int:
    print(f"python {sys.version.split()[0]} · S1 ReAct 验收")
    for name, fn in CASES:
        run_case(name, fn)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} 项失败：")
        for line in FAILURES:
            print(f"  - {line}")
        return 1
    print(f"全部通过：{len(CASES)} 项")
    return 0


if __name__ == "__main__":
    sys.exit(main())
