"""Shell tool.

Named `bash` because that is the habit, but it picks the right interpreter per
platform: bash on POSIX, PowerShell on Windows. Output is tail-truncated --
build logs and test failures are the only lines that matter, and they are at
the end.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Any

from ..core.tool import Tool, ToolContext, ToolResult

_MAX_LINES = 200
_MAX_CHARS = 8000
_MAX_TIMEOUT = 120.0

# ---- approval policy -----------------------------------------------------
# A conservative classifier, not a sandbox. Anything it does not recognise as
# read-only asks the human. Exit codes and paths are still the real guardrail.
_ALLOWED_HEADS = {
    # listing / reading
    "ls", "dir", "cat", "type", "head", "tail", "find", "grep", "rg", "wc",
    "tree", "sort", "uniq", "pwd", "cd", "echo", "which", "file", "stat",
    # powershell read-only cmdlets
    "get-childitem", "gci", "get-content", "gc", "get-location", "gl",
    "select-string", "sls", "findstr", "where", "where.exe", "get-command",
    "select-object", "measure-object", "sort-object", "format-table",
    "get-item", "get-itemproperty", "test-path", "resolve-path",
    "get-process", "get-service", "get-date", "get-filehash",
    # tooling probes: how the agent verifies its own work
    "python", "python3", "py", "pytest", "uv", "node", "pnpm", "git",
}
_DESTRUCTIVE = (
    "remove-item", "rm ", "rmdir", "del ", "erase ", "rmtree", "shutil.",
    "os.remove", "os.unlink", "move-item", "mv ", "rename-item", "ren ",
    "copy-item", "cp ", "set-content", "add-content", "clear-content",
    "out-file", "new-item", "mkdir", "touch", "chmod", "chown", "tee ",
    "pip install", "uv add", "uv pip", "npm install", "npm i ", "pnpm add",
    "git push", "git commit", "git add", "git reset", "git checkout", "git clean",
    "shutdown", "taskkill", "stop-process", "reg add", "reg delete", ">",
)
_GIT_READ_ONLY = {
    "status", "diff", "log", "show", "branch", "rev-parse", "ls-files",
    "remote", "describe", "blame", "config", "grep",
}


def command_is_read_only(command: str) -> bool:
    """True only when every pipeline segment is a recognised read-only call."""
    text = command.strip().lower().replace("2>&1", "").replace("2>$null", "").replace("2>nul", "")
    if not text:
        return False
    for segment in re.split(r"[|;\n]|&&|\|\|", text):
        segment = segment.strip()
        if not segment:
            continue
        if any(bad in segment for bad in _DESTRUCTIVE):
            return False
        head = segment.split()[0]
        head = head.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        if head not in _ALLOWED_HEADS:
            return False
        if head == "git":
            words = segment.split()[1:]
            sub = next((w for w in words if not w.startswith("-")), "")
            if sub and sub not in _GIT_READ_ONLY:
                return False
    return True


def needs_approval(args: dict[str, Any]) -> bool:
    return not command_is_read_only(str(args.get("command") or ""))


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _candidates(command: str) -> list[list[str]]:
    if os.name == "nt":
        prefix = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
        return [
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", prefix + command],
            ["pwsh.exe", "-NoProfile", "-NonInteractive", "-Command", prefix + command],
        ]
    return [["/bin/bash", "-lc", command]]


def _tail(text: str) -> tuple[str, bool]:
    truncated = False
    lines = text.splitlines()
    if len(lines) > _MAX_LINES:
        lines = lines[-_MAX_LINES:]
        truncated = True
    text = "\n".join(lines)
    if len(text) > _MAX_CHARS:
        text = text[-_MAX_CHARS:]
        truncated = True
    return text, truncated


def run_bash(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolResult.failure("empty_command", "command 为空。", "给出要执行的命令，例如 ls。")

    timeout = float(args.get("timeout") or 30)
    timeout = max(1.0, min(timeout, _MAX_TIMEOUT))

    last_error: Exception | None = None
    for argv in _candidates(command):
        try:
            proc = subprocess.run(
                argv, cwd=str(ctx.cwd), capture_output=True, timeout=timeout
            )
        except FileNotFoundError as exc:
            last_error = exc
            continue
        except subprocess.TimeoutExpired:
            return ToolResult.failure(
                "timeout",
                f"命令超过 {timeout:.0f}s 未结束，已终止：{command}",
                "缩小范围（只跑单个文件、只列子目录），或者换一个更快的命令。",
            )
        except OSError as exc:
            return ToolResult.failure("spawn_failed", f"{type(exc).__name__}: {exc}", "shell 无法启动。")

        stdout = _decode(proc.stdout).rstrip()
        stderr = _decode(proc.stderr).rstrip()
        parts = [part for part in (stdout, f"[stderr]\n{stderr}" if stderr else "") if part]
        text = "\n".join(parts) if parts else "(无输出)"
        text, truncated = _tail(text)
        if truncated:
            text += f"\n... 输出过长，只保留末尾 {_MAX_LINES} 行 / {_MAX_CHARS} 字符"

        body = f"$ {command}\nexit_code: {proc.returncode}\n{text}"
        if proc.returncode != 0:
            return ToolResult.failure(
                "nonzero_exit",
                body,
                "非零退出码有时是正常的（例如 grep 无匹配）。如果这是预期结果，继续下一步；否则读 stderr 修正，不要原样重跑。",
            )
        return ToolResult.success(body)

    return ToolResult.failure(
        "shell_not_found",
        f"找不到可用 shell：{last_error}",
        "Windows 需要 powershell.exe 或 pwsh.exe；POSIX 需要 /bin/bash。",
    )


BASH = Tool(
    name="bash",
    description=(
        "执行一条 shell 命令并返回 exit_code 与输出（Windows 走 PowerShell，其他平台走 bash）。"
        "用于列目录、跑测试、调用 git 等。输出过长会只保留末尾部分。"
    ),
    schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的单条命令"},
            "timeout": {
                "type": "number",
                "description": f"超时秒数，默认 30，上限 {int(_MAX_TIMEOUT)}",
            },
        },
        "required": ["command"],
    },
    handler=run_bash,
    mutation=needs_approval,
    timeout_s=120,
)
