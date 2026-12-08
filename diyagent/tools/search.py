"""Search tools: find files by name, find text inside files.

Pure Python on purpose. No ripgrep dependency, no shell quoting problems, same
behaviour on Windows, macOS and Linux. An agent must never stall because an
external binary happens to be missing.

Both tools are read-only: no approval, no mutation.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any, Iterator

from ..core.tool import Tool, ToolContext, ToolResult
from .fs import _relative, _resolve

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
        ".DS_Store",
        "dist",
        "build",
        ".next",
        "target",
        "site-packages",
    }
)

DEFAULT_GLOB_LIMIT = 200
MAX_GLOB_LIMIT = 2000
DEFAULT_MATCH_LIMIT = 100
MAX_MATCH_LIMIT = 1000
MAX_FILE_BYTES = 2_000_000
MAX_LINE_CHARS = 240


def _walk(root: Path) -> Iterator[Path]:
    """Every file under root, skipping vendored/hidden/generated directories."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            yield Path(dirpath) / name


def _skip(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return True
    return any(part in IGNORED_DIRS or part.startswith(".") for part in parts[:-1])


def _root_of(raw: Any, ctx: ToolContext) -> tuple[Path | None, str, str]:
    root, error = _resolve(raw or ".", ctx)
    if root is None:
        return None, "", error
    rel = _relative(root, ctx)
    if not root.exists():
        return None, rel, f"路径不存在：{rel}"
    if not root.is_dir():
        return None, rel, f"不是一个目录：{rel}"
    return root, rel, ""


def glob_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    pattern = str(args.get("pattern") or "").strip()
    if not pattern:
        return ToolResult.failure(
            "missing_pattern",
            "缺少 pattern。",
            '例如 "*.py"（自动递归）或 "diyagent/**/*.py"。',
        )
    root, rel_root, error = _root_of(args.get("path"), ctx)
    if root is None:
        return ToolResult.failure(
            "bad_root",
            error,
            "path 必须是工作目录内的一个已存在目录；不给就是工作目录本身。",
        )

    normalized = pattern.replace("\\", "/").lstrip("./")
    if "/" not in normalized:
        normalized = "**/" + normalized

    limit = int(args.get("limit") or DEFAULT_GLOB_LIMIT)
    limit = max(1, min(limit, MAX_GLOB_LIMIT))

    try:
        found = [p for p in root.glob(normalized) if p.is_file() and not _skip(p, root)]
    except (ValueError, OSError) as exc:
        return ToolResult.failure(
            "bad_pattern", f"pattern 无法执行：{exc}", '改用简单形式，例如 "*.py" 或 "src/**/*.ts"。'
        )

    if not found:
        return ToolResult.success(
            f"在 {rel_root} 下没有匹配 {pattern} 的文件。",
            matches=0,
            hint='换个写法试试：不带目录的模式会自动递归，例如 "*.md"。',
        )

    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    shown = found[:limit]
    lines = "\n".join(_relative(p, ctx) for p in shown)
    footer = f"\n... 还有 {len(found) - len(shown)} 个未显示，用更精确的 pattern 或调大 limit。" if len(found) > len(shown) else ""
    return ToolResult.success(
        f"{len(found)} 个文件匹配 {pattern}（按修改时间新→旧）：\n{lines}{footer}",
        matches=len(found),
    )


def grep_text(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return ToolResult.failure("missing_pattern", "缺少 pattern。", "给一个正则表达式，例如 \"def main\"。")

    include = str(args.get("glob") or args.get("include") or "").strip()
    ignore_case = args.get("ignore_case")
    flags = re.IGNORECASE if (True if ignore_case is None else bool(ignore_case)) else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return ToolResult.failure(
            "bad_pattern",
            f"正则无效：{exc}",
            "转义特殊字符，或改用更简单的字面片段搜索。",
        )

    root, rel_root, error = _root_of(args.get("path"), ctx)
    if root is None:
        return ToolResult.failure(
            "bad_root", error, "path 必须是工作目录内的一个已存在目录；不给就是工作目录本身。"
        )

    limit = int(args.get("limit") or DEFAULT_MATCH_LIMIT)
    limit = max(1, min(limit, MAX_MATCH_LIMIT))

    hits: list[str] = []
    files_scanned = 0
    files_hit = 0
    truncated = False

    for path in _walk(root):
        if include:
            rel_posix = _relative(path, ctx)
            if not (fnmatch.fnmatch(path.name, include) or fnmatch.fnmatch(rel_posix, include)):
                continue
        if path.name == ".env":  # secrets must not land in context or traces
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue

        files_scanned += 1
        hit_this_file = False
        rel_posix = _relative(path, ctx)
        for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), start=1):
            if not regex.search(line):
                continue
            text = line.strip()
            if len(text) > MAX_LINE_CHARS:
                text = text[:MAX_LINE_CHARS] + "…"
            hits.append(f"{rel_posix}:{lineno}: {text}")
            hit_this_file = True
            if len(hits) >= limit:
                truncated = True
                break
        if hit_this_file:
            files_hit += 1
        if truncated:
            break

    if not hits:
        return ToolResult.success(
            f"在 {rel_root} 下扫了 {files_scanned} 个文件，没有匹配 {pattern!r} 的内容。",
            matches=0,
            hint="确认关键词大小写/拼写，或用 glob 参数把范围限定到相关文件类型。",
        )

    footer = "\n... 还有更多匹配未显示，用更精确的 pattern 或 glob 参数缩小范围。" if truncated else ""
    head = f"{len(hits)} 处匹配，分布在 {files_hit} 个文件（扫了 {files_scanned} 个）："
    return ToolResult.success("\n".join([head, *hits]) + footer, matches=len(hits))


GLOB = Tool(
    name="glob",
    description=(
        "按文件名/路径模式找文件，返回按修改时间排序的相对路径。\n"
        '不带目录的模式会自动递归，例如 "*.py" 等价于 "**/*.py"；也支持 "diyagent/**/*.py" 这种写法。\n'
        "自动跳过 .git、.venv、node_modules、__pycache__、dist 等目录。找文件优先用它，不要用 bash 遍历目录。"
    ),
    schema={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": '文件模式，例如 "*.py"、"README*"、"src/**/*.ts"'},
            "path": {"type": "string", "description": "从哪个目录开始找，默认工作目录"},
            "limit": {"type": "integer", "description": f"最多返回多少个，默认 {DEFAULT_GLOB_LIMIT}"},
        },
        "required": ["pattern"],
    },
    handler=glob_files,
)

GREP = Tool(
    name="grep",
    description=(
        "在文件内容里搜索正则表达式，返回“文件:行号: 内容”。找代码、找符号、找配置优先用它，"
        "不要用 bash 里的 findstr/Select-String（跨平台不一致，格式也难读）。\n"
        '用 glob 参数限定文件类型，例如 glob="*.py"。默认忽略大小写，默认跳过 .env。'
    ),
    schema={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Python 正则表达式"},
            "path": {"type": "string", "description": "从哪个目录开始搜，默认工作目录"},
            "glob": {"type": "string", "description": '只搜匹配该模式的文件，例如 "*.py"、"*.{py,md}" 请分开写'},
            "ignore_case": {"type": "boolean", "description": "是否忽略大小写，默认 true"},
            "limit": {"type": "integer", "description": f"最多返回多少行匹配，默认 {DEFAULT_MATCH_LIMIT}"},
        },
        "required": ["pattern"],
    },
    handler=grep_text,
)
