"""File tools.

Paths resolve against ToolContext.cwd and may not escape it. That is a
*convenience* guard for S1, not the security boundary -- S8 puts the real
capability table in the harness, in code, where a prompt cannot talk it out of
anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.tool import Tool, ToolContext, ToolResult

DEFAULT_READ_LIMIT = 400
MAX_READ_LIMIT = 1000


def _relative(path: Path, ctx: ToolContext) -> str:
    try:
        return path.relative_to(ctx.cwd.resolve()).as_posix()
    except ValueError:
        return str(path)


def _resolve(raw: Any, ctx: ToolContext) -> tuple[Path | None, str]:
    text = str(raw or "").strip()
    if not text:
        return None, "路径为空"
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = ctx.cwd / candidate
    try:
        candidate = candidate.resolve()
    except OSError as exc:
        return None, f"路径无法解析：{exc}"
    root = ctx.cwd.resolve()
    if candidate != root and root not in candidate.parents:
        return None, "路径在工作目录之外"
    return candidate, ""


def read_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    path, error = _resolve(args.get("path"), ctx)
    if path is None:
        return ToolResult.failure(
            "outside_workspace",
            f"{args.get('path')!r} 不可访问：{error}",
            "只能操作当前工作目录内的文件。先用 bash 列目录确认实际路径。",
        )
    rel = _relative(path, ctx)

    if not path.exists():
        return ToolResult.failure(
            "file_not_found",
            f"文件不存在：{rel}",
            "先用 bash 列目录（Windows 用 dir / ls）确认路径，不要重复读同一个不存在的路径。",
        )
    if path.is_dir():
        return ToolResult.failure(
            "is_a_directory",
            f"{rel} 是一个目录。",
            "列出目录内容，或者读目录里的具体文件。",
        )

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return ToolResult.failure("read_failed", f"读取失败：{exc}", "确认文件权限，或换一个文件。")

    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return ToolResult.success(f"{rel}（空文件，0 行）", path=rel, lines=0)

    offset = max(1, int(args.get("offset") or 1))
    limit = int(args.get("limit") or DEFAULT_READ_LIMIT)
    limit = max(1, min(limit, MAX_READ_LIMIT))

    start = offset - 1
    if start >= total:
        return ToolResult.failure(
            "offset_out_of_range",
            f"offset={offset} 超出范围，文件共 {total} 行。",
            f"offset 最大取 {total}。",
        )

    window = lines[start : start + limit]
    body = "\n".join(
        f"{start + index + 1:>6}\t{line}" for index, line in enumerate(window)
    )
    head = f"{rel}（第 {start + 1}-{start + len(window)} 行，共 {total} 行）"
    shown = start + len(window)
    footer = f"\n... 还有 {total - shown} 行，用 offset={shown + 1} 继续。" if shown < total else ""
    return ToolResult.success(f"{head}\n{body}{footer}", path=rel, lines=total)


def write_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    path, error = _resolve(args.get("path"), ctx)
    if path is None:
        return ToolResult.failure(
            "outside_workspace",
            f"{args.get('path')!r} 不可写：{error}",
            "只能写当前工作目录内的文件。",
        )
    content = args.get("content")
    if content is None:
        return ToolResult.failure("missing_content", "缺少 content 参数。", "提供完整文件内容。")
    content = str(content)
    rel = _relative(path, ctx)

    if path.is_dir():
        return ToolResult.failure("is_a_directory", f"{rel} 是一个目录。", "指定一个文件路径。")

    previous: str | None = None
    if path.exists():
        try:
            previous = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            previous = None
        if previous == content:
            # idempotent by design: a retried write must not look like progress
            return ToolResult.success(f"文件内容未变化，已跳过：{rel}", path=rel)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
    except OSError as exc:
        return ToolResult.failure("write_failed", f"写入失败：{exc}", "检查目录是否存在、文件是否被占用。")

    lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
    change = "新建" if previous is None else f"覆盖（原 {previous.count(chr(10)) + 1} 行）"
    return ToolResult.success(
        f"已写入 {rel}：{change} → {lines} 行，{len(content)} 字符",
        path=rel,
        touched=[rel],
    )


def _find_all(text: str, needle: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return positions
        positions.append(index)
        start = index + len(needle)


def edit_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Surgical replace: old_string -> new_string, once unless replace_all.

    Rewriting a whole file to change one line burns tokens and invites silent
    regressions elsewhere. This is the tool that stops the model doing that.
    Line endings of the original file are preserved.
    """
    path, error = _resolve(args.get("path"), ctx)
    if path is None:
        return ToolResult.failure(
            "outside_workspace",
            f"{args.get('path')!r} 不可写：{error}",
            "只能改当前工作目录内的文件。",
        )
    rel = _relative(path, ctx)

    if not path.exists():
        return ToolResult.failure(
            "file_not_found",
            f"文件不存在：{rel}",
            "edit_file 只能改已存在的文件；新建文件用 write_file。",
        )
    if path.is_dir():
        return ToolResult.failure("is_a_directory", f"{rel} 是一个目录。", "指定一个文件路径。")

    old = args.get("old_string")
    new = args.get("new_string")
    if old is None or new is None:
        return ToolResult.failure(
            "missing_argument", "缺少 old_string 或 new_string。", "两个参数都要给。"
        )
    old, new = str(old), str(new)
    if not old:
        return ToolResult.failure(
            "empty_old_string",
            "old_string 为空。",
            "要整篇重写用 write_file；edit_file 至少要给一段要替换的原文。",
        )
    if old == new:
        return ToolResult.failure("no_change", "old_string 与 new_string 相同。", "给出真实的新内容。")

    try:
        raw = path.read_bytes()
    except OSError as exc:
        return ToolResult.failure("read_failed", f"读取失败：{exc}", "确认文件权限，或换一个文件。")

    text = raw.decode("utf-8", errors="replace")
    uses_crlf = "\r\n" in text
    normalized = text.replace("\r\n", "\n")
    old_n = old.replace("\r\n", "\n")
    new_n = new.replace("\r\n", "\n")

    count = normalized.count(old_n)
    if count == 0:
        hint = "old_string 必须与文件现有内容逐字符一致（含缩进和空格），先 read_file 复制准确片段。"
        if new_n and new_n in normalized:
            hint += " 注意：文件里已经存在 new_string 的内容，可能之前已经改过。"
        return ToolResult.failure("string_not_found", f"在 {rel} 里找不到 old_string。", hint)

    replace_all = bool(args.get("replace_all"))
    if count > 1 and not replace_all:
        where = "、".join(
            f"第 {normalized.count(chr(10), 0, pos) + 1} 行" for pos in _find_all(normalized, old_n)[:8]
        )
        return ToolResult.failure(
            "ambiguous_match",
            f"old_string 在 {rel} 里出现 {count} 次（{where}）。",
            "把 old_string 多带几行上下文使它唯一，或传 replace_all=true 全部替换。",
        )

    updated = normalized.replace(old_n, new_n, -1 if replace_all else 1)
    first_line = normalized.count("\n", 0, normalized.find(old_n)) + 1
    if uses_crlf:
        updated = updated.replace("\n", "\r\n")

    try:
        path.write_bytes(updated.encode("utf-8"))
    except OSError as exc:
        return ToolResult.failure("write_failed", f"写入失败：{exc}", "检查文件是否被占用。")

    replaced = count if replace_all else 1
    before = normalized.count("\n") + 1
    after = updated.count("\n") + 1
    return ToolResult.success(
        f"已修改 {rel}：第 {first_line} 行起，替换 {replaced} 处，{before} 行 → {after} 行"
        + ("（原文件为 CRLF，已保持）" if uses_crlf else ""),
        path=rel,
        touched=[rel],
        replaced=replaced,
    )


READ_FILE = Tool(
    name="read_file",
    description=(
        "读取当前工作目录内的一个文本文件，返回带行号的内容。"
        "大文件用 offset/limit 分段读，不要一次读全书。"
    ),
    schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "offset": {"type": "integer", "description": "起始行号，从 1 开始，默认 1"},
            "limit": {"type": "integer", "description": f"最多返回多少行，默认 {DEFAULT_READ_LIMIT}"},
        },
        "required": ["path"],
    },
    handler=read_file,
)

WRITE_FILE = Tool(
    name="write_file",
    description=(
        "把完整内容写入一个文件（覆盖写）。目录不存在会自动创建。"
        "内容较短时整体重写比逐行编辑更可靠；写之前先 read_file 确认现状。"
    ),
    schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "content": {"type": "string", "description": "文件的完整新内容"},
        },
        "required": ["path", "content"],
    },
    handler=write_file,
    mutation=True,
)

EDIT_FILE = Tool(
    name="edit_file",
    description=(
        "局部修改一个已存在的文本文件：把 old_string 替换成 new_string。改代码、改文档优先用它，"
        "不要用 write_file 整篇重写。\n"
        "规则：old_string 必须与文件现有内容逐字符一致（含缩进），并且默认要求全文唯一——"
        "多带一两行上下文就能保证唯一。不要带行号，不要用省略号代替中间内容。\n"
        "要改多处相同片段时传 replace_all=true。原文写 CRLF 的文件会自动保持 CRLF。"
    ),
    schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "old_string": {"type": "string", "description": "被替换的原文，必须与文件内容逐字符一致"},
            "new_string": {"type": "string", "description": "替换后的新内容，可以为空字符串（表示删除）"},
            "replace_all": {
                "type": "boolean",
                "description": "为 true 时替换所有匹配处；默认 false，要求 old_string 唯一",
            },
        },
        "required": ["path", "old_string", "new_string"],
    },
    handler=edit_file,
    mutation=True,
)
