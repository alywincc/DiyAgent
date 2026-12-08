"""Network tool: fetch a URL and hand the model readable text.

Standard library only -- urllib, no requests, no new dependency. The point is
not to be a browser: it is to make "I cannot reach the network" impossible to
say truthfully, and to keep a 60 KB JSON blob from eating the context window.
"""

from __future__ import annotations

import gzip
import html as html_module
import re
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any

from ..core.tool import Tool, ToolContext, ToolResult

DEFAULT_MAX_CHARS = 20_000
MAX_BYTES = 2_000_000
TIMEOUT_S = 20.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 diyagent/0.2"
)

_SCRIPT_STYLE = re.compile(r"<(script|style|noscript|template)\b[^>]*>.*?</\1>", re.I | re.S)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"<[^>]+>")
_BLANK_RUN = re.compile(r"\n{3,}")
_SPACE_RUN = re.compile(r"[ \t\u00a0]{2,}")


def _decode(raw: bytes, charset: str | None) -> str:
    for codec in (charset, "utf-8", "gb18030"):
        if not codec:
            continue
        try:
            return raw.decode(codec, errors="replace")
        except LookupError:
            continue
    return raw.decode("utf-8", errors="replace")


def _html_to_text(markup: str) -> str:
    text = _SCRIPT_STYLE.sub(" ", markup)
    text = _COMMENT.sub(" ", text)
    # block-level tags become newlines, everything else becomes a space
    text = re.sub(r"</(p|div|li|tr|h[1-6]|section|article|br)\s*>", "\n", text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = _TAG.sub(" ", text)
    text = html_module.unescape(text)
    text = _SPACE_RUN.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()


def web_fetch(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if not url:
        return ToolResult.failure("missing_url", "缺少 url。", "给一个完整的 http:// 或 https:// 地址。")
    if not url.lower().startswith(("http://", "https://")):
        return ToolResult.failure(
            "bad_url", f"不支持的地址：{url}", "只支持 http:// 和 https:// 开头的完整 URL。"
        )

    limit = int(args.get("max_chars") or DEFAULT_MAX_CHARS)
    limit = max(500, min(limit, 60_000))

    safe_url = urllib.parse.quote(url, safe=":/?#[]@!$&'()*+,;=%~")
    request = urllib.request.Request(
        safe_url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Accept-Encoding": "identity",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310 - user asked for it
            status = getattr(response, "status", 200)
            ctype = response.headers.get_content_type()
            charset = response.headers.get_content_charset()
            encoding = (response.headers.get("Content-Encoding") or "").lower()
            raw = response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = _decode(exc.read(2048), exc.headers.get_content_charset())[:300].strip()
        except Exception:  # noqa: BLE001 - error page is a nicety, never the point
            detail = ""
        hint = "4xx 检查 URL 是否写错、是否需要 Cookie；5xx 稍后重试或换一个源。"
        return ToolResult.failure(
            "http_error", f"HTTP {exc.code} {exc.reason}" + (f"\n{detail}" if detail else ""), hint
        )
    except urllib.error.URLError as exc:
        return ToolResult.failure(
            "network_error",
            f"无法连接：{exc.reason}",
            "确认网络/代理是否可用；本机不通时也可以试 bash 里的 curl 访问同一 URL。",
        )
    except (TimeoutError, OSError, ValueError) as exc:
        return ToolResult.failure(
            "network_error",
            f"请求失败：{exc}",
            f"超时上限 {TIMEOUT_S:.0f} 秒。站点慢就换源，或改用 bash+curl 自己控制参数。",
        )

    truncated_bytes = len(raw) > MAX_BYTES
    raw = raw[:MAX_BYTES]

    if encoding == "gzip":
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
    elif encoding == "deflate":
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            pass

    text = _decode(raw, charset)
    looks_html = ctype in {"text/html", "application/xhtml+xml"} or (
        text.lstrip()[:1] == "<" and "<html" in text[:2000].lower()
    )
    if looks_html:
        text = _html_to_text(text)

    body = text.strip()
    if not body:
        return ToolResult.failure(
            "empty_body", f"HTTP {status}，但正文为空（可能是 JS 渲染的页面）。",
            "换一个返回静态内容的接口，或用 bash+curl 直接取接口 JSON。",
        )

    if len(body) > limit:
        body = body[:limit].rstrip() + f"\n\n... 正文已截断（原文 {len(text)} 字符，上限 {limit}）。"
    if truncated_bytes:
        body += "\n（响应体超过 2MB，只读了前 2MB）"

    head = f"{url}\nHTTP {status} · {ctype} · {len(text)} 字符" + ("（HTML 已转纯文本）" if looks_html else "")
    return ToolResult.success(f"{head}\n\n{body}", url=url, status=status, content_type=ctype)


WEB_FETCH = Tool(
    name="web_fetch",
    description=(
        "抓取一个 URL 并返回可读正文（HTML 会自动转成纯文本，JSON/文本原样返回）。\n"
        "需要联网数据时用它：热搜、天气、接口文档、公开 API、网页正文。"
        "不要说自己不能联网——先抓一次，拿不到再说。\n"
        "返回内容按字符数上限截断；要结构化数据请直接抓 API 而不是抓页面。"
    ),
    schema={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "完整的 http/https 地址"},
            "max_chars": {
                "type": "integer",
                "description": f"正文最多返回多少字符，默认 {DEFAULT_MAX_CHARS}，上限 60000",
            },
        },
        "required": ["url"],
    },
    handler=web_fetch,
)
