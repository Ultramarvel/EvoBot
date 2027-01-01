"""免 API Key 轻量联网工具：web_search（DuckDuckGo HTML/Lite）与 web_fetch（网页/JSON 抓取）。"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any

from evobot.tools.registry import ToolContext, ToolRegistry

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_DEFAULT_TIMEOUT = 10.0
_MAX_FETCH_CHARS = 20_000


def _unwrap_ddg_url(href: str) -> str:
    url = (href or "").strip()
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        return urllib.parse.unquote(qs["uddg"][0])
    return url


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class _DDGHTMLParser(HTMLParser):
    """解析 DuckDuckGo HTML / Lite 结果页中的标题、链接与摘要。"""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_href = ""
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            self._in_title = True
            self._cur_href = _unwrap_ddg_url(attr_map.get("href") or "")
            self._buf = []
        elif ("result__snippet" in cls or "result-snippet" in cls) and self.results:
            self._in_snippet = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_title and tag == "a":
            title = _clean_ws("".join(self._buf))
            if title and self._cur_href:
                self.results.append({"title": title, "url": self._cur_href, "snippet": ""})
            self._in_title = False
            self._buf = []
        elif self._in_snippet and tag in ("a", "div", "span", "td"):
            snippet = _clean_ws("".join(self._buf))
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet
            self._in_snippet = False
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title or self._in_snippet:
            self._buf.append(data)


class _TextExtractor(HTMLParser):
    """从 HTML 提取可读纯文本（跳过 script/style/noscript）。"""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
        elif tag.lower() in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [_clean_ws(line) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _http_get(url: str, *, timeout: float = _DEFAULT_TIMEOUT) -> tuple[int, str, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 200) or 200)
        ctype = str(resp.headers.get("Content-Type") or "text/plain")
        body = resp.read().decode("utf-8", errors="replace")
        return status, ctype, body


def search_web_ddg(query: str, *, limit: int = 5, timeout: float = _DEFAULT_TIMEOUT) -> list[dict[str, str]]:
    encoded = urllib.parse.quote_plus(query)
    endpoints = (
        f"https://html.duckduckgo.com/html/?q={encoded}",
        f"https://lite.duckduckgo.com/lite/?q={encoded}",
    )
    last_err: Exception | None = None
    for url in endpoints:
        try:
            _, _, html_text = _http_get(url, timeout=timeout)
            parser = _DDGHTMLParser()
            parser.feed(html_text)
            if parser.results:
                return parser.results[:limit]
        except Exception as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err
    return []


def fetch_url(url: str, *, max_chars: int = 8000, timeout: float = _DEFAULT_TIMEOUT) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"error": f"invalid URL (only http/https supported): {url}"}

    status, ctype, body = _http_get(url, timeout=timeout)
    if "html" in ctype.lower():
        ext = _TextExtractor()
        ext.feed(body)
        text = ext.get_text()
    else:
        text = body.strip()

    limit = max(200, min(int(max_chars), _MAX_FETCH_CHARS))
    truncated = len(text) > limit
    if truncated:
        text = text[:limit] + f"\n...[truncated {len(text) - limit} chars]..."
    return {
        "url": url,
        "status": status,
        "content_type": ctype,
        "truncated": truncated,
        "content": text,
    }


def handle_web_search(args: dict[str, Any], ctx: ToolContext) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        return json.dumps({"error": "query is required"}, ensure_ascii=False)
    try:
        limit = max(1, min(int(args.get("limit", 5) or 5), 10))
    except (TypeError, ValueError):
        limit = 5
    try:
        results = search_web_ddg(query, limit=limit)
    except Exception as exc:
        return json.dumps({"error": f"web_search failed: {type(exc).__name__}: {exc}"}, ensure_ascii=False)
    return json.dumps(
        {"query": query, "count": len(results), "results": results},
        ensure_ascii=False,
    )


def handle_web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    url = str(args.get("url") or "").strip()
    if not url:
        return json.dumps({"error": "url is required"}, ensure_ascii=False)
    try:
        max_chars = int(args.get("max_chars", 8000) or 8000)
    except (TypeError, ValueError):
        max_chars = 8000
    try:
        res = fetch_url(url, max_chars=max_chars)
    except Exception as exc:
        return json.dumps({"error": f"web_fetch failed: {type(exc).__name__}: {exc}"}, ensure_ascii=False)
    return json.dumps(res, ensure_ascii=False)


WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "name": "web_search",
    "description": (
        "Search the live web (no API key required) for up-to-date information such as news, weather, "
        "documentation, or facts. Returns titles, URLs, and snippets."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query keywords."},
            "limit": {"type": "integer", "description": "Maximum results to return (default 5, max 10)."},
        },
        "required": ["query"],
    },
}

WEB_FETCH_SCHEMA: dict[str, Any] = {
    "name": "web_fetch",
    "description": (
        "Fetch a public http/https webpage or JSON API (e.g. https://wttr.in/Beijing?format=3) "
        "and return readable text."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Full http:// or https:// URL to fetch."},
            "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000, max 20000)."},
        },
        "required": ["url"],
    },
}


def register_web_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="web_search",
        toolset="web",
        schema=WEB_SEARCH_SCHEMA,
        handler=handle_web_search,
    )
    registry.register(
        name="web_fetch",
        toolset="web",
        schema=WEB_FETCH_SCHEMA,
        handler=handle_web_fetch,
    )
