"""
Tool implementations for the ReAct research agent.
Each tool is a plain Python callable: (args: str) -> str
Every tool is defensive: network failures degrade gracefully instead of crashing
the agent loop, since sandboxed / offline environments are common.
"""
from __future__ import annotations

import ast
import io
import math
import operator
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict


# --------------------------------------------------------------------------- #
# 1. Calculator — safe arithmetic evaluator (no eval())
# --------------------------------------------------------------------------- #
_ALLOWED_OPS: Dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
    "round": round, "pi": math.pi, "e": math.e,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        fname = getattr(node.func, "id", None)
        if fname in _ALLOWED_FUNCS and callable(_ALLOWED_FUNCS[fname]):
            args = [_safe_eval(a) for a in node.args]
            return _ALLOWED_FUNCS[fname](*args)
        raise ValueError(f"Function not allowed: {fname}")
    if isinstance(node, ast.Name) and node.id in _ALLOWED_FUNCS:
        return _ALLOWED_FUNCS[node.id]
    raise ValueError(f"Disallowed expression: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Evaluate a math expression safely, e.g. '2 * (3 + 4) ** 2'."""
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
        return f"{result}"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: could not evaluate '{expression}' ({exc})"


# --------------------------------------------------------------------------- #
# 2. Notepad — simple in-memory scratchpad the agent can write to / read from
# --------------------------------------------------------------------------- #
class Notepad:
    def __init__(self) -> None:
        self._entries: list[str] = []

    def write(self, text: str) -> str:
        self._entries.append(text.strip())
        return f"Saved note #{len(self._entries)}."

    def read(self, _: str = "") -> str:
        if not self._entries:
            return "Notepad is empty."
        return "\n".join(f"{i+1}. {e}" for i, e in enumerate(self._entries))


# --------------------------------------------------------------------------- #
# 3. Network helpers with graceful offline fallback
# --------------------------------------------------------------------------- #
def _http_get(url: str, timeout: float = 6.0) -> str | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ResearchAgent/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read().decode(charset, errors="ignore")
    except Exception:
        return None


def wikipedia_summary(topic: str) -> str:
    """Fetch a short Wikipedia summary for a topic via the REST API."""
    topic = topic.strip()
    if not topic:
        return "ERROR: empty topic given to wikipedia_summary"
    slug = urllib.parse.quote(topic.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    raw = _http_get(url)
    if raw is None:
        return (f"UNAVAILABLE: no outbound network access in this environment, "
                f"so I could not reach Wikipedia for '{topic}'.")
    import json
    try:
        data = json.loads(raw)
        extract = data.get("extract")
        if extract:
            return extract
        return f"UNAVAILABLE: no Wikipedia summary found for '{topic}'."
    except Exception:
        return f"UNAVAILABLE: malformed response fetching '{topic}'."


def web_search(query: str) -> str:
    """Scrape DuckDuckGo's HTML endpoint for top result snippets."""
    query = query.strip()
    if not query:
        return "ERROR: empty query given to web_search"
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
    raw = _http_get(url)
    if raw is None:
        return (f"UNAVAILABLE: no outbound network access in this environment, "
                f"so I could not search the web for '{query}'.")
    results = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', raw, re.S)
    results = [re.sub(r"<.*?>", "", r).strip() for r in results][:3]
    if not results:
        return f"No search results parsed for '{query}'."
    return " | ".join(results)


def fetch_url(url: str) -> str:
    """Fetch a URL and return a trimmed plain-text excerpt."""
    url = url.strip()
    raw = _http_get(url)
    if raw is None:
        return f"UNAVAILABLE: could not fetch '{url}' (no network access or invalid URL)."
    text = re.sub(r"<script.*?</script>|<style.*?</style>", "", raw, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1500] + ("..." if len(text) > 1500 else "")


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[[str], str]


def build_toolbox(notepad: Notepad) -> Dict[str, Tool]:
    tools = [
        Tool("calculator", "Evaluate a math expression. Input: a numeric expression.", calculator),
        Tool("wikipedia_summary", "Get a short Wikipedia summary of a topic. Input: topic name.", wikipedia_summary),
        Tool("web_search", "Search the web and return top snippets. Input: search query.", web_search),
        Tool("fetch_url", "Fetch a URL and return readable text. Input: a URL.", fetch_url),
        Tool("notepad_write", "Save a fact/note for later. Input: text to save.", notepad.write),
        Tool("notepad_read", "Read back all saved notes. Input: ignored.", notepad.read),
    ]
    return {t.name: t for t in tools}
