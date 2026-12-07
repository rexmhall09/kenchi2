"""Kenchi 2 search tools: the live web tool and a deterministic fixture.

The web tool is Kenchi 1's `web_search`: its exact schema is
`SEARCH_TOOL_SCHEMA` (Kenchi 1's `WEB_SEARCH_TOOL` wrapped in `type: function`).
The Wikipedia search itself is vendored here (stdlib only) from Kenchi 1's tool,
with its title ordering.

`fixture_search` is the deterministic alternative: a local JSON file mapping
query -> list of `{"title", "url", "snippet"}` records; a query absent from the
fixture returns no results, and the formatted result is `No results.`
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

SEARCH_TOOL_NAME = "web_search"

#: The web search tool, EXACTLY Kenchi 1's schema (wrapped in type: function).
SEARCH_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web and return the top results.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "The search query."}},
                       "required": ["query"]},
    },
}


def title_first(query, results):
    """Put the page whose title IS the query at the top (Kenchi 1's ordering)."""
    def key(text):
        return re.sub(r"[\s\-_]+", " ", str(text).strip().lower())

    exact = key(query).rstrip(" ?.!")
    for want in (exact, re.sub(r"^(?:an?|the) ", "", exact)):       # the title as typed, then without an article
        for i, r in enumerate(results):
            if want and key(r.get("title", "")) == want:
                return [r] + list(results[:i]) + list(results[i + 1:])
    return list(results)


_DISAMBIG = re.compile(r"\bmay (also )?refer to:|\bmost often refers to:", re.I)


def wikipedia_search(query, n=5):
    """Top `n` Wikipedia pages for the query, each with the start of its intro (same record format as before).

    Disambiguation pages ("Godot may refer to:") are dropped and the list is filled from the next hits. When the
    search API offers a spelling suggestion ("capital Austrlia" -> "capital australian") and the typed query did
    poorly (fewer than 3 hits, or a typed word appears in none of them), the suggestion is searched instead and
    kept if it returns at least as many pages."""
    pages, suggestion = _wikipedia_pages(query, n)
    if suggestion and suggestion.strip().lower() != str(query).strip().lower() and _poor(query, pages):
        alt, _ = _wikipedia_pages(suggestion, n)
        if len(alt) >= len(pages):
            pages = alt
    return title_first(query, pages)


_FOCUS_STOP = frozenset(
    "a an the of in on at to for by with from and or is are was were be been do does did what who whom whose when "
    "where which why how many much it its this that these those as than then there their his her he she they "
    "i you we me my your our can could would should will has have had not no s t".split())
_FOCUS_SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')          # the sentence split of the training data
_FOCUS_TYPE = ((re.compile(r"\b(when|what year|which year)\b"), re.compile(r"\b(1\d{3}|20\d\d)\b")),
               (re.compile(r"\bhow (many|much|tall|long|far|old|big|high|fast)\b|\bpopulation\b|\bspeed\b"), re.compile(r"\d")))


def _focus_words(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        if w in _FOCUS_STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[:-len(suf)]
                break
        out.append(w)
    return out


def focus_results(question, results, per_result=1):
    """Each result cut down to the `per_result` sentences that best match the question (BM25 over all the
    results' sentences; a question word in the page title counts as matched; small bonuses for the first
    result, a snippet's first sentence, and a year/number when the question asks for one). The model reads
    one or two sentences per page instead of five 80-word intros: its commonest mistake is quoting the wrong
    sentence of the right page. Kept sentences stay in their original order."""
    cands = [(i, j, sent) for i, r in enumerate(results)
             for j, sent in enumerate(_FOCUS_SENT.split(" ".join(str(r.get("snippet", "")).split()))) if sent.strip()]
    if not cands:
        return results
    qt = set(_focus_words(question))
    docs = [_focus_words(c[2]) for c in cands]
    n, avg = len(docs), (sum(map(len, docs)) / len(docs)) or 1.0
    df = {t: sum(t in d for d in docs) for t in qt}
    want = [pat for trig, pat in _FOCUS_TYPE if trig.search(str(question).lower())]
    score = {}
    for (i, j, sent), d in zip(cands, docs):
        title, v = set(_focus_words(results[i].get("title", ""))), 0.0
        for t in qt:
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            tf = d.count(t)
            if tf:
                v += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(d) / avg))
            elif t in title:
                v += 0.5 * idf
        v += 0.3 / (1 + i) + (0.4 if j == 0 else 0.0) + (1.0 if any(p.search(sent) for p in want) else 0.0)
        score[(i, j)] = v
    out = []
    for i, r in enumerate(results):
        mine = sorted((c for c in cands if c[0] == i), key=lambda c: -score[(c[0], c[1])])[:max(1, int(per_result))]
        out.append(dict(r, snippet=" ".join(c[2] for c in sorted(mine, key=lambda c: c[1])) or r.get("snippet", "")))
    return out


def _poor(query, pages):
    if len(pages) < 3:
        return True
    text = " ".join((p["title"] + " " + p["snippet"]).lower() for p in pages)
    return any(len(w) > 3 and w not in text for w in re.findall(r"\w+", str(query).lower()))


def _wikipedia_pages(query, n):
    """One request: up to n non-disambiguation pages (title, url, 80-word intro) and the API's spelling suggestion.
    (Vendored from Kenchi 1's tool: waits for Retry-After on HTTP 429, up to twice, silently.)"""
    params = {"action": "query", "generator": "search", "gsrsearch": str(query), "gsrlimit": int(n) + 4,
              "gsrinfo": "suggestion", "prop": "extracts|pageprops", "ppprop": "disambiguation",
              "exintro": 1, "explaintext": 1, "exlimit": "max", "format": "json"}
    url = WIKIPEDIA_API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "kenchi2-runner/0 (local use)"})
    for attempt in (1, 2, 3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            time.sleep(min(40.0, float(e.headers.get("Retry-After") or 10 * attempt) + 1.0))
    q = data.get("query", {}) or {}
    pages = sorted((q.get("pages", {}) or {}).values(), key=lambda p: p.get("index", 999))
    pages = [p for p in pages if "disambiguation" not in (p.get("pageprops") or {})
             and not _DISAMBIG.search(" ".join((p.get("extract") or "").split()[:80]))]
    return ([{"title": p.get("title", ""),
              "url": "https://en.wikipedia.org/wiki/" + p.get("title", "").replace(" ", "_"),
              "snippet": " ".join((p.get("extract") or "").split()[:80])} for p in pages[:n]],
            (q.get("searchinfo") or {}).get("suggestion"))


def live_wikipedia_search(query, n=5):
    """Live Wikimedia search (the vendored Kenchi 1 tool)."""
    return wikipedia_search(query, n)


def load_fixture(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a fixture JSON file: `{query: [{"title", "url", "snippet"}, ...]}`."""
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("queries"), dict):
        data = data["queries"]
    if not isinstance(data, dict):
        raise ValueError(f"fixture {path} must be a JSON object mapping query to results")
    return data


def fixture_search(query, n=5, fixture: Optional[Union[str, Path, Dict[str, Any]]] = None) -> List[Dict[str, str]]:
    """Deterministic local search: the fixture's records for the query.

    A query absent from the fixture returns no results, and `format_results`
    prints `No results.` for it."""
    if not fixture:
        return []
    data = fixture if isinstance(fixture, dict) else load_fixture(fixture)
    records = data.get(str(query).strip()) or []
    out: List[Dict[str, str]] = []
    for r in records[: int(n)]:
        out.append({"title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": " ".join(str(r.get("snippet", "")).split())})
    return out


# ------------------------------------------------------------------ text normalization (v6; identical in training data)
# Characters the Kenchi 2 tokenizer has a real piece for (frozen from tokenizer sha b8b01928...): Latin letters, and
# every covered symbol, digit and punctuation mark (math signs such as ≈ included). Anything else used to reach the model as UTF-8 byte-fallback tokens, which the model can emit
# partially (undecodable reply). normalize_text: letters with a removable accent lose it; everything else outside
# the set is dropped; parentheticals left empty or holding only labels ("Japanese:") are removed.
TOKENIZER_CHARS = frozenset('!"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~¢£§©«¬®¯°±²³´µ¶·¹º»¼½¿ÁÅÆÉ×ÝÞßàáâãäæçèéêëìíîïðñòóôõö÷øùúûüþāăćčĒēĕğīĭıŌōŏœşšūŭž˙˚˜‐–—‖‘’“”†•…′″⁂⁄₹™→↓↵⇒∀∂∅∆∇∈∎∑−∗∘√∞∣∥∧∨∪∼≈≠≡≤≥⊆⊗⊥⋅⎢⎥ⓐⓑⓒ┓▬◦♦✓❅⟨⟩⟶🇮🇳🙏')
_EMPTY_LABEL = re.compile(r"\b[A-Z][A-Za-z ]{1,30}:\s*(?=[,;)\]])")
_EMPTY_PAREN = re.compile(r"\s*[(\[]\s*(?:[A-Z][A-Za-z ]{1,30}:\s*)?[,;:\s]*[)\]]")


_TRANSLIT = {"ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ħ": "h", "Ħ": "H", "ŋ": "ng", "Ŋ": "NG", "ŧ": "t", "ı": "i",
             "ƒ": "f", "Ø": "O", "ʻ": "'", "ʼ": "'", "ʿ": "'", "ʾ": "'", "ˈ": "", "ˌ": "", "ː": ""}
_IPA = re.compile(r"[\u0250-\u02af\u02b0-\u02ff\u0300-\u036f]")


def _drop_pronunciations(t):
    """'/mʊmˈbaɪ/' and '[ˈmumbəi]' pronunciations (any slash/bracket span with IPA characters)."""
    t = re.sub(r"/[^/\n]{1,60}/", lambda m: "" if _IPA.search(m.group(0)) else m.group(0), t)
    t = re.sub(r"\[[^\]\n]{1,60}\]", lambda m: "" if _IPA.search(m.group(0)) else m.group(0), t)
    return t


def normalize_text(text):
    import unicodedata
    if not text:
        return text
    changed = False
    if any(ch not in TOKENIZER_CHARS and not ch.isspace() for ch in str(text)):
        t0 = _drop_pronunciations(str(text))
        changed = t0 != text
        text = t0
    out = []
    for ch in str(text):
        if ch in TOKENIZER_CHARS or ch.isspace():
            out.append(ch if ch in ("\n", " ") or not ch.isspace() else " ")
            changed |= ch.isspace() and ch not in ("\n", " ")
            continue
        base = _TRANSLIT.get(ch) or "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        base = "".join(c for c in base if c in TOKENIZER_CHARS)
        out.append(base)
        changed = True
    t = "".join(out)
    if not changed:
        return t
    for _ in range(3):
        t2 = _EMPTY_LABEL.sub("", t)
        t2 = re.sub(r"\b(?:pronounced|also pronounced|IPA)\s*(?=[,;)\]])", "", t2)
        t2 = re.sub(r"([(\[])\s*[,;]\s*", r"\1", t2)
        t2 = re.sub(r"\s*[,;]\s*([)\]])", r"\1", t2)
        t2 = _EMPTY_PAREN.sub("", t2)
        t2 = re.sub(r"[ \t]{2,}", " ", t2).replace(" ,", ",").replace(" .", ".")
        if t2 == t:
            break
        t = t2
    return t


def format_results(results: List[Dict[str, Any]], start: int = 1) -> str:
    """Kenchi 1 style: `[1] Title - URL\\nSnippet` lines; empty is `No results.`
    `start` continues the numbering across searches within one turn (v6: [6]-[10] for the second)."""
    if not results:
        return "No results."
    out = []
    for i, r in enumerate(results, start=start):
        title = normalize_text(str(r.get("title", "")))
        url = str(r.get("url", ""))
        snippet = normalize_text(" ".join(str(r.get("snippet", "")).split()))
        out.append(f"[{i}] {title} - {url}\n{snippet}")
    return "\n".join(out)


class SearchBackend:
    """The search the chat loop calls: live web search, or a fixture."""

    def __init__(self, live: bool = True, fixture: Optional[Union[str, Path, Dict[str, Any]]] = None):
        self.live = live
        self.fixture = fixture

    def search(self, query, k=5) -> List[Dict[str, str]]:
        if self.fixture:
            return fixture_search(query, k, self.fixture)
        if self.live:
            return live_wikipedia_search(query, k)
        return []


# ---------------------------------------------------------------------------- calculator
# The arithmetic tool exactly as the SFT data declared it (templates/phrasings.json
# calculator_tools[0]); results are returned as a plain number like the training tool turns.
CALC_TOOL_NAME = "calculator"
CALC_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": CALC_TOOL_NAME,
        "description": "Evaluate an arithmetic expression and return the result.",
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string",
                                                     "description": "An arithmetic expression, for example 12*(3+4)."}},
                       "required": ["expression"]},
    },
}


def _solve_equations(text):
    import ast
    import math
    from fractions import Fraction

    def polynomial(node, source):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value):
                raise ValueError("nonfinite constant")
            literal = ast.get_source_segment(source, node)
            if 'e' in literal.lower():
                raise ValueError("scientific notation unsupported in equations")
            return {(0, 0): Fraction(literal)}
        if isinstance(node, ast.Name) and node.id in ('x', 'y'):
            return {(1, 0) if node.id == 'x' else (0, 1): Fraction(1)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return {k: sign*v for k, v in polynomial(node.operand, source).items()}
        if not isinstance(node, ast.BinOp):
            raise ValueError("unsupported equation")
        a, b = polynomial(node.left, source), polynomial(node.right, source)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = -1 if isinstance(node.op, ast.Sub) else 1
            return {k: a.get(k, 0) + sign*b.get(k, 0) for k in a.keys() | b.keys()}
        if isinstance(node.op, ast.Div) and set(b) == {(0, 0)} and b[0, 0]:
            return {k: v/b[0, 0] for k, v in a.items()}
        if isinstance(node.op, ast.Pow) and b == {(0, 0): 2}:
            b = a
        elif not isinstance(node.op, ast.Mult):
            raise ValueError("unsupported operator")
        out = {}
        for (i,j), v in a.items():
            for (m,n), w in b.items():
                key = (i+m,j+n)
                if sum(key) > 2:
                    raise ValueError("degree exceeds two")
                out[key] = out.get(key, 0) + v*w
        return out

    def fmt(v):
        # whole -> "4"; exact decimal of at most 4 places -> "1.5"; otherwise fraction plus 4 places: "7/3 ≈ 2.3333"
        if v.denominator == 1:
            return str(v)
        d = v.denominator
        for p in (2, 5):
            while d % p == 0:
                d //= p
        if d == 1 and (v * 10000).denominator == 1:
            return f"{float(v):.4f}".rstrip("0")
        return f"{v} ≈ {float(v):.4f}"

    rows = []
    for equation in text.split(';'):
        if '=' not in equation and re.fullmatch(r"\s*[xy](\s*,?\s*[xy])?\s*", equation):
            continue                      # "5*x = 45; x": the model naming the unknown is not another equation
        lhs, rhs = equation.split('=')
        source = f'({lhs.strip()})-({rhs.strip()})'
        p = polynomial(ast.parse(source, mode='eval').body, source)
        rows.append({k:v for k,v in p.items() if v})
    zero = Fraction(0)
    if len(rows) == 2:
        if any(sum(k)>1 for row in rows for k in row):
            raise ValueError("system must be linear")
        (a,b,c),(d,e,f) = [(r.get((1,0),zero),r.get((0,1),zero),-r.get((0,0),zero)) for r in rows]
        det = a*e-b*d
        if det:
            return f"x = {fmt((c*e-b*f)/det)}, y = {fmt((a*f-c*d)/det)}"
        if (not a and not b and c) or (not d and not e and f) or a*f != c*d or b*f != c*e:
            return "no solution"
        return "infinitely many solutions"
    if len(rows) != 1 or any(k[1] for k in rows[0]):
        raise ValueError("expected an equation in x")
    a,b,c = (rows[0].get((i,0),zero) for i in (2,1,0))
    if not a:
        return f"x = {fmt(-c/b)}" if b else ("no solution" if c else "all real numbers")
    disc = b*b-4*a*c
    if disc < 0:
        return "no solution"
    root = Fraction(math.isqrt(disc.numerator),math.isqrt(disc.denominator))
    if root*root != disc:
        return " or ".join(f"x ≈ {v:.4f}" for v in sorted(((-float(b)+s*math.sqrt(disc))/(2*float(a)) for s in (-1,1))))
    return " or ".join(f"x = {fmt(v)}" for v in sorted({(-b-root)/(2*a),(-b+root)/(2*a)}))


def safe_calc(expression: str):
    """Evaluate + - * / // % ** and parentheses over numbers by walking the AST (never eval).
    Also sqrt(x). An expression containing "=" is an equation and goes to `_solve_equations`.
    Raises ValueError on anything else or on unreasonable sizes."""
    import ast
    import math
    import operator as op
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv,
           ast.Mod: op.mod, ast.Pow: op.pow, ast.USub: op.neg, ast.UAdd: op.pos}
    text = str(expression).replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    if len(text) > 200:
        raise ValueError("expression too long")
    if "=" in text:
        return _solve_equations(text)
    tree = ast.parse(text, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
                raise ValueError("exponent too large")
            r = ops[type(n.op)](a, b)
            if isinstance(r, complex):                 # (-8) ** 0.5
                raise ValueError("not a real number")
            return r
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sqrt"
                and len(n.args) == 1 and not n.keywords):
            a = ev(n.args[0])
            if a < 0 or a > 1e30:
                raise ValueError("sqrt of a negative or too large number")
            return math.sqrt(a)
        raise ValueError("unsupported expression")
    v = ev(tree)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("not a finite number")
        v = round(v, 6)
        if v.is_integer():
            v = int(v)
    if abs(v) > 1e30:
        raise ValueError("result too large")
    return v


def run_tool_calls(calls, search=None, calc=False, verbose=False, numbering=None):
    """Execute declared tool calls: web_search (via `search(query)`) and, when enabled, the
    calculator. Undeclared tools and malformed arguments get an error tool message instead
    of silence. Network failures are reported, and the model sees "No results.".
    ``numbering`` (a dict ``{"n": results shown so far this turn}``) continues result numbers
    across searches in one turn and is updated in place; None numbers every search from 1."""
    import sys as _sys
    out = []
    for i, call in enumerate(calls or []):
        fn = call.get("function", {}) if isinstance(call, dict) else {}
        name = fn.get("name")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = None
        cid = call.get("id", f"call_{i}") if isinstance(call, dict) else f"call_{i}"
        if name == SEARCH_TOOL_NAME and search is not None and isinstance(args, dict):
            query = str(args.get("query", ""))
            try:
                results = search(query)
            except Exception as e:  # noqa: BLE001
                if verbose:        # the retry/failure notice never shows in a normal reply
                    print(f"[web_search] search failed: {e}", file=_sys.stderr)
                results = []
            if verbose:
                print(f"[web_search] {json.dumps({'query': query}, ensure_ascii=False)}", file=_sys.stderr)
            start = numbering["n"] + 1 if numbering is not None else 1
            content = format_results(results, start)
            if numbering is not None:
                numbering["n"] += len(results)
        elif name == CALC_TOOL_NAME and calc and isinstance(args, dict):
            expr = str(args.get("expression", ""))
            try:
                content = str(safe_calc(expr))
            except Exception:  # noqa: BLE001
                content = "Error: invalid expression."
            if verbose:
                print(f"[calculator] {expr} -> {content}", file=_sys.stderr)
        else:
            content = f"Error: unknown or malformed tool call {name!r}."
        out.append({"role": "tool", "tool_call_id": cid, "content": content})
    return out


class CachedSearch:
    """Memoize a search function to a JSON file keyed by the exact query, so repeated or
    later runs (another checkpoint) see identical results for identical queries."""

    def __init__(self, fn, path):
        self.fn, self.path = fn, Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.hits = self.misses = 0

    def __call__(self, query, n=5):
        key = str(query).strip()
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        res = self.fn(query, n)
        self.data[key] = res
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=0))
        tmp.replace(self.path)
        return res
