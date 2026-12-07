#!/usr/bin/env python3
"""Kenchi 2 chat runner (Torch native).

    python run.py --weights <packed dir> [--question "Who wrote Frankenstein?"]

Without ``--question`` it is a chat in the terminal.  The runner drives the
Torch-native decoder through ``kenchi2.model_torch.load_packed`` and the shared
codec (``kenchi2/kenchi2/codec.py``); when the model writes a tool call, the
tool runs and the observation is appended as a tool message, so the model
answers from evidence.  The number of tool calls per turn is bounded
(``--max-tool-calls``, default 2); when the model has nothing to call, its
message is the final answer.  No tool is forced by the host and no citations
are injected.

Wikipedia is the default search via ``search_tools.wikipedia_search``; pass
``--search none`` or your own function (``file.py:function``) to change it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kenchi2.model_torch import load_packed  # noqa: E402
from kenchi2.codec import Codec  # noqa: E402
from kenchi2.reason_wire import codec_for  # noqa: E402
from search_tools import focus_results, safe_calc  # noqa: E402
from search_tools import (SEARCH_TOOL_SCHEMA, CALC_TOOL_SCHEMA, CachedSearch, SearchBackend,  # noqa: E402
                          run_tool_calls, wikipedia_search)
from torch_app import generate  # noqa: E402
from kenchi2.chatsafe import Streamer, clean, display_text, generate_reply  # noqa: E402
from kenchi2 import selfcheck  # noqa: E402
from kenchi2.prose_sampling import periodic_tail  # noqa: E402

try:
    from kenchi2.interactive import dispatch_tool_calls, trim_history, print_trace, cited_urls  # noqa: E402
except ImportError:  # interactive.py at the code root
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "kenchi2_interactive", Path(__file__).resolve().parent / "interactive.py")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    dispatch_tool_calls = _mod.dispatch_tool_calls
    trim_history, print_trace = _mod.trim_history, _mod.print_trace  # noqa: E402
    cited_urls = _mod.cited_urls

SEARCH_NAME = "web_search"
_CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = os.environ.get("KENCHI_HF") or str(_CODE_ROOT / "kenchi2" / "pilot")


def resolve_weights_dir(weights, config):
    """K1-style CLI: ``--weights`` may be a packed dir or a model.safetensors file.

    Returns the directory holding ``model.safetensors``/``config.json``/the
    checkpoint tokenizer, or None when the requested checkpoint is invalid
    (an explicit error, never random weights at the user path)."""
    w = Path(weights).expanduser() if weights else Path(DEFAULT_WEIGHTS).expanduser()
    d = w.parent if w.is_file() else w
    cfg = Path(config).expanduser() if config else d / "config.json"
    if not (d / "model.safetensors").is_file() or not cfg.is_file():
        print(f"run.py: invalid --weights {w}: no model.safetensors/config.json there "
              f"(config={cfg}).", file=sys.stderr)
        return None
    return d


def load_search_fn(spec):
    """``--search`` value -> callable, or None for none: "wikipedia" (default), "none",
    or your own function as ``file.py:function`` or ``module.function``."""
    spec = (spec or "wikipedia").strip()
    if spec == "none":
        return None
    if spec == "wikipedia":
        return wikipedia_search
    if ":" in spec:
        path, _, attr = spec.rpartition(":")
        s = importlib.util.spec_from_file_location(Path(path).stem, Path(path).expanduser())
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        name, _, attr = spec.rpartition(".")
        if not name:
            raise ValueError(f"bad --search value {spec!r}: use file.py:function or module.function")
        mod = importlib.import_module(name)
    fn = getattr(mod, attr)
    if not callable(fn):
        raise ValueError(f"{spec!r} is not a function")
    return fn

# ------------------------------------------------------------------ the turn

_DANGLING = {'to', 'is', 'was', 'are', 'were', 'be', 'says', 'said', 'gives', 'names', 'reports', 'notes', 'lists',
             'the', 'a', 'an', 'of', 'in', 'on', 'at', 'as', 'that', 'it\'s', 'its', 'by'}


def lead_only(text):
    """A reply that stops right after its lead phrase ("The evidence points to"): short, no
    citation, no closing punctuation, ends on a word that needs a continuation."""
    import re as _re
    t = (text or '').strip()
    if not t or _re.search(r'\[\d+\]', t) or t[-1] in '.!?)"\'':
        return False
    w = t.split()
    return len(w) <= 8 and w[-1].lower() in _DANGLING


_CUE = set("who what when where why how which made by and about founded created owned written invented from it its "
           "that this the them him her they is was did does do of for in".split())


def elliptical(text):
    """A clipped follow-up that only makes sense with the conversation ("made by?", "and Japan?",
    "who?", "what about China?"): never sent to search on its own."""
    w = re.findall(r"[a-z0-9']+", (text or "").lower())
    if len(w) <= 1:
        return True
    if len(w) <= 4 and (w[0] == "and" or w[:2] in (["what", "about"], ["how", "about"])):
        return True
    return len(w) <= 3 and all(x in _CUE for x in w)


def regenerate_without_lead(gen_fn, codec, model, prompt, gen_ids, max_new_tokens, context, msg, history):
    """One regeneration with the first token of the dangling lead banned (model.suppress_ids is
    honoured by both backends). Still dangling: list the turn's sources instead."""
    first = next((t for t in (gen_ids or []) if t != getattr(codec, "eos_id", None)), None)
    if first is not None and model is not None:
        old = getattr(model, "suppress_ids", None)
        msg2 = None
        try:
            model.suppress_ids = list(old or []) + [int(first)]
            msg2, _, _ = generate_reply(gen_fn, codec, prompt, max_new_tokens, context)
        except Exception:  # noqa: BLE001
            msg2 = None
        finally:
            model.suppress_ids = old
        if msg2 is not None and not msg2.get("tool_calls") and (msg2.get("content") or "").strip() \
                and not lead_only(msg2.get("content")):
            return dict(msg2, kenchi_note="regenerated: the first reply stopped after its lead phrase")
    src = turn_sources(" ".join(f"[{i}]" for i in range(1, 11)), history)
    text = ("Here is what the search returned:\n" + "\n".join(src[:3])) if src else \
        "Could you say a bit more about what you're asking?"
    out = dict(msg, content=text, kenchi_note="the reply stopped after its lead phrase; showing sources")
    out.pop("reasoning_content", None)
    return out


def _turn_results(history):
    """{n: text} of the current turn's numbered results (title line + snippet), whitespace-normalised."""
    res, cur = {}, None
    for m in reversed(history):
        if m.get("role") == "user":
            break
        if m.get("role") == "tool":
            for line in str(m.get("content") or "").splitlines():
                mm = re.match(r"^\[(\d+)\]\s+(.*)", line)
                if mm:
                    cur = int(mm.group(1))
                    res.setdefault(cur, [])
                    res[cur].append(mm.group(2))
                elif cur is not None:
                    res[cur].append(line)
    return {n: " ".join(" ".join(v).split()) for n, v in res.items()}


_PLAIN_SUM = re.compile(r"^\s*([\d\s.,()+\-*/×÷^]+?)\s*=\s*(-?[\d,]*\.?\d+)\.?\s*$")
_PERCENT_OF = re.compile(r"^\s*(\d+(?:\.\d+)?)% of ([\d,]*\.?\d+) is (-?[\d,]*\.?\d+)\.?\s*$")


def checked_arithmetic(content):
    """The corrected reply when a direct reply is one plain sum with the wrong result, else None.

    Small sums are answered without the calculator and are sometimes wrong ("12 × 13 = 15.", "15% of 80 is
    1200."). A reply that is nothing but `numbers and operators = number.` or `p% of n is number.` is recomputed
    with the calculator's own evaluator; a result given to k decimal places is accepted when it equals the
    true value rounded to k places."""
    text = str(content or "")
    m, pct = _PLAIN_SUM.match(text), _PERCENT_OF.match(text)
    try:
        if m and re.search(r"\d\s*[+\-*/×÷^]", m.group(1)):
            shown, value = m.group(2), safe_calc(m.group(1))
        elif pct:
            shown, value = pct.group(3), safe_calc(f"{pct.group(1)} / 100 * {pct.group(2).replace(',', '')}")
        else:
            return None
        if isinstance(value, str):
            return None
        places = len(shown.split(".")[1]) if "." in shown else 0
        given = float(shown.replace(",", ""))
    except Exception:  # noqa: BLE001 - not something the calculator can check
        return None
    if abs(given - round(float(value), places)) < 1e-9 or abs(given - float(value)) < 1e-9:
        return None
    right = f"{value:,}" if "," in shown else str(value)
    return text[:(m or pct).start(2 if m else 3)] + right + "."


_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')        # the sentence split of the training data


def _turn_snippets(history):
    """{n: snippet} of the current turn's numbered results, without the title line."""
    res, cur = {}, None
    for m in reversed(history):
        if m.get("role") == "user":
            break
        if m.get("role") == "tool":
            for line in str(m.get("content") or "").splitlines():
                mm = re.match(r"^\[(\d+)\]\s+(.*)", line)
                if mm:
                    cur = int(mm.group(1))
                    res.setdefault(cur, [])
                elif cur is not None:
                    res[cur].append(line)
    return {n: " ".join(" ".join(v).split()) for n, v in res.items()}


def closest_sentence(quote, snippets):
    """(n, sentence) of the result sentence a mis-copied quote most plainly came from, or (None, None): it must
    share the quote's first six words (a quote that ran on or was cut short) or three quarters of its words."""
    qw = re.findall(r"\w+", quote.lower())
    best = (0, 0.0, None, None)
    for n in sorted(snippets):
        for sent in _SENT_SPLIT.split(snippets[n]):
            sw = re.findall(r"\w+", sent.lower())
            if len(sw) < 4 or not qw:
                continue
            lcp = 0
            for a, b in zip(qw, sw):
                if a != b:
                    break
                lcp += 1
            both = len(set(qw) & set(sw))
            f1 = 2 * both / (len(set(qw)) + len(set(sw)))
            if (lcp >= min(6, len(sw)) or f1 >= 0.75) and (lcp, f1) > best[:2]:
                best = (lcp, f1, n, sent.strip())
    return best[2], best[3]


def repair_citation(msg, history):
    """The model often quotes real evidence under the wrong result number, or copies the sentence with a slip
    (runs two sentences together, stops early). Such a reply used to be thrown away even when its answer was
    right. Here the quote is replaced by the result's own sentence and the numbers are corrected; the usual
    checks then run on the corrected message (the reply span must still be inside the real sentence)."""
    trace = msg.get("reasoning_content")
    if not trace or msg.get("tool_calls"):
        return msg
    res, quotes = _turn_results(history), trace_quotes(trace)
    if not res or not quotes:
        return msg
    snippets, fixed, renum, changed = _turn_snippets(history), [], {}, False
    for n, q in quotes:
        qn = " ".join(q.split())
        verbatim = n in res and bool(qn) and qn in res[n]
        if verbatim and trace.rstrip().endswith('"'):
            fixed.append((n, qn))
            continue
        if verbatim:                        # cut short by the trace guard: the whole sentence it started
            hit, sent = closest_sentence(qn, {n: snippets.get(n, "")})
            hit, sent = (hit, sent) if hit is not None else (n, qn)
        else:
            hit, sent = next(((k, qn) for k in sorted(snippets) if qn and qn in snippets[k]), (None, None))
            if hit is None:
                hit, sent = closest_sentence(qn, snippets)
        if hit is None:
            return msg                      # nothing real to anchor it to: support_problem reports it
        fixed.append((hit, sent))
        changed = True
        if hit != n:
            renum[n] = hit
    if not changed:
        return msg
    content = re.sub(r"\[(\d+)\]", lambda m: f"[{renum.get(int(m.group(1)), int(m.group(1)))}]", msg.get("content") or "")
    return dict(msg, content=content, reasoning_content=" ".join(f'[{n}] "{s}"' for n, s in fixed))


def support_problem(msg, history):
    """Mechanical checks on a cited reply (v6 data invariants), or None when it passes:
    each quoted trace sentence occurs verbatim in the result it cites; the reply span occurs in the quote;
    a definition sentence ('... [n]') occurs in its cited result."""
    res = _turn_results(history)
    if not res or msg.get("tool_calls"):
        return None
    content = (msg.get("content") or "").strip()
    quotes = trace_quotes(msg.get("reasoning_content"))
    for n, q in quotes:
        if n not in res or " ".join(q.split()) not in res[n]:
            return f"quote not in result [{n}]"
    m = re.match(r"^(.{1,120}?) \[(\d+)\]\.$", content, re.S)
    if quotes and m:
        span, n = m.group(1), int(m.group(2))
        q = dict(quotes).get(n)
        if q is None:
            return f"reply cites [{n}] but quotes another result"
        if span.lower() not in q.lower():
            return "reply span not in the quoted sentence"
    if not quotes and re.search(r"\[\d+\]\s*$", content):
        # one cited sentence (a definition) or several, each followed by its own [n] (a comparison)
        for seg, n in re.findall(r"(.+?)\s*\[(\d+)\]", content, re.S):
            seg = " ".join(seg.split()).rstrip(".")
            if len(seg) >= 40 and int(n) in res and seg not in res[int(n)]:
                return f"sentence not in result [{n}]"
    return None


def regenerate_unsupported(gen_fn, codec, model, prompt, gen_ids, max_new_tokens, context, msg, history, problem):
    """One regeneration with the first token of the failing quote (or of the reply) banned; if it still fails the
    checks, show the turn's cited sources without the unsupported span."""
    ids = [t for t in (gen_ids or []) if t != getattr(codec, "eos_id", None)]
    k = 0
    for i in range(len(ids)):
        text = codec.sp.decode_ids(ids[:i + 1])
        if '"' in text and len(text.split('"', 1)[1]) > 0:
            k = i
            break
    if ids and model is not None:
        old = getattr(model, "suppress_ids", None)
        try:
            model.suppress_ids = list(old or []) + [int(ids[k])]
            msg2, _, _ = generate_reply(gen_fn, codec, prompt, max_new_tokens, context)
        except Exception:  # noqa: BLE001
            msg2 = None
        finally:
            model.suppress_ids = old
        if msg2 is not None and not msg2.get("tool_calls") and (msg2.get("content") or "").strip() \
                and support_problem(msg2, history) is None:
            return dict(msg2, kenchi_note=f"regenerated: {problem}")
    cited = re.findall(r"\[(\d+)\]", (msg.get("content") or "") + " " + (msg.get("reasoning_content") or ""))
    src = turn_sources(" ".join(f"[{n}]" for n in cited) or " ".join(f"[{i}]" for i in range(1, 11)), history)
    out = dict(msg, content=("Here is what the search returned:\n" + "\n".join(src[:3])) if src else
               "Could you say a bit more about what you're asking?", kenchi_note=f"unsupported reply ({problem}); showing sources")
    out.pop("reasoning_content", None)
    return out


def turn_sources(answer, history):
    """`[n] Title - URL` for each [n] cited in `answer`, looked up by its number in the current
    turn's tool results (numbering continues across the turn's searches)."""
    lines = {}
    for m in reversed(history):
        if m.get("role") == "user":
            break
        if m.get("role") == "tool":
            for line in str(m.get("content") or "").splitlines():
                mm = re.match(r"^\[(\d+)\]\s+(.*\S)", line)
                if mm:
                    lines.setdefault(int(mm.group(1)), f"[{mm.group(1)}] {mm.group(2)}")
    out = []
    for n in re.findall(r"\[(\d+)\]", str(answer or "")):
        if int(n) in lines and lines[int(n)] not in out:
            out.append(lines[int(n)])
    return out


def capitalize_display(text):
    """Training keeps the evidence's own case in the reply ('retina [5].', best for copying);
    the program capitalises the first letter of what it shows."""
    t = str(text or "")
    # Only a cited short span ('retina [5].'); never math or code ('x = 4.', 'sqrt(2) ≈ 1.41', '7 + 8 = 15.').
    if not re.fullmatch(r"\s*[^\n]{1,160}? \[\d+\]\.\s*", t) or re.match(r"\s*([A-Za-z]\b|\w+\(|\d)", t):
        return t
    for i, ch in enumerate(t):
        if ch.isalpha():
            word = re.match(r"\w+", t[i:]).group(0)
            if any(c.isupper() for c in word[1:]):      # iPhone, eBay: leave as written
                return t
            return t[:i] + ch.upper() + t[i + 1:]
        if not ch.isspace() and ch not in "\"'([":
            break
    return t


def trace_quotes(trace):
    """[(n, sentence)] from a v6 evidence trace `[n] "sentence"` (possibly several). The sentence runs to
    the closing quote of ITS segment, so quotation marks inside it are kept (no cut at nested quotes)."""
    out = []
    for seg in re.split(r'(?=\[\d+\]\s*")', str(trace or "")):
        m = re.match(r'\[(\d+)\]\s*"(.*?)"?\s*$', seg.strip(), re.S)      # closing quote optional: a trace cut by the trace guard
        if m:
            out.append((int(m.group(1)), m.group(2).strip()))
    return out


def turn_tools(search, calc):
    """Tools declared to the model, in the trained schemas: web_search, then the calculator."""
    tools = ([SEARCH_TOOL_SCHEMA] if search else []) + ([CALC_TOOL_SCHEMA] if calc else [])
    return tools or None


def run_turn(codec, model, history, *, search=None, max_tool_calls=2, max_new_tokens=256,
             verbose=False, show_thinking=False, stream=False, checker=None, calc=False,
             gen_fn=None, hidden_fn=None):
    """Append one assistant turn (with any tool traffic) to ``history``; return the final message.

    Up to ``max_tool_calls`` tool rounds, then one more generation so the model can answer
    from the last results (SFT episodes use up to two searches before the answer). History is
    trimmed before every generation call. Tools: web_search when ``search`` is given, the
    calculator when ``calc``; results use the trained layouts (format_results / plain number).
    ``gen_fn(prompt, cap, on_token)`` selects the backend (default: Torch ``generate``)."""
    tools = turn_tools(search, calc)
    context = (getattr(model, "cfg", None) or {}).get("context")
    if gen_fn is None:
        gen_fn = lambda p, cap, cb: generate(model, p, cap, codec.eos_id, on_token=cb, codec=codec)  # noqa: E731
    if hidden_fn is None:
        hidden_fn = selfcheck.hidden_torch
    msg: dict = {}
    numbering = {"n": 0}          # one result numbering per turn, as trained (v6)
    for rnd in range(max_tool_calls + 1):
        history[:] = trim_history(history, codec, context, tools=tools)
        prompt = codec.prompt(history, tools=tools, final_assistant=True)
        streamer = Streamer(codec, show_thinking) if stream else None
        msg, gen_ids, retried = generate_reply(gen_fn, codec, prompt, max_new_tokens, context, on_token=streamer)
        if streamer is not None:
            streamer.finish()
            msg["kenchi_streamed"] = streamer.streamed and not retried
        if (show_thinking and not stream) or verbose:
            print_trace(msg, "model trace")
        if verbose and msg.get("kenchi_note"):
            print(f"[note] {msg['kenchi_note']}", file=sys.stderr)
        calls = msg.get("tool_calls") or []
        if not calls and lead_only(msg.get("content")):
            # Never show a lead phrase with no value (v4 eval: EOS was the top token right after
            # "The evidence points to"). Regenerate once with the lead's first token banned; if that
            # also dangles, show the turn's sources (never an "I don't know" lookalike).
            if show_thinking or verbose:
                print(f"[suppressed incomplete reply] {msg.get('content')}", flush=True)
            msg = regenerate_without_lead(gen_fn, codec, model, prompt, gen_ids, max_new_tokens, context, msg, history)
        if not calls and rnd == 0 and calc and not msg.get("reasoning_content"):
            right = checked_arithmetic(msg.get("content"))
            if right:
                if msg.get("kenchi_streamed"):          # the wrong sum is already on screen
                    print(f"[calculator check] {right}", flush=True)
                msg = dict(msg, content=right, kenchi_note="arithmetic corrected by the calculator")
        if not calls and rnd > 0:
            msg = repair_citation(msg, history)
            problem = support_problem(msg, history)
            if not problem and periodic_tail([t for t in (gen_ids or []) if t != getattr(codec, "eos_id", None)], 20):
                problem = "repetition loop"
            if problem:
                if show_thinking or verbose:
                    print(f"[unsupported reply: {problem}] {msg.get('content')}", flush=True)
                msg = regenerate_unsupported(gen_fn, codec, model, prompt, gen_ids, max_new_tokens, context, msg,
                                             history, problem)
        if not calls and checker is not None and rnd > 0:      # knowledge checker: answers after a tool result only
            said = msg.get("content")
            msg = checker.apply(msg, lambda: hidden_fn(model, prompt + codec.target(clean(msg))), history)
            if verbose and "kenchi_self_check_p" in msg:
                print(f"[knowledge checker] p={msg['kenchi_self_check_p']:.2f} ({msg['kenchi_self_check']}): {said}", flush=True)
            if msg.get("kenchi_self_check") == "abstained" and getattr(checker, "v2", False):
                src = turn_sources(" ".join(f"[{i}]" for i in range(1, 11)), history)
                msg = dict(msg, content=checker.meta.get("not_sure_text", "I'm not sure about this one.")
                           + ("\n" + "\n".join(src[:3]) if src else ""))
                msg.pop("reasoning_content", None)
        history.append(clean(msg))
        if not calls or tools is None or rnd == max_tool_calls:
            return msg
        focus, find = os.environ.get("KENCHI_SEARCH_FOCUS"), search
        if focus and search is not None:        # experiment: show only each result's best sentence(s) for this question
            asked = next((m.get("content") for m in reversed(history) if m.get("role") == "user"), "") or ""
            find = lambda q, *a, **k: focus_results(f"{asked} {q}", search(q, *a, **k), int(focus))  # noqa: E731
        results = run_tool_calls(calls, find, calc=calc, verbose=verbose, numbering=numbering)
        empty = [i for i, (c, t) in enumerate(zip(calls, results)) if t["content"] == "No results."
                 and (c.get("function") or {}).get("name") == "web_search"]
        if empty and search is not None:
            # Empty results are the program's job (the model is never trained to phrase a refusal):
            # retry once with the user's question as typed, else say so ourselves.
            # An elliptical follow-up ("made by?") is no search query: retry only with a
            # self-contained user message.
            user_q = next((m.get("content") for m in reversed(history) if m.get("role") == "user"), "")
            q0 = json.loads((calls[empty[0]].get("function") or {}).get("arguments") or "{}").get("query", "")
            ok_retry = bool(user_q) and user_q.strip().lower() != q0.strip().lower() and not elliptical(user_q)
            num2 = {"n": numbering["n"]}
            retry = run_tool_calls([{"id": results[empty[0]]["tool_call_id"], "function": {"name": "web_search",
                                     "arguments": json.dumps({"query": user_q})}}], search, numbering=num2) if ok_retry else []
            if retry and retry[0]["content"] != "No results.":
                results[empty[0]] = retry[0]
                numbering["n"] = num2["n"]
            else:
                history.pop()       # drop the call the program answered itself
                reply = {"role": "assistant", "content": f'No results for "{q0}".', "kenchi_note": "search returned nothing"}
                history.append({"role": "assistant", "content": reply["content"]})   # the turn stays in the conversation
                return reply
        history.extend(results)
    return msg

# ------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description="Kenchi 2 chat runner (Torch native).")
    ap.add_argument("--weights", default=None,
                    help="packed checkpoint directory, or model.safetensors file "
                         f"(default: {DEFAULT_WEIGHTS})")
    ap.add_argument("--config", default=None, help="config JSON next to --weights")
    ap.add_argument("--question", default=None, help="ask one question and exit")
    ap.add_argument("--system", default=None, help="a system message")
    ap.add_argument("--search", default="wikipedia",
                    help="wikipedia (default), none, or file.py:function / module.function")
    ap.add_argument("--fixture", default=None, metavar="PATH",
                    help="deterministic search with --search none: a local JSON file "
                         "{query: [{title, url, snippet}, ...]} (absent queries: no results)")
    ap.add_argument("--max-tool-calls", type=int, default=2, help="tool rounds per question (then one answer round)")
    ap.add_argument("--no-calc", action="store_true", help="do not offer the calculator tool")
    ap.add_argument("--loops", type=int, choices=range(1, 11), help="shared core iterations")
    ap.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                    help="auto: MLX (packed W4, Apple Silicon) when importable, else Torch")
    ap.add_argument("--search-cache", default=None, metavar="JSON",
                    help="memoize search results to this file, keyed by query (deterministic reruns)")
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="sampling temperature for a direct plain reply with no tool result in the turn, after its first "
                         "8 tokens (a 4-gram is never repeated); everything else stays greedy. 0 = greedy everywhere")
    ap.add_argument("--top-p", type=float, default=0.9, help="nucleus mass used with --temperature")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: PyTorch's choice)")
    ap.add_argument("--verbose", action="store_true", help="print the tool traffic")
    ap.add_argument("--show-thinking", action="store_true",
                    help="surface labelled model reasoning_content traces")
    ap.add_argument("--no-stream", action="store_true", help="print the reply only when it is complete")
    ap.add_argument("--self-check", action="store_true", help="force the knowledge checker on when a head exists")
    ap.add_argument("--self-check-threshold", type=float, default=None,
                    help="knowledge-checker threshold (default: the fitted one in honesty_head.json); higher = says 'not sure' more")
    ap.add_argument("--head-dir", default=None, help="directory holding honesty_head.* (default: the model directory)")
    ap.add_argument("--no-self-check", action="store_true",
                    help="disable the detached honesty head even when the export enables it")
    args = ap.parse_args(argv)

    if not (0 <= args.temperature < float("inf") and 0 < args.top_p <= 1):
        ap.error("temperature must be finite and nonnegative and top-p must be in (0, 1]")

    def sampling():
        if args.temperature and history[-1]["role"] == "user":
            from kenchi2.prose_sampling import guard_for
            return codec, args.temperature, args.top_p, guard_for(codec, history)
        return None

    weights_dir = resolve_weights_dir(args.weights, args.config)
    if weights_dir is None:
        return 1
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    backend = args.backend
    if backend == "auto":
        try:
            import mlx.core as _mx
            _mx.set_cache_limit(1 << 30)    # bound MLX's buffer cache: a long chat otherwise grows to several GB
            backend = "mlx"
        except ImportError:
            backend = "torch"
    codec = codec_for(weights_dir)          # the requested checkpoint's tokenizer.model
    if backend == "mlx":
        import run_mlx
        model = run_mlx.load_model(str(Path(weights_dir) / "model.safetensors"), str(Path(weights_dir) / "config.json"))
        gen_fn = lambda p, cap, cb: run_mlx.generate(model, codec, p, max_new_tokens=cap, on_token=cb, sampling=sampling())  # noqa: E731
        hidden_fn = selfcheck.hidden_mlx
    else:
        model = load_packed(weights_dir)
        gen_fn = lambda p, cap, cb: generate(model, p, cap, codec.eos_id, on_token=cb, sampling=sampling(), codec=codec)
        hidden_fn = None
    from kenchi2.packing import order
    cur = {"loops": int((getattr(model, "cfg", None) or {}).get("loops", 2))}
    def set_loops(n):
        model.schedule = order(dict(model.cfg, loops=n))
        cur["loops"] = n
    if args.loops is not None:
        set_loops(args.loops)
    checker = selfcheck.load_for(weights_dir, enabled=False if args.no_self_check else (True if args.self_check else None),
                                 head_dir=args.head_dir, threshold=args.self_check_threshold)
    # The honesty head reads the trunk's final state, so it is only valid at the loop count it was fitted at.
    head_loops = checker.meta.get("loops") if checker is not None else None
    def active_checker():
        return checker if checker is None or head_loops in (None, cur["loops"]) else None
    if checker is not None and active_checker() is None:
        print(f"Knowledge checker off: it was fitted at {head_loops} loops.")
    # --fixture is an explicit offline contract. Never choose a live backend first.
    search = (SearchBackend(live=False, fixture=args.fixture).search
              if args.fixture else load_search_fn(args.search))
    if search is not None and args.search_cache:
        search = CachedSearch(search, args.search_cache)
    calc = not args.no_calc
    context = (getattr(model, "cfg", None) or {}).get("context")
    system = [{"role": "system", "content": args.system}] if args.system else []
    history = list(system)

    # The self-check may replace an answer, so answers are not streamed while it is on.
    stream = not args.no_stream and sys.stdout.isatty() and checker is None

    def ask(q):
        t0 = time.time()
        mark = len(history)
        history.append({"role": "user", "content": q})
        try:
            msg = run_turn(codec, model, history, search=search, max_tool_calls=args.max_tool_calls,
                           max_new_tokens=args.max_new_tokens, verbose=args.verbose,
                           show_thinking=args.show_thinking, stream=stream, checker=active_checker(),
                           calc=calc, gen_fn=gen_fn, hidden_fn=hidden_fn)
        except KeyboardInterrupt:
            del history[mark:]            # forget the interrupted turn entirely
            print("\n[interrupted]", flush=True)
            return
        except Exception as e:  # noqa: BLE001 - a bad turn must never end the chat
            del history[mark:]
            print(f"[error] {type(e).__name__}: {e} (turn dropped; /new starts over)", flush=True)
            return
        history[:] = trim_history(history, codec, context,
                                  tools=turn_tools(search, calc),
                                  reserve=args.max_new_tokens)
        if not msg.get("kenchi_streamed") or msg.get("kenchi_self_check") == "abstained":
            print(capitalize_display(display_text(msg)), flush=True)
        src = turn_sources(msg.get("content") or "", history)
        if src and msg.get("kenchi_self_check") != "abstained":   # an abstention already lists its sources
            # the source title/link comes from the result number, not the model
            print("Sources:\n" + "\n".join("  " + x for x in src))
            for n, quote in trace_quotes(msg.get("reasoning_content") or ""):
                print(f'  [{n}] > "{quote}"')
        if args.verbose:
            print(f"[{time.time() - t0:.1f} s]", file=sys.stderr)

    if args.question:
        ask(args.question)
        return 0
    print("Kenchi 2 chat. Ctrl-C stops a reply; Ctrl-D quits; /new restarts the conversation.")
    while True:
        try:
            q = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.split()[:1] == ["/loops"]:
            parts = q.split()
            if len(parts) == 2 and parts[1] in {str(i) for i in range(1, 11)}:
                set_loops(int(parts[1]))
                print(f"Using {parts[1]} loops." + ("" if checker is None or active_checker() is not None
                                                     else f" Knowledge checker off (fitted at {head_loops} loops)."))
            else:
                print("Usage: /loops 1–10")
            continue
        if q == "/new":
            del history[len(system):]
            continue
        if q:
            ask(q)


if __name__ == "__main__":
    raise SystemExit(main())
