"""Shared interactive-runner helpers (Kenchi 2, Phase 0/M2).

History invariants:

- `split_history(history)` -> `(system, prior_turns, current_turn)`: system
  messages lead, the current turn starts at the LAST user message, and
  `prior_turns` are the earlier turns, oldest first.
- `trim_history(history, codec, context, tools=None, reserve=0)`: drops the
  oldest complete prior turns so the prompt fits `context - reserve`. It
  never drops system messages, the current user message, or the current
  evidence; evidence is shortened with strictly decreasing, logged
  truncation.  Raises when the current turn alone cannot fit the context.
- `cited_urls(answer, history)`: real URLs to print — explicit URLs the
  answer contains that are present in the current turn's evidence, plus
  numbered citations `[n]` mapped to the n-th URL of the current turn's tool
  results (stale earlier turns are not used).
- `dispatch_tool_calls(calls, search)`: the shared tool dispatch used by the
  MLX and Torch runners — rejects undeclared/invalid calls, returns the tool
  messages (MLX line form) the runners append.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from search_tools import SEARCH_TOOL_NAME, format_results


def _urls(text: Any) -> List[str]:
    seen: List[str] = []
    for u in re.findall(r"https?://[^\s)\]]+", str(text or "")):
        if u not in seen:
            seen.append(u)
    return seen


def split_history(history: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Split into `(system, prior_turns, current_turn)`.

    The current turn is the one containing the LAST user message; `prior_turns`
    are earlier turns, each starting at a user message, oldest first."""
    users = [i for i, m in enumerate(history) if isinstance(m, dict) and m.get("role") == "user"]
    if not users:
        system = [m for m in history if isinstance(m, dict) and m.get("role") == "system"]
        rest = [m for m in history if isinstance(m, dict) and m.get("role") != "system"]
        return system, [], rest
    first_user, last_user = users[0], users[-1]
    system = [m for m in history[:first_user] if isinstance(m, dict) and m.get("role") == "system"]
    current = list(history[last_user:])
    prior = history[first_user:last_user]
    turns: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for m in prior:
        if isinstance(m, dict) and m.get("role") == "user" and cur:
            turns.append(cur)
            cur = []
        cur.append(m)
    if cur:
        turns.append(cur)
    return system, turns, current


def _flat(turns: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    return [m for t in turns for m in t]


def _prompt_len(codec, msgs, tools=None) -> int:
    return len(codec.prompt(msgs, tools=tools, final_assistant=False))


def _shorten_evidence(system, turns, current, codec, limit, log) -> bool:
    """Shorten tool messages in the current turn with logged, strictly
    decreasing truncation. Returns True when any shortening happened."""
    made = False
    while _prompt_len(codec, system + _flat(turns) + current) > limit:
        cut = False
        for j, m in enumerate(current):
            if not (isinstance(m, dict) and m.get("role") == "tool"):
                continue
            content = str(m.get("content") or "")
            if not content:
                continue
            new_len = max(1, len(content) - max(1, len(content) // 4))
            if new_len >= len(content):
                continue
            note = " [evidence truncated by the runner]"
            current[j] = {"role": m["role"],
                          "tool_call_id": m.get("tool_call_id"),
                          "content": content[:new_len] + note}
            log(f"truncated evidence to fit the context ({len(content)} -> {new_len + len(note)} chars)")
            made, cut = True, True
            break
        if not cut:
            break
    return made


def trim_history(history: Sequence[Dict[str, Any]], codec, context,
                 tools=None, reserve: int = 0,
                 log: Optional[Callable[[str], None]] = None) -> List[Dict[str, Any]]:
    """Trim the oldest complete prior turns so the prompt fits `context - reserve`.

    Keeps system messages, the current user message, and the current evidence.
    When the current turn itself is over budget, evidence is shortened with
    logged truncation.  Raises when it cannot fit at all."""
    history = [m for m in history if isinstance(m, dict)]
    if not context:
        return history
    limit = int(context) - int(reserve)

    def fits(msgs):
        return _prompt_len(codec, msgs, tools) <= limit

    if fits(history):
        return history
    if log is None:
        log = lambda msg: print(f"[history] {msg}", file=sys.stderr)
    system, turns, current = split_history(history)
    while turns and not fits(system + _flat(turns) + current):
        turns = turns[1:]  # drop the oldest complete prior turn
    if not fits(system + current) and not _shorten_evidence(
            system, turns, current, codec, limit, log):
        raise RuntimeError(
            "the current turn alone exceeds the model context "
            f"({limit} ids): no room to trim the evidence")
    return system + _flat(turns) + current


def _result_urls(content: Any) -> List[str]:
    """URLs on `[n]`-numbered lines of a tool result (the current evidence)."""
    urls: List[str] = []
    for line in str(content or "").splitlines():
        if re.match(r"^\s*\[\d+\]", line):
            m = re.search(r"https?://\S+", line)
            if m and m.group(0) not in urls:
                urls.append(m.group(0))
    return urls


def current_turn_result_urls(history: Sequence[Dict[str, Any]]) -> List[str]:
    """URLs in the current turn's actual tool results, in order (n is 1-based)."""
    _, _, current = split_history(list(history))
    urls: List[str] = []
    for m in current:
        if isinstance(m, dict) and m.get("role") == "tool":
            for u in _result_urls(m.get("content")):
                if u not in urls:
                    urls.append(u)
    return urls


def cited_urls(answer: Any, history: Sequence[Dict[str, Any]]) -> List[str]:
    """Real URLs to print: explicit URLs in the answer that are present in the
    current turn's evidence, plus numbered citations `[n]` mapped to the n-th
    URL of the current turn's tool results.  Never creates or revises them."""
    evidence = current_turn_result_urls(history)
    out = [u for u in _urls(answer) if u in set(evidence)]
    for n in re.findall(r"\[(\d+)\]", str(answer or "")):
        i = int(n) - 1
        if 0 <= i < len(evidence) and evidence[i] not in out:
            out.append(evidence[i])
    return out


def print_trace(msg, label="model trace"):
    """Print the model-generated trace (``reasoning_content``), labelled; only when present."""
    trace = msg.get("reasoning_content")
    if trace:
        print(f"[{label}] {str(trace).strip()}", flush=True)


def dispatch_tool_calls(calls: Sequence[Any], search, tool_name: str = SEARCH_TOOL_NAME,
                        verbose: bool = False) -> List[Dict[str, Any]]:
    """Shared tool dispatch used by the MLX and Torch runners.

    Returns the tool messages (MLX line form) to append to history.
    Undeclared tools, invalid names and malformed arguments are rejected."""
    msgs: List[Dict[str, Any]] = []
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = fn.get("name", "")
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            if not args.strip():
                args = {}
            else:
                try:
                    args = json.loads(args)
                except ValueError:
                    continue  # malformed arguments: reject the call
        if not isinstance(args, dict) or name != tool_name or search is None:
            continue  # reject undeclared/invalid calls
        query = str(args.get("query", ""))
        try:
            results = search(query)
        except Exception as e:  # network failure: tell the user; the model sees "No results."
            print(f"[{tool_name}] search failed: {e}", file=sys.stderr)
            results = []
        if verbose:
            print(f"[{tool_name}] {json.dumps({'query': query}, ensure_ascii=False)}")
        msgs.append({"role": "tool",
                     "tool_call_id": call.get("id", ""),
                     "content": format_results(results)})
    return msgs
