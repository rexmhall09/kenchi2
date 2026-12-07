#!/usr/bin/env python3
"""Kenchi 2 runner (MLX): ordinary application I/O for Phase 0.

Usage:

    ./chat.sh                                        # interactive chat
    python run_mlx.py --question "What is Kenchi 2?"
    python run_mlx.py --question "What is Kenchi 2?" --fixture fixture.json
    KENCHI_HF=/path/to/model ./chat.sh

This file is pure I/O: `kenchi2.model_mlx` (the model author's module) makes
the model — `load_packed(directory)` when it is available, otherwise
`Decoder(cfg)` + `pack()` + `load_weights(weights)`; `kenchi2.codec.Codec`
tokenizes; and the search backend runs when the model calls
`search_wikipedia` (live Wikimedia via Kenchi 1's tool, or a local fixture
with `--fixture`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from kenchi2.codec import Codec  # noqa: E402
from kenchi2.reason_wire import codec_for  # noqa: E402
try:
    from kenchi2.interactive import (split_history, cited_urls, trim_history,
                                     dispatch_tool_calls, print_trace)  # noqa: E402
except ImportError:  # interactive.py at the code root
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "kenchi2_interactive", Path(__file__).resolve().parent / "interactive.py")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    split_history = _mod.split_history
    cited_urls, trim_history = _mod.cited_urls, _mod.trim_history  # noqa: E402
    dispatch_tool_calls = _mod.dispatch_tool_calls  # noqa: E402
    print_trace = _mod.print_trace  # noqa: E402
from search_tools import SEARCH_TOOL_NAME, SEARCH_TOOL_SCHEMA, SearchBackend, format_results  # noqa: E402
from kenchi2.chatsafe import Streamer, clean, display_text, generate_reply, robust_parse  # noqa: E402
from kenchi2 import selfcheck  # noqa: E402


def load_model(weights=None, config=None):
    """The MLX model: `kenchi2.model_mlx.load_packed(directory)` when the model
    author provides it, else `Decoder(cfg)` + `pack()` + `load_weights(weights)`.

    `model(ids, cache=cache)` -> logits is the model API used by `generate`."""
    from kenchi2 import model_mlx

    directory = Path((config or weights or ".")).expanduser().parent
    if hasattr(model_mlx, "load_packed"):
        return model_mlx.load_packed(str(directory))
    cfg: dict = {}
    if config and Path(config).is_file():
        data = json.loads(Path(config).expanduser().read_text())
        cfg = data.get("model", data) if isinstance(data, dict) else {}
    model = model_mlx.Decoder(cfg)
    if hasattr(model, "pack"):
        model.pack()
    model.load_weights(Path(weights))
    return model


def generate(model, codec, prompt_ids, max_new_tokens=256, context=None, reserve=0, suppress=None, on_token=None, sampling=None):
    """Greedy ids from `prompt_ids`, up to and including the EOS id.

    Clips `max_new_tokens` to the model context minus `reserve`; the context
    defaults to `model.cfg["context"]`.  Raises a clear error when there is
    no room.  Uses `model.new_cache()` when present: the first call gets the
    whole prompt, then only new ids are passed."""
    import mlx.core as mx

    if context is None:
        context = (getattr(model, "cfg", None) or {}).get("context")
    ids = [int(t) for t in prompt_ids]
    if context:
        room = int(context) - len(ids) - int(reserve)
        if room <= 0:
            raise RuntimeError(
                f"no room in the model context for a reply: the prompt is "
                f"{len(ids)} ids and the context is {int(context)} (reserve {int(reserve)})")
        max_new_tokens = min(int(max_new_tokens), room)
    step = ids
    from kenchi2.prose_sampling import decide, sample, stop_loop, stop_trace_at_newline
    out: list[int] = []
    cache = model.new_cache() if hasattr(model, "new_cache") else None
    import os
    on = (os.environ.get("KENCHI_SUPPRESS", "1") != "0") if suppress is None else bool(suppress)
    banned = list(getattr(model, "suppress_ids", None) or []) if on else []
    if banned:
        vocab = int((getattr(model, "cfg", None) or {}).get("vocab", 16384))
        import numpy as _np
        _m = _np.zeros(vocab, dtype=bool); _m[banned] = True; banned_mask = mx.array(_m)
    for _ in range(int(max_new_tokens)):
        if cache is not None:
            inp = mx.array([step])
            logits = model.prefill(inp, cache) if not out and hasattr(model, 'prefill') else model(inp, cache=cache)
        else:
            logits = model(mx.array([step]))
        row = logits[0, -1] if logits.ndim == 3 else logits[0]
        if banned:
            row = mx.where(banned_mask, mx.array(float('-inf'), dtype=row.dtype), row)
        ban, sampled = decide(sampling[0], out, sampling) if sampling else (set(), False)
        ban.discard(codec.eos_id)
        if sampled:
            nxt = sample(row.astype(mx.float32), out, sampling[1], sampling[2], ban)
        else:
            if ban:
                import numpy as _np2
                _b = _np2.zeros(row.shape[-1], dtype=bool); _b[list(ban)] = True
                row = mx.where(mx.array(_b), mx.array(float('-inf'), dtype=row.dtype), row)
            nxt = int(mx.argmax(row).item())
        nxt = stop_trace_at_newline(codec, out, stop_loop(codec, out, nxt))
        out.append(nxt)
        if on_token is not None and nxt != codec.eos_id:
            on_token(nxt)
        if nxt == codec.eos_id or len(out) >= int(max_new_tokens):
            break
        step = [nxt]
    return out


def infer(messages, tools=None, model=None, codec=None):
    """The local MLX inference adapter: OpenAI-style `messages` in, an
    OpenAI-style assistant message out."""
    codec = codec if codec is not None else Codec()
    if model is None:
        model = load_model()
    ids = codec.prompt(messages, tools=tools)
    return clean(robust_parse(codec, generate(model, codec, ids)))


def chat_turn(model, codec, messages, tools, search, max_new_tokens=256, max_rounds=4,
              context=None, verbose=False, show_thinking=False, stream=False, checker=None):
    """One turn: prompt the model, and run the declared search tool calls.

    Returns `(assistant message, history)`: `history` ends at the last tool
    result — the final assistant message is NOT in it, so the CLI stores the
    complete turn by appending the message itself.  History is trimmed before
    every generation call.  A round without executable calls ends the turn, so
    undeclared/invalid calls cannot result in blank loops.  Network failures
    print distinctly (not a no-result).  With `show_thinking` (or `verbose`)
    the model's `reasoning_content` is printed, labelled, per call and final."""
    history = list(messages)
    if context is None:
        context = (getattr(model, "cfg", None) or {}).get("context")
    msg: dict = {}
    for _ in range(max_rounds):
        history[:] = trim_history(history, codec, context, tools=tools)
        ids = codec.prompt(history, tools=tools, final_assistant=True)
        streamer = Streamer(codec, show_thinking) if stream else None
        msg, _, retried = generate_reply(
            lambda p, cap, cb: generate(model, codec, p, max_new_tokens=cap, on_token=cb),
            codec, ids, max_new_tokens, context, on_token=streamer)
        if streamer is not None:
            streamer.finish()
            msg["kenchi_streamed"] = streamer.streamed and not retried
        if (show_thinking and not stream) or verbose:
            print_trace(msg, "model trace")
        if verbose and msg.get("kenchi_note"):
            print(f"[note] {msg['kenchi_note']}", file=sys.stderr)
        calls = msg.get("tool_calls") or []
        if not calls:
            if checker is not None:
                msg = checker.apply(msg, lambda: selfcheck.hidden_mlx(model, ids + codec.target(clean(msg))))
            break
        made_progress = False
        history.append(clean(msg))
        for i, call in enumerate(calls):
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            if fn.get("name") != SEARCH_TOOL_NAME:
                continue  # reject undeclared/invalid calls
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            query = str(args.get("query", ""))
            try:
                results = search.search(query) if search else []
            except Exception as e:  # network failure: visible to the user; the model sees "No results."
                print(f"[web_search] search failed: {e}", file=sys.stderr)
                if verbose:
                    print(f"[web_search] error: {type(e).__name__}: {e}", file=sys.stderr)
                results = []
            made_progress = True
            if verbose:
                print(f"[web_search] {json.dumps({'query': query}, ensure_ascii=False)}")
                print(format_results(results))
            history.append({"role": "tool",
                            "tool_call_id": call.get("id", f"call_{i}"),
                            "content": format_results(results)})
        if not made_progress:
            break  # no executable calls: end the turn instead of looping
    return msg, history


def main(argv=None):
    hf = os.environ.get("KENCHI_HF")
    ap = argparse.ArgumentParser(description="Kenchi 2 runner (MLX).")
    ap.add_argument("--weights", default=str(Path(hf) / "model.safetensors") if hf else None,
                    help="model.safetensors (default: $KENCHI_HF/model.safetensors)")
    ap.add_argument("--config", default=str(Path(hf) / "config.json") if hf else None,
                    help="config.json (default: $KENCHI_HF/config.json)")
    ap.add_argument("--question", default=None, help="ask one question and exit")
    ap.add_argument("--verbose", action="store_true", help="print timings and tool events")
    ap.add_argument("--fixture", default=None, metavar="PATH",
                    help="deterministic search: a local JSON file "
                         "{query: [{title, url, snippet}, ...]} (absent queries: no results)")
    ap.add_argument("--search", default=None, choices=["none"],
                    help="none: disable the web tool (default: live web search)")
    ap.add_argument("--show-thinking", action="store_true",
                    help="surface labelled model reasoning_content traces")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--no-stream", action="store_true", help="print the reply only when it is complete")
    ap.add_argument("--no-self-check", action="store_true",
                    help="disable the detached honesty head even when the export enables it")
    args = ap.parse_args(argv)

    if not args.weights or not Path(args.weights).is_file():
        print(f"run_mlx.py: {args.weights or '(no --weights)'} not found. Set KENCHI_HF to the "
              "pilot folder (or pass --weights/--config).", file=sys.stderr)
        return 1

    codec = codec_for(Path(args.weights).parent)
    model = load_model(args.weights, args.config)
    checker = selfcheck.load_for(Path(args.weights).parent, enabled=False if args.no_self_check else None)
    stream = not args.no_stream and sys.stdout.isatty() and checker is None
    search = None if args.search == "none" \
        else SearchBackend(live=True, fixture=args.fixture)
    tools = [SEARCH_TOOL_SCHEMA] if search else None
    history: List[Dict[str, Any]] = []
    context = (getattr(model, "cfg", None) or {}).get("context")

    def ask(q):
        t0 = time.time()
        mark = len(history)
        history.append({"role": "user", "content": q})
        try:
            msg, new = chat_turn(model, codec, history, tools, search,
                                 max_new_tokens=args.max_new_tokens, verbose=args.verbose,
                                 show_thinking=args.show_thinking, stream=stream, checker=checker)
        except KeyboardInterrupt:
            del history[mark:]            # forget the interrupted turn entirely
            print("\n[interrupted]", flush=True)
            return
        except Exception as e:  # noqa: BLE001 - a bad turn must never end the chat
            del history[mark:]
            print(f"[error] {type(e).__name__}: {e} (turn dropped; /new starts over)", flush=True)
            return
        history[:] = trim_history(new + [clean(msg)], codec, context, reserve=args.max_new_tokens)
        if not msg.get("kenchi_streamed") or msg.get("kenchi_self_check") == "abstained":
            print(display_text(msg))
        urls = cited_urls(msg.get("content") or "", history)
        if urls:
            print("Citations: " + " ".join(urls))
        if args.verbose:
            print(f"[{time.time() - t0:.1f} s]")

    if args.question:
        ask(args.question)
        return 0

    print("Kenchi 2 runner (MLX). Type a question, /new to start over, or /quit.")
    while True:
        try:
            q = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q == "/quit":
            return 0
        if q == "/new":
            history.clear()
            continue
        if not q:
            continue
        ask(q)


if __name__ == "__main__":
    raise SystemExit(main())
