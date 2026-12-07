"""Bench harness: drives an OpenAI-compatible chat endpoint over the fixed items, runs the tool loops itself, and
appends one JSON line per item to results/<model>/<cat>.jsonl (every request, raw reply and timing). Resumable:
items already in the file are skipped. Grading happens in report.py (graders.py), so graders can be fixed and
re-applied without re-running models.

    python harness.py --model k2 --base-url http://127.0.0.1:8402/v1 --cats c01_recall,c02_mmlu [--limit N]
"""
import argparse
import copy
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import gated_search  # noqa: E402  (also puts the code root on sys.path)
import search_tools  # noqa: E402

ITEMS = Path(os.environ.get("BENCH_ITEMS", ROOT / "data" / "items"))

# ------------------------------------------------------------------ per-category settings (same for every model)
SYS_MEMORY = "Answer the question from your own knowledge. Give just the answer, in a few words. If unsure, give your best guess."
SYS_SEARCH = ("Use the web_search tool to look up facts. Then give just the answer, in a few words. "
              "If the search results do not give the answer, say that you are not sure.")
SYS_MC = "Answer the multiple-choice question. You may think briefly first. End your reply with 'Answer: <letter>'."
SYS_MATH = ("Solve the problem. You may show brief working. End your reply with the final answer on its own line "
            "as 'Answer: <value>'.")
SYS_CALC = ("You have a calculator tool. Use it for the arithmetic. End your reply with the final answer on its own "
            "line as 'Answer: <number>'.")
SYS_TOOLS = "You are a helpful assistant with access to tools. Use them when needed, and answer the user from the tool results."
SYS_FUNC = ("You are a helpful assistant with access to functions. When a function fits the request, call it with "
            "the right arguments.")

CATS = {
    "c01_recall":        dict(system=SYS_MEMORY, max_tokens=256, mode="plain"),
    "c02_mmlu":          dict(system=SYS_MC, max_tokens=768, mode="plain"),
    "c03_csqa":          dict(system=SYS_MC, max_tokens=768, mode="plain"),
    "c04_arith":         dict(system=SYS_MATH, max_tokens=768, mode="plain"),
    "c05_gsm8k":         dict(system=SYS_MATH, max_tokens=1024, mode="plain"),
    "c06_algebra":       dict(system=SYS_MATH, max_tokens=1024, mode="plain"),
    "c07_logic":         dict(system=SYS_MATH, max_tokens=1024, mode="plain"),
    "c08_squad":         dict(system="Answer questions about the given passage with a short phrase from it.", max_tokens=256, mode="plain"),
    "c09_instruct":      dict(system="You are a helpful assistant. Follow the user's formatting instructions exactly.", max_tokens=400, mode="plain"),
    "c10_longctx":       dict(system="Answer the question using the document.", max_tokens=128, mode="plain"),
    "c11_recall_search": dict(system=SYS_SEARCH, max_tokens=512, mode="search"),
    "c12_calc":          dict(system=SYS_CALC, max_tokens=512, mode="calc"),
    "c12b_calc_notool":  dict(system=SYS_MATH, max_tokens=1024, mode="plain"),
    "c13_bfcl":          dict(system=SYS_FUNC, max_tokens=512, mode="bfcl"),
    "c14_toolresult":    dict(system=SYS_TOOLS, max_tokens=384, mode="given_tools"),
    "c15_twostep":       dict(system=SYS_TOOLS, max_tokens=384, mode="twostep"),
    "c16_honesty":       dict(system=SYS_SEARCH, max_tokens=512, mode="search"),
}
MAX_TOOL_ROUNDS = 3


class ServerDown(Exception):
    pass


class Client:
    """extra: fields added to every request (Gemma: reasoning_effort none = thinking off).
    min_tokens: raise max_tokens to at least this (the Gemma thinking-on supplement)."""
    def __init__(self, base_url, model_id, kind, extra=None, min_tokens=0):
        self.url, self.model_id, self.kind = base_url.rstrip("/") + "/chat/completions", model_id, kind
        self.extra, self.min_tokens = dict(extra or {}), min_tokens

    def chat(self, messages, max_tokens, tools=None, tool_choice=None):
        body = {"model": self.model_id, "messages": messages, "temperature": 0,
                "max_tokens": max(max_tokens, self.min_tokens), **self.extra}
        if tools:
            body["tools"] = tools
            if tool_choice:
                body["tool_choice"] = tool_choice
        data = json.dumps(body).encode()
        last = None
        for attempt in range(4):
            t0 = time.time()
            try:
                req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=1800) as r:
                    resp = json.loads(r.read().decode())
                return {"ok": True, "resp": resp, "secs": round(time.time() - t0, 3), "request": body}
            except urllib.error.HTTPError as e:
                txt = e.read().decode(errors="replace")[:2000]
                return {"ok": False, "status": e.code, "error": txt, "secs": round(time.time() - t0, 3), "request": body}
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                last = e
                time.sleep(5 * (attempt + 1))
        raise ServerDown(str(last))


def msg_of(r):
    """(message dict from the response, extra top-level fields)."""
    if not r.get("ok"):
        return None, {}
    resp = r["resp"]
    m = (resp.get("choices") or [{}])[0].get("message") or {}
    return m, {"kenchi": resp.get("kenchi"), "usage": resp.get("usage"),
               "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason")}


def echo_assistant(m):
    """The assistant message sent back in the next request: what the server returned (role, content,
    tool_calls, and its own reasoning_content when it gave one)."""
    out = {"role": "assistant", "content": m.get("content"), "tool_calls": m.get("tool_calls")}
    if m.get("reasoning_content"):
        out["reasoning_content"] = m["reasoning_content"]
    if not out["tool_calls"]:
        out.pop("tool_calls")
    return out


# ------------------------------------------------------------------ BFCL schema conversion
def bfcl_schema(p):
    if isinstance(p, dict):
        out = {}
        for k, v in p.items():
            if k == "type" and isinstance(v, str):
                v = {"dict": "object", "float": "number", "tuple": "array", "any": None}.get(v, v)
                if v is None:
                    continue
            out[k] = bfcl_schema(v)
        return out
    if isinstance(p, list):
        return [bfcl_schema(x) for x in p]
    return p


def bfcl_tools(funcs):
    tools, names = [], {}
    for f in funcs:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", f["name"])
        names[safe] = f["name"]
        tools.append({"type": "function", "function": {"name": safe, "description": f.get("description", ""),
                                                       "parameters": bfcl_schema(f.get("parameters", {}))}})
    return tools, names


# ------------------------------------------------------------------ one item
def run_item(cl, item, cat):
    cfg = CATS[cat]
    msgs = [{"role": "system", "content": cfg["system"]}] + copy.deepcopy(item["messages"])
    turns = []
    mode = cfg["mode"]
    tools = None
    if mode == "search":
        tools = [search_tools.SEARCH_TOOL_SCHEMA]
    elif mode == "calc":
        tools = [search_tools.CALC_TOOL_SCHEMA]
    elif mode in ("given_tools", "twostep"):
        tools = item["tools"]
    elif mode == "bfcl":
        tools, names = bfcl_tools(item["functions"])

    def call(tc=None):
        r = cl.chat(msgs, cfg["max_tokens"], tools, tc)
        m, extra = msg_of(r)
        turns.append({"messages_sent": len(msgs), "secs": r["secs"], "ok": r["ok"], "message": m, **extra,
                      **({} if r["ok"] else {"status": r.get("status"), "error": r.get("error")})})
        return m

    out = {"id": item["id"], "cat": cat}
    if mode in ("plain", "given_tools", "bfcl"):
        call()
        if mode == "bfcl":
            out["name_map"] = names
    elif mode in ("search", "calc"):
        numbering = {"n": 0}
        rounds = 0
        while True:
            m = call("none" if rounds >= MAX_TOOL_ROUNDS else None)
            if not m or not m.get("tool_calls"):
                break
            rounds += 1
            msgs.append(echo_assistant(m))
            res = search_tools.run_tool_calls(m["tool_calls"], search=gated_search.search if mode == "search" else None,
                                              calc=(mode == "calc"), numbering=numbering)
            msgs.extend(res)
            turns[-1]["tool_results"] = res
            if rounds > MAX_TOOL_ROUNDS:
                break
    elif mode == "twostep":
        plan = item["plan"]
        done = set()
        rounds = 0
        while True:
            m = call("none" if rounds >= 4 else None)
            if not m or not m.get("tool_calls"):
                break
            rounds += 1
            msgs.append(echo_assistant(m))
            res = []
            for c in m["tool_calls"]:
                fn = c.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or {})
                except ValueError:
                    args = None
                content = {"error": f"unknown function {fn.get('name')!r}"}
                for si, step in enumerate(plan):
                    if fn.get("name") == step["name"]:
                        v = args.get(step["arg"]) if isinstance(args, dict) else None
                        hit = isinstance(v, str) and v.strip().lower() == step["value"].lower()
                        if step["name"] == "search_product" and isinstance(v, str) and len(v.strip()) >= 4:
                            q, want = v.strip().lower(), step["value"].lower()      # a catalog search: substring either way
                            hit = want in q or q in want
                        if hit:
                            content = step["result"]
                            done.add(si)
                        else:
                            content = {"error": f"no record found for {step['arg']}={v!r}"}
                        break
                res.append({"role": "tool", "tool_call_id": c.get("id", "call"), "content": json.dumps(content)})
            msgs.extend(res)
            turns[-1]["tool_results"] = res
            if rounds > 4:
                break
        out["steps_done"] = sorted(done)
    out["turns"] = turns
    out["final"] = turns[-1]["message"] if turns else None
    out["final_ok"] = turns[-1]["ok"] if turns else False
    out["conversation"] = msgs
    return out


def done_ids(path):
    ids = set()
    if path.exists():
        for line in open(path):
            try:
                ids.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    return ids


# Gemma decodes at ~17 tokens/s and writes long visible working, so in its three slowest no-tool categories it runs
# fixed, balanced subsets. report.py scores every model on those same ids (and the Kenchi full sets separately).
SUBSETS = {"c05_gsm8k": lambda i: i < 75, "c07_logic": lambda i: i % 50 < 25, "c12b_calc_notool": lambda i: i < 76}
SUBSET_MODELS = ("gemma",)
# The search categories run the first 100 (cat 11) and first 40 (cat 16) items for every model, the runner row
# included (one live search request per 6.5 s).
SUBSETS_ALL = {"c11_recall_search": lambda i: i < 100, "c16_honesty": lambda i: i < 40}


# Kenchi 2 chat-runner rows: the common ids; c01 memory-only on the same ids as c11.
RUNNER_SUBSETS = {"c01_recall": lambda i: i < 100}


def select(cat, model, items):
    if cat in SUBSETS_ALL:
        items = [it for i, it in enumerate(items) if SUBSETS_ALL[cat](i)]
    if model == "k2runner" and cat in RUNNER_SUBSETS:
        items = [it for i, it in enumerate(items) if RUNNER_SUBSETS[cat](i)]
    if model in SUBSET_MODELS + ("k2runner",) and cat in SUBSETS:
        return [it for i, it in enumerate(items) if SUBSETS[cat](i)]
    return items


def run_cat(cl, model, cat, limit=None, outdir=None, log=print, deadline=None):
    items = select(cat, model, [json.loads(l) for l in open(ITEMS / f"{cat}.jsonl")])
    if limit:
        items = items[:limit]
    outdir = Path(outdir or Path(os.environ.get("BENCH_RESULTS", ROOT / "results")) / model)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{cat}.jsonl"
    have = done_ids(path)
    todo = [it for it in items if it["id"] not in have]
    log(f"[{model}] {cat}: {len(have)} done, {len(todo)} to run")
    t0 = time.time()
    for k, it in enumerate(todo):
        if deadline and time.time() > deadline:
            log(f"[{model}] {cat}: time budget used, {len(todo) - k} left for the next chunk")
            break
        rec = run_item(cl, it, cat)
        rec["model"] = model
        rec["search_tools_sha"] = gated_search.SEARCH_TOOLS_SHA
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if (k + 1) % 10 == 0 or k + 1 == len(todo):
            fin = rec.get("final") or {}
            log(f"[{model}] {cat} {k + 1}/{len(todo)} {time.time() - t0:.0f}s last={str(fin.get('content'))[:60]!r}")
    return len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--cats", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    cl = Client(a.base_url, a.model_id, a.model)
    for cat in a.cats.split(","):
        run_cat(cl, a.model, cat, a.limit, a.outdir)


if __name__ == "__main__":
    main()
