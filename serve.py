#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for Kenchi 2 (Torch native).

Serves ``POST /v1/chat/completions``, ``GET /v1/models`` and ``GET /health`` so
stock harnesses (the OpenAI SDK, LangChain, smolagents, LiteLLM, ...) can drive
Kenchi 2.  Prompts go through the shared codec (``codec.py``): messages are
rendered with ``codec.prompt`` and the generated ids with ``codec.parse``, so
the Torch-native, HF and MLX paths return the same raw messages.

Protocol notes:

* ``tools`` are caller-owned: the server returns tool calls in the response and
  never runs them.  No tool is forced by the host and no citations or abstentions
  are invented by the server.
* ``--own-tools calc,search`` (opt-in, off by default): a request that declares
  no tools gets the chat runner's turn. The server offers the model its own
  calculator and live Wikipedia search, runs the calls and returns the final
  text with source links and the knowledge checker, as in the chat.
* Requests are normalised first, so the model sees one prompt shape whichever
  client sent it: content parts become text, ``developer`` is ``system``, the
  older ``functions`` / ``function_call`` / ``function``-role API and
  Anthropic-style ``input_schema`` tools are accepted, and a tool result that is
  a JSON object is passed as JSON text.
* Decoding matches the REPL: the loop and trace guards always run, and a direct
  reply to a user message is sampled (``temperature``, default 0.7; 0 is greedy,
  ``top_p`` default 0.9) with the repeat guard.
* Tool-call ids are made up per response (``call_`` + random hex); ``tool``
  messages are matched to calls by order, like the model format has no ids.
* A prompt longer than the context is rejected with HTTP 400.
* ``stream: true`` is answered with SSE chunks after the text is generated.
* ``--backend fake`` is scripted for HTTP tests without loading a model.

Usage:

    python serve.py --backend torch --weights <packed dir> --port 8000
    python serve.py --backend fake --port 8123
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kenchi2.codec import Codec  # noqa: E402
from kenchi2.reason_wire import codec_for  # noqa: E402
from torch_app import generate  # noqa: E402
from kenchi2.chatsafe import clean, generate_reply  # noqa: E402
from kenchi2 import selfcheck  # noqa: E402

MODEL_ID = "kenchi2"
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
        print(f"serve.py: invalid --weights {w}: no model.safetensors/config.json there "
              f"(config={cfg}).", file=sys.stderr)
        return None
    return d


def _codec():
    """The pilot Codec: the pilot dir under the package, generated if missing."""
    from kenchi2.codec import Codec, generate_pilot_tokenizer
    pilot = Path(__file__).resolve().parent / "kenchi2" / "pilot"
    if not (pilot / "tokenizer.model").is_file():
        generate_pilot_tokenizer(pilot / "tokenizer.model")
    return Codec(pilot)
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_TEMPERATURE = 0.7
FAKE_CONTEXT = 512
_LOCK = threading.Lock()


# ------------------------------------------------------------------ fake generator (tests)

def fake_generate(codec, messages, tools):
    """Scripted generator: text echo, or a ``web_search`` tool call when tools are given."""
    last = (messages or [{}])[-1]
    role = last.get("role")
    if role == "tool":
        ids = codec.text_ids("Based on the results: I don't know.") + [codec.eos_id]
    elif role == "user" and tools:
        tool = tools[0]
        name = tool.get("name") or (tool.get("function") or {}).get("name") or "web_search"
        props = ((tool.get("parameters") or {}).get("properties") or {})
        q = codec.text_ids(str(last.get("content") or "")) or [5]
        call = {"name": name, "arguments": {k: q[0] for k in props}}
        ids = codec.text_ids(json.dumps(call, separators=(",", ":"), ensure_ascii=False)) + [codec.eos_id]
    elif role == "user":
        ids = codec.text_ids(str(last.get("content") or "")) + [codec.eos_id]
    else:
        ids = []
    return codec.parse(ids)


# ------------------------------------------------------------------ request normalisation
# Harnesses differ in how they spell the same request. Everything is brought to the one shape the codec
# renders (string content, `tools` with name/description/parameters, assistant `tool_calls`), so the model
# sees the same prompt whichever client sent it.

_TEXT_PARTS = ("text", "input_text", "output_text")


def _text_of(content):
    """Message content -> plain text: strings as they are, lists of content parts joined (text parts only),
    any other JSON value (a tool that returned an object) as compact JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, (dict, str)) for p in content) and any(
            isinstance(p, str) or p.get("type") in _TEXT_PARTS + ("image_url", "input_image", "image", "tool_result") for p in content):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif part.get("type") in _TEXT_PARTS and isinstance(part.get("text"), str):
                out.append(part["text"])
            elif part.get("type") == "tool_result":
                out.append(_text_of(part.get("content")))
        return "\n".join(x for x in out if x)
    return json.dumps(content, ensure_ascii=False)


def normalize_tools_field(req):
    """`tools` in OpenAI form, from OpenAI tools, the older `functions` field, or Anthropic-style
    `{name, description, input_schema}` entries. Non-function tool types are dropped."""
    tools = []
    for t in (req.get("tools") or []) + [{"type": "function", "function": f} for f in (req.get("functions") or [])]:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if not isinstance(fn.get("name"), str) or not fn["name"] or (t.get("type") not in (None, "function", "custom") and "function" not in t):
            continue
        params = fn.get("parameters", fn.get("input_schema"))
        one = {"name": fn["name"]}
        if fn.get("description"):
            one["description"] = fn["description"]
        if isinstance(params, dict):
            one["parameters"] = params
        tools.append({"type": "function", "function": one})
    return tools or None


def normalize_messages(messages):
    """OpenAI-style messages from the variants clients send: `developer` -> system, the older `function` role ->
    tool, `function_call` -> tool_calls, content parts -> text, object-valued tool results -> JSON text."""
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = {"developer": "system", "function": "tool", "model": "assistant", "human": "user"}.get(m.get("role"), m.get("role") or "user")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"unknown message role: {m.get('role')!r}")
        one = {"role": role, "content": _text_of(m.get("content"))}
        if role == "assistant":
            calls = list(m.get("tool_calls") or [])
            if not calls and isinstance(m.get("function_call"), dict):
                calls = [{"type": "function", "function": m["function_call"]}]
            if calls:
                one["tool_calls"] = calls
                one["content"] = None          # the model format has no text next to a call
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                one["reasoning_content"] = m["reasoning_content"]
        if role == "system" and not one["content"]:
            continue
        out.append(one)
    return out


# ------------------------------------------------------------------ backend

def _finish(backend, prompt_ids, gen_fn, max_new_tokens, hidden_fn, messages=None):
    """Robust parse (a malformed or cut-off reply never raises), optional self-check,
    OpenAI finish_reason ('length' when the cap was hit without a usable reply).
    Knowledge checker: a v2 head scores only an answer that follows a tool result (what it was fitted on). The
    verdict is reported (`kenchi_self_check`, `kenchi_self_check_p` on the message); the text is replaced only
    when the server was started with --self-check, so a caller's harness sees the model's own reply by default."""
    msg, gen, _ = generate_reply(gen_fn, backend.codec, prompt_ids, max_new_tokens, backend.max_context)
    ck = backend.checker
    if not msg.get('tool_calls') and ck is not None:
        hidden = lambda: hidden_fn(prompt_ids + backend.codec.target(clean(msg)))  # noqa: E731
        if not getattr(ck, 'v2', False):
            msg = ck.apply(msg, hidden)
        elif messages and messages[-1].get('role') == 'tool':
            said = msg.get('content')
            msg = ck.apply(msg, hidden, list(messages))
            if msg.get('kenchi_self_check') == 'abstained':
                msg = dict(msg, content=ck.meta.get('not_sure_text', "I'm not sure about this one.")
                           if getattr(backend, 'enforce_check', False) else said)
    note = msg.get('kenchi_note') or ''
    out = clean(msg)
    if msg.get('kenchi_self_check'):
        out['self_check'] = msg['kenchi_self_check']
        out['self_check_p'] = round(float(msg.get('kenchi_self_check_p', 0.0)), 4)
    out['finish_reason'] = ('tool_calls' if out.get('tool_calls') else
                            'length' if ('token cap' in note or 'cut off' in note) else 'stop')
    out['prompt_tokens'], out['completion_tokens'] = len(prompt_ids), len(gen)
    return out


def _own_turn(backend, gen_for, hidden_fn, messages, max_new_tokens, temperature, top_p):
    """The chat runner's turn for a request that declares no tools: the model is offered the server's own tools
    (calculator; web search with --own-tools calc,search), the server runs the calls and returns the final text,
    with the sources of a cited answer listed under it and the knowledge checker applied as in the chat.
    `gen_for(sampling)` -> gen_fn; sampling follows the chat's rule on the live conversation."""
    import run as R
    from kenchi2.chatsafe import display_text
    codec = backend.codec
    history = [dict(m) for m in messages]
    n0 = len(history)
    tools = R.turn_tools(backend.own_search, backend.own_calc)
    prompt_tokens = len(codec.prompt(history, tools=tools, final_assistant=True))
    gen_fn = lambda p, cap, cb: gen_for(_sampling(codec, history, temperature, top_p))(p, cap, cb)   # noqa: E731
    msg = R.run_turn(codec, backend.model, history, search=backend.own_search, max_tool_calls=2,
                     max_new_tokens=max_new_tokens, checker=backend.checker, calc=backend.own_calc,
                     gen_fn=gen_fn, hidden_fn=hidden_fn)
    text = R.capitalize_display(display_text(msg))
    src = R.turn_sources(msg.get('content') or '', history)
    if src and msg.get('kenchi_self_check') != 'abstained':        # an abstention already lists its sources
        text += '\n\nSources:\n' + '\n'.join(src)
    trace, completion_tokens = [], 0
    for m in history[n0:]:
        if m.get('role') == 'assistant':
            completion_tokens += len(codec.target(clean(m)))
            for tc in m.get('tool_calls') or []:
                f = tc.get('function') or {}
                trace.append({'name': f.get('name'), 'arguments': f.get('arguments'), 'result': None})
        elif m.get('role') == 'tool':
            for t in trace:
                if t['result'] is None:
                    t['result'] = m.get('content')
                    break
    note = msg.get('kenchi_note') or ''
    out = {'role': 'assistant', 'content': text, 'own_tools': trace,
           'finish_reason': 'length' if ('token cap' in note or 'cut off' in note) else 'stop',
           'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens}
    if msg.get('reasoning_content'):
        out['reasoning_content'] = msg['reasoning_content']
    if msg.get('kenchi_self_check'):
        out['self_check'] = msg['kenchi_self_check']
        out['self_check_p'] = round(float(msg.get('kenchi_self_check_p', 0.0)), 4)
    return out


def _sampling(codec, messages, temperature, top_p):
    """The REPL's rule: sample only a direct reply to a user message (never a turn that follows a tool result),
    with the repeat guard built from the conversation. Temperature 0 is greedy."""
    if not temperature or not messages or messages[-1].get("role") != "user":
        return None
    from kenchi2.prose_sampling import guard_for
    return codec, float(temperature), float(top_p), guard_for(codec, messages)


class TorchBackend:
    def __init__(self, weights_dir, threads=0, self_check=None):
        from kenchi2.model_torch import load_packed
        if threads:
            import torch
            torch.set_num_threads(threads)
        self.model = load_packed(Path(weights_dir).expanduser())
        # codec_for: ReasonCodec for short-trace-v1 checkpoints, the exact old
        # Codec otherwise (legacy models unchanged).
        self.codec = codec_for(Path(weights_dir).expanduser())   # the requested checkpoint's tokenizer.model
        self.max_context = int(self.model.cfg["context"])
        self.checker = selfcheck.load_for(Path(weights_dir).expanduser(), enabled=self_check)

    def complete(self, messages, tools, max_new_tokens, temperature=0.0, top_p=0.9):
        prompt_ids = self.codec.prompt(messages, tools)
        samp = _sampling(self.codec, messages, temperature, top_p)
        return _finish(self, prompt_ids,
                       lambda p, cap, cb: generate(self.model, p, cap, eos_id=self.codec.eos_id, sampling=samp, codec=self.codec),
                       max_new_tokens, lambda ids: selfcheck.hidden_torch(self.model, ids), messages)

    def own_turn(self, messages, max_new_tokens, temperature=0.0, top_p=0.9):
        gen_for = lambda samp: (lambda p, cap, cb: generate(self.model, p, cap, eos_id=self.codec.eos_id,   # noqa: E731
                                                            sampling=samp, codec=self.codec))
        return _own_turn(self, gen_for, selfcheck.hidden_torch, messages, max_new_tokens, temperature, top_p)


class MLXBackend:
    """Packed W4 on Apple Metal (about 40x faster than Torch CPU on an M2)."""
    def __init__(self, weights_dir, self_check=None):
        import run_mlx
        import mlx.core as mx
        mx.set_cache_limit(1 << 30)     # bound MLX's buffer cache: a long-running server otherwise grows to several GB
        d = Path(weights_dir).expanduser()
        self._gen = run_mlx.generate
        self.model = run_mlx.load_model(str(d / "model.safetensors"), str(d / "config.json"))
        self.codec = codec_for(d)
        self.max_context = int(self.model.cfg["context"])
        self.checker = selfcheck.load_for(d, enabled=self_check)

    def complete(self, messages, tools, max_new_tokens, temperature=0.0, top_p=0.9):
        prompt_ids = self.codec.prompt(messages, tools)
        samp = _sampling(self.codec, messages, temperature, top_p)
        return _finish(self, prompt_ids,
                       lambda p, cap, cb: self._gen(self.model, self.codec, p, max_new_tokens=cap, sampling=samp),
                       max_new_tokens, lambda ids: selfcheck.hidden_mlx(self.model, ids), messages)

    def own_turn(self, messages, max_new_tokens, temperature=0.0, top_p=0.9):
        gen_for = lambda samp: (lambda p, cap, cb: self._gen(self.model, self.codec, p, max_new_tokens=cap,   # noqa: E731
                                                             sampling=samp))
        return _own_turn(self, gen_for, selfcheck.hidden_mlx, messages, max_new_tokens, temperature, top_p)


class FakeBackend:
    def __init__(self):
        self.codec = _codec()
        self.max_context = FAKE_CONTEXT

    def complete(self, messages, tools, max_new_tokens, temperature=0.0, top_p=0.9):
        msg = fake_generate(self.codec, messages, tools)
        msg["finish_reason"] = "tool_calls" if msg.get("tool_calls") else "stop"
        msg["prompt_tokens"] = len(self.codec.prompt(messages, tools))
        msg["completion_tokens"] = 0
        return msg


# ------------------------------------------------------------------ response building

def _error(message, err_type, param=None, code=None):
    return {"error": {"message": message, "type": err_type, "param": param, "code": code}}


def _tool_calls_of(msg):
    if not msg.get("tool_calls"):
        return None
    return [{"id": "call_" + secrets.token_hex(8), "type": "function",
             "function": {"name": tc["function"]["name"],
                          "arguments": tc["function"]["arguments"]}}
            for tc in msg["tool_calls"]]


def _completion(msg, model_id):
    tool_calls = _tool_calls_of(msg)
    finish = msg.get("finish_reason", "stop")
    message = {"role": "assistant", "content": msg.get("content"), "refusal": None,
               "tool_calls": tool_calls}
    if msg.get("reasoning_content"):
        message["reasoning_content"] = msg.get("reasoning_content")
    if msg.get("self_check"):                      # knowledge-checker verdict for an answer after a tool result
        message["kenchi_self_check"] = msg["self_check"]
        message["kenchi_self_check_p"] = msg.get("self_check_p")
    if msg.get("own_tools"):                       # calls the server ran itself (request declared no tools)
        message["kenchi_own_tools"] = msg["own_tools"]
    return {
        "id": "chatcmpl-" + secrets.token_hex(12),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": msg.get("prompt_tokens", 0),
                  "completion_tokens": msg.get("completion_tokens", 0),
                  "total_tokens": msg.get("prompt_tokens", 0) + msg.get("completion_tokens", 0)},
    }


def _stream_chunks(cid, created, model_id, msg):
    out = []
    tool_calls = _tool_calls_of(msg)
    deltas = []
    if msg.get("reasoning_content"):
        deltas.append({"reasoning_content": msg["reasoning_content"]})
    if msg.get("content"):
        deltas.append({"content": msg["content"]})
    if tool_calls:
        deltas.append({"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                        "function": {"name": tc["function"]["name"],
                                                      "arguments": tc["function"]["arguments"]}}
                                      for i, tc in enumerate(tool_calls)]})
    if not deltas:
        deltas = [{}]
    deltas[0] = {"role": "assistant", **deltas[0]}
    for delta in deltas:
        out.append(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n")
    out.append(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': msg.get('finish_reason', 'stop')}]})}\n\n")
    out.append("data: [DONE]\n\n")
    return out


# ------------------------------------------------------------------ HTTP server

class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "created": int(time.time()),
                 "owned_by": "kenchi2"}]})
        else:
            self._json(404, _error(f"The requested path was not found: {self.path}",
                                   "invalid_request_error"))

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._json(404, _error(f"The requested path was not found: {self.path}",
                                   "invalid_request_error"))
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            req = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._json(400, _error("The request body is not valid JSON.", "invalid_request_error"))
            return
        if not isinstance(req, dict) or not req.get("messages"):
            self._json(400, _error("messages is a required field.", "invalid_request_error",
                                   param="messages"))
            return
        with _LOCK:                                    # one request at a time
            self._chat_completions(req)

    def _chat_completions(self, req):
        backend = self.server.backend
        model_id = req.get("model") or MODEL_ID
        try:
            messages = normalize_messages(req["messages"])
            tools = normalize_tools_field(req)
        except (ValueError, TypeError, AttributeError) as e:
            self._json(400, _error(f"Invalid request: {e}", "invalid_request_error", param="messages"))
            return
        if req.get("tool_choice") == "none" or req.get("function_call") == "none":
            tools = None
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or DEFAULT_MAX_NEW_TOKENS
        try:
            max_new = int(max_tokens)
        except (TypeError, ValueError):
            max_new = DEFAULT_MAX_NEW_TOKENS
        try:                       # no temperature given: the REPL's default; 0 is greedy
            temperature = DEFAULT_TEMPERATURE if req.get("temperature") is None else max(0.0, min(2.0, float(req["temperature"])))
            top_p = 0.9 if req.get("top_p") is None else float(req["top_p"])
            top_p = top_p if 0 < top_p <= 1 else 0.9
        except (TypeError, ValueError):
            temperature, top_p = DEFAULT_TEMPERATURE, 0.9
        # No tools declared: the chat runner's turn with the server's own tools (see --own-tools). A conversation
        # that already carries tool traffic belongs to a caller's harness and is left alone.
        own = (tools is None and hasattr(backend, "own_turn")
               and (getattr(backend, "own_calc", False) or getattr(backend, "own_search", None) is not None)
               and req.get("tool_choice") != "none" and req.get("function_call") != "none"
               and not any(m.get("role") == "tool" or m.get("tool_calls") for m in messages))
        try:
            prompt_ids = backend.codec.prompt(messages, tools)
        except (ValueError, TypeError, KeyError) as e:
            self._json(400, _error(f"Invalid request: {e}", "invalid_request_error", param="messages"))
            return
        limit = backend.max_context - max_new
        if len(prompt_ids) > limit:
            self._json(400, _error(
                f"This model's maximum context length is {backend.max_context} tokens. "
                f"Your prompt is {len(prompt_ids)} tokens long; with max_tokens={max_new} the "
                f"allowed maximum is {limit} tokens. Reduce the prompt or lower max_tokens.",
                "invalid_request_error", param="messages", code="context_length_exceeded"))
            return
        msg = (backend.own_turn(messages, max_new, temperature, top_p) if own
               else backend.complete(messages, tools, max_new, temperature, top_p))
        legacy = bool(req.get("functions")) and not req.get("tools")
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for line in _stream_chunks("chatcmpl-" + secrets.token_hex(12), int(time.time()), model_id, msg):
                self.wfile.write(line.encode())
            self.wfile.flush()
            return
        body = _completion(msg, model_id)
        if legacy and body["choices"][0]["message"].get("tool_calls"):     # the older `functions` API answers with function_call
            m = body["choices"][0]["message"]
            m["function_call"] = m.pop("tool_calls")[0]["function"]
            body["choices"][0]["finish_reason"] = "function_call"
        self._json(200, body)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, backend):
        super().__init__(addr, _Handler)
        self.backend = backend


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kenchi 2 OpenAI-compatible server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "torch", "fake"],
                    help="auto: MLX when available (Apple Silicon), else Torch")
    ap.add_argument("--weights", default=None,
                    help="packed checkpoint directory or model.safetensors file "
                         f"(default: {DEFAULT_WEIGHTS})")
    ap.add_argument("--config", default=None, help="config JSON next to --weights")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for the torch backend")
    ap.add_argument("--no-self-check", action="store_true",
                    help="disable the detached honesty head even when the export enables it")
    ap.add_argument("--self-check", action="store_true",
                    help="replace an answer the knowledge checker scores below its threshold with its not-sure "
                         "text (default: the reply is left as is and the verdict is reported on the message)")
    ap.add_argument("--own-tools", default="none", choices=["none", "calc", "search", "calc,search"],
                    help="opt-in: tools the server runs itself for a request that declares none (the chat's "
                         "calculator and live Wikipedia search). Default none: the server only runs the model.")
    args = ap.parse_args(argv)
    if args.backend == "auto":
        try:
            import mlx.core  # noqa: F401
            from kenchi2.model_mlx import require_master_runtime  # noqa: F401
            args.backend = "mlx"
        except Exception:  # noqa: BLE001
            args.backend = "torch"


    if args.backend != "fake":
        weights_dir = resolve_weights_dir(args.weights, args.config)
        if weights_dir is None:
            return 1
    else:
        weights_dir = None
    sc = False if args.no_self_check else (True if args.self_check else None)
    if args.backend == "fake":
        backend = FakeBackend()
    elif args.backend == "mlx":
        backend = MLXBackend(weights_dir, self_check=sc)
    else:
        backend = TorchBackend(weights_dir, threads=args.threads, self_check=sc)
    backend.enforce_check = bool(args.self_check)
    own = set() if args.own_tools == "none" else set(args.own_tools.split(","))
    backend.own_calc = "calc" in own
    backend.own_search = None
    if "search" in own:
        import run as R
        backend.own_search = R.load_search_fn("wikipedia")
    server = _Server((args.host, args.port), backend)
    print(f"Kenchi 2 server (backend={args.backend}) listening on "
          f"http://{server.server_address[0]}:{server.server_address[1]}/v1/chat/completions",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
