"""Real localhost HTTP tests for serve.py.

Start the real server on a free port with ``--backend fake`` and drive it with
``urllib.request``.  No model is loaded and no network is used.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = None


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _start_server(port):
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "serve.py"), "--backend", "fake",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("serve.py did not come up on port " + str(port))


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    proc = _start_server(port)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _post(server, path, payload, timeout=30):
    req = urllib.request.Request(server + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def _get(server, path):
    with urllib.request.urlopen(server + path, timeout=10) as r:
        return r.status, json.loads(r.read().decode())


def test_health_and_models(server):
    status, body = _get(server, "/health")
    assert status == 200 and body == {"status": "ok"}
    status, body = _get(server, "/v1/models")
    assert status == 200 and body["object"] == "list" and body["data"][0]["id"] == "kenchi2"


def test_chat_text(server):
    status, body = _post(server, "/v1/chat/completions",
                         {"messages": [{"role": "user", "content": "hello"}]})
    assert status == 200
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"]
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_tools_are_caller_owned(server):
    # The server returns the tool call; it never runs it.
    tool = {"type": "function", "function": {
        "name": "web_search", "description": "Search",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                        "required": ["query"]}}}
    status, body = _post(server, "/v1/chat/completions",
                         {"messages": [{"role": "user", "content": "kenchi2"}], "tools": [tool]})
    assert status == 200
    calls = body["choices"][0]["message"]["tool_calls"]
    assert calls and calls[0]["function"]["name"] == "web_search"
    assert calls[0]["id"]


def test_tool_result_roundtrip(server):
    status, body = _post(server, "/v1/chat/completions", {"messages": [
        {"role": "user", "content": "kenchi2"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "web_search", "arguments": '{"query": "kenchi2"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"results": []}'},
    ]})
    assert status == 200 and body["choices"][0]["message"]["content"]


def test_invalid_body_is_400(server):
    req = urllib.request.Request(server + "/v1/chat/completions", data=b"{not json",
                                 headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=10)
    assert ei.value.code == 400
    assert "error" in json.loads(ei.value.read().decode())
    req = urllib.request.Request(server + "/v1/chat/completions", data=b"{}",
                                 headers={"Content-Type": "application/json"}, method="POST")
    with pytest.raises(urllib.error.HTTPError) as ei:
        urllib.request.urlopen(req, timeout=10)
    assert ei.value.code == 400


def test_stream_sse(server):
    req = urllib.request.Request(server + "/v1/chat/completions",
                                 data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                                   "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    lines = []
    with urllib.request.urlopen(req, timeout=30) as r:
        for raw in r:
            l = raw.decode().strip()
            if l:
                lines.append(l)
    assert lines and lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[len("data: "):]) for l in lines[:-1] if l.startswith("data: {")]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert any(c["choices"][0]["delta"].get("content") for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
