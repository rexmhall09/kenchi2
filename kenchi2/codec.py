"""Ordinary application I/O for Kenchi 2 (Phase 0 build).

`Codec(path)` is the I/O layer over the tiny pilot SentencePiece tokenizer.
The tokenizer file must already exist (generate one with
`generate_pilot_tokenizer`); `Codec` raises otherwise.

Renderer (shared by `prompt` and `target`):

- `prompt(messages, tools=None, final_assistant=True)` = `[BOS]` + (the
  `<|tools|>` control when tools are given, then their concise JSON) + the
  rendered messages + (the final assistant role control).
- Non-assistant messages render as `[role_id] + text_ids(content) + [EOS]`.
- Prior assistant messages render as `[role_id("assistant")] + target`, so
  `prompt([u, a]) == prompt([u]) + target(a)`.
- `target(message)` = the raw text (the compact form
  `{"name": ..., "arguments": {...}}` for tool calls) plus EOS, without the
  assistant lead.

Token ids: `bos_id`, `eos_id` from the trainer (2, 2 here); `role_id(role)`
and `tools_id()` are looked up dynamically from the processor. Control
symbols: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>`, `<|tools|>`,
`<|tool_call|>`, `<|tool_result|>`, `<|end|>` (`CONTROL_SYMBOLS`); literal
markers typed in arbitrary text encode as byte pieces, never as the controls.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import sentencepiece as spm

PILOT_VOCAB_SIZE = 1024
PILOT_MODEL_NAME = "tokenizer.model"
PILOT_SEED = 20261127

CONTROL_SYMBOLS = (
    "<|system|>",       # role control: system
    "<|user|>",         # role control: user
    "<|assistant|>",    # role control: assistant
    "<|tool|>",         # role control: tool results
    "<|tools|>",        # tools header marker in the prompt
    "<|tool_call|>",    # reserved by the model author
    "<|tool_result|>",  # reserved by the model author
    "<|end|>",          # end-of-turn control
)
TOOLS_MARKER = CONTROL_SYMBOLS[4]

MARKERS = {
    "system": CONTROL_SYMBOLS[0],
    "user": CONTROL_SYMBOLS[1],
    "assistant": CONTROL_SYMBOLS[2],
    "tool": CONTROL_SYMBOLS[3],
    "tool_call": CONTROL_SYMBOLS[5],
    "tool_result": CONTROL_SYMBOLS[6],
    "end": CONTROL_SYMBOLS[7],
}


def json_schema_render(schema: Any, sort_keys: bool = True, **kwargs: Any) -> str:
    """Deterministic, concise JSON text: sorted keys, compact separators."""
    kwargs.setdefault("ensure_ascii", False)
    return json.dumps(schema, sort_keys=sort_keys, separators=(",", ":"), **kwargs)


def normalize_tools(tools: Any) -> List[Dict[str, Any]]:
    """OpenAI-style tools -> plain `{"name", "description", "parameters"}` dicts
    for rendering."""
    out: List[Dict[str, Any]] = []
    for t in tools or []:
        if not isinstance(t, dict):
            raise ValueError(f"tool must be a dict, got {type(t).__name__}")
        if isinstance(t.get("function"), dict):
            t = t["function"]
        if not t.get("name"):
            raise ValueError("tool without a name")
        out.append({k: t[k] for k in ("name", "description", "parameters") if k in t})
    return out


def tools_text(tools: Any) -> str:
    """The shared tools header: `Tools:` followed by each tool's concise JSON."""
    ts = normalize_tools(tools)
    if not ts:
        return ""
    return "Tools:" + ";".join(json_schema_render(t) for t in ts)


def compact_tool_call(call: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
    """The raw compact form used on the wire: `{"name": ..., "arguments": {...}}`.

    Malformed arguments raise instead of silently becoming `{}`."""
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name", str(call.get("name", "")))
    args = fn.get("arguments", fn.get("parameters", {}))
    if isinstance(args, str):
        if not args.strip():
            args = {}
        else:
            try:
                args = json.loads(args)
            except ValueError as e:
                raise ValueError(f"malformed tool arguments: {e}") from e
    if not isinstance(args, dict):
        raise ValueError(f"tool arguments must be a JSON object, got {type(args).__name__}")
    return {"name": name, "arguments": args}


def generate_pilot_corpus(seed: int = PILOT_SEED, n: int = 400) -> str:
    """A small, deterministic pilot corpus for the tokenizer trainer."""
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "kappa", "lambda", "omega", "theta",
             "invoice", "ship", "pack", "checked", "dispatch", "overnight"]
    lines: List[str] = []
    for i in range(n):
        kind = rng.randrange(6)
        if kind == 0:
            lines.append(" ".join(rng.sample(words, rng.randint(4, 10))) + ".")
            lines.append("The quick brown fox jumps over the lazy dog. Pack the boxes carefully, "
                         "then ship them by overnight express. Check the label twice.")
        elif kind == 1:
            lines.append('{"name": "web_search", "arguments": {"query": "Kenchi 2"}}')
            lines.append('{"name": "calculator", "arguments": {"expression": "2 + 2"}}')
            lines.append('{"name": "read_file", "arguments": {"path": "notes.txt", "offset": 1, "limit": 10}}')
            lines.append('{"name": "write_file", "arguments": {"path": "a.txt", "content": "hello"}}')
            lines.append('{"name": "web_search", "arguments": {"query": "invoice 1842"}}')
        elif kind == 2:
            lines.append("A note about Kenchi 2: it is a small language model made by Rex Hall (rexmhall09).")
            lines.append("facts and figures, dates like 2026-11-28 and 12.50 USD, IDs such as 42 and 7")
        elif kind == 3:
            lines.append("Do the job now. Check the result. If it fails, try again once, then report.")
            lines.append("I don't know the answer yet, but here is what I found in the file.")
        elif kind == 4:
            lines.append("invoice number 1842 total 12.50 USD due 2026-11-28 status open")
            lines.append("user asked about the flight: departure 2026-12-01, arrival 2026-12-02")
        else:
            lines.append("[" + str(i) + "] " + " ".join(rng.sample(words, 5)) + "\n"
                         "[" + str(i + 1) + "] " + " ".join(rng.sample(words, 5)))
    return "\n".join(lines) + "\n"


def generate_pilot_tokenizer(model_file: Any, vocab_size: int = PILOT_VOCAB_SIZE,
                             seed: int = PILOT_SEED):
    """Train the 1024-piece pilot BPE tokenizer, cached at `model_file`.

    `byte_fallback` is on, so unknown characters (including literal role
    markers typed in text) encode as byte pieces rather than controls."""
    model_file = Path(model_file).expanduser()
    model_file.parent.mkdir(parents=True, exist_ok=True)
    corpus = model_file.with_name(model_file.stem + ".corpus.txt")
    corpus.write_text(generate_pilot_corpus(seed=seed), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(model_file.with_suffix("")),
        vocab_size=int(vocab_size),
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        hard_vocab_limit=False,
        add_dummy_prefix=False,
        control_symbols=list(CONTROL_SYMBOLS),
        pad_id=3,
    )
    return model_file


class Codec:
    """Tokenize and parse for Kenchi 2. `Codec(path)`: a pilot dir or model file.

    The tokenizer file must already exist; `Codec` raises otherwise."""

    MARKERS = MARKERS

    def __init__(self, path: Any = None):
        if path is not None:
            p = Path(path).expanduser()
        else:
            p = Path(__file__).resolve().parent
        self.model_file = p if p.is_file() else p / PILOT_MODEL_NAME
        if not self.model_file.is_file():
            raise FileNotFoundError(
                f"tokenizer not found: {self.model_file} (generate one with "
                "generate_pilot_tokenizer)")
        self.sp = spm.SentencePieceProcessor(model_file=str(self.model_file))
        # Typed-redaction tokenizers need their text convention at encode/decode time;
        # auto-detected (piece 14 = <|redacted|>), off for older tokenizers.
        from .textconv import maybe_wrap
        self.sp = maybe_wrap(self.sp)

        # Special ids from the trainer (unk 0, bos 1, eos 2, pad 3).
        self.unk_id = int(self.sp.unk_id())
        self.bos_id = int(self.sp.bos_id())
        self.eos_id = int(self.sp.eos_id())
        self.pad_id = int(self.sp.pad_id())
        self.control_symbols = CONTROL_SYMBOLS

    # ---------------------------------------------------------- token ids

    def text_ids(self, text: str) -> List[int]:
        """Arbitrary text -> ids via the SentencePiece model."""
        if not text:
            return []
        return [int(t) for t in self.sp.encode(text, out_type=int)]

    def _control_id(self, symbol: str) -> int:
        pid = int(self.sp.piece_to_id(symbol))
        if pid <= 0 or not self.sp.is_control(pid):
            raise ValueError(f"{symbol!r} is missing or not a control in the tokenizer")
        return pid

    def role_id(self, role: str = "user") -> int:
        """The control id of `role`'s marker, looked up in the processor now.

        Strict: a missing or non-control marker raises."""
        marker = self.MARKERS.get(role)
        if marker is None:
            raise ValueError(f"unknown role {role!r}")
        return self._control_id(marker)

    def tools_id(self) -> int:
        """The `<|tools|>` control id, looked up now."""
        return self._control_id(TOOLS_MARKER)

    def role_ids(self) -> Dict[str, int]:
        """`{role: id}` for every role, looked up dynamically."""
        return {role: self.role_id(role) for role in self.MARKERS}

    # ---------------------------------------------------------- render

    def _render_message(self, message: Dict[str, Any]) -> List[int]:
        """One message -> ids. Assistant messages render as their target."""
        if str(message.get("role") or "user") == "assistant":
            return [self.role_id('assistant')] + self.target(message)
        ids = [self.role_id(message.get("role") or "user")]
        content = message.get("content")
        if isinstance(content, str) and content:
            ids += self.text_ids(content)
        return ids + [self.eos_id]

    def prompt(self, messages: List[Dict[str, Any]], tools: Any = None,
               final_assistant: bool = True) -> List[int]:
        """Messages (+ tools) -> ids the model is prompted with: BOS, the tools
        control and tools, the messages, then the final assistant role."""
        ids: List[int] = [self.bos_id]
        if tools:
            ids.append(self.tools_id())
            ids += self.text_ids(tools_text(tools))
        for m in messages or []:
            ids += self._render_message(m)
        if final_assistant and not (messages
                                    and str(messages[-1].get("role") or "user") == "assistant"):
            ids.append(self.role_id("assistant"))
        return ids

    def target(self, message: Dict[str, Any]) -> List[int]:
        """One assistant message -> its training target: the raw text (the
        compact JSON form for tool calls) plus EOS, without the assistant lead."""
        ids: List[int] = []
        content = message.get("content")
        if isinstance(content, str) and content:
            ids += self.text_ids(content)
        for i, call in enumerate(message.get("tool_calls") or []):
            ids += self.text_ids(json_schema_render(compact_tool_call(call, i)))
        return ids + [self.eos_id]

    # ---------------------------------------------------------- parse

    def parse(self, ids: Any) -> Dict[str, Any]:
        """Generated ids -> an OpenAI-style assistant message.

        Rejects a generated id stream that starts with a non-assistant
        control or carries interior controls."""
        ids = [int(t) for t in (ids or [])]
        controls = set(self.role_ids().values()) | {self.tools_id()}
        while ids and ids[-1] == self.eos_id:
            ids.pop()
        if ids and ids[0] in controls:
            if ids[0] != self.role_id("assistant"):
                raise ValueError("generated ids start with a non-assistant control")
            ids = ids[1:]
        for t in ids:
            if t in controls:
                raise ValueError(f"interior control in generated ids: {t}")
        text = self.sp.decode_ids(ids) if ids else ""
        return self._message_from_text(text)

    def _message_from_text(self, text: str) -> Dict[str, Any]:
        text = (text or "").strip()
        obj = None
        if text:
            try:
                obj = json.loads(text)
            except ValueError:
                obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) \
                and ("arguments" in obj or "parameters" in obj):
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                if not args.strip():
                    args = {}
                else:
                    try:
                        args = json.loads(args)
                    except ValueError as e:
                        raise ValueError(f"malformed tool arguments: {e}") from e
            if not isinstance(args, dict):
                raise ValueError(f"tool arguments must be a JSON object, got {type(args).__name__}")
            return {"role": "assistant", "content": None,
                    "tool_calls": [{"id": "call_0", "type": "function",
                                    "function": {"name": obj["name"],
                                                 "arguments": json_schema_render(args)}}]}
        return {"role": "assistant", "content": text}
