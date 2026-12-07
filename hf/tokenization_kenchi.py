# Kenchi 2 tokenizer for the Hugging Face adapter (kenchi2-hf).
#
# Standalone: it vendors the exact frozen `Codec` definitions below (no repo
# imports, no `sys.path` edits), so `AutoTokenizer.from_pretrained(...,
# trust_remote_code=True)` works in an isolated copy of the HF folder.
# The `Kenchi2Tokenizer` wrapper delegates `prompt`/`target`/`parse` to the
# vendored `Codec` (`tokenizer.eos_token_id` is `codec.eos_id`).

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


# ---- typed-redaction text convention (standalone copy of kenchi2/textconv.py) ----

import os as _os
import re as _re

MARKER_PIECE = '<|redacted|>'
MARKER_ID = 14
FIRST_FREE = 537
OPENERS = '\n([{“‘'
_OPEN_RE = _re.compile('(\n+|[' + _re.escape(OPENERS[1:]) + '])')
_DEC_RE = _re.compile('(\n+|[' + _re.escape(OPENERS[1:]) + ']) ')
PUA_RE = _re.compile('[\\ue000-\\uf8ff]')


def wrap(s: str) -> str:
    return ' ' + _OPEN_RE.sub(r'\1 ', s)


def unwrap(s: str) -> str:
    if s.startswith(' '):
        s = s[1:]
    return _DEC_RE.sub(r'\1', s)


def is_typed(sp) -> bool:
    try:
        return len(sp) > FIRST_FREE and sp.id_to_piece(MARKER_ID) == MARKER_PIECE
    except Exception:  # noqa: BLE001
        return False


class TextWrappedSP:
    """SentencePiece proxy applying the typed text convention to encode/decode."""

    def __init__(self, sp):
        self._sp = sp

    def __getattr__(self, k):
        return getattr(self._sp, k)

    def __len__(self):
        return len(self._sp)

    def encode(self, text, out_type=int, **kw):
        if out_type is not int:
            raise ValueError('wrapped encode supports out_type=int only')
        return self._sp.encode(wrap(PUA_RE.sub('�', text)), out_type=int)

    def decode_ids(self, ids):
        return unwrap(self._sp.decode([int(i) for i in ids if int(i) >= FIRST_FREE]))

    decode = decode_ids


def maybe_wrap(sp, enabled=None):
    """enabled=None: auto (typed tokenizer detected, unless KENCHI_TEXT_WRAPPER=0)."""
    if isinstance(sp, TextWrappedSP):
        return sp
    if enabled is None:
        enabled = _os.environ.get('KENCHI_TEXT_WRAPPER', '1') != '0' and is_typed(sp)
    return TextWrappedSP(sp) if enabled else sp


class Codec:
    """Tokenize and parse for Kenchi 2. `Codec(path)`: a pilot dir or model file.

    The tokenizer file must already exist; `Codec` raises otherwise."""

    MARKERS = MARKERS

    def __init__(self, path: Any = None):
        p = Path(path).expanduser() if path is not None \
            else Path(__file__).resolve().parent / PILOT_MODEL_NAME
        self.model_file = p if p.is_file() else p / PILOT_MODEL_NAME
        if not self.model_file.is_file():
            raise FileNotFoundError(
                f"tokenizer not found: {self.model_file} (generate one with "
                "generate_pilot_tokenizer)")
        self.sp = maybe_wrap(spm.SentencePieceProcessor(model_file=str(self.model_file)))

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


# ------------------------------------------------------------------ wrapper

# ---- lenient reply parsing (standalone copy of kenchi2/chatsafe.py) ----
def _controls(codec) -> set:
    ids = set()
    for attr in ('bos_id', 'eos_id', 'pad_id', 'unk_id'):
        v = getattr(codec, attr, None)
        if v is not None:
            ids.add(int(v))
    try:
        ids |= {int(v) for v in codec.role_ids().values()}
        ids.add(int(codec.tools_id()))
    except Exception:  # noqa: BLE001
        pass
    return ids


def _reason_ids(codec):
    try:
        return int(codec.reason_start_id()), int(codec.reason_end_id())
    except Exception:  # noqa: BLE001
        return None, None


def _text_message(codec, ids: list) -> Dict[str, Any]:
    text = codec.sp.decode_ids(ids) if ids else ''
    try:
        return codec._message_from_text(text)
    except ValueError:
        return {'role': 'assistant', 'content': (text or '').strip()}


def repair(codec, ids, error=None) -> Dict[str, Any]:
    ids = [int(t) for t in (ids or [])]
    eos = getattr(codec, 'eos_id', None)
    while ids and ids[-1] == eos:
        ids.pop()
    try:
        if ids and ids[0] == codec.role_id('assistant'):
            ids = ids[1:]
    except Exception:  # noqa: BLE001
        pass
    rs, re_ = _reason_ids(codec)
    controls = _controls(codec)
    trace: list = []
    body = ids
    note = f'repaired malformed reply ({error})' if error else 'repaired malformed reply'
    if rs is not None and ids and ids[0] == rs:
        rest = ids[1:]
        if re_ in rest:
            j = rest.index(re_)
            trace, body = rest[:j], rest[j + 1:]
        else:
            trace, body = rest, []
            note = 'cut off inside the reasoning block'
    drop = controls | ({rs, re_} if rs is not None else set())
    trace = [t for t in trace if t not in drop]
    body = [t for t in body if t not in drop]
    msg = _text_message(codec, body)
    if trace:
        msg['reasoning_content'] = codec.sp.decode_ids(trace)
    msg['kenchi_note'] = note
    return msg



from transformers import PreTrainedTokenizer


class Kenchi2Tokenizer(PreTrainedTokenizer):
    """Standalone HF tokenizer delegating the renderer to the vendored `Codec`."""

    vocab_files_names = {"model_file": "tokenizer.model"}
    model_input_names = ["input_ids"]

    def __init__(self, model_file=None, **kwargs):
        if model_file is None:
            model_file = Path(__file__).with_name("tokenizer.model")
        if not Path(model_file).is_file():
            raise FileNotFoundError(f"tokenizer not found: {model_file}")
        self._codec = Codec(model_file)
        # The checkpoint's config.json decides the wire format (like the native codec_for):
        # short-trace-v1 exports need the reasoning codec even under this class name.
        cfg_file = Path(model_file).with_name("config.json")
        if cfg_file.is_file():
            fmt = json.loads(cfg_file.read_text()).get("kenchi_reasoning_format")
            if fmt == "short-trace-v1":
                self._codec = _ReasonCodec(model_file)
            elif fmt is not None:
                raise ValueError(f"unknown kenchi_reasoning_format: {fmt!r}")
        super().__init__(**kwargs)

    @property
    def codec(self):
        return self._codec

    @property
    def model_file(self):
        return self._codec.model_file

    # ids
    @property
    def vocab_size(self) -> int:
        return int(self._codec.sp.get_piece_size())

    def get_vocab(self):
        return {self._codec.sp.id_to_piece(i): i for i in range(self.vocab_size)}

    def __len__(self) -> int:
        return self.vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._codec.eos_id

    @property
    def bos_token_id(self) -> int:
        return self._codec.bos_id

    @property
    def pad_token_id(self) -> int:
        return self._codec.pad_id

    @property
    def unk_token_id(self) -> int:
        return self._codec.unk_id

    @property
    def control_symbols(self):
        return self._codec.control_symbols

    def role_ids(self):
        return self._codec.role_ids()

    def tools_id(self) -> int:
        return self._codec.tools_id()

    # runners API
    def prompt(self, messages, tools=None, final_assistant=True):
        return self._codec.prompt(messages, tools=tools, final_assistant=final_assistant)

    def target(self, message):
        return self._codec.target(message)

    def parse(self, generated_ids):
        return self._codec.parse(generated_ids)

    def parse_lenient(self, generated_ids):
        """Never raises: repairs a cut-off reasoning block or malformed reply (see repair())."""
        try:
            return self._codec.parse(generated_ids)
        except ValueError as e:
            return repair(self._codec, generated_ids, e)

    def text_ids(self, text):
        return self._codec.text_ids(text)

    def encode(self, text, add_special_tokens=True, **kwargs):
        """Plain text -> ids, with BOS first by default (a document starts with BOS, id 1).
        `add_special_tokens=False` or `text_ids(text)` gives the bare text ids."""
        ids = self._codec.text_ids(text)
        return self.build_inputs_with_special_tokens(ids) if add_special_tokens else ids

    # `tok(text)` and `tok.encode(text)` prepend BOS, as the model expects at the start of a document.
    # Chat prompts are built by `prompt` / `apply_chat_template`, which add BOS themselves and are unaffected.
    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        ids = [self.bos_token_id] + list(token_ids_0)
        return ids if token_ids_1 is None else ids + list(token_ids_1)

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        if already_has_special_tokens:
            return [1 if t == self.bos_token_id else 0 for t in token_ids_0 + (token_ids_1 or [])]
        return [1] + [0] * len(token_ids_0) + ([0] * len(token_ids_1) if token_ids_1 is not None else [])

    def decode(self, ids, **kwargs):
        if hasattr(ids, 'tolist'): ids = ids.tolist()          # a tensor or array
        if isinstance(ids, int): ids = [ids]
        return self._codec.sp.decode_ids([int(t) for t in (ids or [])])

    def _tokenize(self, text):
        return [self._codec.sp.id_to_piece(t) for t in self._codec.text_ids(text)]

    def convert_tokens_to_ids(self, tokens):
        return [int(self._codec.sp.piece_to_id(t)) for t in (tokens or [])]

    def convert_ids_to_tokens(self, ids):
        return [self._codec.sp.id_to_piece(int(i)) for i in (ids or [])]

    def save_vocabulary(self, save_directory, filename_prefix=None):
        dest = Path(save_directory) / ((filename_prefix or "") + "tokenizer.model")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self._codec.model_file.read_bytes())
        return (str(dest),)

    def _wire_text(self, conversation, tools=None, final_assistant=False) -> str:
        """Inspectable wire text: control markers + content (NOT plain text).

        Uses the same controls `apply_chat_template` encodes; literal
        occurrences of those markers inside message text are data and are not
        the controls."""
        codec = self._codec
        lines = []
        if tools:
            lines.append("<|tools|>" + tools_text(tools))
        for m in conversation or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            lines.append(codec.MARKERS.get(role, codec.MARKERS["user"]))
            if role == "assistant":
                trace = m.get("reasoning_content")
                if isinstance(trace, str) and trace:
                    lines.append(REASON_START_MARKER + trace + REASON_END_MARKER)
            content = m.get("content")
            if isinstance(content, str) and content:
                lines.append(content)
            for call in m.get("tool_calls") or []:
                lines.append(json.dumps(compact_tool_call(call), sort_keys=True,
                                         separators=(",", ":")))
        if final_assistant:
            lines.append(codec.MARKERS["assistant"])
        return "\n".join(lines)

    def apply_chat_template(self, conversation, tools=None, tokenize=True,
                            add_generation_prompt=False, return_tensors=None, **kwargs):
        """Apply the Kenchi 2 wire to `conversation` (OpenAI-style messages).

        - `tokenize=True` -> the exact native codec ids
          (`self._codec.prompt(conversation, tools, final_assistant=...)`);
          `return_tensors="pt"` -> `torch.tensor` of shape `[1, T]`.
        - `tokenize=False` -> the inspectable wire text (`_wire_text`).
        - `add_generation_prompt` appends the final assistant role.
        Unsupported combinations raise instead of silently truncating."""
        unsupported = sorted(kwargs)
        if unsupported:
            raise ValueError(f"unsupported apply_chat_template options: {unsupported}")
        if return_tensors is not None and not tokenize:
            raise ValueError("return_tensors requires tokenize=True")
        if return_tensors not in (None, "pt"):
            raise ValueError(f"unsupported return_tensors: {return_tensors!r} (only 'pt')")
        final = bool(add_generation_prompt)
        ids = self._codec.prompt(conversation, tools=tools, final_assistant=final)
        if tokenize:
            if return_tensors == "pt":
                import torch
                return torch.tensor([ids], dtype=torch.long)
            return ids
        return self._wire_text(conversation, tools=tools, final_assistant=final)


# ------------------------------------------------------------------ reason wire

REASON_FORMAT = "short-trace-v1"
REASON_START_MARKER = "<|reason_start|>"
REASON_END_MARKER = "<|reason_end|>"


class _ReasonCodec(Codec):
    """Vendored native `ReasonCodec` semantics (short-trace-v1, no repo imports).

    `target` = [START] + trace_ids + [END] + old content/compact call + EOS;
    `parse` returns the trace in ``reasoning_content`` (only when present) and
    rejects unbalanced/repeated/nested/empty blocks and interior controls,
    including BOS/EOS/PAD/UNK.  Prior assistant messages in `prompt` render as
    [assistant] + target (native `Codec._render_message` semantics)."""

    def reason_start_id(self) -> int:
        return int(self.sp.piece_to_id(REASON_START_MARKER))

    def reason_end_id(self) -> int:
        return int(self.sp.piece_to_id(REASON_END_MARKER))

    def target(self, message):
        ids: List[int] = []
        trace = message.get("reasoning_content")
        if isinstance(trace, str) and trace:
            ids += [self.reason_start_id()] + self.text_ids(trace) + [self.reason_end_id()]
        return ids + super().target(message)

    def parse(self, ids):
        ids = [int(t) for t in (ids or [])]
        while ids and ids[-1] == int(self.sp.eos_id()):
            ids.pop()
        controls = set(self.role_ids().values()) | {
            self.reason_start_id(), self.reason_end_id(), self.tools_id(),
            self.bos_id, self.eos_id, self.pad_id, self.unk_id}
        if ids and ids[0] == self.role_id("assistant"):
            ids = ids[1:]
        trace: List[int] = []
        if ids and ids[0] == self.reason_start_id():
            rest = ids[1:]
            if self.reason_start_id() in rest:
                raise ValueError("nested reason trace")
            if self.reason_end_id() not in rest:
                raise ValueError("unbalanced reason trace: missing <|reason_end|>")
            j = rest.index(self.reason_end_id())
            trace, ids = rest[:j], rest[j + 1:]
            if not trace:
                raise ValueError("empty reason trace")
        if self.reason_start_id() in ids or self.reason_end_id() in ids:
            raise ValueError("repeated reason markers")
        for t in trace:
            if t in controls:
                raise ValueError("interior control in reason trace")
        for t in ids:
            if t in controls:
                raise ValueError(f"interior control in generated ids: {t}")
        msg = super().parse(ids)
        if trace:
            msg["reasoning_content"] = self.sp.decode_ids(trace)
        return msg


class Kenchi2ReasonTokenizer(Kenchi2Tokenizer):
    """The standalone reason-wire tokenizer; delegates the renderer to the
    vendored native `_ReasonCodec` (`prompt`/`target`/`parse` included)."""

    def __init__(self, model_file=None, **kwargs):
        super().__init__(model_file=model_file, **kwargs)
        self._codec = _ReasonCodec(self._codec.model_file)

    def reason_start_id(self) -> int:
        return self._codec.reason_start_id()

    def reason_end_id(self) -> int:
        return self._codec.reason_end_id()

    def target(self, message):
        return self._codec.target(message)

    def parse(self, generated_ids):
        return self._codec.parse(generated_ids)


def load_kenchi2_tokenizer(directory=None):
    """Standalone dispatch on the local tokenizer config (never repo code).

    Reads `tokenizer_config.json`, then `config.json`, in the directory; if
    `kenchi_reasoning_format == "short-trace-v1"` it returns
    `Kenchi2ReasonTokenizer`, otherwise `Kenchi2Tokenizer`."""
    d = Path(directory) if directory is not None else Path(__file__).resolve().parent
    cfg: Dict[str, Any] = {}
    for name in ("tokenizer_config.json", "config.json"):
        f = d / name
        if f.is_file():
            try:
                cfg = json.loads(f.read_text())
            except ValueError:
                cfg = {}
            if cfg:
                break
    if cfg.get("kenchi_reasoning_format") == REASON_FORMAT:
        return Kenchi2ReasonTokenizer(model_file=d / "tokenizer.model")
    return Kenchi2Tokenizer(model_file=d / "tokenizer.model")
