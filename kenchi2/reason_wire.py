"""Kenchi 2 reason wire (Phase 0): explicit user CoT I/O, ``short-trace-v1``.

`ReasonCodec(Codec)` adds an optional, short, plain-text trace to the
assistant turn:

    target:  [START] + trace_ids + [END] + old content/compact call + [EOS]

The trace is the model's reasoning_content — it is never fabricated.
`codec_for(path)` dispatches on the checkpoint's immutable ``config.json``:
``kenchi_reasoning_format == "short-trace-v1"`` -> `ReasonCodec`, otherwise
the exact old `Codec` (legacy models are untouched).

`.target`/`.parse` and previous assistant `.prompt` agree; `parse` returns
the trace in ``reasoning_content`` (only when present) and rejects
malformed/interior controls.  User literals such as ``<think>`` or
``<|reason_start|>`` typed in text encode as data, not the controls.

Vocab specials: ``<|reason_start|>`` = 12,
``<|reason_end|>`` = 13 (SP CONTROLs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from kenchi2.codec import (CONTROL_SYMBOLS, PILOT_VOCAB_SIZE, Codec,
                           generate_pilot_corpus)

REASON_FORMAT = "short-trace-v1"
REASON_START_MARKER = "<|reason_start|>"
REASON_END_MARKER = "<|reason_end|>"

#: The expanded reason-wire vocabulary: the old controls + the two trace controls.
REASON_CONTROL_SYMBOLS = tuple(CONTROL_SYMBOLS) + (REASON_START_MARKER, REASON_END_MARKER)


def generate_reason_tokenizer(model_file, vocab_size=PILOT_VOCAB_SIZE):
    """Generate the expanded reason-wire pilot tokenizer at `model_file`.

    Same trainer args as the pilot tokenizer, plus the two trace control
    symbols (``<|reason_start|>`` = 12, ``<|reason_end|>`` = 13)."""
    import sentencepiece as spm
    model_file = Path(model_file).expanduser()
    model_file.parent.mkdir(parents=True, exist_ok=True)
    corpus = model_file.with_name(model_file.stem + ".corpus.txt")
    corpus.write_text(generate_pilot_corpus(), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(model_file.with_suffix("")),
        vocab_size=int(vocab_size), model_type="bpe", character_coverage=1.0,
        byte_fallback=True, hard_vocab_limit=False, add_dummy_prefix=False,
        control_symbols=list(REASON_CONTROL_SYMBOLS), pad_id=3)
    return model_file


class ReasonCodec(Codec):
    """The old Codec plus the short-trace-v1 wire."""

    def reason_start_id(self) -> int:
        """The ``<|reason_start|>`` control id (looked up in the processor)."""
        return int(self._control_id(REASON_START_MARKER))

    def reason_end_id(self) -> int:
        """The ``<|reason_end|>`` control id (looked up in the processor)."""
        return int(self._control_id(REASON_END_MARKER))

    def target(self, message: Dict[str, Any]) -> List[int]:
        """Assistant message -> target: START + trace + END + old content/calls + EOS."""
        ids: List[int] = []
        trace = message.get("reasoning_content")
        if isinstance(trace, str) and trace:
            ids.append(self.reason_start_id())
            ids += self.text_ids(trace)
            ids.append(self.reason_end_id())
        ids += super().target(message)
        return ids

    def parse(self, ids) -> Dict[str, Any]:
        """Generated ids -> an OpenAI assistant message.

        Requires at most one balanced leading trace.  Rejects unbalanced,
        repeated, nested or empty blocks, and interior controls, including
        BOS/EOS/PAD/UNK.  Returns ``reasoning_content`` only when a trace is
        present."""
        ids = [int(t) for t in (ids or [])]
        while ids and ids[-1] == self.eos_id:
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


def _config_file(path):
    p = Path(path).expanduser()
    return p / "config.json" if p.is_dir() else p.parent / "config.json"


def codec_for(path):
    """Dispatch on the checkpoint's immutable ``config.json``.

    `path` may be the checkpoint dir, a `tokenizer.model`, or a
    `model.safetensors` file (the parent dir's config.json is read, and the
    codec uses the parent's `tokenizer.model`).  ``kenchi_reasoning_format ==
    "short-trace-v1"`` -> `ReasonCodec`; an absent key -> the exact old
    `Codec`; an unknown value or unparseable config -> raise (never treat an
    error config as plain)."""
    f = _config_file(path)
    if not f.is_file():
        return Codec(path)
    try:
        cfg = json.loads(f.read_text())
    except ValueError as e:
        raise ValueError(f"unparseable config {f}: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError(f"config {f} is not a JSON object")
    fmt = cfg.get("kenchi_reasoning_format")
    if fmt is None:
        return Codec(path)
    if fmt != REASON_FORMAT:
        raise ValueError(f"unknown kenchi_reasoning_format: {fmt!r}")
    target = path
    if Path(path).is_file() and Path(path).suffix != ".model":
        target = Path(path).parent       # model.safetensors -> the tokenizer next to it
    return ReasonCodec(target)
