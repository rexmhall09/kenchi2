"""Text convention of the typed-redaction tokenizer, for inference (standalone copy).

The typed tokenizer (pieces 14-536 are redaction placeholders, piece 14 is
``<|redacted|>``, piece 537 is a newline) is trained on text that was prefixed with
one space, with one more space inserted after every run of newlines and after every
``( [ { “ ‘``, and with private-use characters replaced by U+FFFD. Decoding drops IDs
below 537 and removes exactly those spaces. This mirrors
``train/typed_tokenizer.encode_text`` / ``decode_text``; a test checks they agree.

``maybe_wrap(sp)`` returns a SentencePiece proxy whose ``encode`` / ``decode_ids`` /
``decode`` follow the convention when ``sp`` is the typed tokenizer and returns ``sp``
unchanged otherwise, so older tokenizers keep their behaviour.
"""
from __future__ import annotations

import os
import re

MARKER_PIECE = '<|redacted|>'
MARKER_ID = 14
FIRST_FREE = 537
OPENERS = '\n([{“‘'
_OPEN_RE = re.compile('(\n+|[' + re.escape(OPENERS[1:]) + '])')
_DEC_RE = re.compile('(\n+|[' + re.escape(OPENERS[1:]) + ']) ')
PUA_RE = re.compile('[\\ue000-\\uf8ff]')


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
        enabled = os.environ.get('KENCHI_TEXT_WRAPPER', '1') != '0' and is_typed(sp)
    return TextWrappedSP(sp) if enabled else sp
