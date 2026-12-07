"""Tokenizer for the typed-redaction corpus: fit, encode/decode convention, checks.

Vocabulary: exactly 16,384 SentencePiece BPE pieces.

=======  ===========================================================================
IDs      pieces
=======  ===========================================================================
0-3      ``<unk>`` ``<s>`` (BOS) ``</s>`` (EOS) ``<pad>``
4-11     chat role controls ``<|system|> <|user|> <|assistant|> <|tool|> <|tools|>
         <|tool_call|> <|tool_result|> <|end|>``
12-13    ``<|reason_start|> <|reason_end|>``
14       ``<|redacted|>`` document marker (pretraining only)
15-24    type placeholders ``<|PER|> <|ORG|> <|LOC|> <|GRP|> <|EVT|> <|WRK|> <|DATE|>
         <|NUM|> <|CITE|> <|URL|>`` (pretraining only)
25-536   ID placeholders ``<|id_000|>`` ... ``<|id_511|>`` (pretraining only)
537      ``\\n`` (user-defined: a newline is always its own piece)
538-793  byte-fallback pieces ``<0x00>`` ... ``<0xFF>``
794-     learned BPE pieces
=======  ===========================================================================

IDs 4-536 are CONTROL pieces: ``SentencePieceProcessor.encode`` never produces them
from text, whatever the text contains.  Placeholders are inserted by
:func:`encode_redacted`, which maps the private-use characters written by
:mod:`typed_redact` to their IDs; ordinary text cannot contain those characters
because the redactor replaces source private-use characters with U+FFFD and
:func:`encode_text` does the same.

Copy-stable segmentation (so a pointer head can copy names and numbers from a tool
result into a reply token-for-token):

* ``split_digits=True``: every digit is its own piece.
* Training text is pre-split (``pretokenization_delimiter``) between letters and
  sentence punctuation ``. , ; : ! ? " ( ) [ ] { } “ ”`` and between digits and
  anything else, and around newlines, so no learned piece mixes them.  BPE can only
  emit pieces in its vocabulary, so this holds at encode time without pre-splitting.
* Leading-space convention: :func:`encode_text` prefixes the text with one space and
  inserts one space after every run of newlines and after every ``(``, ``[``,
  ``{``, ``“`` and ``‘``.  A word therefore gets the same ``▁word`` pieces at the start
  of a text, after a newline, after an opening bracket and mid-sentence.
  :func:`decode_text` removes exactly those spaces, so ``decode_text(encode_text(s))
  == s`` for every string.  Straight double quotes are not included (they open and
  close), so a name right after an opening ``"`` still tokenizes without ``▁``.

**Every consumer (pretraining packer, SFT, inference) must encode text with
``encode_text`` and decode with ``decode_text``**; using ``sp.encode`` directly
gives a different (still valid, but off-distribution) segmentation at line starts.
"""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

try:
    from train import typed_redact as tr
except ImportError:
    import typed_redact as tr

VOCAB_SIZE = 16384
CHAT_CONTROLS = ('<|system|>', '<|user|>', '<|assistant|>', '<|tool|>', '<|tools|>', '<|tool_call|>',
                 '<|tool_result|>', '<|end|>', '<|reason_start|>', '<|reason_end|>')
CONTROLS = CHAT_CONTROLS + tr.PLACEHOLDER_PIECES
MARKER_ID = 14
TYPE_IDS = {t: 15 + i for i, t in enumerate(tr.TYPES)}
ID0 = 15 + len(tr.TYPES)                     # 25
FIRST_FREE = ID0 + tr.ID_BUDGET               # 537
NEWLINE_ID = FIRST_FREE                       # user-defined "\n"
PLACEHOLDER_IDS = range(MARKER_ID, FIRST_FREE)  # never to be produced at inference

DELIM = '\x1f'
OPENERS = '\n([{“‘'
SENT_PUNCT = '.,;:!?"()[]{}“”'
_OPEN_RE = re.compile('(\n+|[' + re.escape(OPENERS[1:]) + '])')
_DEC_RE = re.compile('(\n+|[' + re.escape(OPENERS[1:]) + ']) ')
_P = re.escape(SENT_PUNCT)
_PRESPLIT = (
    re.compile(r'(?<=[^\W\d_])(?=[' + _P + '])|(?<=[' + _P + r'])(?=[^\W\d_])'),
    re.compile(r'(?<=\d)(?=\D)|(?<=\D)(?=\d)'),
    re.compile(r'(?<=\n)|(?=\n)'),
)


def wrap(s: str) -> str:
    """The text transform behind :func:`encode_text` (lossless; see module doc)."""
    return ' ' + _OPEN_RE.sub(r'\1 ', s)


def unwrap(s: str) -> str:
    if s.startswith(' '):
        s = s[1:]
    return _DEC_RE.sub(r'\1', s)


def encode_text(sp, s: str) -> list[int]:
    """Encode ordinary (natural) text.  Never yields control or placeholder IDs."""
    s = tr.PUA_RE.sub('�', s)
    return sp.encode(wrap(s))


def decode_text(sp, ids) -> str:
    return unwrap(sp.decode([int(i) for i in ids if int(i) >= FIRST_FREE]))


def encode_redacted(sp, text: str) -> list[int]:
    """Encode redacted text: private-use placeholder characters -> reserved IDs."""
    out = []
    wrapped = wrap(text)
    pos = 0
    for m in tr.PUA_RE.finditer(wrapped):
        if m.start() > pos:
            out.extend(sp.encode(wrapped[pos:m.start()]))
        out.append(placeholder_id(m.group(0)))
        pos = m.end()
    if pos < len(wrapped):
        out.extend(sp.encode(wrapped[pos:]))
    return out


def decode_redacted(sp, ids) -> str:
    """Inverse of :func:`encode_redacted` (placeholders back to private-use characters)."""
    out, run = [], []
    for i in map(int, ids):
        if MARKER_ID <= i < FIRST_FREE:
            if run:
                out.append(sp.decode(run))
                run = []
            out.append(placeholder_char(i))
        else:
            run.append(i)
    if run:
        out.append(sp.decode(run))
    return unwrap(''.join(out))


def placeholder_char(i: int) -> str:
    if i == MARKER_ID:
        return tr.MARKER_CHAR
    if 15 <= i < ID0:
        return chr(tr.TYPE_BASE + i - 15)
    return chr(tr.ID_BASE + i - ID0)


def placeholder_id(ch: str) -> int:
    c = ord(ch)
    if c == ord(tr.MARKER_CHAR):
        return MARKER_ID
    if tr.TYPE_BASE <= c < tr.TYPE_BASE + len(tr.TYPES):
        return 15 + (c - tr.TYPE_BASE)
    if tr.ID_BASE <= c < tr.ID_BASE + tr.ID_BUDGET:
        return ID0 + (c - tr.ID_BASE)
    raise ValueError(f'not a placeholder character: U+{c:04X}')


def presplit(s: str) -> str:
    for rx in _PRESPLIT:
        s = rx.sub(DELIM, s)
    return s


def fit_fragments(text: str):
    """Training fragments from one redacted text: wrap, cut at placeholders, pre-split."""
    for frag in tr.PUA_RE.split(wrap(text)):
        for part in re.split(r'(?<=\n\n )', frag):     # paragraph breaks keep lines short
            if part.strip():
                yield presplit(part[:60000])


def fit(fragments, model_prefix: str, threads: int = 16):
    import sentencepiece as spm
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(fragments), model_prefix=model_prefix, vocab_size=VOCAB_SIZE,
        model_type='bpe', character_coverage=0.9999, byte_fallback=True,
        add_dummy_prefix=False, remove_extra_whitespaces=False, normalization_rule_name='identity',
        split_digits=True, split_by_unicode_script=True, split_by_number=True,
        split_by_whitespace=True, pretokenization_delimiter=DELIM,
        control_symbols=list(CONTROLS), user_defined_symbols=['\n'],
        unk_id=0, bos_id=1, eos_id=2, pad_id=3, num_threads=threads,
        max_sentence_length=1 << 16, input_sentence_size=0, shuffle_input_sentence=False,
        hard_vocab_limit=True, minloglevel=1)


# --------------------------------------------------------------------------------------
# Checks (used by the README and the packer)
# --------------------------------------------------------------------------------------

def check(sp) -> dict:
    """Layout, vocabulary-scan and copy-stability checks.  Raises on any violation."""
    res = {}
    assert len(sp) == VOCAB_SIZE, len(sp)
    assert (sp.unk_id(), sp.bos_id(), sp.eos_id(), sp.pad_id()) == (0, 1, 2, 3)
    for i, p in enumerate(CONTROLS, 4):
        assert sp.piece_to_id(p) == i and sp.is_control(i), (p, i, sp.piece_to_id(p))
    assert sp.piece_to_id('\n') == NEWLINE_ID
    res['layout'] = 'ok'
    digit_mixed, punct_mixed = [], []
    for i in range(FIRST_FREE, len(sp)):
        if sp.is_byte(i):
            continue
        p = sp.id_to_piece(i).replace('▁', ' ')
        if re.search(r'\d', p) and len(p.strip()) > 1:
            digit_mixed.append(p)
        if re.search(r'[^\W\d_]', p) and any(c in SENT_PUNCT for c in p):
            punct_mixed.append(p)
    res['pieces_mixing_digit_with_anything'] = digit_mixed
    res['pieces_mixing_letters_with_sentence_punct'] = punct_mixed
    assert not digit_mixed and not punct_mixed, (digit_mixed[:10], punct_mixed[:10])
    # literal control strings in text never become controls
    for probe in ['<|user|> hi <|assistant|>', '<|PER|><|id_017|> and <|redacted|>', 'x',
                  '<|reason_start|>think<|reason_end|>']:
        ids = encode_text(sp, probe)
        assert all(i >= FIRST_FREE for i in ids), (probe, ids)
        assert decode_text(sp, ids) == tr.PUA_RE.sub('�', probe), probe
    res['literal_controls_encode_as_text'] = 'ok'
    # copy stability: the value's IDs appear identically in every context
    values = ['Mary Shelley', 'Velkora Dransk', 'Jean-Baptiste Okonkwo', '1818', '3.14159', '42 km',
              '$1,250', '12.5%', 'Port Cindrell', 'McAllister']
    contexts = ['{v}', 'It was {v}.', 'by {v}, then', 'see ({v})', 'line one\n{v} next',
                'says {v} [1]', 'in {v}; also', 'Answer: {v}', '[{v}]', '“{v}”']
    table = {}
    for v in values:
        mid = encode_text(sp, f'the value {v} is')
        core = encode_text(sp, v)
        row = {}
        for c in contexts:
            ids = encode_text(sp, c.format(v=v))
            row[c] = _contains(ids, core)
        row['mid_sentence'] = _contains(mid, core)
        table[v] = row
    res['copy_stability'] = table
    res['copy_stability_failures'] = [(v, c) for v, r in table.items() for c, ok in r.items() if not ok]
    return res


def _contains(hay, needle):
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))
