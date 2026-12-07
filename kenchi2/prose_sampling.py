"""Decoding for direct, plain-text (prose) replies: a repeat guard from the first token, nucleus sampling after
SAMPLE_AFTER tokens.

`sampling` (as passed to the generate loops) is (codec, temperature, top_p[, Guard]). The guard bans any token that
would complete a 4-gram already present in this reply or in the conversation's earlier assistant replies (so a poem
cannot repeat a line, and "write another" cannot reproduce the previous poem's opening). It is active only while the
reply reads as prose: no trace, not a JSON call, and no arithmetic ("x = 4.", "2 + 2 = 4." asked twice must not be
pushed off the right answer).

What an earlier reply contributes depends on what it was:
  - poem-like (3+ short lines): every 4-gram, so "write another" cannot reuse a line;
  - other long replies (HISTORY_MIN_TOKENS or more: a story, an essay): only 4-grams inside the first
    HISTORY_OPENING tokens, so the next reply cannot open the same way (the opening is decoded greedily) while
    names and phrases from the body can be said again (a story could not say "Lily" twice: "Lanka");
  - short replies: nothing. A short reply is a fact, a greeting or the model's name, and saying it again is
    correct: with every earlier reply banned, "made by?" after "I'm Kenchi 2 ... made by Rex Hall (rexmhall09)."
    could not say "Rex" again and produced "Rechi 2" / "Reynolds".
Tokens overlapping a PROTECTED phrase are never banned on account of an earlier reply."""
import re

import numpy as np

SAMPLE_AFTER = 8
HISTORY_MIN_TOKENS = 40
HISTORY_OPENING = 12
PROTECTED = ("Kenchi 2", "Rex Hall", "rexmhall09")
_MATH = re.compile(r"[=≈]|\d\s*[-+*/×÷^%]|^\s*[-+]?\d")


def plain_prefix(codec, tokens):
    if codec.reason_start_id() in tokens:
        return False
    text = codec.sp.decode_ids(tokens).lstrip()
    return bool(text) and text[0] not in '{[<'


def prose_prefix(codec, tokens):
    """Plain text that is not arithmetic or a variable assignment (decided on what has been generated so far)."""
    if not tokens or tokens[0] == codec.reason_start_id():      # a trace starts the reply, never later
        return False
    text = codec.sp.decode_ids(tokens).lstrip()
    return bool(text) and text[0] not in '{[<' and not _MATH.search(text)


class Guard:
    """4-gram repeat ban over this reply plus earlier replies (token id lists). `limits[k]`: only 4-grams ending
    before that index of earlier reply k are banned (None: all of it). `keep[k]`: positions never banned."""

    def __init__(self, history=(), limits=None, keep=None):
        self.hist = {}
        for k, h in enumerate(history):
            end = len(h) if not limits or limits[k] is None else min(len(h), int(limits[k]))
            skip = keep[k] if keep else ()
            for i in range(end - 3):
                if i + 3 not in skip:
                    self.hist.setdefault(tuple(h[i:i + 3]), set()).add(h[i + 3])

    def banned(self, tokens):
        if len(tokens) < 3:
            return set()
        key = tuple(tokens[-3:])
        out = set(self.hist.get(key, ()))
        for i in range(len(tokens) - 3):
            if tuple(tokens[i:i + 3]) == key:
                out.add(tokens[i + 3])
        return out


def poem_like(text):
    lines = [ln for ln in str(text).strip().splitlines() if ln.strip()]
    return len(lines) >= 3 and sorted(len(ln) for ln in lines)[len(lines) // 2] <= 60


def protected_positions(codec, ids):
    """Indices of the tokens that overlap a PROTECTED phrase in the text (by characters, so a token that
    merges the phrase's edge with punctuation, like ')' + '.', is covered too)."""
    try:
        pieces = [codec.sp.id_to_piece(int(t)).replace("\u2581", " ") for t in ids]
    except Exception:  # noqa: BLE001 - a codec without piece access protects nothing
        return set()
    text, starts = "", []
    for piece in pieces:
        starts.append(len(text))
        text += piece
    keep = set()
    for phrase in PROTECTED:
        for m in re.finditer(re.escape(phrase), text):
            keep.update(i for i, st in enumerate(starts) if st < m.end() and st + len(pieces[i]) > m.start())
    return keep


def guard_for(codec, history_messages):
    """A Guard over the conversation's earlier direct assistant replies (no tool calls); see the module text."""
    hist, limits, keep = [], [], []
    for m in history_messages:
        if m.get("role") != "assistant" or not m.get("content") or m.get("tool_calls"):
            continue
        ids = list(codec.sp.encode(m["content"]))
        poem = poem_like(m["content"])
        if not poem and len(ids) < HISTORY_MIN_TOKENS:
            continue
        hist.append(ids)
        limits.append(None if poem else HISTORY_OPENING)
        keep.append(protected_positions(codec, ids))
    g = Guard(hist, limits, keep)
    g.no_shout = shout_unasked(history_messages)
    return g


_ASKS_CAPS = re.compile(r"\b(caps|capitals?|capitali[sz]e\w*|upper[- ]?case|shout\w*|yell\w*|scream\w*|loud\w*)\b", re.I)
_CAPS_PIECES = {}


def shout_unasked(history_messages):
    """True when nothing in the conversation asks for capitals: no system prompt (a persona may shout), and no
    user message that mentions capitals or is itself written in them."""
    for m in history_messages:
        text = str(m.get("content") or "")
        if m.get("role") == "system" and text.strip():
            return False
        if m.get("role") == "user":
            letters = [c for c in text if c.isalpha()]
            if _ASKS_CAPS.search(text) or (len(letters) >= 8 and sum(c.isupper() for c in letters) > 0.7 * len(letters)):
                return False
    return True


def caps_pieces(codec):
    """{token id: number of letters} for the pieces whose letters are all capitals (cached per tokenizer)."""
    key = id(codec.sp)
    if key not in _CAPS_PIECES:
        out = {}
        try:
            for i in range(codec.sp.get_piece_size()):
                letters = [c for c in codec.sp.id_to_piece(i) if c.isalpha()]
                if letters and all(c.isupper() for c in letters):
                    out[i] = len(letters)
        except Exception:  # noqa: BLE001 - a codec without piece access bans nothing
            out = {}
        _CAPS_PIECES[key] = out
    return _CAPS_PIECES[key]


def shout_ban(codec, text):
    """Token ids that would write a second ALL-CAPS word in a row. The persona fine-tuning data has characters
    who speak only in capitals, and some checkpoints drift into that voice with no persona asked for ("I'M
    SHELL, A WOODWORKING INSTRUCTOR ..."). One capitalised word is always allowed (NASA, OK); one-letter words
    (I, A) neither count nor break a run."""
    m = re.search(r"[A-Za-z']*$", text)
    cur, before = m.group(0), text[:m.start()]
    caps = lambda w: sum(c.isalpha() for c in w) >= 2 and not any(c.islower() for c in w)  # noqa: E731
    prev = None
    for w in reversed(re.findall(r"[A-Za-z']+", before)):
        if sum(c.isalpha() for c in w) >= 2:
            prev = w
            break
    if prev is None or not caps(prev) or any(c.islower() for c in cur):
        return set()
    pieces, have = caps_pieces(codec), sum(c.isalpha() for c in cur)
    return {i for i, n in pieces.items() if have + n >= 2}


def decide(codec, out, sampling):
    """-> (banned ids, sample?) for the next token of a reply generated with `sampling`."""
    if not sampling or not prose_prefix(codec, out):
        return set(), False
    guard = sampling[3] if len(sampling) > 3 and sampling[3] is not None else Guard()
    ban = guard.banned(out) | {codec.reason_start_id()}
    if getattr(guard, "no_shout", False) and out:
        ban |= shout_ban(codec, codec.sp.decode_ids(out))
    return ban, len(out) >= SAMPLE_AFTER


def sample(logits, tokens, temperature, top_p, banned=()):
    scores = np.asarray(logits, dtype=np.float64).copy()
    for i in range(len(tokens) - 3):
        if tokens[i:i + 3] == tokens[-3:]:
            scores[tokens[i + 3]] = -np.inf
    for t in banned:
        scores[t] = -np.inf
    order = np.argsort(-scores)
    weights = np.exp((scores[order] - scores[order[0]]) / temperature)
    cumulative = np.cumsum(weights)
    end = np.searchsorted(cumulative, top_p * cumulative[-1]) + 1
    return int(np.random.choice(order[:end], p=weights[:end] / weights[:end].sum()))


_NEWLINE_IDS = {}


def newline_ids(codec):
    """Token ids whose text contains a newline (cached per tokenizer)."""
    key = id(codec.sp)
    if key not in _NEWLINE_IDS:
        n = codec.sp.get_piece_size()
        _NEWLINE_IDS[key] = {i for i in range(n) if "\n" in codec.sp.decode_ids([i])}
    return _NEWLINE_IDS[key]


def stop_trace_at_newline(codec, out, nxt):
    """A reasoning trace is one line (`[n] "quote"`; no v6 training trace contains a newline). Inside an open
    trace, a newline token is replaced by <|reason_end|>: a quote that runs on into the next result line
    (`[n] Title - URL`) ends there and the reply follows, instead of an unclosed trace (parse error)."""
    if codec is None or not hasattr(codec, 'reason_end_id') or not hasattr(codec.sp, 'get_piece_size'):
        return nxt
    rs, re_ = codec.reason_start_id(), codec.reason_end_id()
    last = max((i for i, t in enumerate(out) if t == rs), default=-1)
    if last < 0 or re_ in out[last:] or last == len(out) - 1:      # closing right after the marker = empty trace (parse error)
        return nxt
    if nxt == rs or nxt == getattr(codec, 'eos_id', None) or nxt in newline_ids(codec):
        return re_      # a second trace marker or EOS inside an open trace also closes it (one trace per reply)
    return nxt



def periodic_tail(seq, min_len=24, max_period=32):
    """True when `seq` ends in a block of 1..max_period tokens repeated 3+ times over at least min_len tokens."""
    n = len(seq)
    for p in range(1, max_period + 1):
        need = -(-max(3 * p, min_len) // p) * p
        if n >= need and all(seq[i] == seq[i - p] for i in range(n - need + p, n)):
            return True
    return False


def stop_loop(codec, out, nxt):
    """Greedy decoding can fall into a loop ("The The The ...", one line repeated to the token cap). When the
    next token would complete such a tail, end the reply instead (inside an open trace the trace guard turns
    this EOS into <|reason_end|>)."""
    eos = getattr(codec, 'eos_id', None)
    if eos is None or nxt == eos or len(out) < 23:
        return nxt
    return eos if periodic_tail(out[-96:] + [nxt]) else nxt
