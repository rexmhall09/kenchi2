"""Never crash a chat on a malformed or truncated model reply.

``robust_parse(codec, ids, truncated)`` returns ``codec.parse(ids)`` when that works.
Otherwise it repairs the reply:

* an unterminated ``<|reason_start|>`` block (typically the token cap hit while the
  model was still reasoning) becomes ``reasoning_content`` with empty ``content``;
* stray or repeated control / reasoning markers are dropped;
* a reply that looks like a tool call but has malformed JSON arguments is kept as
  plain text (never executed);
* whatever text remains becomes ``content``.

A repaired message carries ``kenchi_note`` (why it was repaired; not rendered into
later prompts). ``display_text(msg)`` is what a REPL should print.
"""
from __future__ import annotations

from typing import Any, Dict, List

CUT_OFF_NOTE = ("(The reply was cut off while the model was still reasoning. "
                "Try again, ask more simply, or raise --max-new-tokens.)")
EMPTY_NOTE = "(The model returned an empty reply.)"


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


def _text_message(codec, ids: List[int]) -> Dict[str, Any]:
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
    trace: List[int] = []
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


def robust_parse(codec, ids, truncated=False) -> Dict[str, Any]:
    try:
        msg = codec.parse(ids)
    except ValueError as e:
        msg = repair(codec, ids, e)
    if truncated and not msg.get('tool_calls'):
        msg.setdefault('kenchi_note', 'hit the token cap')
    return msg


def needs_retry(msg) -> bool:
    """A reply worth regenerating once with a larger cap: cut off inside reasoning,
    or truncated without any usable content."""
    note = msg.get('kenchi_note') or ''
    return 'cut off inside' in note or ('token cap' in note and not (msg.get('content') or '').strip()
                                        and not msg.get('tool_calls'))


def clean(msg) -> Dict[str, Any]:
    """The message as stored in history (no runtime-only keys)."""
    return {k: v for k, v in msg.items() if not k.startswith('kenchi_')}


def display_text(msg) -> str:
    content = (msg.get('content') or '').strip()
    if content:
        return content
    if 'cut off inside' in (msg.get('kenchi_note') or ''):
        return CUT_OFF_NOTE
    return EMPTY_NOTE


class Streamer:
    """Print a reply as it is generated. Reasoning is shown dimmed only with
    show_thinking; a reply that turns out to be a tool call (starts with '{') is not
    echoed. `streamed` says whether the answer text was already printed."""

    def __init__(self, codec, show_thinking=False, out=None):
        import sys
        self.codec, self.show, self.out = codec, show_thinking, out or sys.stdout
        self.rs, self.re = _reason_ids(codec)
        self.drop = _controls(codec)
        self.mode = 'start'
        self.ids: List[int] = []
        self.trace: List[int] = []
        self.shown = ''
        self.tshown = ''
        self.streamed = False

    def _delta(self, ids, shown):
        text = self.codec.sp.decode_ids(ids)
        return text[len(shown):] if text.startswith(shown) else '', text

    def __call__(self, tok: int):
        tok = int(tok)
        if self.mode == 'start' and self.rs is not None and tok == self.rs:
            self.mode = 'reason'
            if self.show:
                self.out.write('\033[2m[thinking] ')
            return
        if self.mode == 'reason':
            if tok == self.re:
                self.mode = 'body'
                if self.show:
                    self.out.write('\033[0m\n')
                    self.out.flush()
                return
            if self.show and tok not in self.drop:
                self.trace.append(tok)
                d, self.tshown = self._delta(self.trace, self.tshown)
                self.out.write(d)
                self.out.flush()
            return
        if tok in self.drop or tok in (self.rs, self.re):
            return
        self.ids.append(tok)
        d, text = self._delta(self.ids, self.shown)
        if self.mode in ('start', 'body') and text.strip():
            self.mode = 'tool' if text.lstrip().startswith('{') else 'answer'
        if self.mode == 'answer' and d:
            self.out.write(d)
            self.out.flush()
            self.shown = text
            self.streamed = True

    def finish(self):
        if self.mode == 'reason' and self.show:
            self.out.write('\033[0m\n')
        if self.streamed:
            self.out.write('\n')
        self.out.flush()


def generate_reply(gen_fn, codec, prompt_ids, max_new_tokens, context=None, on_token=None):
    """gen_fn(prompt_ids, cap, on_token) -> new ids (EOS may or may not be included).
    Parses robustly; regenerates once with twice the cap (within the context) when
    the reply was cut off inside its reasoning. Returns (msg, ids, retried)."""
    room = (int(context) - len(prompt_ids)) if context else max_new_tokens * 2
    cap = max(1, min(int(max_new_tokens), room))
    gen = gen_fn(prompt_ids, cap, on_token)
    eos = getattr(codec, 'eos_id', None)
    hit_cap = len(gen) >= cap and (not gen or gen[-1] != eos)
    msg = robust_parse(codec, gen, truncated=hit_cap)
    if needs_retry(msg) and hit_cap and cap < room:
        cap2 = min(room, cap * 2)
        gen = gen_fn(prompt_ids, cap2, None)
        hit_cap = len(gen) >= cap2 and (not gen or gen[-1] != eos)
        msg = robust_parse(codec, gen, truncated=hit_cap)
        msg['kenchi_retried'] = cap2
        return msg, gen, True
    return msg, gen, False
