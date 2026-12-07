"""Prose decoding: a direct plain reply is repeat-guarded from its first token (no repeated 4-gram, also across earlier
replies), sampled after 8 tokens; traces, calls and arithmetic stay greedy and unguarded; temperature 0 is greedy."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kenchi2.prose_sampling import plain_prefix, sample  # noqa: E402

V = 40
LOOP = [5, 6, 7, 8, 9, 10]          # a model that loves to loop on this cycle


class FakeCodec:
    eos_id = 1

    class sp:
        @staticmethod
        def decode_ids(ids):
            return ' '.join('w%d' % i for i in ids)

    def reason_start_id(self):
        return 3


class FakeModel:
    """Next-token logits peak on the loop continuation; position = number of ids seen so far (cache-free stub)."""
    cfg = {'context': 2048, 'vocab': V}
    suppress_ids = None

    def __init__(self, mx=False):
        self.mx, self.n = mx, 0

    def new_cache(self):
        return object()

    def _logits(self, n_new):
        self.n += n_new
        row = np.zeros(V, dtype=np.float32)
        row[LOOP[(self.n - 1) % len(LOOP)]] = 6.0
        row[11:15] = 4.0                  # plausible alternatives
        return row

    def __call__(self, ids, cache=None):
        n = ids.shape[1] if hasattr(ids, 'shape') and len(ids.shape) > 1 else len(ids[0])
        row = self._logits(n)
        if self.mx:
            import mlx.core as mx
            return mx.array(row)[None, None, :]
        import torch
        return torch.tensor(row)[None, None, :]


def has_repeat4(t, after=0):
    """A 4-gram ending at index >= `after` that already occurred earlier."""
    seen = set()
    for i in range(len(t) - 3):
        g = tuple(t[i:i + 4])
        if g in seen and i + 3 >= after:
            return True
        seen.add(g)
    return False


def test_greedy_when_off():
    import torch_app
    out = torch_app.generate(FakeModel(), [[2, 2, 2]], 60, eos_id=1, sampling=None)
    assert has_repeat4(out)                  # the loop the guard exists for


def test_torch_sampled_after_24_no_repeat():
    import torch_app
    np.random.seed(0)
    codec = FakeCodec()
    out = torch_app.generate(FakeModel(), [[2, 2, 2]], 200, eos_id=1, sampling=(codec, 0.7, 0.9))
    assert len(out) >= 100
    assert not has_repeat4(out)                    # guarded from the first token: no 4-gram ever repeats


def test_reasoning_reply_stays_greedy():
    import torch_app
    codec = FakeCodec()
    class RC(FakeCodec):
        def reason_start_id(self):
            return 5                          # the loop cycle contains the reason-start id -> a reasoning reply
    out = torch_app.generate(FakeModel(), [[2, 2, 2]], 60, eos_id=1, sampling=(RC(), 0.7, 0.9))
    assert has_repeat4(out)


def test_mlx_sampled_no_repeat():
    mx = pytest.importorskip('mlx.core')
    import run_mlx
    np.random.seed(1)
    codec = FakeCodec()
    out = run_mlx.generate(FakeModel(mx=True), codec, [2, 2, 2], max_new_tokens=200, sampling=(codec, 0.7, 0.9))
    assert len(out) >= 100 and not has_repeat4(out)


def test_sampler_bans_repeated_fourgram_and_respects_top_p():
    toks = [9, 1, 2, 3, 4, 8, 7, 1, 2, 3]
    logits = np.zeros(10)
    logits[4] = 100.0
    assert 4 not in {sample(logits, toks, 0.7, 0.9) for _ in range(50)}
    logits = np.zeros(10)
    logits[5] = 20
    assert {sample(logits, [1], 0.7, 0.9) for _ in range(20)} == {5}


def test_guard_covers_earlier_replies_and_skips_math():
    from kenchi2.prose_sampling import Guard, decide
    codec = FakeCodec()
    g = Guard([[5, 6, 7, 8]])                      # an earlier reply
    assert decide(codec, [5, 6, 7], (codec, 0.7, 0.9, g))[0] >= {8}
    class MC(FakeCodec):
        class sp:
            @staticmethod
            def decode_ids(ids):
                return '2 + 2 = 4'
    assert decide(MC(), [5, 6, 7], (MC(), 0.7, 0.9, g)) == (set(), False)   # "2 + 2" asked twice keeps its answer


REAL_TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer/tokenizer.model"


def _real_codec():
    import pytest
    if not REAL_TOKENIZER.exists():
        pytest.skip("tokenizer not present")
    import sentencepiece as spm

    class C:
        sp = spm.SentencePieceProcessor(model_file=str(REAL_TOKENIZER))
    return C()


def _can_say(codec, guard, text):
    """True when `text` can be generated token by token without hitting the guard's ban."""
    ids = list(codec.sp.encode(text))
    return all(ids[i] not in guard.banned(ids[:i]) for i in range(len(ids)))


def test_guard_lets_short_facts_and_names_repeat_but_not_poems():
    from kenchi2 import prose_sampling as ps
    c = _real_codec()
    A = lambda text: {"role": "assistant", "content": text}  # noqa: E731
    greeting = "Hi! I'm Kenchi 2, a small language model made by Rex Hall (rexmhall09)."
    assert _can_say(c, ps.guard_for(c, [A(greeting)]), "I was made by Rex Hall (rexmhall09).")   # short reply: free
    long_identity = ("I'm Kenchi 2, a small language model made by Rex Hall (rexmhall09). I run locally on your "
                     "computer, I can search Wikipedia for facts, do arithmetic, and write short pieces of text for you.")
    g = ps.guard_for(c, [A(long_identity)])
    assert _can_say(c, g, "I was made by Rex Hall (rexmhall09).")       # the name survives a long earlier reply
    assert _can_say(c, g, 'My name is "Kenchi 2".')
    assert not _can_say(c, g, long_identity)                             # ...but the same opening does not
    story = ("Once upon a time, there was a little girl named Lily. She loved making paintboxes. One day, Lily was "
             "playing with a robot that she had never seen. Lily and her mommy worked on it all day long.")
    g = ps.guard_for(c, [A(story)])
    assert _can_say(c, g, "After a while, Lily and her mommy worked on it again.")    # body phrases are free
    assert not _can_say(c, g, "Once upon a time, there was a little boy.")            # the opening is not
    haiku = "First snow, no footprints\nthe yard holds its breath a while\nthen the dog runs out"
    g = ps.guard_for(c, [A(haiku)])
    assert not _can_say(c, g, "Morning light, cold air\nthe yard holds its breath a while\nthen it lets it go")
    assert not ps.guard_for(c, [A("You're welcome!"), A("Paris is the capital of France.")]).hist


def test_stop_loop_ends_degenerate_repeats_only():
    from kenchi2.prose_sampling import periodic_tail, stop_loop

    class C:
        eos_id = 0
    assert stop_loop(C, [7] * 23, 7) == 0                                # "The The The ..."
    line = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert stop_loop(C, (line * 3)[:-1], line[-1]) == 0                  # one line three times
    assert stop_loop(C, [1, 2, 3, 4] * 5 + [1, 2, 3], 9) == 9            # the loop breaks: carry on
    assert stop_loop(C, list(range(40)), 41) == 41
    assert not periodic_tail([5, 6] * 4)                                 # short repeats ("ha ha ha") are fine
