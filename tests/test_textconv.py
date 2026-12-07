"""Inference text convention matches the data side's typed_tokenizer exactly."""
import pytest

from kenchi2 import textconv as C

tt = pytest.importorskip('train.typed_tokenizer')

SAMPLES = ['Hello world.', '\nA\n\n(b) [c] {d} “e” ‘f’', '  lead', 'xy', '', 'a(b(c', 'end\n']


def test_constants_match():
    assert C.FIRST_FREE == tt.FIRST_FREE and C.MARKER_ID == tt.MARKER_ID
    assert C.PUA_RE.pattern.encode().decode('unicode_escape') == tt.tr.PUA_RE.pattern or C.PUA_RE.search('')


@pytest.mark.parametrize('s', SAMPLES)
def test_wrap_unwrap_match(s):
    assert C.wrap(s) == tt.wrap(s)
    assert C.unwrap(C.wrap(s)) == tt.unwrap(tt.wrap(s))


class FakeSP:
    """Records what text reaches SentencePiece."""
    def __init__(self):
        self.seen = []
    def encode(self, text, out_type=int):
        self.seen.append(text)
        return [600 + ord(c) % 100 for c in text]
    def decode(self, ids):
        return ''.join(chr(i) for i in ids)
    def __len__(self):
        return 16384
    def id_to_piece(self, i):
        return '<|redacted|>' if i == 14 else 'x'


def test_wrapped_encode_and_decode_match_typed_tokenizer():
    a, b = FakeSP(), FakeSP()
    w = C.maybe_wrap(a)
    assert isinstance(w, C.TextWrappedSP)
    for s in SAMPLES:
        assert w.encode(s, out_type=int) == tt.encode_text(b, s)
    ids = [3, 14, 700, 701, 5, 702]
    assert w.decode_ids(ids) == tt.decode_text(b, ids)


def test_untyped_tokenizer_not_wrapped():
    class Old(FakeSP):
        def id_to_piece(self, i):
            return '<|tool_result|>'
    assert not isinstance(C.maybe_wrap(Old()), C.TextWrappedSP)
