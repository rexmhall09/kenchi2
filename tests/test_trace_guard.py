"""Runtime trace guard: inside an open reasoning trace a newline token becomes <|reason_end|>, so a quote that runs on
into the next result line ('\\n[2] Title - URL') closes instead of leaving an unbalanced trace (parse error)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kenchi2.prose_sampling import stop_trace_at_newline  # noqa: E402

RS, RE, NL, QUOTE, WORD = 12, 13, 20, 21, 22


class Codec:
    class sp:
        @staticmethod
        def get_piece_size():
            return 30

        @staticmethod
        def decode_ids(ids):
            return ''.join({NL: '\n', QUOTE: '"', WORD: 'word '}.get(i, 'x') for i in ids)

    def reason_start_id(self):
        return RS

    def reason_end_id(self):
        return RE


def test_newline_inside_trace_closes_it():
    c = Codec()
    assert stop_trace_at_newline(c, [RS, WORD, QUOTE, WORD], NL) == RE


def test_second_marker_or_eos_inside_trace_closes_it():
    c = Codec()
    c.eos_id = 2
    assert stop_trace_at_newline(c, [RS, WORD, QUOTE], RS) == RE
    assert stop_trace_at_newline(c, [RS, WORD, QUOTE], 2) == RE
    assert stop_trace_at_newline(c, [RS, WORD, RE, WORD], 2) == 2              # EOS after the trace ends the reply


def test_newline_outside_trace_is_kept():
    c = Codec()
    assert stop_trace_at_newline(c, [WORD, WORD], NL) == NL                      # plain reply (a poem keeps its lines)
    assert stop_trace_at_newline(c, [RS, WORD, RE, WORD], NL) == NL              # after the trace closed


def test_other_tokens_untouched():
    c = Codec()
    assert stop_trace_at_newline(c, [RS, WORD], WORD) == WORD
    assert stop_trace_at_newline(None, [RS, WORD], NL) == NL


def test_real_run_on_quote_is_closed_by_the_real_tokenizer():
    """With the shipped tokenizer: the run-on S2 failure '[5] "The prime ideals of the ring of\\n\\n[5] Prime number'
    ends at the first newline."""
    import pytest
    tok = Path(__file__).resolve().parents[1] / 'tokenizer' / 'tokenizer.model'
    if not tok.exists():
        pytest.skip('tokenizer not present')
    from kenchi2.reason_wire import ReasonCodec
    c = ReasonCodec(str(tok.parent))
    ids = [c.reason_start_id()] + c.sp.encode('[5] "The prime ideals of the ring of\n\n[5] Prime number')
    out = []
    for t in ids:
        t2 = stop_trace_at_newline(c, out, t)
        out.append(t2)
        if t2 == c.reason_end_id():
            break
    assert out[-1] == c.reason_end_id()
    assert '\n' not in c.sp.decode_ids(out[1:-1])
