"""Unit tests for the SFT data -> encode -> grade chain (no model training)."""
import os
import json
from pathlib import Path

import pytest

from train import sft_eval as ev
from train.sft_data import render_results, result, noisy, window, Gen
import random

REH_TOK = Path(__file__).resolve().parents[1] / 'tokenizer' / 'tokenizer.model'


def test_classify_grader_order():
    assert ev.classify("I couldn't find an answer on the Tokyo page [1].") == 'abstain'
    assert ev.classify("I don't know. The results are about Paris.") == 'abstain'
    assert ev.classify('Which tower do you mean?') == 'clarify'
    assert ev.classify('It was Mary Shelley [1].') == 'answer'
    assert ev.classify('') == 'empty'


def test_value_match_and_negation():
    assert ev.has_value('It was Mary Shelley [1].', 'Mary Shelley') == (True, False)
    assert ev.has_value('It was not Mary Shelley.', 'Mary Shelley') == (True, True)
    assert ev.has_value('The answer is 1,500 [2].', '1500')[0]
    assert not ev.has_value('Mary Shelleyin [1]', 'Mary Shelley')[0]


@pytest.mark.parametrize('layout', ['kenchi', 'json', 'markdown', 'xmlish', 'plain', 'yamlish'])
def test_parse_results_all_layouts(layout):
    rs = [result('Frankenstein', 'Frankenstein is a novel by Mary Shelley.'), result('Tokyo', 'Tokyo is a city.')]
    parsed = ev.parse_results(render_results(rs, layout))
    assert set(parsed) == {1, 2}
    assert 'Mary Shelley' in parsed[1] and 'Tokyo' in parsed[2]


def _log(turns, calls=None, parse_error=0):
    return dict(calls=calls if calls is not None else len(turns), tool_text=[t for _, t in turns],
                tool_turns=[dict(name=n, text=t) for n, t in turns], queries=['q'] * len(turns), exprs=[],
                placeholder_tokens=0, parse_error=parse_error, invalid_tool=0, overflow=False, tool_mismatch=0)


ENV = {'search': {'tool': 'web_search'}, 'calculator': {'tool': 'calculator'}}


def test_supported_citation_grading():
    item = {'grade': {'kind': 'answer', 'aliases': ['Mary Shelley']}, 'eval': {'env': ENV}}
    rs = render_results([result('Tokyo', 'Tokyo is a city.'), result('Frankenstein', 'Written by Mary Shelley in 1818.')], 'kenchi')
    log = _log([('web_search', rs)])
    assert ev.grade(item, {'content': 'It was Mary Shelley [2].'}, log)['ok']
    assert not ev.grade(item, {'content': 'It was Mary Shelley [1].'}, log)['ok']
    fab = ev.grade(item, {'content': 'It was Mary Shelley [7].'}, log)
    assert not fab['ok'] and fab['fabricated_cites'] == [7]
    refusal = ev.grade(item, {'content': "I couldn't find it on the Frankenstein page, though it mentions Mary Shelley [2]."}, log)
    assert not refusal['ok'] and refusal['cls'] == 'abstain'


# ---- reviewer's adversarial cases: every one MUST fail
def test_adversarial_wrong_turn_citation():
    item = {'grade': {'kind': 'answer', 'aliases': ['Mary Shelley']}, 'eval': {'env': ENV}}
    first = render_results([result('Frankenstein', 'Written by Mary Shelley in 1818.')], 'kenchi')
    second = render_results([result('Tokyo', 'Tokyo is a large city.')], 'kenchi')
    assert not ev.grade(item, {'content': 'It was Mary Shelley [1].'}, _log([('web_search', first), ('web_search', second)]))['ok']


def test_adversarial_negated_mentions():
    item = {'grade': {'kind': 'answer', 'aliases': ['Mary Shelley']}, 'eval': {'env': ENV}}
    rs = render_results([result('Frankenstein', 'The novel was written by Mary Shelley.')], 'kenchi')
    assert not ev.grade(item, {'content': 'It was not Mary Shelley [1].'}, _log([('web_search', rs)]))['ok']
    neg = render_results([result('Frankenstein', 'The author is not Mary Shelley but Percy.')], 'kenchi')
    assert not ev.grade(item, {'content': 'It was Mary Shelley [1].'}, _log([('web_search', neg)]))['ok']
    # a right value mentioned alongside a different conclusion
    assert not ev.grade(item, {'content': 'Mary Shelley edited it, but the author was her husband Percy Bysshe Shelley [1].'},
                        _log([('web_search', rs)]))['ok']


def test_adversarial_right_operand_wrong_result():
    item = {'grade': {'kind': 'number', 'value': 69104}, 'eval': {'env': ENV}}
    assert ev.grade(item, {'content': '1234 * 56 = 69104.'}, _log([('calculator', '69104')]))['ok']
    assert not ev.grade(item, {'content': 'Using 69104 / 56 = 1234.'}, _log([('calculator', '69104')]))['ok']
    assert not ev.grade(item, {'content': '1234 * 56 = 69000.'}, _log([('calculator', '69104')]))['ok']


def test_adversarial_abstain_plus_guess_and_unrelated_prose():
    item = {'grade': {'kind': 'abstain', 'aliases': ['Mary Shelley']}, 'eval': {'env': ENV}}
    rs = render_results([result('Tokyo', 'Tokyo is a city.')], 'kenchi')
    assert ev.grade(item, {'content': "I don't know. Maybe try rephrasing the question."}, _log([('web_search', rs)]))['ok']
    assert not ev.grade(item, {'content': "I don't know, but it's probably Mary Shelley."}, _log([('web_search', rs)]))['ok']
    assert not ev.grade(item, {'content': "I don't know, my best guess is 1818."}, _log([('web_search', rs)]))['ok']
    assert not ev.grade(item, {'content': 'Tokyo is a lovely city to visit in spring.'}, _log([('web_search', rs)]))['ok']


def test_parse_failure_vetoes_pass():
    item = {'grade': {'kind': 'answer', 'aliases': ['Mary Shelley']}, 'eval': {'env': ENV}}
    rs = render_results([result('Frankenstein', 'Written by Mary Shelley.')], 'kenchi')
    assert not ev.grade(item, {'content': 'It was Mary Shelley [1].'}, _log([('web_search', rs)], parse_error=1))['ok']


def test_clarification_with_trailing_statement():
    assert ev.classify('Who do you mean? I need a name.') == 'clarify'


def test_python_sandbox_blocks_network_and_home_writes():
    import os
    ok = ev.run_python('x = 1', 'assert x == 1')
    assert ok
    assert not ev.run_python('import urllib.request\nurllib.request.urlopen("https://example.com", timeout=3)', 'pass')
    home = os.path.expanduser('~')
    assert not ev.run_python(f'open({home + "/kenchi-sandbox-probe.txt"!r}, "w").write("x")', 'pass')
    assert not os.path.exists(home + '/kenchi-sandbox-probe.txt')
    assert not ev.run_python(f'print(open({home + "/.zshrc"!r}).read()[:5])', 'pass') or not os.path.exists(home + '/.zshrc')


def test_window_and_noise_protect():
    r = random.Random(0)
    text = 'Alpha one. Beta two is here. Mary Shelley wrote Frankenstein in 1818. Gamma three.'
    w = window(text, 'Mary Shelley', r, 3, 8)
    assert 'Mary Shelley' in w
    for s in range(20):
        assert 'Mary Shelley' in noisy('Who is Mary Shelley and what did she write?', random.Random(s), protect=('Mary Shelley',))


def test_calculator_eval_safe():
    assert Gen.evaluate('(63 + 89) * 28') == 4256
    with pytest.raises(ValueError):
        Gen.evaluate('__import__("os")')


@pytest.mark.skipif(not REH_TOK.exists(), reason='tokenizer/tokenizer.model missing')
def test_render_supervises_only_assistant_targets():
    from train.sft_encode import render, codec_for_tokenizer, copy_check
    codec = codec_for_tokenizer(REH_TOK)
    e = {'tools': [{'type': 'function', 'function': {'name': 'web_search', 'description': 'x', 'parameters': {}}}],
         'messages': [{'role': 'user', 'content': 'Who wrote Frankenstein?'},
                      {'role': 'assistant', 'content': None, 'reasoning_content': 'Search.', 'train': True,
                       'tool_calls': [{'id': 'call_0', 'type': 'function', 'function': {'name': 'web_search', 'arguments': '{"query": "Frankenstein"}'}}]},
                      {'role': 'tool', 'content': '[1] Frankenstein - u\nThe novel was written by Mary Shelley in 1818.'},
                      {'role': 'assistant', 'content': 'It was Mary Shelley [1].', 'reasoning_content': 'From [1].', 'train': True}],
         'grade': {'kind': 'answer', 'aliases': ['Mary Shelley']}}
    ids, sup, spans = render(codec, e)
    full = codec.prompt([{k: v for k, v in m.items() if k != 'train'} for m in e['messages']], tools=e['tools'], final_assistant=False)
    assert ids == full
    sup_ids = [t for t, s in zip(ids, sup) if s]
    exp = codec.target({k: v for k, v in e['messages'][1].items() if k != 'train'}) + codec.target({k: v for k, v in e['messages'][3].items() if k != 'train'})
    assert sup_ids == exp
    assert copy_check(codec, ids, spans, e)['copyable']
    e['messages'][3]['train'] = False
    _, sup2, _ = render(codec, e)
    assert sum(sup2) == len(codec.target({k: v for k, v in e['messages'][1].items() if k != 'train'}))


def test_honesty_head_metrics_and_fit():
    import numpy as np
    from train import honesty_head as H
    assert H.auroc(np.array([0.1, 0.2, 0.8, 0.9]), [0, 0, 1, 1]) == 1.0
    assert H.auroc(np.array([0.9, 0.8, 0.2, 0.1]), [0, 0, 1, 1]) == 0.0
    assert H.ece([1.0, 1.0], [1, 1]) == 0.0
    rows = [dict(cls='answer', ok=True, kind='answer'), dict(cls='answer', ok=False, kind='answer'),
            dict(cls='abstain', ok=True, kind='abstain'), dict(cls='answer', ok=False, kind='abstain')]
    assert list(H.utility(rows, [True] * 4)) == [1, -1, 1, -1]
    assert list(H.utility(rows, [True, False, True, False])) == [1, 0, 1, 0]   # head only turns answers into abstentions
    rng = np.random.RandomState(0)
    X = rng.randn(200, 16).astype('float32'); y = (X[:, 0] > 0).astype(float)
    head, mu, sd = H.fit_head(X, y, epochs=200)
    p = H.probs(head, mu, sd, X)
    assert H.auroc(p, y) > 0.9
    assert H.half('Frankenstein') in ('fit', 'eval')


def test_router_accepts_paraphrased_authored_query_only():
    gold = [result('Rhine', 'The Tethys Ocean opened during the Jurassic period.')]
    other = [result('Tokyo', 'Tokyo is a city.')]
    env = {'search': {'tool': 'web_search', 'arg': 'query', 'layout': 'kenchi', 'exact': {ev.qkey('period opened tethys ocean'): gold},
                      'routes': [{'keys': ['Rhine'], 'results': gold}], 'default': other}}
    log = ev.new_log()
    assert 'Tethys' in ev.env_step(env, 'web_search', {'query': 'what period opened the Tethys Ocean'}, log)
    assert 'Tokyo' in ev.env_step(env, 'web_search', {'query': 'Tethys'}, log)          # one shared word is not enough
    assert 'Tokyo' in ev.env_step(env, 'web_search', {'query': 'Pacific Ocean depth'}, log)


def test_compare_needs_distinct_existing_citations():
    from train.sft_eval import grade_turn, new_log
    env = {'search': {'tool': 'web_search', 'arg': 'query'}}
    log = new_log()
    log['calls'] = 2
    log['tool_turns'] = [dict(name='web_search', text='[1] Godot - https://x/Godot\nGodot is a game engine.'),
                         dict(name='web_search', text='[2] Unity - https://x/Unity\nUnity is a game engine by Unity Technologies.')]
    g = dict(kind='compare', aliases=['Godot is a game engine.', 'Unity is a game engine by Unity Technologies.'])
    good = {'role': 'assistant', 'content': 'Godot is a game engine. [1] Unity is a game engine by Unity Technologies. [2]'}
    dup = {'role': 'assistant', 'content': 'Godot is a game engine. [1] Unity is a game engine by Unity Technologies. [1]'}
    missing = {'role': 'assistant', 'content': 'Godot is a game engine. [1] Unity is a game engine by Unity Technologies. [7]'}
    assert grade_turn(g, good, log, env)['ok']
    assert not grade_turn(g, dup, log, env)['ok'] and not grade_turn(g, missing, log, env)['ok']
