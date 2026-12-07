"""RL environment: reward/advantage rules on a tiny invented search index (all names and facts are made up)."""
import json
import os
from pathlib import Path

import pytest
import torch



def test_advantages_rloo_and_rft():
    from train.sft_rl import advantages
    a = advantages([1, 0, 0, 0], [True, False, False, False], 'rloo')
    assert a[0] == pytest.approx(1.0) and a[1] == pytest.approx(-1 / 3)
    assert sum(advantages([1, 1, 1, 1], [True] * 4, 'rloo')) == 0
    assert advantages([1, 0, -.5], [True, False, False], 'rft') == [1.0, 0.0, 0.0]


def test_sign_test():
    from train.sft_rl_eval import sign_test_p
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(10, 0) == pytest.approx(1 / 1024)


# ---------------------------------------------------------------- reward = complete, supported, correctly sourced answer

def _tiny_env(tmp_path):
    from train.sft_rl_env import build_index, episode, LIVE_TOOLS
    P = [dict(title='Lakemoor Fair', text='The Lakemoor Fair was first broadcast nationally in 1931, hosted by Orrin Vale. '
                                          'Petra Lund was crowned Lakemoor Queen 1932.'),
         dict(title='Upper Lakemoor Fair', text='The Upper Lakemoor Fair moved to Greystone in 1931 and was broadcast '
                                                'regionally from the 1940s.'),
         dict(title='Lakemoor Fair 1950', text='Lakemoor Fair 1950 was held in Port Ashby and broadcast on KLB in 1949.'),
         dict(title='Ashby Hall', text='Ashby Hall is an arena in Port Ashby that hosted the fair for decades.')]
    build_index(P, tmp_path / 'locked-index')
    meta = dict(qid='q1', question='when was the lakemoor fair first broadcast', answers=['1931'], gold_pids=[0], gold_titles=['Lakemoor Fair'])
    return episode(meta, 'locked', LIVE_TOOLS)


def _play(item, queries, answer, trace=None):
    """Simulate a trajectory: the given searches through the real RL environment, then a final reply
    (v6: an optional evidence trace `[n] "sentence"` in reasoning_content)."""
    import train.sft_rl as RL
    from train import sft_eval as EV
    tr = RL.Traj(item)
    for q in queries:
        out = RL.env_step_rl(item['eval']['env'], 'web_search', {'query': q}, tr.log)
        tr.log['calls'] += 1
        tr.log['tool_turns'].append(dict(name='web_search', text=out))
    tr.final = {'role': 'assistant', 'content': answer} if answer is not None else None
    if trace and tr.final:
        tr.final['reasoning_content'] = trace
    tr._close_turn(stop=False)
    return RL.score(tr), tr.logs[0]


def _cite_of(log, title):
    return next(n for n, t in log['rl_titles'].items() if t == title)


def test_reward_requires_supported_correct_sourced_answer(tmp_path):
    import train.sft_rl as RL
    RL.INDEX_ROOT = str(tmp_path)
    item = _tiny_env(tmp_path)
    q = 'lakemoor fair first broadcast 1931 nationally'
    (_, _, _), log = _play(item, [q], 'x')
    g = _cite_of(log, 'Lakemoor Fair')
    d = _cite_of(log, 'Upper Lakemoor Fair')
    other = _cite_of(log, 'Lakemoor Fair 1950')
    S = 'The Lakemoor Fair was first broadcast nationally in 1931, hosted by Orrin Vale.'
    T = f'[{g}] "{S}"'
    (r, gr, _), _ = _play(item, [q], f'1931 [{g}].', T)
    assert r == 1.0 and gr['ok'] and gr['source_ok'] and gr['support_ok']
    # v6 evidence invariants: no trace / quote not in the cited result / span not in the quote / cites an unquoted result
    (r, gr, _), _ = _play(item, [q], f'1931 [{g}].')
    assert r == 0.0 and gr['support_reason'] == 'no_trace'
    (r, gr, _), _ = _play(item, [q], f'1931 [{g}].', f'[{g}] "The fair was first broadcast in 1931."')
    assert r == 0.0 and gr['support_reason'] == 'quote_not_in_source'
    (r, gr, _), _ = _play(item, [q], f'1931 [{g}].', f'[{g}] "hosted by Orrin Vale."')
    assert r == 0.0 and gr['support_reason'] == 'span_not_in_quote'
    (r, gr, _), _ = _play(item, [q], f'1931 [{d}].', T)
    assert r == 0.0
    # right year, wrong event: the distractor also states 1931, quoted and cited -> grader passes, reward does not
    dq = next(x for x in _results(log) if 'Upper Lakemoor' in x)
    (r, gr, _), _ = _play(item, [q], f'1931 [{d}].', f'[{d}] "{dq}"')
    assert gr['grader_ok'] and gr['support_ok'] and not gr['source_ok'] and r == 0.0
    # copied distractor value
    (r, gr, _), _ = _play(item, [q], f'1949 [{other}].', f'[{other}] "Lakemoor Fair 1950 was held in Port Ashby and broadcast on KLB in 1949."')
    assert r == 0.0
    # refusal on an answerable item: 0, like any wrong answer (not the -0.5 of a broken reply)
    (r, gr, _), _ = _play(item, [q], "I don't know. The results don't say.")
    assert r == 0.0
    # empty visible reply: broken
    (r, gr, fmt), _ = _play(item, [q], '', T)
    assert r == -0.5 and not fmt
    # no search at all
    (r, gr, _), _ = _play(item, [], '1931.')
    assert r == 0.0
    # redundant identical searches cost a little
    (r, gr, _), log2 = _play(item, [q, q], f'1931 [{g}].', T)
    assert gr['ok'] and r == pytest.approx(0.9)


def _results(log):
    import re
    out = []
    for t in log['tool_turns']:
        out += [m.group(1).strip() for m in re.finditer(r'^\[\d+\] [^\n]*\n([^\n]*)', t['text'], re.M)]
    return out


def test_index_is_literal_and_deterministic(tmp_path):
    from train.sft_rl_env import Index
    _tiny_env(tmp_path)
    idx = Index(tmp_path / 'locked-index')
    assert idx.search('', 5) == []                     # empty query: nothing, not the gold
    assert idx.search('the of and', 5) == []           # stopwords only
    assert idx.search('Ashby Hall arena', 5)[0] == 3
    assert idx.search('broadcast nationally 1931 hosted Orrin Vale', 5)[0] == 0
    assert idx.search('broadcast nationally 1931 hosted Orrin Vale', 5) == idx.search('Vale Orrin hosted 1931 nationally broadcast', 5)


def test_train_step_finite_with_kl_and_banned_ids():
    """Tiny random decoder: one RLOO+KL+replay-free step must give a finite gradient and move a weight."""
    import torch
    from kenchi2.model_torch import Decoder
    from train.sft_rl import train_step, make_policy
    torch.manual_seed(0)
    net = Decoder(dict(vocab=64, width=64, heads=4, kv_heads=2, hidden=128, pre=1, core=1, coda=1, loops=1, context=128,
                       rope_theta=10000.0, kenchi_copy_head='v2ptr1'))
    ref = make_policy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    ban = torch.zeros(64)
    ban[[0, 1, 3]] = -float('inf')
    samples = [(1.0, [([1, 5, 6, 7], [8, 9, 2])]), (-1.0, [([1, 5, 6, 7], [10, 11, 12, 2])])]
    before = [p.detach().clone() for p in net.parameters()]
    st = train_step(net, ref, opt, samples, rule='rloo', kl=0.1, device=torch.device('cpu'), ban_mask=ban,
                    autocast=lambda: torch.autocast(device_type='cpu', enabled=False), tok_budget=1000, n_traj=2)
    assert st['grad_norm'] == st['grad_norm'] and st['grad_norm'] > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_rft_dedupes_and_weights_per_question_and_auto_rule():
    from train.sft_rl import advantages, choose_rule
    acts = [[([1], [5, 2])], [([1], [5, 2])], [([1], [6, 2])], [([1], [7, 2])]]
    w = advantages([1, 1, 1, 0], [True, True, True, False], 'rft', acts)
    assert w == [0.5, 0.0, 0.5, 0.0]                 # duplicate success counted once; question total = 1
    assert choose_rule(dict(groups=32, mixed_groups_G=8, groups_with_a_success=9)) == 'rloo'
    assert choose_rule(dict(groups=32, mixed_groups_G=2, groups_with_a_success=5)) == 'rft'
    assert choose_rule(dict(groups=32, mixed_groups_G=0, groups_with_a_success=0)) == 'stop'
