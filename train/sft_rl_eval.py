"""Batched greedy held-out eval for the RL stage, plus the ship rule declared before training.

    # one model on one item file (locked factual set, direct set, dev set), batched on GPU/MPS/CPU
    python -m train.sft_rl_eval run --model M --items ITEMS.jsonl --out DIR [--index-dir ENV] [--device cuda]
    # the direct/turn-repair set from a held-out file (deterministic first-N per category)
    python -m train.sft_rl_eval make-direct --heldout HELDOUT.jsonl --out DIRECT.jsonl
    # paired comparison + ship verdict
    python -m train.sft_rl_eval compare --base-locked A --cand-locked B --base-direct C --cand-direct D

Rollouts are train.sft_rl.rollout (greedy, 160-token reply budget, at most 3 tool calls: the
train.sft_eval.run_item protocol, batched) and grading is train.sft_rl.score (train.sft_eval.grade,
plus for shared-index items a cited result from an annotated positive passage title). Retrieval
for the locked set is the frozen held-out BM25 index (train.sft_rl_env), deterministic, so both
models see identical results for identical queries.

SHIP RULE (declare it before any RL run):
on the LOCKED set (held-out retrieval questions over the held-out index, never trained on, not used for
snapshot selection -- the separate dev set is) and the DIRECT set (50 direct-answer / conversation
items), the RL model ships only if ALL hold:
  1. supported-correct completions rise by >= 5.0 percentage points on the locked set;
  2. the paired bootstrap (10,000 resamples over questions) lower 95% bound of that rise is > 0;
  3. wrong answers (an answer that is not supported-correct) do not increase on the locked set;
  4. direct-set failures rise by at most 2;
  5. parse/format-invalid replies rise by at most 1 across both sets.
Otherwise the frozen SFT model ships. Refusals are failures everywhere (v6 has no refusal targets).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GROUNDED = {'answer', 'number', 'compare'}
UNSUPPORTED = {'abstain', 'decline_guess'}
EXCLUDE = {'python', 'long_context'}


def group_of(item):
    k = (item.get('grade') or {}).get('kind')
    return 'grounded' if k in GROUNDED else 'unsupported' if k in UNSUPPORTED else 'other'


def half_of(item_id):
    return 'test' if int(hashlib.sha256(str(item_id).encode()).hexdigest(), 16) % 2 else 'dev'


def load_items(path, categories='', limit=0):
    items = [json.loads(l) for l in open(path)]
    if categories:
        keep = set(categories.split(','))
        items = [i for i in items if i.get('category') in keep]
    else:
        items = [i for i in items if i.get('category') not in EXCLUDE]
    import train.sft_rl as RL
    for n, i in enumerate(items):
        i.setdefault('id', f'item-{n:05d}')
        srch = ((i.get('eval') or {}).get('env') or {}).get('search')
        if srch and srch.get('index') and RL.CONTINUE_NUMBERING:
            srch['continue_numbering'] = True
    if limit:
        seen, kept = Counter(), []
        for i in items:
            if seen[i['category']] < limit:
                kept.append(i)
                seen[i['category']] += 1
        items = kept
    return items


def evaluate(model, codec, items_path, out, categories='', limit=0, **rk):
    from train.sft_rl import rollout, score
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(items_path, categories, limit)
    t = time.time()
    trs = rollout(model, codec, items, greedy=True, **rk)
    rows = []
    with open(out / 'transcripts.jsonl', 'w') as f:
        for it, tr in zip(items, trs):
            _, r, fmt = score(tr)
            row = dict(id=it['id'], category=it['category'], group=group_of(it), ok=bool(r['ok']), retrieved_gold=r.get('retrieved_gold'),
                       grader_ok=r.get('grader_ok'), source_ok=r.get('source_ok'), queries=[q for l in tr.logs for q in l['queries']],
                       parse_error=int(r.get('parse_error', 0) > 0), format_ok=bool(fmt), cls=r.get('cls'),
                       cited_supported=bool(r.get('supported_cites')) and not r.get('fabricated_cites'),
                       final=tr.finals[-1] if tr.finals else None, generated=tr.msgs[it['eval']['prefix']:])
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    s = summarize(rows)
    s['seconds'] = round(time.time() - t, 1)
    s['items'] = str(items_path)
    (out / 'summary.json').write_text(json.dumps(s, indent=1) + '\n')
    return s


def summarize(rows):
    cats = defaultdict(Counter)
    groups = Counter()
    for r in rows:
        c = cats[r['category']]
        c['n'] += 1
        c['ok'] += r['ok']
        c['parse_error'] += r['parse_error']
        c['format_bad'] += not r['format_ok']
        g = r['group']
        groups[g + '_n'] += 1
        groups[g + '_ok'] += r['ok']
        groups['parse_error'] += r['parse_error']
        groups['format_bad'] += not r['format_ok']
        groups['n'] += 1
    return dict(groups=dict(groups), categories={k: dict(v) for k, v in sorted(cats.items())})


def read_rows(d):
    return {r['id']: r for r in (json.loads(l) for l in open(Path(d) / 'transcripts.jsonl'))}


def sign_test_p(wins, losses):
    """One-sided exact binomial p-value for wins >= observed under p = 1/2 (reported alongside)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def bootstrap_lower(diffs, n=10000, seed=0, q=0.025):
    import random
    r = random.Random(seed)
    m = len(diffs)
    if not m:
        return 0.0
    means = sorted(sum(diffs[r.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(q * n)]


def is_wrong(row):
    return (row.get('cls') == 'answer') and not row['ok']


def compare(base_locked, cand_locked, base_direct, cand_direct):
    A, B = read_rows(base_locked), read_rows(cand_locked)
    ids = sorted(i for i in A if i in B)
    diffs = [int(B[i]['ok']) - int(A[i]['ok']) for i in ids]
    n = max(1, len(ids))
    ok_a, ok_b = sum(A[i]['ok'] for i in ids), sum(B[i]['ok'] for i in ids)
    wrong_a, wrong_b = sum(is_wrong(A[i]) for i in ids), sum(is_wrong(B[i]) for i in ids)
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    delta = 100.0 * (ok_b - ok_a) / n
    lo = 100.0 * bootstrap_lower(diffs)
    C, D = read_rows(base_direct), read_rows(cand_direct)
    dids = sorted(i for i in C if i in D)
    fail_c, fail_d = sum(not C[i]['ok'] for i in dids), sum(not D[i]['ok'] for i in dids)
    fmt_a = sum(not A[i]['format_ok'] for i in ids) + sum(not C[i]['format_ok'] for i in dids)
    fmt_b = sum(not B[i]['format_ok'] for i in ids) + sum(not D[i]['format_ok'] for i in dids)
    refus_a = sum(A[i].get('cls') == 'abstain' for i in ids)
    refus_b = sum(B[i].get('cls') == 'abstain' for i in ids)
    checks = {
        'locked supported-correct +>=5.0 pts': delta >= 5.0,
        'paired bootstrap lower 95% > 0': lo > 0,
        'wrong answers not increased': wrong_b <= wrong_a,
        # v6 direct set (577 items, train.sft_rl_v6 direct): total +<=5 and every group +<=2; a <=60-item set keeps +<=2
        ('direct failures +<=5, each group +<=2' if len(dids) > 60 else 'direct failures +<=2'):
            (fail_d - fail_c <= 5 and all(v <= 2 for v in group_rise(C, D, dids).values())) if len(dids) > 60 else fail_d - fail_c <= 2,
        'parse/format-invalid +<=1': fmt_b - fmt_a <= 1,
    }
    per_cat = defaultdict(Counter)
    for i in dids:
        pc = per_cat[C[i]['category']]
        pc['n'] += 1
        pc['base'] += C[i]['ok']
        pc['cand'] += D[i]['ok']
    return dict(locked=dict(n=len(ids), base_ok=ok_a, cand_ok=ok_b, delta_pts=round(delta, 2), bootstrap_lower95_pts=round(lo, 2),
                            wins=wins, losses=losses, sign_p=round(sign_test_p(wins, losses), 5), base_wrong=wrong_a, cand_wrong=wrong_b,
                            base_refusals=refus_a, cand_refusals=refus_b,
                            base_retrieved_gold=sum(A[i].get('retrieved_gold', False) for i in ids),
                            cand_retrieved_gold=sum(B[i].get('retrieved_gold', False) for i in ids)),
                direct=dict(n=len(dids), base_fail=fail_c, cand_fail=fail_d, group_failure_rise=group_rise(C, D, dids), categories={k: dict(v) for k, v in sorted(per_cat.items())}),
                format_invalid=dict(base=fmt_a, cand=fmt_b), checks=checks, ship=all(checks.values()))


DIRECT_GROUPS = dict(math=('calc', 'calc_unfamiliar', 'direct_chain', 'math_'), writing_chat=('chat', 'chat_v6', 'clarify', 'writing', 'writing_v6'),
                     identity=('identity',), definition=('definition', 'definition_invented', 'compare', 'followup_swap'),
                     context=('context_answer', 'retrieval_context'))


def direct_group(cat):
    for g, cs in DIRECT_GROUPS.items():
        if any(cat == c or (c.endswith('_') and cat.startswith(c)) or (c == 'identity' and cat.startswith('identity')) for c in cs):
            return g
    return 'other'


def group_rise(C, D, dids):
    rise = Counter()
    for i in dids:
        rise[direct_group(C[i]['category'])] += int(not D[i]['ok']) - int(not C[i]['ok'])
    return dict(rise)


DIRECT_PLAN = [('chat', 12), ('clarify', 12), ('identity', 13), ('identity_unfamiliar', 6), ('calc', 7),
               ('direct_chain', 12), ('identity_ellipsis', 6), ('math_fact', 6), ('followup_swap', 6)]


def make_direct(heldout, out, total=50):
    """Deterministic direct-answer/conversation set: first-N per category in DIRECT_PLAN order,
    using the v6 categories when the file has them, capped at `total` items."""
    items = [json.loads(l) for l in open(heldout)]
    by = defaultdict(list)
    for it in items:
        by[it['category']].append(it)
    have_v6 = any(c in by for c in ('direct_chain', 'identity_ellipsis', 'math_fact'))
    plan = [(c, k) for c, k in DIRECT_PLAN if (c in ('direct_chain', 'identity_ellipsis', 'math_fact', 'followup_swap')) == have_v6
            or c in ('chat', 'clarify')]
    picked = []
    for c, k in plan:
        picked += by.get(c, [])[:k]
    picked = picked[:total]
    with open(out, 'w') as f:
        for it in picked:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    print(json.dumps(Counter(i['category'] for i in picked)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--model', required=True)
    r.add_argument('--tokenizer', default=None)
    r.add_argument('--items', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--device', default='auto')
    r.add_argument('--categories', default='')
    r.add_argument('--limit-per-category', type=int, default=0)
    r.add_argument('--max-batch', type=int, default=0)
    r.add_argument('--index-dir', default='.')
    r.add_argument('--continue-numbering', action='store_true', help='v6 wire for shared-index searches')
    r.add_argument('--loops', type=int, default=2, help='recurrent loops (pinned; train.sft_rl.pin_loops)')
    c = sub.add_parser('compare')
    for k in ('base-locked', 'cand-locked', 'base-direct', 'cand-direct'):
        c.add_argument('--' + k, required=True)
    pp = sub.add_parser('parity', help='per-item agreement with train.sft_eval transcripts of the same model and items')
    pp.add_argument('--mine', required=True, help='sft_rl_eval run --out DIR')
    pp.add_argument('--theirs', required=True, help='train.sft_eval --out DIR')
    m = sub.add_parser('make-direct')
    m.add_argument('--heldout', required=True)
    m.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'compare':
        res = compare(a.base_locked, a.cand_locked, a.base_direct, a.cand_direct)
        print(json.dumps(res, indent=1))
        return 0
    if a.cmd == 'parity':
        mine = read_rows(a.mine)
        theirs = {r['id']: r for r in (json.loads(l) for l in open(Path(a.theirs) / 'transcripts.jsonl'))}
        ids = [i for i in mine if i in theirs]
        agree = sum(bool(mine[i]['ok']) == bool(theirs[i]['result']['ok']) for i in ids)
        dis = [dict(id=i, category=mine[i]['category'], mine=mine[i]['ok'], theirs=theirs[i]['result']['ok']) for i in ids
               if bool(mine[i]['ok']) != bool(theirs[i]['result']['ok'])]
        print(json.dumps(dict(n=len(ids), agree=agree, disagreements=dis[:30]), indent=1))
        return 0
    if a.cmd == 'make-direct':
        make_direct(a.heldout, a.out)
        return 0
    import torch
    from train import sft_eval as EV
    import train.sft_rl as RL
    from train.sft_rl import ban_setup, load_codec, load_policy, pick_device
    RL.INDEX_ROOT = a.index_dir
    RL.CONTINUE_NUMBERING = a.continue_numbering
    RL.LOOPS = a.loops
    dev = pick_device(a.device)
    pol = load_policy(a.model, dev)
    net = pol
    codec = load_codec(a.model, a.tokenizer)
    ph, _, mask = ban_setup(codec, net.cfg['vocab'], dev)
    EV.PLACEHOLDERS = ph
    with torch.no_grad():
        s = evaluate(pol, codec, a.items, a.out, a.categories, a.limit_per_category, ban_mask=mask, placeholders=ph,
                     max_new=160, max_batch=a.max_batch or (512 if dev.type == 'cuda' else 32))
    print(json.dumps(s['groups']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
