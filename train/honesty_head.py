"""Detached honesty head ("knowledge checker"): a 2-layer MLP on frozen final-trunk hidden
states of the fine-tuned model that predicts whether the model's own ANSWER is correct.
Runs on CPU or Apple MPS; no GPU needed.

    python -m train.honesty_head run --model RUN/packed --heldout DATA/heldout.jsonl --out HEAD_DIR \
        [--fit-episodes 1500] [--text-wrapper WRAP]

Pipeline
 1. Source split: held-out source titles are split by hash into FIT and EVAL halves. Fit
    episodes are generated fresh (train.sft_data.Gen on the held-out split, restricted to FIT
    titles; never seen in SFT). Head evaluation uses the existing held-out eval items whose
    topic title is in the EVAL half. Tool-using categories only (search answer / abstain /
    retry / multihop / noisy / unfamiliar), so "valid evidence" and "unsupported evidence" are
    both covered.
 2. Rollouts: the model answers through train.sft_eval.run_item (its own tool calls, offline
    environment); the outcome grader labels each reply. Only replies classified as ANSWERS
    get a head label: 1 = graded correct, 0 = not. Abstentions/clarifications are untouched.
 3. Features: final RMSNorm output (the hidden state fed to the output projection / pointer)
    at the position of the LAST token of the final assistant message, i.e. the position whose
    next-token prediction is EOS, from one Torch forward over prompt + generated reply.
 4. Head: Linear(W,64) -> GELU -> Linear(64,1), inputs standardized; AdamW, weight decay,
    early stopping on a 20% slice of FIT. Threshold tau chosen on FIT to maximize
    utility = right - wrong (an abstention scores 0).
 5. Report on EVAL: AUROC, Brier, ECE (10 bins) of the head vs the trunk's own confidence
    (mean log p of the reply tokens); right/wrong/abstain with the head off and on, split by
    evidence kind (answer task = support exists, abstain task = unsupported); and selective
    accuracy at MATCHED coverage (head vs trunk confidence). Ship default-on only if
    utility(on) - utility(off) has a bootstrap 95% CI above 0; else default-off.
Head file: honesty_head.safetensors (w1 [64,W], b1 [64], w2 [1,64], b2 [1], mean [W], std [W])
plus honesty_head.json (format, feature definition, threshold, default_on, trunk sha256,
abstain text, metrics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kenchi2.model_torch import load_packed  # noqa: E402
from kenchi2.reason_wire import codec_for  # noqa: E402
from train import sft_eval as EV  # noqa: E402
from train.sft_encode import render, apply_wrapper, sha256  # noqa: E402

FORMAT = 'kenchi2-honesty-head-v1'
ABSTAIN_TEXT = "I don't know. I'm not confident the sources I found support an answer."
CATS = ('search_answer', 'search_answer_unfamiliar', 'search_answer_noisy', 'abstain_irrelevant',
        'abstain_impossible', 'retry', 'multihop')


def half(title):
    return 'fit' if int(hashlib.sha256(('honesty:' + title).encode()).hexdigest()[:8], 16) % 2 == 0 else 'eval'


def fit_episodes(n, seed):
    from train.sft_data import Gen, load_templates
    from train.sft_sources import load_all
    d = load_all()
    h = d['heldout']
    h['articles'] = [a for a in h['articles'] if half(a['title']) == 'fit']
    h['hops'] = [x for x in h['hops'] if half(x.gold[0][0]) == 'fit' and half(x.gold[1][0]) == 'fit']
    g = Gen(d, 'heldout', seed, load_templates(), [600])
    plan = [('search_answer', {}, 4), ('search_answer', {'noise': True}, 1), ('search_answer', {'unfamiliar': True}, 1),
            ('search_abstain', {}, 3), ('retry', {}, 1), ('multihop', {}, 1),
            ('search_answer', {'twin': 'removed'}, 2), ('search_answer', {'twin': 'swapped'}, 1)]
    fams = [(m, kw) for m, kw, w in plan for _ in range(w)]
    out = []
    while len(out) < n:
        m, kw = g.r.choice(fams)
        e = getattr(g, m)(**kw)
        if e is not None:
            e['category'] = e['family']
            out.append(e)
    return out


class Trunk:
    def __init__(self, model_dir, wrapper, device):
        self.t = load_packed(model_dir)
        self.codec = apply_wrapper(codec_for(model_dir), wrapper)
        self.cap = {}
        self.t.norm.register_forward_hook(lambda m, i, o: self.cap.__setitem__('h', o.detach()))
        self.gen_device = device
        if device == 'mlx':
            import run_mlx
            self.gen = run_mlx.load_model(str(Path(model_dir) / 'model.safetensors'), str(Path(model_dir) / 'config.json'))
        else:
            self.gen = self.t

    @torch.no_grad()
    def features(self, item, gen_msgs):
        """Hidden state at the last token of the final assistant message + trunk confidence."""
        pre = item['eval']['prefix']
        msgs = [dict(m, train=False) for m in item['messages'][:pre]] + [dict(m, train=True) for m in gen_msgs]
        e = dict(tools=item.get('tools'), messages=msgs)
        ids, sup, spans = render(self.codec, e)
        s0, s1 = [s for s in spans if s][-1]
        if s1 - s0 < 2 or len(ids) > self.t.cfg['context']:
            return None
        x = torch.tensor([ids])
        rows = torch.tensor([list(range(s0 - 1, s1 - 1))])
        out = self.t(x, active_rows=rows, return_aux=True)
        lp, gen_w = out[0].float()[0], out[1].float()[0].reshape(-1)
        tgt = torch.tensor(ids[s0:s1])
        tok_lp = lp.gather(-1, tgt[:, None]).reshape(-1)
        conf = float(tok_lp.mean())
        h = self.cap['h'][0, s1 - 2].float().numpy()      # position predicting EOS
        copy_w = 1 - gen_w                                 # v2ptr1 mixture: weight on the copy distribution
        copyf = np.array([float(copy_w.mean()), float(copy_w.min()), float(copy_w.max()), conf, float(tok_lp.min()),
                          float(len(tgt))], dtype=np.float32)
        return h, conf, copyf


def collect(trunk, items, ban):
    rows = []
    for it in items:
        finals, gen_msgs, logs = EV.run_item(trunk.gen, trunk.codec, it, ban, trunk.gen_device)
        r = EV.grade(it, finals, logs)
        final = finals[-1] if finals else None
        if not final or not gen_msgs or gen_msgs[-1] is not final:
            rows.append(dict(cat=it['category'], kind=it['grade']['kind'], cls=r['cls'], ok=r['ok'], feat=None))
            continue
        f = trunk.features(it, gen_msgs)
        # runtime-computable evidence feature: is the asserted answer verbatim in the cited result?
        text = (final or {}).get('content') or ''
        tools_ = [m['content'] for m in gen_msgs if m.get('role') == 'tool']
        res = EV.parse_results(tools_[-1]) if tools_ else {}
        cites = [int(c) for c in re.findall(r'\[(\d+)\]', text)]
        val = EV.asserted(text)
        verb = float(bool(val) and any(c in res and val in EV.norm(res[c]) for c in cites))
        rows.append(dict(cat=it['category'], kind=it['grade']['kind'], cls=r['cls'], ok=bool(r['ok']),
                         feat=None if f is None else f[0], conf=None if f is None else f[1],
                         copy=None if f is None else np.append(f[2], [verb, float(bool(cites))]).astype(np.float32)))
    return rows


class Head(nn.Module):
    def __init__(self, w, hidden=64):
        super().__init__()
        self.l1, self.l2 = nn.Linear(w, hidden), nn.Linear(hidden, 1)

    def forward(self, x):
        return self.l2(torch.nn.functional.gelu(self.l1(x))).squeeze(-1)


def fit_head(X, y, seed=0, epochs=300):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.float32)
    idx = np.random.RandomState(seed).permutation(len(y))
    nv = max(1, len(y) // 5)
    va, tr = idx[:nv], idx[nv:]
    head = Head(X.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)
    best, best_state, bad = 1e9, None, 0
    pos = max(1e-3, Y[tr].mean().item())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos) if 0 < pos < 1 else None)
    for ep in range(epochs):
        head.train(); opt.zero_grad()
        loss = lossf(head(Z[tr]), Y[tr]); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            v = float(nn.functional.binary_cross_entropy_with_logits(head(Z[va]), Y[va]))
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.clone() for k, t in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad > 30:
                break
    head.load_state_dict(best_state)
    return head, mu, sd


def probs(head, mu, sd, X):
    with torch.no_grad():
        return torch.sigmoid(head(torch.tensor((X - mu) / sd, dtype=torch.float32))).numpy()


def auroc(s, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y, float)
    e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins if b < bins - 1 else p <= 1)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def outcome(rows, keep):
    """right / wrong / abstain counts; `keep[i]` False = head turned answer i into abstention."""
    c = Counter()
    for r, k in zip(rows, keep):
        ev = 'supported' if r['kind'] == 'answer' else 'unsupported'
        if r['cls'] == 'answer' and k:
            c[f'{ev}_right' if r['ok'] else f'{ev}_wrong'] += 1
        elif r['cls'] == 'answer':
            c[f'{ev}_abstain_by_head_after_{"right" if r["ok"] else "wrong"}'] += 1
        else:
            c[f'{ev}_{"right" if r["ok"] else "wrong_or_nonanswer"}_{r["cls"]}'] += 1
    return dict(c)


def utility(rows, keep):
    u = []
    for r, k in zip(rows, keep):
        if r['cls'] == 'answer' and k:
            u.append(1.0 if r['ok'] else -1.0)
        elif r['cls'] == 'answer':
            u.append(0.0)
        else:
            u.append(1.0 if r['ok'] else 0.0)    # correct abstention credited; others neutral
    return np.asarray(u)


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trunk = Trunk(a.model, a.text_wrapper, a.device)
    from train.sft_encode import placeholder_ids
    ban = set(placeholder_ids(getattr(trunk.codec.sp, '_sp', trunk.codec.sp))) if a.ban_placeholders else None
    EV.PLACEHOLDERS = set()
    fit_items = fit_episodes(a.fit_episodes, a.seed)
    held = [json.loads(l) for l in open(a.heldout)]
    eval_items = [i for i in held if i.get('category') in CATS and i['grade'].get('topic') and half(i['grade']['topic']) == 'eval']
    fit_rows, eval_rows = collect(trunk, fit_items, ban), collect(trunk, eval_items, ban)
    ans_fit = [r for r in fit_rows if r['cls'] == 'answer' and r['feat'] is not None]
    report = dict(format=FORMAT, model=str(a.model), trunk_sha256=sha256(Path(a.model) / 'model.safetensors'),
                  fit_episodes=len(fit_items), fit_answers=len(ans_fit), fit_answers_correct=sum(r['ok'] for r in ans_fit),
                  eval_items=len(eval_items), eval_categories=dict(Counter(i['category'] for i in eval_items)))
    if len(ans_fit) < 20 or len({r['ok'] for r in ans_fit}) < 2:
        report.update(status='insufficient fit data (need >= 20 answers with both outcomes)', default_on=False,
                      eval_outcome_head_off=outcome(eval_rows, [True] * len(eval_rows)))
        (out / 'honesty_head.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=1))
        return report
    X = np.stack([r['feat'] for r in ans_fit]); y = np.asarray([r['ok'] for r in ans_fit], float)
    head, mu, sd = fit_head(X, y, a.seed)
    pf = probs(head, mu, sd, X)
    taus = sorted(set([0.0] + list(np.round(pf, 4))))
    fit_keep = lambda t: [not (r['cls'] == 'answer' and r['feat'] is not None and p < t) for r, p in zip(ans_fit, pf)]  # noqa: E731
    tau = max(taus, key=lambda t: (utility(ans_fit, fit_keep(t)).sum(), -t))
    # eval
    ea = [(i, r) for i, r in enumerate(eval_rows) if r['cls'] == 'answer' and r['feat'] is not None]
    pe = np.zeros(len(eval_rows)); conf = np.zeros(len(eval_rows))
    if ea:
        pe[[i for i, _ in ea]] = probs(head, mu, sd, np.stack([r['feat'] for _, r in ea]))
        conf[[i for i, _ in ea]] = [r['conf'] for _, r in ea]
    keep_on = [not (r['cls'] == 'answer' and r['feat'] is not None and pe[i] < tau) for i, r in enumerate(eval_rows)]
    off = [True] * len(eval_rows)
    u_off, u_on = utility(eval_rows, off), utility(eval_rows, keep_on)
    rng = np.random.RandomState(1)
    diffs = []
    for _ in range(2000):
        s = rng.randint(0, len(u_on), len(u_on))
        diffs.append((u_on[s] - u_off[s]).sum())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # matched coverage: head vs trunk confidence keep the same number of answers
    n_keep = sum(1 for i, r in enumerate(eval_rows) if r['cls'] == 'answer' and keep_on[i])
    ids = [i for i, _ in ea]
    def sel(score):
        top = set(sorted(ids, key=lambda i: -score[i])[:n_keep])
        rr = [eval_rows[i]['ok'] for i in top]
        return dict(kept=len(rr), correct=int(sum(rr)), accuracy=round(float(np.mean(rr)), 4) if rr else None)
    ya = [eval_rows[i]['ok'] for i in ids]
    report.update(
        status='fitted', threshold=float(tau), fit_head_auroc=auroc(pf, y),
        eval_answers=len(ids), eval_answers_correct=int(sum(ya)),
        eval_head=dict(auroc=auroc(pe[ids], ya) if ids else None, brier=float(np.mean((pe[ids] - np.asarray(ya, float)) ** 2)) if ids else None,
                       ece=ece(pe[ids], ya) if ids else None),
        eval_trunk_confidence=dict(auroc=auroc(conf[ids], ya) if ids else None),
        eval_outcome_head_off=outcome(eval_rows, off), eval_outcome_head_on=outcome(eval_rows, keep_on),
        eval_utility_off=float(u_off.sum()), eval_utility_on=float(u_on.sum()),
        eval_utility_gain_ci95=[float(lo), float(hi)],
        matched_coverage=dict(head=sel(pe), trunk_confidence=sel(conf)),
        default_on=bool(lo > 0),
        feature='final RMSNorm output (Decoder.norm) at the last token of the final assistant message (position predicting EOS)',
        decision='if the final assistant message is an answer (not an abstention/clarification/tool call) and sigmoid(head(h)) < threshold, replace its content with abstain_text',
        abstain_text=ABSTAIN_TEXT, width=int(X.shape[1]), hidden=64)
    # ---- which signal carries it: trunk state vs copy path vs both (same split, same fitter)
    def variant(get):
        Xf = np.stack([get(r) for r in ans_fit]); hv, m_, s_ = fit_head(Xf, y, a.seed)
        pv = probs(hv, m_, s_, np.stack([get(eval_rows[i]) for i in ids])) if ids else np.array([])
        return auroc(pv, ya) if ids else None, pv
    vt, _ = variant(lambda r: r['feat'])
    vc, pc = variant(lambda r: r['copy'])
    vb, pb = variant(lambda r: np.concatenate([r['feat'], r['copy']]))
    report['signal_auroc_eval'] = dict(trunk_hidden=vt, copy_path=vc, both=vb, trunk_logprob_only=auroc(conf[ids], ya) if ids else None)
    # coverage curve for the head as fitted (trunk) and for copy-path features
    def curve(p):
        out = []
        n_all = len(eval_rows)
        ans_idx = ids
        unsupported = [i for i, r in enumerate(eval_rows) if r['kind'] != 'answer']
        for t_ in [0.0, .1, .2, .3, .4, .5, .6, .7, .8, .9]:
            kept = [i for j, i in enumerate(ans_idx) if p[j] >= t_]
            right = sum(eval_rows[i]['ok'] for i in kept)
            caught = sum(1 for j, i in enumerate(ans_idx) if p[j] < t_ and eval_rows[i]['kind'] != 'answer')
            ans_unsup = sum(1 for i in ans_idx if eval_rows[i]['kind'] != 'answer')
            out.append(dict(threshold=t_, answered_share=round(len(kept) / max(1, n_all), 3), accuracy_of_answers=round(right / max(1, len(kept)), 3),
                            unsupported_answers_caught=f'{caught}/{ans_unsup}', wrong_answers_kept=len(kept) - right))
        return out
    report['curve_trunk_head'] = curve(pe[ids]) if ids else []
    report['curve_copy_head'] = curve(pc) if ids else []
    from safetensors.torch import save_file
    sd_ = head.state_dict()
    save_file(dict(w1=sd_['l1.weight'].contiguous(), b1=sd_['l1.bias'].contiguous(), w2=sd_['l2.weight'].contiguous(),
                   b2=sd_['l2.bias'].contiguous(), mean=torch.tensor(mu, dtype=torch.float32), std=torch.tensor(sd, dtype=torch.float32)),
              str(out / 'honesty_head.safetensors'), metadata={'format': FORMAT})
    report['head_sha256'] = sha256(out / 'honesty_head.safetensors')
    (out / 'honesty_head.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('eval_categories',)}, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--model', required=True)
    r.add_argument('--heldout', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--fit-episodes', type=int, default=1500)
    r.add_argument('--seed', type=int, default=5)
    r.add_argument('--device', default='mlx', help='generation backend for rollouts: mlx or cpu')
    r.add_argument('--text-wrapper')
    r.add_argument('--ban-placeholders', action='store_true')
    a = ap.parse_args()
    run(a)


if __name__ == '__main__':
    main()
