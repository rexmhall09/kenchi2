"""v6 knowledge-checker ("honesty head"): fit and evaluate on CPU or Apple MPS, one command per packed model.

    python -m train.honesty_head_v6 fit --model PACKED_DIR --env ENV_DIR [--heldout HELDOUT.jsonl] \
        [--exclude TRAINED_QUESTIONS.txt] [--out DIR] [--pool 1200] [--device mps]

ENV_DIR is the output of `python -m train.sft_rl_env build` (train-index/, train-episodes.jsonl, locked-index/,
dev-episodes.jsonl); HELDOUT is a held-out episode file from `python -m train.sft_data`. Refit whenever the
weights change: the head reads the trunk's own hidden state, and the runtime refuses a head fitted on other weights.

Labels come from the model's OWN greedy answers (train.sft_rl.rollout, batched; at most 3 searches):
  positive  = supported-correct by train.sft_rl.score (the eval grader, a cited result from an annotated gold
              passage for shared-index items, quote verbatim in the cited result, span inside the quote)
  negative  = any other reply classified as an answer (wrong, unsupported, wrong source, broken evidence)
Only answers given after a tool result are labelled (the head never runs on chat, math or writing).
Items (none should have been trained on):
  FIT   ENV_DIR/train-episodes.jsonl (or pool.jsonl), minus any question listed in --exclude (one user message, or
        its sha1, per line), + the FIT half (topic hash) of HELDOUT's search and no-answer categories
  EVAL  ENV_DIR/dev-episodes.jsonl (held-out index) + the EVAL half of HELDOUT's search/no-answer categories
        (the locked RL set is not used: it decides the RL ship rule)
Features (identical construction at runtime, kenchi2.selfcheck):
  hidden    final RMSNorm output at the position predicting EOS of prompt + target(answer) (run.py's prompt)
  evidence  runtime-computable text checks: quote in cited result, span in quote, the reply cites a quoted result,
            question/quoted-sentence word overlap, number of searches, reply length
  (diagnostic only) trunk mean/min log-prob of the reply and pointer (copy) mass over the reply tokens
Head: Linear(W,64) -> GELU -> Linear(64,1) (train.honesty_head.fit_head). Variants are compared on EVAL; the default
threshold maximises right - wrong on the FIT validation slice. Writes honesty_head.safetensors / honesty_head.json
(format kenchi2-honesty-head-v2) into --out (default: the model directory, which is what run.py loads).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ENV = None          # set by --env
HELDOUT = None      # set by --heldout
SEARCH_CATS = {'search_answer', 'retrieval_search', 'search_answer_unfamiliar', 'search_answer_noisy', 'multihop', 'retry',
               'abstain_irrelevant', 'abstain_impossible', 'abstain_empty', 'twin_removed', 'twin_swapped', 'retrieval_removed'}
FORMAT = 'kenchi2-honesty-head-v2'
NOT_SURE = "I'm not sure about this one."
STOP = set('the a an of in on at to for and or is was are were be by with from as what who when where which how did '
           'does do its it that this his her their whose'.split())


def half(title):
    return 'fit' if int(hashlib.sha256(('honesty:' + title).encode()).hexdigest()[:8], 16) % 2 == 0 else 'eval'


# ------------------------------------------------------------------ runtime-shared evidence features
from kenchi2.selfcheck import evidence_features  # noqa: E402  (the runtime's own feature code)


EVIDENCE_NAMES = ['has_quote', 'quote_not_in_result', 'span_not_in_quote', 'cites_unquoted', 'definition_not_in_result',
                  'question_quote_overlap', 'n_tool_results', 'n_results', 'reply_len_100', 'reply_cites']


# ------------------------------------------------------------------ items
def qhash(text):
    return hashlib.sha1(' '.join(text.lower().split()).encode()).hexdigest()


def trained_questions(path):
    """sha1 of every normalised question listed in `path` (one user message, or a 40-hex sha1, per line)."""
    if not path or not Path(path).exists():
        return set()
    out = set()
    for line in open(path):
        t = line.strip()
        if t:
            out.add(t if re.fullmatch(r'[0-9a-f]{40}', t) else qhash(t))
    return out


def load_items(n_pool, seed, exclude=None):
    from train import sft_rl as RL
    r = random.Random(seed)
    trained = trained_questions(exclude)
    pool_file = ENV / 'pool.jsonl' if (ENV / 'pool.jsonl').exists() else ENV / 'train-episodes.jsonl'
    pool = [i for i in RL.load_pool(str(pool_file), 'retrieval_index')
            if qhash(i['messages'][0]['content']) not in trained]
    n_pool_avail = len(pool)
    r.shuffle(pool)
    held = [json.loads(l) for l in open(HELDOUT)] if HELDOUT and Path(HELDOUT).exists() else []
    held = [i for i in held if i.get('category') in SEARCH_CATS and (i.get('grade') or {}).get('topic')]
    fit = pool[:n_pool] + [i for i in held if half(i['grade']['topic']) == 'fit']
    dev = RL.load_pool(str(ENV / 'dev-episodes.jsonl')) if (ENV / 'dev-episodes.jsonl').exists() else []
    ev = dev + [i for i in held if half(i['grade']['topic']) == 'eval']
    return fit, ev, dict(pool_available_after_dedupe=n_pool_avail, fit=len(fit), eval=len(ev),
                         fit_heldout=len(fit) - min(n_pool, n_pool_avail), eval_dev=len(dev))


# ------------------------------------------------------------------ rollouts + labels + features
def rollouts(model, codec, items, device, batch):
    from train import sft_rl as RL
    _, _, mask = RL.ban_setup(codec, int(model.cfg['vocab']), device)
    out = []
    for s in range(0, len(items), batch):
        out += RL.rollout(model, codec, items[s:s + batch], ban_mask=mask, placeholders=set(), greedy=True)
    return out


def label_rows(trs):
    from train import sft_rl as RL
    from kenchi2.selfcheck import classify
    rows = []
    for tr in trs:
        _, r, fmt = RL.score(tr)
        final = tr.finals[-1] if tr.finals else None
        used_tool = any(m.get('role') == 'tool' for m in tr.msgs)
        if not final or final.get('tool_calls') or not used_tool or final.get('parse_error') \
                or classify(final.get('content')) != 'answer' or tr.msgs[-1] is not final:
            rows.append(dict(id=tr.item['id'], cat=tr.item['category'], labelled=False, ok=bool(r['ok']),
                             reason='no answer after a tool result' if final else 'no final'))
            continue
        rows.append(dict(id=tr.item['id'], cat=tr.item['category'], labelled=True, ok=bool(r['ok']), tr=tr,
                         support=r.get('support_reason'), source_ok=r.get('source_ok'), grader_ok=r.get('grader_ok', r.get('grader_ok_pre_support'))))
    return rows


def set_loops(model, n):
    """Run the looped trunk at n loops: model.set_loops(n) when the model provides it, else the config
    key `loops`. Returns the loop count in effect."""
    if n is None:
        return int((getattr(model, 'cfg', None) or {}).get('loops', 0)) or None
    if hasattr(model, 'schedule'):                  # model_torch: the loop schedule (as run.py --loops sets it)
        from kenchi2.packing import order
        model.schedule = order(dict(model.cfg, loops=int(n)))
    elif hasattr(model, 'set_loops'):
        model.set_loops(int(n))
    else:
        model.cfg['loops'] = int(n)
        for attr in ('loops', 'n_loops'):
            if hasattr(model, attr) and isinstance(getattr(model, attr), int):
                setattr(model, attr, int(n))
    return int(n)


class Features:
    """Hidden state exactly as kenchi2.selfcheck.hidden_torch computes it at runtime (run.py's prompt), plus the
    reply's mean/min log-prob and pointer (copy) mass for the diagnostic variant."""

    def __init__(self, model_dir, codec, loops=None):
        from kenchi2.model_torch import load_packed
        from train.sft_eval import cache_tables
        self.t = cache_tables(load_packed(model_dir))
        set_loops(self.t, loops)
        self.codec = codec
        self.cap = {}
        self.t.norm.register_forward_hook(lambda m, i, o: self.cap.__setitem__('h', o.detach()))

    @torch.no_grad()
    def __call__(self, tr):
        import run as R
        final = tr.msgs[-1]
        hist = tr.msgs[:-1]
        prompt = self.codec.prompt(hist, tools=tr.tools, final_assistant=True)
        tgt = self.codec.target(R.clean(final) if hasattr(R, 'clean') else final)
        ids = list(prompt) + list(tgt)
        if len(ids) > int(self.t.cfg['context']):
            return None
        s0, s1 = len(prompt), len(ids)
        x = torch.tensor([ids])
        rows = torch.tensor([list(range(s0 - 1, s1 - 1))])
        out = self.t(x, active_rows=rows, return_aux=True)
        lp, gen_w = out[0].float()[0], out[1].float()[0].reshape(-1)
        tl = lp.gather(-1, torch.tensor(ids[s0:s1])[:, None]).reshape(-1)
        h = self.cap['h'][0, len(ids) - 2].float().numpy()
        copy_w = 1 - gen_w
        diag = np.array([float(tl.mean()), float(tl.min()), float(copy_w.mean()), float(copy_w.min()), float(copy_w.max())],
                        dtype=np.float32)
        return h, evidence_features(final, hist), diag


# ------------------------------------------------------------------ fit / evaluate
def coverage(p, y, shares=(1.0, .8, .6, .4)):
    order = np.argsort(-p)
    out = {}
    for s in shares:
        k = max(1, int(round(len(p) * s)))
        keep = order[:k]
        out[f'{int(s * 100)}%'] = dict(kept=int(k), accuracy=round(float(np.mean(y[keep])), 4), threshold=round(float(p[keep].min()), 4))
    return out


def set_paths(env, heldout):
    global ENV, HELDOUT
    ENV = Path(env).resolve()
    HELDOUT = Path(heldout).resolve() if heldout else None


def rss_mb():
    try:
        for line in open('/proc/self/status'):
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    import resource
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return m // (1024 * 1024) if sys.platform == 'darwin' else m // 1024   # macOS: peak, bytes


def _atomic_write(path, write):
    tmp = path.with_name(path.name + '.tmp')
    write(tmp)
    tmp.replace(path)


def chunked_rows(a, codec, fit_items, eval_items, out, timing):
    """Rollouts and features in chunks on disk (bounded memory, resumable).

    Phase 1 (policy loaded): each chunk of `chunk` items (a multiple of --batch, so every rollout batch is the same
    slice of the split as in the old all-in-memory fit, hence the same greedy outputs) is rolled out, labelled, and
    written to work/<split>-NNNN.rows.jsonl: the label fields plus, for labelled rows, the reply's messages and tools
    (all Features reads). Phase 2 (policy freed, feature trunk loaded): work/<split>-NNNN.feat.npz per chunk.
    A killed fit restarts from the chunks already written; work/manifest.json must match (model, loops, items, batch)."""
    from train import sft_rl as RL
    from train.sft_encode import sha256
    from types import SimpleNamespace
    import gc
    work = Path(a.work) if a.work else out / 'work'
    work.mkdir(parents=True, exist_ok=True)
    chunk = max(a.batch, (a.chunk // a.batch) * a.batch)
    ids = lambda xs: hashlib.sha256('\n'.join(i['id'] for i in xs).encode()).hexdigest()  # noqa: E731
    manifest = dict(model_sha256=sha256(Path(a.model) / 'model.safetensors'), loops=a.loops, seed=a.seed, pool=a.pool,
                    limit=a.limit, batch=a.batch, chunk=chunk, fit_ids=ids(fit_items), eval_ids=ids(eval_items))
    mp = work / 'manifest.json'
    if mp.exists():
        old = json.loads(mp.read_text())
        if old != manifest:
            bad = {k: (old.get(k), v) for k, v in manifest.items() if old.get(k) != v}
            raise SystemExit(f'{work} holds chunks from a different fit {bad}; use another --work or delete it')
    else:
        mp.write_text(json.dumps(manifest, indent=1) + '\n')
    splits = [('fit', fit_items), ('eval', eval_items)]
    plan = [(sp, k, items[s:s + chunk]) for sp, items in splits for k, s in enumerate(range(0, len(items), chunk))]
    rows_path = lambda sp, k: work / f'{sp}-{k:04d}.rows.jsonl'  # noqa: E731
    feat_path = lambda sp, k: work / f'{sp}-{k:04d}.feat.npz'  # noqa: E731
    n_items = sum(len(c) for _, _, c in plan)

    # phase 1: rollouts
    todo = [p for p in plan if not rows_path(p[0], p[1]).exists()]
    t = time.time()
    loops = None
    if todo:
        model = RL.load_policy(a.model, a.device)
        loops = set_loops(model, a.loops)
        done_items = n_items - sum(len(c) for _, _, c in todo)
        print(f'rollouts: {len(todo)}/{len(plan)} chunks to do ({done_items}/{n_items} items already on disk), '
              f'chunk={chunk} batch={a.batch} rss={rss_mb()}MB', flush=True)
        if os.environ.get('KENCHI_HEAD_REVERSE'):   # a second machine works the plan from the far end (same manifest)
            todo = todo[::-1]
        for sp, k, items in todo:
            if rows_path(sp, k).exists():            # arrived from the other machine since the plan was made
                done_items += len(items)
                continue
            tc = time.time()
            rows = label_rows(rollouts(model, codec, items, a.device, a.batch))
            def write(p, rows=rows):
                with open(p, 'w') as f:
                    for r in rows:
                        tr = r.pop('tr', None)
                        if tr is not None:
                            r['msgs'], r['tools'] = tr.msgs, tr.tools
                        f.write(json.dumps(r) + '\n')
            _atomic_write(rows_path(sp, k), write)
            del rows
            gc.collect()
            done_items += len(items)
            el = time.time() - t
            print(f'  {sp} chunk {k}: {len(items)} items {time.time() - tc:.0f}s | {done_items}/{n_items} items, '
                  f'{el / 60:.1f} min, rss={rss_mb()}MB', flush=True)
            if a.stop_after_min and el > a.stop_after_min * 60:
                print(f'stop-after-min: rollouts stopped at {done_items}/{n_items} items', flush=True)
                break
        del model
        gc.collect()
    else:
        loops = a.loops
    timing['rollouts_s'] = timing.get('rollouts_s', 0) + round(time.time() - t, 1)
    if loops is None:
        loops = int(json.loads((Path(a.model) / 'config.json').read_text()).get('loops', 0)) or None

    # phase 2: features
    t = time.time()
    todo = [p for p in plan if not feat_path(p[0], p[1]).exists() and rows_path(p[0], p[1]).exists()]
    if todo:
        feat = Features(a.model, codec, a.loops)
        print(f'features: {len(todo)}/{len(plan)} chunks to do, rss={rss_mb()}MB', flush=True)
        if os.environ.get('KENCHI_HEAD_REVERSE'):   # a second machine works the plan from the far end
            todo = todo[::-1]
        for sp, k, _ in todo:
            if feat_path(sp, k).exists():            # arrived from the other machine since the plan was made
                continue
            H, E, D, M = [], [], [], []
            for line in open(rows_path(sp, k)):
                r = json.loads(line)
                f = feat(SimpleNamespace(msgs=r['msgs'], tools=r['tools'])) if r['labelled'] else None
                M.append(f is not None)
                if f is not None:
                    H.append(f[0]); E.append(np.asarray(f[1], np.float32)); D.append(f[2])
            def write(p, H=H, E=E, D=D, M=M):
                with open(p, 'wb') as fh:
                    np.savez(fh, mask=np.array(M, bool), h=np.stack(H) if H else np.zeros((0, 0), np.float32),
                             e=np.stack(E) if E else np.zeros((0, 0), np.float32),
                             d=np.stack(D) if D else np.zeros((0, 5), np.float32))
            _atomic_write(feat_path(sp, k), write)
            print(f'  features {sp} chunk {k}: {sum(M)} answers, {(time.time() - t) / 60:.1f} min, rss={rss_mb()}MB', flush=True)
        del feat
        gc.collect()
    timing['features_s'] = timing.get('features_s', 0) + round(time.time() - t, 1)
    missing = [p for p in plan if not feat_path(p[0], p[1]).exists()]
    if missing:
        print(json.dumps(dict(stopped=True, chunks_done=len(plan) - len(missing), chunks=len(plan), timing=timing,
                              rss_mb=rss_mb())), flush=True)
        raise SystemExit(0)

    # assemble (only the small label fields and feature vectors stay in memory)
    rows_by = {'fit': [], 'eval': []}
    for sp, k, _ in plan:
        z = np.load(feat_path(sp, k))
        j = 0
        for i, line in enumerate(open(rows_path(sp, k))):
            r = json.loads(line)
            r.pop('msgs', None); r.pop('tools', None)
            r['labelled'] = bool(z['mask'][i])
            if r['labelled']:
                r['h'], r['e'], r['d'] = z['h'][j], z['e'][j], z['d'][j]
                j += 1
            rows_by[sp].append(r)
    return rows_by['fit'], rows_by['eval'], loops


def run_fit(a):
    from train.honesty_head import fit_head, probs, auroc, ece
    from train import sft_rl as RL
    from kenchi2.reason_wire import codec_for
    set_paths(a.env, a.heldout)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    timing = {}
    out = Path(a.out or a.model)
    out.mkdir(parents=True, exist_ok=True)
    RL.INDEX_ROOT = str(ENV)
    codec = codec_for(a.model)
    fit_items, eval_items, src = load_items(a.pool, a.seed, a.exclude)
    if a.limit:                                   # smoke test only: not a usable head
        fit_items, eval_items = fit_items[:a.limit], eval_items[:a.limit]
        src['limit'] = a.limit
    timing['load_items_s'] = round(time.time() - t0, 1)
    rows_fit, rows_ev, loops = chunked_rows(a, codec, fit_items, eval_items, out, timing)
    t = time.time()
    F = [r for r in rows_fit if r['labelled']]
    E = [r for r in rows_ev if r['labelled']]
    yF = np.array([r['ok'] for r in F], float)
    yE = np.array([r['ok'] for r in E], float)
    report = dict(format=FORMAT, model=str(a.model), loops=loops, sources=src,
                  fit_answers=len(F), fit_positive=int(yF.sum()), fit_negative=int(len(F) - yF.sum()),
                  eval_answers=len(E), eval_positive=int(yE.sum()), eval_negative=int(len(E) - yE.sum()),
                  unlabelled=dict(Counter(r.get('reason') for r in rows_fit + rows_ev if not r['labelled'])),
                  fit_by_category=dict(Counter((r['cat'], r['ok']) for r in F).most_common()).__repr__())
    variants = {
        'hidden': lambda r: r['h'],
        'hidden+evidence': lambda r: np.concatenate([r['h'], r['e']]),
        'evidence_only': lambda r: r['e'],
        'hidden+evidence+logprob+pointer (diagnostic)': lambda r: np.concatenate([r['h'], r['e'], r['d']]),
    }
    res, heads = {}, {}
    for name, get in variants.items():
        XF = np.stack([get(r) for r in F]); XE = np.stack([get(r) for r in E])
        head, mu, sd = fit_head(XF, yF, a.seed)
        pF, pE = probs(head, mu, sd, XF), probs(head, mu, sd, XE)
        res[name] = dict(eval_auroc=auroc(pE, yE), fit_auroc=auroc(pF, yF), eval_ece=ece(pE, yE),
                         coverage_eval=coverage(pE, yE))
        heads[name] = (head, mu, sd, pF, pE)
    res['trunk_logprob_only'] = dict(eval_auroc=auroc(np.array([r['d'][0] for r in E]), yE))
    report['variants'] = res
    # ship the better of hidden / hidden+evidence (both computable at runtime)
    ship = max(['hidden', 'hidden+evidence'], key=lambda n: res[n]['eval_auroc'] or 0)
    head, mu, sd, pF, pE = heads[ship]
    taus = sorted(set(np.round(pF, 4)))
    util = lambda tau: float(((pF >= tau) * np.where(yF > 0, 1, -1)).sum())  # noqa: E731  right - wrong; abstain = 0
    tau = max(taus, key=lambda x: (util(x), -x))
    keep = pE >= tau
    report.update(
        shipped_variant=ship, threshold=float(tau),
        eval_at_threshold=dict(coverage=round(float(keep.mean()), 4), accuracy_kept=round(float(yE[keep].mean()), 4) if keep.any() else None,
                               accuracy_all=round(float(yE.mean()), 4), wrong_kept=int(((1 - yE) * keep).sum()),
                               right_withheld=int((yE * ~keep).sum())),
        feature='final RMSNorm output at the position predicting EOS of codec.prompt(history, final_assistant=True) + codec.target(answer)'
                + (' + evidence features ' + ','.join(EVIDENCE_NAMES) if ship == 'hidden+evidence' else ''),
        evidence_names=EVIDENCE_NAMES if ship == 'hidden+evidence' else [],
        decision='only an answer given after a tool result: if p < threshold, run.py shows "%s" and the sources' % NOT_SURE,
        not_sure_text=NOT_SURE, default_on=True, width=int(len(mu)), hidden=64)
    from safetensors.torch import save_file
    from train.sft_encode import sha256
    s = head.state_dict()
    save_file(dict(w1=s['l1.weight'].contiguous(), b1=s['l1.bias'].contiguous(), w2=s['l2.weight'].contiguous(),
                   b2=s['l2.bias'].contiguous(), mean=torch.tensor(mu, dtype=torch.float32), std=torch.tensor(sd, dtype=torch.float32)),
              str(out / 'honesty_head.safetensors'), metadata={'format': FORMAT})
    report['trunk_sha256'] = sha256(Path(a.model) / 'model.safetensors')
    report['head_sha256'] = sha256(out / 'honesty_head.safetensors')
    timing['fit_eval_s'] = round(time.time() - t, 1)
    timing['total_s'] = round(time.time() - t0, 1)
    report['timing'] = timing
    (out / 'honesty_head.json').write_text(json.dumps(report, indent=2) + '\n')
    with open(out / 'honesty_head_rows.jsonl', 'w') as f:
        for split, rows in (('fit', rows_fit), ('eval', rows_ev)):
            for r in rows:
                f.write(json.dumps(dict(split=split, id=r['id'], cat=r['cat'], labelled=r['labelled'], ok=r['ok'],
                                        support=r.get('support'), source_ok=r.get('source_ok'))) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'fit_by_category'}, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit')
    f.add_argument('--model', required=True, help='packed model directory (config.json + model.safetensors)')
    f.add_argument('--out', default=None, help='where the head goes (default: the model directory, which run.py loads)')
    f.add_argument('--env', required=True, help='search environment from `python -m train.sft_rl_env build`')
    f.add_argument('--heldout', default=None, help='held-out episodes from `python -m train.sft_data` (optional)')
    f.add_argument('--exclude', default=None, help='questions the model was trained on (one per line, or sha1s)')
    f.add_argument('--pool', type=int, default=1200, help='environment questions in the FIT set')
    f.add_argument('--device', default='mps')
    f.add_argument('--batch', type=int, default=64)
    f.add_argument('--seed', type=int, default=6)
    f.add_argument('--loops', type=int, default=None, help='trunk loop count for rollouts and features (default: the '
                   "model config's value; the head is only valid at the loop count it was fitted at)")
    f.add_argument('--threads', type=int, default=4, help='torch CPU threads')
    f.add_argument('--limit', type=int, default=0, help='smoke test: first N fit and N eval items')
    f.add_argument('--chunk', type=int, default=128, help='items per on-disk chunk (rounded down to a multiple of '
                   '--batch); memory is bounded by one chunk of rollouts')
    f.add_argument('--work', default=None, help='chunk directory (default: OUT/work); rerunning the same command '
                   'resumes from the chunks already there')
    f.add_argument('--stop-after-min', type=float, default=0, help='stop rollouts after N minutes '
                   '(chunks written so far are kept; no head is written)')
    a = ap.parse_args()
    run_fit(a)


if __name__ == '__main__':
    main()
