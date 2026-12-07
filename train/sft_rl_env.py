"""Query-sensitive search environment for RL: one shared, frozen BM25 index queried literally.

    # build the RL-train corpus + episodes and the separate locked-comparison corpus + episodes
    python -m train.sft_rl_env build --out DIR --retrieval retrieval.jsonl [--reading R.jsonl] [--multihop M.jsonl] \
        [--train-questions 12000] [--locked 200]
    # retrieval sanity: recall@5 of the gold passage for query variants
    python -m train.sft_rl_env probe --index DIR/train-index --episodes DIR/train-episodes.jsonl

Corpus = every passage attached to the chosen retrieval items (positive passages + their negatives,
from your retrieval file via train.sft_retrieval.load_retrieval), de-duplicated. TRAIN items build the
RL index; HELD-OUT items (titles disjoint from train by construction in load_retrieval) build a separate
locked index. A search returns the top-5 passages for
the model's exact query string in the live REPL layout (`[n] Title - URL` + first 100 words).
Nothing is injected: the gold passage is reachable only if the query ranks it. Ties break by
passage id, so retrieval is deterministic (identical cached retrieval for every model).

An episode is answerable only if one of its annotated positive passages states an answer alias
within the 100 words the tool shows. The reward (train.sft_rl.score) additionally requires a cited
result whose title is one of the item's annotated positive titles, which closes the "right year,
wrong event" hole of a value-only grader (a distractor passage that happens to state the value).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SNIPPET_WORDS = 100
K1, B = 1.2, 0.75
_STOP = None


def stop():
    global _STOP
    if _STOP is None:
        from train.sft_data import STOP
        _STOP = STOP
    return _STOP


def toks(text):
    s = stop()
    return [w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in s]


class Index:
    """Inverted BM25 index in numpy arrays (no scipy). Saved as index.npz + passages.jsonl."""

    def __init__(self, d):
        d = Path(d)
        z = np.load(d / 'index.npz', allow_pickle=False)
        self.terms = {t: i for i, t in enumerate(z['terms'].tolist())}
        self.off, self.doc, self.tf = z['off'], z['doc'], z['tf'].astype(np.float32)
        self.dl = z['dl'].astype(np.float32)
        self.N = len(self.dl)
        self.avg = float(self.dl.mean())
        self.idf = z['idf']
        self.norm = K1 * (1 - B + B * self.dl / self.avg)
        self.passages = [json.loads(l) for l in open(d / 'passages.jsonl')]
        self.cache = {}

    def search(self, query, k=5):
        key = (' '.join(toks(query)), k)
        if key in self.cache:
            return self.cache[key]
        sc = np.zeros(self.N, dtype=np.float32)
        for w in set(key[0].split()):
            i = self.terms.get(w)
            if i is None:
                continue
            a, b = self.off[i], self.off[i + 1]
            d, f = self.doc[a:b], self.tf[a:b]
            sc[d] += self.idf[i] * f * (K1 + 1) / (f + self.norm[d])
        if not sc.any():
            top = []
        else:
            cand = np.argpartition(-sc, min(k, self.N - 1))[:k * 4]
            top = sorted(cand.tolist(), key=lambda j: (-sc[j], j))[:k]
            top = [j for j in top if sc[j] > 0]
        if len(self.cache) < 200000:
            self.cache[key] = top
        return top

    def results(self, query, k=5):
        from train.sft_sources import wiki_url
        out = []
        for j in self.search(query, k):
            p = self.passages[j]
            out.append({'title': p['title'], 'url': wiki_url(p['title']), 'snippet': ' '.join(p['text'].split()[:SNIPPET_WORDS]), 'pid': j})
        return out


def build_index(passages, d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    post = {}
    dl = np.zeros(len(passages), dtype=np.int32)
    for j, p in enumerate(passages):
        tt = toks(p['title'] + ' ' + ' '.join(p['text'].split()[:SNIPPET_WORDS]))
        dl[j] = len(tt)
        c = {}
        for w in tt:
            c[w] = c.get(w, 0) + 1
        for w, f in c.items():
            post.setdefault(w, []).append((j, f))
    terms = sorted(post)
    off = np.zeros(len(terms) + 1, dtype=np.int64)
    doc, tf = [], []
    for i, w in enumerate(terms):
        ps = post[w]
        off[i + 1] = off[i] + len(ps)
        doc += [x for x, _ in ps]
        tf += [min(f, 65535) for _, f in ps]
    N = len(passages)
    df = np.diff(off).astype(np.float64)
    idf = np.log(1 + (N - df + .5) / (df + .5)).astype(np.float32)
    np.savez_compressed(d / 'index.npz', terms=np.array(terms), off=off, doc=np.array(doc, dtype=np.int32),
                        tf=np.array(tf, dtype=np.uint16), dl=dl, idf=idf)
    with open(d / 'passages.jsonl', 'w') as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')


_INDEXES = {}


def get_index(path):
    if path not in _INDEXES:
        _INDEXES[path] = Index(path)
    return _INDEXES[path]


def collect(items, r, max_items):
    """Passages (deduplicated) and answerable episodes' metadata from retrieval items."""
    from train.sft_data import type_ok
    from train.sft_eval import states_value
    from train.sft_retrieval import surface
    items = list(items)
    r.shuffle(items)
    items = items[:max_items]
    seen, passages, metas = {}, [], []

    def add(title, text):
        key = (title, ' '.join(text.split()[:20]))
        if key not in seen:
            seen[key] = len(passages)
            passages.append(dict(title=title, text=text))
        return seen[key]
    for it in items:
        gold = [(add(t, x), t, x) for t, x in it['gold']]
        for t, x, _ in it['negs']:
            add(t, x)
        shown = [(j, t, ' '.join(x.split()[:SNIPPET_WORDS])) for j, t, x in gold]
        val = None
        for _, _, sn in shown:
            val = surface(sn, it['answers'])
            if val:
                break
        if not val or len(val.split()) > 8 or not type_ok(it['question'], val):
            continue
        if not any(states_value(sn, a) for _, _, sn in shown for a in it['answers']):
            continue
        metas.append(dict(qid=it['qid'], question=it['question'], answers=list(it['answers']),
                          gold_pids=[j for j, _, _ in gold], gold_titles=sorted({t for _, t, _ in gold})))
    return passages, metas


def episode(meta, index_name, tools):
    """A one-turn episode in the held-out schema (train.sft_eval.grade / run_item compatible)."""
    from train.sft_data import keywords
    title = meta['gold_titles'][0]
    return dict(id=f"rvidx-{index_name}-{meta['qid']}", category='retrieval_index', family='retrieval_index', split=index_name,
                tools=tools, messages=[{'role': 'user', 'content': meta['question']}],
                grade=dict(kind='answer', aliases=meta['answers'], topic=title, key_terms=keywords(re.sub(r'\s*\(.*?\)', '', title))),
                eval=dict(prefix=1, env=dict(search=dict(tool='web_search', arg='query', layout='kenchi', index=index_name)),
                          grade=None),
                rl=dict(gold_titles=meta['gold_titles'], gold_pids=meta['gold_pids'], index=index_name))


LIVE_TOOLS = [{'type': 'function', 'function': {'name': 'web_search', 'description': 'Search the web and return the top results.',
                                                'parameters': {'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'The search query.'}},
                                                               'required': ['query']}}}]


def cmd_build(a):
    from train.sft_data import load_all
    from train.sft_retrieval import load_retrieval
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_all(a.reading, a.multihop)
    held_titles = ({x['title'] for x in data['heldout']['articles']} | {t for h in data['heldout']['hops'] for t, _, _ in h.gold})
    train_titles = ({x['title'] for x in data['train']['articles']} | {t for h in data['train']['hops'] for t, _, _ in h.gold}
                    | {t for h in data['train']['hops'] for t, _ in h.distractors})
    rv = load_retrieval(held_titles, max_negs=a.negs, train_titles=frozenset(train_titles), path=a.retrieval)
    r = random.Random(a.seed)
    stats = {}
    for name, items, nmax, nep in (('train', rv['train'], a.train_questions, None), ('locked', rv['heldout'], len(rv['heldout']), a.locked)):
        passages, metas = collect(items, r, nmax)
        build_index(passages, out / f'{name}-index')
        if nep:   # held-out corpus: a locked comparison set and a disjoint dev set for snapshot selection
            r.shuffle(metas)
            with open(out / 'dev-episodes.jsonl', 'w') as f:
                for m in metas[nep:2 * nep]:
                    f.write(json.dumps(episode(m, name, LIVE_TOOLS), ensure_ascii=False) + '\n')
            metas = metas[:nep]
        with open(out / f'{name}-episodes.jsonl', 'w') as f:
            for m in metas:
                f.write(json.dumps(episode(m, name, LIVE_TOOLS), ensure_ascii=False) + '\n')
        stats[name] = dict(items=min(nmax, len(items)), answerable=len(metas), passages=len(passages))
        print(name, stats[name], flush=True)
    tr = {json.loads(l)['rl']['gold_titles'][0] for l in open(out / 'train-episodes.jsonl')}
    lk = {t for l in open(out / 'locked-episodes.jsonl') for t in json.loads(l)['rl']['gold_titles']}
    stats['title_overlap_train_locked'] = len(tr & lk)
    (out / 'build.json').write_text(json.dumps(stats, indent=1) + '\n')


def variants(q, r):
    from train.sft_data import keywords
    ws = q.split()
    kw = keywords(q)
    shuf = ws[:]
    r.shuffle(shuf)
    return dict(question=q, keywords=' '.join(kw), shuffled=' '.join(shuf), empty='', first_two_keywords=' '.join(kw[:2]))


def cmd_probe(a):
    idx = Index(a.index)
    eps = [json.loads(l) for l in open(a.episodes)][:a.n]
    r = random.Random(0)
    wrong_pool = [e['rl']['gold_titles'][0] for e in eps]
    hits = {}
    for e in eps:
        q = e['messages'][0]['content']
        vs = variants(q, r)
        other = r.choice([t for t in wrong_pool if t not in e['rl']['gold_titles']])
        vs['wrong_entity'] = q + ' ' + other if False else other           # a different article's title
        vs['gold_title'] = e['rl']['gold_titles'][0]
        vs['title_plus_keywords'] = e['rl']['gold_titles'][0] + ' ' + vs['keywords']
        for k, v in vs.items():
            top = idx.search(v, 5)
            h = hits.setdefault(k, [0, 0])
            h[0] += any(j in e['rl']['gold_pids'] for j in top)
            h[1] += 1
    res = {k: dict(recall_at_5=round(h[0] / h[1], 3), n=h[1]) for k, h in hits.items()}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    b.add_argument('--retrieval', help='retrieval JSONL (default $KENCHI_RETRIEVAL)')
    b.add_argument('--reading', help='reading JSONL whose held-out titles stay out of the RL index (optional)')
    b.add_argument('--multihop', help='multi-hop JSONL, same purpose (optional)')
    b.add_argument('--train-questions', type=int, default=12000)
    b.add_argument('--locked', type=int, default=200)
    b.add_argument('--negs', type=int, default=12)
    b.add_argument('--seed', type=int, default=20261202)
    p = sub.add_parser('probe')
    p.add_argument('--index', required=True)
    p.add_argument('--episodes', required=True)
    p.add_argument('--n', type=int, default=400)
    p.add_argument('--out', default='')
    a = ap.parse_args(argv)
    cmd_build(a) if a.cmd == 'build' else cmd_probe(a)


if __name__ == '__main__':
    main()
