"""Evidence loaders for the fine-tuning episode generators: your own question-answering data in two simple
JSONL formats (see train/README.md). This module only reads and normalizes them; nothing is downloaded.

reading file (one article per line), for single-passage questions:

    {"title": "Article title",
     "split": "train" | "heldout",              (optional; default: a 4% hash bucket of the title is held out)
     "paragraphs": [{"text": "...",
                     "questions": [{"id": "q1", "question": "...",
                                    "answers": [{"text": "span", "start": 123}],   (verbatim spans of text)
                                    "impossible": false}]}]}

multi-hop file (one item per line), for two-hop questions over two supporting articles:

    {"id": "h1", "question": "...", "answer": "...", "type": "bridge" | "comparison",
     "split": "train" | "heldout",              (optional; default: train)
     "supporting": [{"title": "...", "sentences": ["...", "..."], "support": [0, 2]},    (exactly two)
                    {"title": "...", "sentences": [...], "support": [1]}],
     "distractors": [{"title": "...", "sentences": [...]}]}

Split policy (by underlying article, not by row): an article is held out as a whole; a train multi-hop item
that shares a supporting title with a held-out item is dropped, and no held-out title is used as train evidence.
Answers are always spans that occur verbatim in the paragraph that supports them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # the repository root
HELDOUT_SHARE = 0.04


def h01(text: str, salt: str = 'kenchi2-sft-split-v1') -> float:
    d = hashlib.sha256((salt + '\0' + text).encode()).digest()
    return int.from_bytes(d[:8], 'big') / 2**64


def clean(text: str) -> str:
    return ' '.join(str(text).replace(' ', ' ').split())


def wiki_url(title: str) -> str:
    """The URL a result line shows. The chat runtime's search tool returns encyclopedia pages, so the training
    results use the same `[n] Title - URL` form (set KENCHI_RESULT_URL to change the base)."""
    base = os.environ.get('KENCHI_RESULT_URL', 'https://en.wikipedia.org/wiki/')
    return base + title.replace(' ', '_')


@dataclass
class Para:
    title: str
    text: str
    pid: str


@dataclass
class QA:
    qid: str
    question: str
    answers: list          # verbatim spans in para.text (first = canonical)
    para: Para
    impossible: bool = False
    source: str = 'reading'
    start: int = -1        # char offset of the FIRST annotated answer in para.text (canonical)


@dataclass
class Hop:
    qid: str
    question: str
    answer: str
    kind: str              # bridge | comparison
    gold: list             # [(title, sentences, support_sent_ids)] in hop order
    distractors: list      # [(title, sentences)]
    split: str = 'train'


def _jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def reading(path):
    """Yield (split, article_title, [Para], [QA]) per article of a reading file."""
    for art in _jsonl(path):
        title = clean(art['title'])
        split = art.get('split') or ('heldout' if h01('reading:' + title) < HELDOUT_SHARE else 'train')
        paras, qas = [], []
        for i, p in enumerate(art.get('paragraphs') or []):
            text = p['text']
            para = Para(title, clean(text), f'reading:{title}:{i}')
            paras.append(para)
            for q in p.get('questions') or []:
                if q.get('impossible'):
                    qas.append(QA(str(q['id']), clean(q['question']), [], para, True))
                    continue
                spans, start = [], -1
                for k, a in enumerate(q.get('answers') or []):
                    s = clean(a['text'])
                    if s and s in para.text and s not in spans:
                        spans.append(s)
                    if k == 0 and s:
                        # map the raw offset (if given) to the whitespace-cleaned paragraph
                        raw = a.get('start', -1)
                        if raw is None or raw < 0:
                            raw = text.find(a['text'])
                        pre = clean(text[:max(raw, 0)])
                        guess = len(pre) + (1 if pre and raw > 0 and text[raw - 1:raw].isspace() else 0)
                        cands = [m.start() for m in re.finditer(re.escape(s), para.text)]
                        start = min(cands, key=lambda c: abs(c - guess)) if cands else -1
                if spans and start >= 0:
                    qas.append(QA(str(q['id']), clean(q['question']), spans, para, False, start=start))
        yield split, title, paras, qas


def multihop(path):
    """Yield Hop items of a multi-hop file (items with exactly two supporting articles)."""
    for r in _jsonl(path):
        sup = r.get('supporting') or []
        if len(sup) != 2:
            continue
        gold = [(clean(s['title']), [clean(x) for x in s['sentences']], sorted(set(int(i) for i in s['support'])))
                for s in sup]
        if any(not ids or max(ids) >= len(sents) for _, sents, ids in gold):
            continue
        dis = [(clean(d['title']), [clean(x) for x in d['sentences']]) for d in r.get('distractors') or []]
        yield Hop(str(r['id']), clean(r['question']), clean(r['answer']), r.get('type', 'bridge'), gold, dis,
                  r.get('split', 'train'))


def load_all(reading_path=None, multihop_path=None, heldout_hops=900):
    """Return dict(train=..., heldout=...) with reading articles and multi-hop items.

    Paths default to $KENCHI_READING / $KENCHI_MULTIHOP; either file may be absent (its families are skipped)."""
    reading_path = reading_path or os.environ.get('KENCHI_READING')
    multihop_path = multihop_path or os.environ.get('KENCHI_MULTIHOP')
    out = {s: dict(articles=[], hops=[]) for s in ('train', 'heldout')}
    if reading_path and Path(reading_path).exists():
        for split, title, paras, qas in reading(reading_path):
            out[split]['articles'].append(dict(title=title, paras=paras, qas=qas))
    if multihop_path and Path(multihop_path).exists():
        hops = list(multihop(multihop_path))
        read_train = {a['title'] for a in out['train']['articles']}
        held = [h for h in hops if h.split == 'heldout' and not any(t in read_train for t, _, _ in h.gold)]
        held.sort(key=lambda h: h01('multihop:' + h.qid))
        held = held[:heldout_hops]
        held_titles = {t for h in held for t, _, _ in h.gold}
        out['heldout']['hops'] = held
        read_held = {a['title'] for a in out['heldout']['articles']}
        for h in hops:
            if h.split == 'heldout' or any(t in held_titles or t in read_held for t, _, _ in h.gold):
                continue
            h.distractors = [(t, s) for t, s in h.distractors if t not in held_titles and t not in read_held]
            out['train']['hops'].append(h)
    train_titles = {a['title'] for a in out['train']['articles']}
    assert not (train_titles & {a['title'] for a in out['heldout']['articles']})
    return out
