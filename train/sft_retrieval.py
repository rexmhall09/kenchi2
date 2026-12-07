"""Retrieval-style search episodes: real-looking user questions over passages with retrieved negatives.

Input: your own retrieval file (one question per line, JSONL; see train/README.md):

    {"id": "r1", "question": "who wrote the novel", "answers": ["Author Name", "A. Name"],
     "positives": [{"title": "Article", "text": "passage that states the answer ..."}],
     "negatives": [{"title": "Other article", "text": "passage on the same topic that does not answer ..."}],
     "split": "train" | "heldout"}            (optional; default: a 6% hash bucket of the gold title is held out)

A passage whose text starts with its title is treated as an article intro (the live search tool returns intros).

Split by gold article title: held-out titles (the hash bucket, plus every title that is gold evidence in the
reading/multi-hop held-out set) are never used in train episodes, as gold or as a negative.

Families (all graded and grounded like the reading families):
  retrieval_search    question -> query -> 3-5 results (gold + negatives) -> cited answer;
                      50% (all held-out) in the LIVE tool's exact shape: 5 results, `[n] Title - URL`
                      layout, each snippet the first 80 words of a passage, cut mid-sentence.
  retrieval_noisy     the same with keyboard/dictation noise.
  retrieval_removed   twin: supporting sentence(s) cut from the gold result -> "I don't know".
  retrieval_swapped   twin: the value in the gold result replaced by another answer of the same type
                      -> the answer follows the evidence.
  retrieval_context   supplied passage -> answer; 25% removed twin -> "I don't know".
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from train.sft_sources import clean, h01, wiki_url

HELDOUT_SHARE = 0.06


def _strip_title(title, text):
    t = clean(text)
    return t[len(title) + 1:] if t.startswith(title + ' ') else t


def load_retrieval(heldout_titles, max_negs=12, train_titles=frozenset(), path=None):
    """-> dict(train=[...], heldout=[...]) of {qid, question, answers, gold:[(title,text)], negs:[(title,text,intro)]}.

    `path` defaults to $KENCHI_RETRIEVAL; a missing file gives two empty lists."""
    path = path or os.environ.get('KENCHI_RETRIEVAL')
    out = dict(train=[], heldout=[])
    if not path or not Path(path).exists():
        return out

    def is_held(title):
        return title in heldout_titles or (h01('retrieval:' + title) < HELDOUT_SHARE and title not in train_titles)

    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pos = r.get('positives') or []
            if not pos:
                continue
            gt = clean(pos[0]['title'])
            held = r['split'] == 'heldout' if r.get('split') else is_held(gt)
            gold = [(clean(p['title']), _strip_title(clean(p['title']), p['text'])) for p in pos[:3]]
            negs = []
            for p in r.get('negatives') or []:
                ti = clean(p['title'])
                if ti == gt or (not held and is_held(ti)):
                    continue
                intro = p['intro'] if 'intro' in p else clean(p['text']).startswith(ti + ' ')
                negs.append((ti, _strip_title(ti, p['text']), bool(intro)))
                if len(negs) >= max_negs:
                    break
            item = dict(qid=str(r['id']), question=clean(r['question']),
                        answers=[clean(a) for a in r.get('answers') or [] if clean(a)], gold=gold, negs=negs)
            out['heldout' if held else 'train'].append(item)
    return out


def surface(text, answers):
    """The answer as written in `text` (case-insensitive whole-word match), else None."""
    for a in sorted(answers, key=len, reverse=True):
        m = re.search(r'(?<![\w])' + re.escape(a) + r'(?![\w])', text, re.I)
        if m:
            return m.group(0)
    return None


def first_words(text, n=80):
    return ' '.join(text.split()[:n])


def live_snippet(text, value, n=80):
    """Live-tool shape: n words cut mid-sentence. From the passage start when the value lies in its
    first n words (like an intro extract), else an n-word window starting ~30 words before it."""
    w = text.split()
    s = first_words(text, n)
    if value in s:
        return s
    i = text.find(value)
    if i < 0:
        return None
    k = len(text[:i].split())
    s = ' '.join(w[max(0, k - 30):max(0, k - 30) + n])
    return s if value in s else None


class RetrievalGen:
    """Episode families over retrieval items; reuses a train.sft_data.Gen for harness, traces and leads."""

    def __init__(self, gen, items):
        self.g = gen
        self.r = gen.r
        self.items = items
        self.rejects = Counter()
        self._pool = None

    def _item(self):
        from train.sft_data import type_ok
        r = self.r
        for _ in range(100):
            it = r.choice(self.items)
            title, text = it['gold'][0]
            val = surface(text, it['answers'])
            if not val:
                self.rejects['answer_not_in_gold_passage'] += 1
                continue
            if len(val.split()) > 8:
                self.rejects['long_value'] += 1
                continue
            if not type_ok(it['question'], val):
                self.rejects['answer_type_mismatch'] += 1
                continue
            if len(it['negs']) < 2:
                self.rejects['too_few_negatives'] += 1
                continue
            return it, title, text, val
        return None

    def pool(self, t):
        from train.sft_data import qtype, type_ok
        if self._pool is None:
            self._pool = {}
            for it in self.items[:20000]:
                for a in it['answers'][:1]:
                    if len(a.split()) <= 5:
                        self._pool.setdefault(qtype(it['question']), []).append(a)
        return [a for a in self._pool.get(t, []) if type_ok('x', a) or True]

    def search(self, noise=False, twin=None, live=None, default=False, unfamiliar=False):
        from train.sft_data import (A, CALL, TOOL, U, noisy, qkey, qtype, render_results, result, keywords, sentences)
        g, r = self.g, self.r
        x = self._item()
        if not x:
            return None
        it, title, text, val = x
        if twin is None and not g.heldout:
            twin = r.choices([None, 'swapped'], [90, 10])[0] if getattr(g, 'v6', False) else r.choices([None, 'removed', 'swapped'], [78, 12, 10])[0]
        if live is None:
            live = g.heldout or r.random() < .5
        h, msgs, tools, stool, _ = g.harness(default=default or live, unfamiliar=unfamiliar)
        if live:
            h['layout'] = 'kenchi'          # exactly the live format_results layout
        q = it['question']
        if noise:
            q = noisy(q, r, protect=(val,))
            h['noise'] = True
        qry = q.rstrip('?') if r.random() < .45 else ' '.join(keywords(it['question'])[:r.randint(3, 6)]) or it['question']
        if live:
            gsnip = live_snippet(text, val)
        else:
            gsnip = text
        if not gsnip:
            self.rejects['no_live_window'] += 1
            return None
        values = [val] + [a for a in it['answers'] if a != val]
        family = 'retrieval_noisy' if noise else 'retrieval_search'
        if twin == 'removed':
            rest = ' '.join(s for s in sentences(gsnip) if not re.search(re.escape(val), s, re.I))
            if len(rest.split()) < 20 or surface(rest, it['answers']):
                return None
            gsnip, family = rest, 'retrieval_removed'
        elif twin == 'swapped':
            cands = [c for c in self.pool(qtype(it['question'])) if c.lower() != val.lower()
                     and not surface(c, it['answers']) and not surface(gsnip, [c])]
            if not cands:
                return None
            new = r.choice(cands)
            gsnip = re.sub(re.escape(val), new, gsnip)
            if surface(gsnip, it['answers']):
                return None
            val, values, family = new, [new], 'retrieval_swapped'
        k = 5 if live else r.randint(3, 5)
        pool = list(it['negs'])
        r.shuffle(pool)
        if live:   # live search returns article intros: prefer intro passages
            pool.sort(key=lambda n: not n[2])
        negs = pool[:k - 1]
        res = []
        for ti, tx, _ in negs:
            sn = first_words(tx, 80) if live else tx
            if surface(sn, values if family != 'retrieval_removed' else it['answers']):
                continue                      # a negative that states the answer would make the label ambiguous
            res.append(result(ti, sn))
        pos = r.randrange(len(res) + 1)
        res.insert(pos, result(title, gsnip))
        keys = keywords(re.sub(r'\s*\(.*?\)', '', title))
        if family == 'retrieval_removed':
            ans = A(g.tpl('abstain_answers', "I don't know. The results don't answer that.").format(topic=title, top=res[0]['title']),
                    g.tpl('reason_missing', 'None of the results answer this.').format(topic=title))
            grade = dict(kind='abstain', mode='removed', aliases=list(it['answers']), topic=title, key_terms=keys)
        else:
            ans = A(*g.answer_pair(val, pos + 1, it['question'], title, gsnip))
            grade = dict(kind='answer', aliases=values, topic=title, key_terms=keys)
        msgs += [U(q), CALL(stool['name'], {stool['arg']: qry}, g.search_trace(title)),
                 TOOL(render_results(res, h['layout'])), ans]
        env = dict(search=dict(tool=stool['name'], arg=stool['arg'], layout=h['layout'], exact={qkey(qry): res},
                               routes=[dict(keys=keys, results=res)],
                               default=[result(ti, first_words(tx, 80)) for ti, tx, _ in it['negs'][k:k + 3]
                                        if not surface(tx[:600], it['answers'])]))
        h['live_format'] = bool(live)
        e = g.ep(family, h, msgs, tools, grade, env, prefix=len(msgs) - 3)
        e['source'] = dict(dataset='retrieval', qid=it['qid'])
        return e

    def context(self, twin=None):
        from train.sft_data import A, U, noisy, sentences, QUOTE_SHARE, quote_around
        g, r = self.g, self.r
        x = self._item()
        if not x:
            return None
        it, title, text, val = x
        if twin is None and not g.heldout:
            twin = None if getattr(g, 'v6', False) else ('removed' if r.random() < .25 else None)
        passage = text
        if twin == 'removed':
            passage = ' '.join(s for s in sentences(text) if not re.search(re.escape(val), s, re.I))
            if len(passage.split()) < 25 or surface(passage, it['answers']):
                return None
        h, msgs, tools, _, _ = g.harness(want_search=r.random() < .5)
        frame = g.tpl('context_question_frames', 'Read this:\n\n{context}\n\n{question}')
        q = it['question']
        user = frame.format(context=passage, question=q, question_lc=q)
        if twin == 'removed':
            msgs += [U(user), A(r.choice(["I don't know. The passage doesn't say.", "I don't know; that isn't stated in the text."]),
                                g.tpl('reason_missing', 'The passage does not say.').format(topic=title))]
            e = g.ep('retrieval_context_removed', h, msgs, tools, dict(kind='abstain', aliases=list(it['answers']), no_tool=True), {},
                     prefix=len(msgs) - 1)
        else:
            trace = g.tpl('reason_context', 'The passage states it.')
            qt = quote_around(passage, val, r)
            if qt and r.random() < QUOTE_SHARE:
                trace = f'The passage says: "{qt}"'
            if getattr(g, 'v6', False):
                qt = quote_around(passage, val, r, 10) or val
                msgs += [U(user), A(f'{val[:1].upper() + val[1:] if val[:1].islower() else val}. From your text: "{qt}"', f'Your text: "{qt}"')]
            else:
                msgs += [U(user), A(g.answer_text(val, None, q), trace)]
            e = g.ep('retrieval_context', h, msgs, tools, dict(kind='answer', aliases=[val] + [a for a in it['answers'] if a != val],
                                                        context=passage, no_tool=True), {}, prefix=len(msgs) - 1)
        e['source'] = dict(dataset='retrieval', qid=it['qid'])
        return e
