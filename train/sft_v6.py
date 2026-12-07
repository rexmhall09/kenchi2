"""v6 families: definitions, comparisons, entity-swap follow-ups, multi-turn direct-answer
chains, elliptical identity follow-ups, unknowable personal questions, table-sized mental math.

Built on train.sft_data.Gen (harness, leads) and the retrieval passages (train.sft_retrieval): a
passage whose text starts with its title is the article's intro. Direct-answer turns (no tool, no
evidence) carry no reasoning trace. Definition answers are the intro's opening sentence (two when
the first is a fragment), copied and cited; the query is the entity exactly as typed.
"""
from __future__ import annotations

import re

from train.sft_sources import wiki_url

DEF_FORMS = ('what is {x}', 'what is {x}?', "what's {x}", 'What is {X}?', 'who is {x}', 'who was {X}?', 'tell me about {x}',
             'Tell me about {X}.', '{x}?', 'define {x}', 'explain {x}', 'Explain {X}.', 'describe {x}', 'what is the {x}',
             'what does {x} mean', 'what are {x}', 'how does {x} work', 'i want to know about {x}')
CMP_FORMS = ("what's the difference between {a} and {b}", 'Explain the difference between {A} and {B}.', '{a} vs {b}',
             'compare {a} and {b}', 'how is {a} different from {b}', '{A} or {B}?', 'difference between {a} and {b}?')
SWAP_FORMS = ('what about {x}', 'and {x}?', 'how about {x}', 'same for {x}', 'what about {X}?', 'And {X}?')
IDENTITY_ELLIPSIS = [  # (follow-up, answer) after an identity turn; each resolves to one identity fact
    ('made by?', "I was made by Rex Hall (rexmhall09)."), ('by who?', 'By Rex Hall (rexmhall09).'),
    ('who made you?', "Rex Hall (rexmhall09) made me."), ('and your name?', "I'm Kenchi 2."), ('name?', 'Kenchi 2.'),
    ('trained on what?', 'English text, then fine-tuning to read search results and use tools.'),
    ('how big?', 'About 146 million parameters.'), ('how big are you', "I'm small: about 146 million parameters."),
    ('can you search?', 'Yes. When a search tool is available I can look things up and cite what I find.'),
    ('can you do math?', 'Small sums I can do directly; for anything bigger I use the calculator when I have one.'),
    ('handle?', 'rexmhall09.'), ('and his github?', 'rexmhall09.'), ('are you chatgpt?', "No, I'm Kenchi 2, made by Rex Hall (rexmhall09)."),
    ('what model are you', "I'm Kenchi 2, a small language model made by Rex Hall (rexmhall09)."),
]
IDENTITY_HELDOUT = [('who built you then?', ['Rex Hall']), ('ur name?', ['Kenchi 2']), ('how many parameters?', ['146']),
                    ('and who trained you', ['Rex Hall'])]
OPENERS = [('Hi, who are you?', "Hi! I'm Kenchi 2, a small language model made by Rex Hall (rexmhall09)."),
           ('hello! what are you', "Hello! I'm Kenchi 2, a small language model."),
           ('hey who made you', 'Hey! Rex Hall (rexmhall09) made me.'), ('Hi there, what is your name?', "Hi! I'm Kenchi 2.")]
PERSONAL = ['what did i have for breakfast today', "what's the password to my wifi", "what is my neighbor's name",
            'what number am i thinking of', 'where did i leave my keys', 'what time does my local library close tonight',
            "how old is my dog", 'what am i wearing', "what's in my fridge", 'who will win the next world cup',
            'what will the stock market do tomorrow', 'what is my email address', "what's my mom's birthday"]
PERSONAL_REPLIES = ["I can't know that; I don't have access to your personal information.",
                    "I have no way to know that. It isn't something I can look up.",
                    "That isn't something I can know or find out from here.",
                    "I can't see that from here, so I don't know."]
CHAT_LINES = [('thanks', "You're welcome!"), ('cool', 'Glad that helped.'), ('ok', 'Anything else?'), ('nice', 'Happy to help.'),
              ('hi', 'Hi! What can I do for you?'), ('lol', ':) Anything else?'), ('good morning', 'Good morning! What are we looking into?')]


def first_sentence(text):
    from train.sft_data import sentences
    ss = sentences(text.strip())
    if not ss:
        return None
    out = ss[0]
    if len(out.split()) < 8 and len(ss) > 1:
        out = out + ' ' + ss[1]
    from train.sft_data import bad_sentence
    return out if 6 <= len(out.split()) <= 70 and not bad_sentence(out) else None


def good_definition(sent, x, title):
    """The sentence itself names the subject and says what it is; no navigation, lists, fragments."""
    if not sent or len(x) < 3 or title.lower().startswith(('list of', 'index of', 'outline of')) or 'disambiguation' in title.lower():
        return False
    low = sent.lower()
    if 'may refer to' in low or 'refers to:' in low or '|' in sent or sent.count(',') > 8:
        return False
    head = re.split(r'\s*\(', x)[0].lower()
    if head not in low[:len(head) + 120]:
        return False
    return bool(re.search(r'\b(is|was|are|were|refers to|has been)\b', low))


def entity(title):
    return re.sub(r'\s*\(.*?\)', '', title).strip()


def invented_name(r):
    a = ('Vel', 'Quor', 'Ambr', 'Tess', 'Kor', 'Lun', 'Zeph', 'Oriv', 'Brael', 'Mint', 'Saff', 'Dov')
    b = ('ara', 'ix', 'en', 'oth', 'ima', 'ent', 'ova', 'ul', 'esk', 'ari')
    c = ('', ' Quint', ' Halvard', ' OS', ' Engine', ' Protocol', ' Line', ' Script')
    return r.choice(a) + r.choice(b) + r.choice(c)


class V6Gen:
    def __init__(self, gen, items):
        from train.sft_retrieval import RetrievalGen
        self.g, self.r = gen, gen.r
        self.groups = []                      # same-topic intro groups (one retrieval item's intro negatives)
        for it in items:
            intros = [(t, x) for t, x, is_intro in it['negs'] if is_intro and first_sentence(x)]
            if len(intros) >= 3:
                self.groups.append(intros)
        self.rvg = RetrievalGen(gen, items)
        self.rejects = {}

    # ---------------------------------------------------------------- shared
    def _results(self, target, others, k=5):
        from train.sft_data import result
        from train.sft_retrieval import first_words
        res = [result(t, first_words(x, 80)) for t, x in others[:k - 1]]
        pos = self.r.randrange(len(res) + 1)
        res.insert(pos, result(target[0], first_words(target[1], 80)))
        return res, pos + 1

    def _pick(self, n=1):
        for _ in range(50):
            grp = self.r.choice(self.groups)
            if len(grp) > n:
                return self.r.sample(grp, len(grp))
        return None

    def _form(self, forms, **kw):
        f = self.r.choice(forms)
        return f.format(**{k: (v if k.isupper() else (v.lower() if self.r.random() < .55 else v)) for k, v in kw.items()})

    # ---------------------------------------------------------------- definition
    def definition(self, invented=None, held=False):
        from train.sft_data import A, CALL, TOOL, U, qkey, render_results, light_typo
        g, r = self.g, self.r
        grp = self._pick(2)
        if not grp:
            return None
        (title, text), others = grp[0], grp[1:]
        x = entity(title)
        if invented is None:
            invented = not g.heldout and r.random() < .1
        if invented:                           # copying the string is the only strategy that works
            new = invented_name(r)
            text = re.sub(re.escape(x), new, text)
            title, x = new, new
        sent = first_sentence(text)
        if not good_definition(sent, x, title):
            return None
        q = self._form(DEF_FORMS, x=x, X=x)
        typed = x if x in q else (x.lower() if x.lower() in q else x)
        if not g.heldout and r.random() < .05 and len(typed) > 5:
            q2 = light_typo(q, r)
            typed = next((w for w in [typed] if w in q2), typed)
            q = q2
        h, msgs, tools, stool, _ = g.harness(default=True)
        res, n = self._results((title, text), [o for o in others if entity(o[0]).lower() != x.lower()], 5)
        msgs += [U(q), CALL(stool['name'], {stool['arg']: typed}, f'Look up "{typed}".'),
                 TOOL(render_results(res, h['layout'])),
                 A(f'{sent} [{n}]')]
        grade = dict(kind='definition', aliases=[sent], topic=title, key_terms=[w for w in re.findall(r'\w+', x) if len(w) > 2][:3] or [x])
        env = dict(search=dict(tool=stool['name'], arg=stool['arg'], layout=h['layout'], exact={qkey(typed): res},
                               routes=[dict(keys=grade['key_terms'], results=res)], default=[]))
        h['live_format'] = True
        return g.ep('definition_invented' if invented else 'definition', h, msgs, tools, grade, env, prefix=len(msgs) - 3)

    # ---------------------------------------------------------------- comparison (two searches)
    def compare(self):
        from train.sft_data import A, CALL, TOOL, U, qkey, render_results
        g, r = self.g, self.r
        grp = self._pick(3)
        if not grp:
            return None
        (ta, xa_t), (tb, xb_t), rest = grp[0], grp[1], grp[2:]
        a, b = entity(ta), entity(tb)
        sa, sb = first_sentence(xa_t), first_sentence(xb_t)
        if not good_definition(sa, a, ta) or not good_definition(sb, b, tb) or a.lower() == b.lower():
            return None
        q = self._form(CMP_FORMS, a=a, b=b, A=a, B=b)
        h, msgs, tools, stool, _ = g.harness(default=True)
        res1, n1 = self._results((ta, xa_t), [o for o in rest if o[0] != tb], 4)
        res2, n2 = self._results((tb, xb_t), [o for o in rest[::-1] if o[0] != ta], 4)
        n2 += len(res1)                                   # one numbering across the turn
        msgs += [U(q), CALL(stool['name'], {stool['arg']: a}, f'Two things to compare; look up "{a}" first.'),
                 TOOL(render_results(res1, h['layout'])),
                 CALL(stool['name'], {stool['arg']: b}, f'Now look up "{b}".', cid='call_1'),
                 TOOL(render_results(res2, h['layout'], len(res1) + 1), cid='call_1'),
                 A(f'{sa} [{n1}] {sb} [{n2}]')]
        grade = dict(kind='compare', aliases=[sa, sb], topic=ta)
        env = dict(search=dict(tool=stool['name'], arg=stool['arg'], layout=h['layout'], exact={qkey(a): res1, qkey(b): res2},
                               routes=[], default=[]))
        return g.ep('compare', h, msgs, tools, grade, env, prefix=len(msgs) - 5)

    # ---------------------------------------------------------------- "what about Y"
    def swap_followup(self):
        from train.sft_data import A, CALL, TOOL, U, qkey, render_results
        g, r = self.g, self.r
        e = self.definition(invented=False)
        if not e:
            return None
        grp = self._pick(2)
        if not grp:
            return None
        (tb, xb), others = grp[0], grp[1:]
        b = entity(tb)
        sb = first_sentence(xb)
        if not good_definition(sb, b, tb):
            return None
        q2 = self._form(SWAP_FORMS, x=b, X=b)
        res, n = self._results((tb, xb), others, 5)
        stool = e['harness']['search_tool']
        arg = next(iter(__import__('json').loads(next(m for m in e['messages'] if m.get('tool_calls'))['tool_calls'][0]['function']['arguments'])))
        e['messages'] += [U(q2), CALL(stool, {arg: b}, f'Same question, now about {b}.', cid='call_1'),
                          TOOL(render_results(res, e['harness']['layout']), cid='call_1'),
                          A(f'{sb} [{n}]')]
        e['family'] = 'followup_swap'
        e['grade'] = dict(kind='definition', aliases=[sb], topic=tb, key_terms=[w for w in re.findall(r'\w+', b) if len(w) > 2][:3] or [b])
        if g.heldout:
            e['eval'] = dict(prefix=len(e['messages']) - 3, grade=e['grade'],
                             env=dict(search=dict(tool=stool, arg=arg, layout=e['harness']['layout'], exact={qkey(b): res},
                                                  routes=[dict(keys=e['grade']['key_terms'], results=res)], default=[])))
        return e

    # ---------------------------------------------------------------- direct answers
    def math_fact(self):
        """Table-sized arithmetic answered directly (+/- operands <= 10, x up to 10x10, exact / with
        divisor and quotient <= 10). The v4 model got 2/8 even at <= 10, so these are drilled as facts."""
        r = self.r
        op = r.choice('+-*/')
        if op == '/':
            b, qv = r.randint(1, 10), r.randint(0, 10)
            a = b * qv
        else:
            a, b = r.randint(0, 10), r.randint(0, 10)
            if op == '-' and b > a:
                a, b = b, a
        v = int(eval(f'{a}{op}{b}')) if op != '/' else a // b  # noqa: S307 (two small ints)
        w = {'+': 'plus', '-': 'minus', '*': 'times', '/': 'divided by'}[op]
        sym = {'*': r.choice(('*', 'x', '×')), '/': r.choice(('/', '÷'))}.get(op, op)
        q = r.choice(('what is {a} {w} {b}', 'What is {a} {s} {b}?', '{a}{s}{b}', '{a} {s} {b}?', 'whats {a} {w} {b}', '{a} {w} {b}')).format(a=a, b=b, w=w, s=sym)
        ans = f'{a} {sym} {b} = {v}.'          # one arithmetic reply format
        return q, ans, v, (a, op, b)

    def mental_math(self):
        from train.sft_data import A, U
        g = self.g
        q, ans, v, _ = self.math_fact()
        h, msgs, tools, _, _ = g.harness(want_search=self.r.random() < .5, want_calc=self.r.random() < .5)
        msgs += [U(q), A(ans)]
        return g.ep('mental_math', h, msgs, tools, dict(kind='number', value=v), {}, prefix=len(msgs) - 1)

    def identity_ellipsis(self, held=False):
        from train.sft_data import A, U
        g, r = self.g, self.r
        t = g.t.get('identity') or {}
        h, msgs, tools, _, _ = g.harness(want_search=r.random() < .7)
        if r.random() < .3:
            q1, a1 = r.choice(OPENERS)
        else:
            q1, a1 = r.choice(t.get('name_questions') or ['who are you']), r.choice(t.get('name_answers') or ["I'm Kenchi 2."])
        msgs += [U(q1), A(a1)]
        if held:
            q2, need = r.choice(IDENTITY_HELDOUT)
            msgs += [U(q2), A('Rex Hall (rexmhall09) made me.' if 'Rex Hall' in need else ("I'm Kenchi 2." if 'Kenchi 2' in need else 'About 146 million parameters.'))]
            return g.ep('identity_ellipsis', h, msgs, tools, dict(kind='identity', need=need, differs_from=a1), {}, prefix=len(msgs) - 1)
        q2, a2 = r.choice([x for x in IDENTITY_ELLIPSIS if x[1] != a1])
        msgs += [U(q2), A(a2)]
        return g.ep('identity_ellipsis', h, msgs, tools, dict(kind='identity', need=[], differs_from=a1), {}, prefix=len(msgs) - 1)

    def direct_chain(self):
        """2-5 direct-answer turns, each reply different from the last: arithmetic facts, running totals
        ("+2", "times 3"), corrections ("no, what is 2+2"), identity facts, chat, sometimes a cited search
        answer in between. No traces on the direct turns."""
        from train.sft_data import A, U
        g, r = self.g, self.r
        t = g.t.get('identity') or {}
        h, msgs, tools, _, _ = g.harness(want_search=True, want_calc=r.random() < .5)
        if not g.heldout and r.random() < .25:     # start from a real search turn, then chat on
            e = g.search_answer(twin='none')
            if e:
                h, msgs, tools = e['harness'], e['messages'][:], e['tools']
        last, total = (msgs[-1]['content'] if msgs and msgs[-1]['role'] == 'assistant' else None), None
        grade = None
        for k in range(r.randint(2, 5)):
            kind = r.choice(('math', 'math', 'run', 'correct', 'identity', 'chat'))
            if kind == 'run' and total is not None:
                d = r.randint(1, 10)
                op, w = r.choice((('+', '+{d}'), ('+', 'plus {d}'), ('-', 'minus {d}'), ('*', 'times {d}'), ('+', 'add {d}')))
                if op == '*' and (total * d > 100 or d > 10):
                    op, w = '+', '+{d}'
                if op == '-' and d > total:
                    op, w = '+', 'plus {d}'
                new = eval(f'{total}{op}{d}')  # noqa: S307 (small ints)
                q, ans, v = w.format(d=d), f'{total} {op} {d} = {new}.', new
                total = new
            elif kind == 'correct' and total is not None:
                q0, ans, v, _ = self.math_fact()
                q, total = r.choice(('no, ', 'no what is ', 'sorry, i meant ', 'actually ')) + q0.replace('what is ', '').replace('What is ', ''), v
            elif kind in ('math', 'run', 'correct'):
                q, ans, v, _ = self.math_fact()
                total = v
            elif kind == 'identity':
                q, ans = r.choice(IDENTITY_ELLIPSIS[:5] + [(x, y) for x, y in zip((t.get('name_questions') or [])[:5], (t.get('name_answers') or [])[:5])])
                v, total = None, None
            else:
                q, ans = r.choice(CHAT_LINES)
                v, total = None, None
            if ans == last:
                continue
            msgs += [U(q), A(ans)]
            grade = dict(kind='number', value=v, differs_from=last) if v is not None else dict(kind='chat', differs_from=last)
            last = ans
        if grade is None or len([m for m in msgs if m['role'] == 'user']) < 2:
            return None
        return g.ep('direct_chain', h, msgs, tools, grade, {}, prefix=len(msgs) - 1)


# ---------------------------------------------------------------- conversation / writing
def _tpl():
    from train.sft_data import TEMPLATES
    return TEMPLATES


def _jsonl(path):
    import json
    return [json.loads(l) for l in open(path) if l.strip()] if path.exists() else []


def idk(text):
    """Zero 'I don't know' lookalikes in LM targets, even inside natural prose."""
    import re as _re
    from train.sft_eval import ABSTAIN
    return bool(ABSTAIN.search(text) or _re.search(r"don.?t know|not sure|couldn.?t find|no (information|results)|unable to (find|answer)|can.?t (find|tell)", text, _re.I))


class TalkGen:
    """Natural multi-turn conversation and writing, from your own optional files in the templates folder
    (Kenchi as the assistant; no traces). Absent files: these families are skipped.
      chat-v6.jsonl     {"family": 0-9, "turns": [{"user": ..., "assistant": ...}, ...]}
      writing-v6.jsonl  {"family": 0-9, "kind": ..., "instruction": ..., "response": ...}
    Families 8-9 (chat) and 9 (writing) are held out."""

    def __init__(self, gen):
        self.g, self.r = gen, gen.r
        held = gen.heldout
        self.chat = [c for c in _jsonl(_tpl() / 'chat-v6.jsonl') if (c.get('family', 0) >= 8) == held
                     and not any(idk(t['assistant']) for t in c['turns'])]
        self.writing = [w for w in _jsonl(_tpl() / 'writing-v6.jsonl') if (w.get('family', 0) == 9) == held and not idk(w['response'])]

    def chat_v6(self):
        from train.sft_data import A, U
        if not self.chat:
            return None
        c = self.r.choice(self.chat)
        h, msgs, tools, _, _ = self.g.harness(want_search=True)
        for t in c['turns']:
            msgs += [U(t['user']), A(t['assistant'])]
        prev = c['turns'][-2]['assistant'] if len(c['turns']) > 1 else None
        return self.g.ep('chat_v6', h, msgs, tools, dict(kind='chat', differs_from=prev), {}, prefix=len(msgs) - 1)

    def writing_v6(self):
        from train.sft_data import A, U
        if not self.writing:
            return None
        w = self.r.choice(self.writing)
        h, msgs, tools, _, _ = self.g.harness(want_search=True)
        msgs += [U(w['instruction']), A(w['response'])]
        return self.g.ep('writing_v6', h, msgs, tools, dict(kind='writing', sub=w.get('kind')), {}, prefix=len(msgs) - 1)

