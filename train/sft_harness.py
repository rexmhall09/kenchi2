"""Harness variation for fine-tuning data and the harness evals (the model must not depend on one tool format
or harness).

A "harness" here is everything around the conversation that another program could choose differently:
the system prompt, which tools are offered and in what order, the name / argument name / description of the
search and calculator tools, and how search results are laid out in the tool message.

One definition for every builder, so that the held-out pieces are held out everywhere:

    h = sample_harness(rng, templates)                      # train
    h = sample_harness(rng, templates, heldout=True)        # eval only: pieces no train episode ever uses
    h = canonical_harness(templates)                        # exactly what run.py sends
    text = render_results(results, h['layout'])             # results: [{'title', 'url', 'snippet'}, ...]

`h` is a plain dict: system (str), tools (OpenAI list), search (spec or None), calc (spec or None),
layout (dict), meta (JSON-serialisable summary for the episode's `harness` field).

Citations: the reply cites `[n]`, where n is the number shown for that result, or its 1-based position in
layouts that show no number. Every layout keeps results in the given order and numbers from `start`.
"""
from __future__ import annotations

import json
import os
import re
from html import escape as _esc

CANONICAL_LAYOUT = {'kind': 'kenchi'}

# ---------------------------------------------------------------- held-out pieces (never in train episodes)
HELDOUT_NAME_PARTS = ('hunt', 'scan', 'consult', 'archive', 'almanac', 'vault', 'tally', 'abacus', 'reckon')
HELDOUT_ARGS = ('needle', 'wanted', 'ask', 'figures', 'sum_text')
HELDOUT_SYSTEM_FAMILIES = ('student_tutor', 'markdown_heavy')
N_HELDOUT_SEARCH_TOOLS = 4          # the last four search tool specs in templates/phrasings.json
N_HELDOUT_CALC_TOOLS = 2
HELDOUT_LAYOUT_KINDS = ('yamlish', 'html_list', 'md_table')

# ---------------------------------------------------------------- tool specs
_S_VERBS = ('search', 'find', 'lookup', 'look_up', 'query', 'fetch', 'get', 'retrieve', 'browse', 'ask')
_S_NOUNS = ('web', 'wiki', 'wikipedia', 'docs', 'documents', 'kb', 'knowledge', 'knowledge_base', 'articles', 'pages',
            'info', 'encyclopedia', 'index', 'library', 'corpus', 'internet', 'sources', 'references', 'notes', 'results')
_S_ARGS = ('query', 'query', 'query', 'q', 'q', 'text', 'search_terms', 'topic', 'keywords', 'question', 'input',
           'search_query', 'term', 'phrase', 'terms', 'search', 'string', 'request', 'searchQuery', 'query_text')
_S_HELD_VERBS, _S_HELD_NOUNS, _S_HELD_ARGS = ('hunt', 'scan', 'consult'), ('archive', 'almanac', 'vault'), ('needle', 'wanted', 'ask')
_S_DESC_A = ('Search', 'Look up', 'Find', 'Query', 'Run a search over', 'Search through', 'Get results from')
_S_DESC_B = ('the web', 'Wikipedia', 'the knowledge base', 'the document index', 'an encyclopedia', 'the internet',
             'the reference library', 'our articles', 'the corpus', 'online sources')
_S_DESC_C = ('and return the top results.', 'for relevant passages.', 'and get back matching snippets.', '.',
             'and return a ranked list of results.', 'for pages that match.', 'and return short extracts.',
             'Returns titles and text.', 'Use this for facts you need to check.')
_S_ARG_DESC = ('The search query.', 'Search terms.', 'What to look for.', 'Words to search for.', 'The text to search for.',
               'A few keywords.', 'Query string.', 'The topic to look up.', 'What you want to find.', '')

_C_VERBS = ('calculate', 'compute', 'evaluate', 'eval', 'solve', 'calc', 'run', 'do')
_C_NOUNS = ('math', 'expression', 'arithmetic', 'numbers', 'calculator', 'calculation', 'formula')
_C_ARGS = ('expression', 'expression', 'expression', 'expr', 'input', 'formula', 'equation', 'math', 'calculation',
           'problem', 'q', 'text', 'code')
_C_HELD_VERBS, _C_HELD_NOUNS, _C_HELD_ARGS = ('tally', 'reckon'), ('abacus',), ('figures', 'sum_text')
_C_DESC = ('Evaluate an arithmetic expression and return the result.', 'Compute a math expression.', 'Do arithmetic.',
           'Evaluate a numeric expression with + - * / and parentheses.', 'A calculator. Give it an expression, get a number back.',
           'Calculate the value of an arithmetic expression. Supports parentheses and decimals.', 'Work out a calculation exactly.',
           'Run a calculation and return the answer.', 'Use this for any arithmetic instead of doing it in your head.')
_C_ARG_DESC = ('An arithmetic expression, for example 12*(3+4).', 'The expression to compute.', 'A string such as 7*(8-3).',
               'Expression to evaluate.', 'The arithmetic to perform, e.g. 100/4.', 'Math to evaluate.', '')
_PREFIXES = ('', '', '', '', '', '', 'tools.', 'functions.', 'mcp__search__', 'api_', 'default_api.', 'assistant.')


def _style(r, a, b, held):
    """Join two name parts in one of the naming conventions seen in real tool lists."""
    a1, b1 = a.replace('_', ''), b.replace('_', '')
    styles = [f'{a}_{b}', f'{a}_{b}', f'{b}_{a}', a1 + b1.capitalize(), b1 + a1.capitalize(), f'{b1}.{a1}', f'{a1}-{b1}',
              a, b1 + '_tool', (a1 + b1).lower(), a1.capitalize() + b1.capitalize()]
    name = r.choice(styles)
    if not held:
        name = r.choice(_PREFIXES) + name
    return name


def _held_name(r, a, b):
    """A held-out name always shows one of the held-out name parts."""
    while True:
        name = _style(r, a, b, True)
        if any(p in name.lower() for p in HELDOUT_NAME_PARTS):
            return name


def _search_description(r):
    a, b, c = r.choice(_S_DESC_A), r.choice(_S_DESC_B), r.choice(_S_DESC_C)
    return f"{a} {b}." if c == '.' else f"{a} {b}. {c}" if c[0].isupper() else f"{a} {b} {c}"


def _is_heldout_name(name, arg, heldout_names):
    low = name.lower()
    return name in heldout_names or arg in HELDOUT_ARGS or any(p in low for p in HELDOUT_NAME_PARTS)


def split_template_tools(templates):
    st, ct = templates['search_tools'], templates['calculator_tools']
    return (st[:-N_HELDOUT_SEARCH_TOOLS], st[-N_HELDOUT_SEARCH_TOOLS:], ct[:-N_HELDOUT_CALC_TOOLS], ct[-N_HELDOUT_CALC_TOOLS:])


def sample_search_spec(r, templates, heldout=False):
    s_train, s_held, _, _ = split_template_tools(templates)
    held_names = {s['name'] for s in s_held}
    if heldout:
        if r.random() < .5:
            return dict(r.choice(s_held))
        verb, noun = (r.choice(_S_HELD_VERBS), r.choice(_S_NOUNS + _S_HELD_NOUNS)) if r.random() < .5 else (r.choice(_S_VERBS), r.choice(_S_HELD_NOUNS))
        name = _held_name(r, verb, noun) if r.random() < .8 else r.choice(_S_HELD_VERBS + _S_HELD_NOUNS)
        return dict(name=name, description=_search_description(r),
                    arg=r.choice(_S_HELD_ARGS + _S_ARGS[:3]), arg_description=r.choice(_S_ARG_DESC))
    if r.random() < .4:
        return dict(r.choice(s_train))
    for _ in range(50):
        spec = dict(name=_style(r, r.choice(_S_VERBS), r.choice(_S_NOUNS), False), description=_search_description(r),
                    arg=r.choice(_S_ARGS), arg_description=r.choice(_S_ARG_DESC))
        if not _is_heldout_name(spec['name'], spec['arg'], held_names):
            return spec
    return dict(s_train[0])


def sample_calc_spec(r, templates, heldout=False):
    _, _, c_train, c_held = split_template_tools(templates)
    held_names = {s['name'] for s in c_held}
    if heldout:
        if r.random() < .5:
            return dict(r.choice(c_held))
        return dict(name=_held_name(r, r.choice(_C_HELD_VERBS), r.choice(_C_NOUNS + _C_HELD_NOUNS)), description=r.choice(_C_DESC),
                    arg=r.choice(_C_HELD_ARGS + _C_ARGS[:2]), arg_description=r.choice(_C_ARG_DESC))
    if r.random() < .4:
        return dict(r.choice(c_train))
    for _ in range(50):
        spec = dict(name=_style(r, r.choice(_C_VERBS), r.choice(_C_NOUNS), False).replace('mcp__search__', 'mcp__math__'),
                    description=r.choice(_C_DESC), arg=r.choice(_C_ARGS), arg_description=r.choice(_C_ARG_DESC))
        if not _is_heldout_name(spec['name'], spec['arg'], held_names):
            return spec
    return dict(c_train[0])


def tool_schema(spec, extra_optional=None, r=None):
    """OpenAI tool from a one-argument spec. With `r`, the schema's incidental shape varies the way real
    harnesses vary it (missing descriptions, additionalProperties, strict, a title)."""
    prop = {'type': 'string'}
    if spec.get('arg_description'):
        prop['description'] = spec['arg_description']
    props = {spec['arg']: prop}
    if extra_optional:
        props.update(extra_optional)
    params = {'type': 'object', 'properties': props, 'required': [spec['arg']]}
    fn = {'name': spec['name'], 'description': spec['description'], 'parameters': params}
    if r is not None:
        if r.random() < .15:
            params['additionalProperties'] = False
        if r.random() < .08:
            fn['strict'] = True
        if r.random() < .06:
            props[spec['arg']]['title'] = spec['arg'].replace('_', ' ').title()
    return {'type': 'function', 'function': fn}


def other_tool_schema(spec):
    return {'type': 'function', 'function': {'name': spec['name'], 'description': spec['description'],
                                             'parameters': {'type': 'object', 'properties': spec['params'],
                                                            'required': spec.get('required', [])}}}


# ---------------------------------------------------------------- result layouts
_JSON_CONTAINERS = ('results', 'results', 'items', 'hits', 'data', 'documents', 'matches', None)
_JSON_IDS = ('id', 'id', 'rank', 'index', 'position', 'n', None)
_JSON_TEXTS = ('text', 'snippet', 'content', 'body', 'summary', 'extract', 'description', 'passage')
_JSON_TITLES = ('title', 'title', 'name', 'heading', 'page')
_JSON_URLS = ('url', 'url', 'link', 'source', None, None)
_XML_TAGS = ('result', 'document', 'doc', 'source', 'item', 'passage', 'search_result')
_PLAIN = ('numbered', 'result_n', 'paren', 'block', 'pipe', 'hash', 'source_n', 'record', 'passages')
_MD = ('bold', 'heading', 'bullets', 'links', 'quote')


# Extended train layouts: a model trained on a few layouts reads results in unseen layouts far worse than in the trained
# ones, so the train pool can get more structurally different layouts. Off by default; a build opts in with KENCHI_LAYOUT_EXT=<share of non-canonical
# layouts>. None of these is a held-out kind, and none escapes or rewraps the snippet text (the quoted evidence sentence must
# stay literal in the tool message).
EXT_RATE = float(os.environ.get('KENCHI_LAYOUT_EXT', '0') or 0)
EXT_LAYOUT_KINDS = ('csv', 'ini', 'nested_json', 'kvline', 'headers', 'logfmt', 'indent', 'deflist', 'arrow', 'sexp', 'bbcode', 'wiki', 'trailing')
_EXT_TEXT = ('text', 'snippet', 'content', 'body', 'excerpt', 'passage', 'summary')
_EXT_TITLE = ('title', 'name', 'page', 'heading', 'doc')
_EXT_ID = ('id', 'n', 'rank', 'no', 'idx', 'result')


def _sample_ext_layout(r):
    k = r.choice(EXT_LAYOUT_KINDS)
    L = {'kind': k, 'id': r.choice(_EXT_ID), 'title': r.choice(_EXT_TITLE), 'text': r.choice(_EXT_TEXT)}
    if k == 'csv':
        L.update(sep=r.choice((',', ';', ', ')), header=r.random() < .6, quote=r.random() < .6)
    elif k == 'ini':
        L.update(section=r.choice(('[{i}]', '[result {i}]', '[doc.{i}]', '## {i}')), eq=r.choice((' = ', '=', ': ')))
    elif k == 'nested_json':
        L.update(container=r.choice(('results', 'hits', 'documents', 'matches', 'response')), inner=r.choice(('doc', 'page', 'document', 'source', 'fields')),
                 meta=r.choice(('score', 'lang', 'none', 'both')), indent=r.choice((None, None, 2, 1)), wrap=r.random() < .5)
    elif k == 'kvline':
        L.update(sep=r.choice(('; ', ' | ', '  ', ', ')), eq=r.choice(('=', ': ', '=')))
    elif k == 'headers':
        L.update(rule=r.choice(('-----', '=====', '* * *', '')), idkey=r.choice(('Doc-ID', 'Result', 'Entry', 'No.')), tkey=r.choice(('Subject', 'Title', 'Page', 'From')))
    elif k == 'indent':
        L.update(mark=r.choice(('{i})', '{i}.', '{i}:', '#{i}', '({i})', '[{i}]')), pad=r.choice(('    ', '  ', '\t', '  > ')))
    elif k == 'arrow':
        L.update(open=r.choice(('<<{i}>>', '{{{i}}}', '|{i}|', '~{i}~', '@{i}')), mid=r.choice((' :: ', ' => ', ' -- ', ' // ', ' >> ')))
    elif k == 'wiki':
        L.update(bar=r.choice(('==', '===', '**', '__')), with_n=r.choice(('{i}: {t}', '{i}. {t}', '{t} [{i}]', '{t} ({i})')))
    elif k == 'trailing':
        L.update(src=r.choice((' (from: {t})', ' — {t}', ' [source: {t}]', ' ({t})')), mark=r.choice(('{i}. ', '{i}) ', '[{i}] ', '({i}) ')))
    return L


def _render_ext(rows, L):
    k, idk, tk, xk = L['kind'], L['id'], L['title'], L['text']
    one = lambda s: re.sub(r'\s+', ' ', s)
    esc = lambda s: one(s).replace('\\', '\\\\').replace('"', '\\"')     # backslash-escaped double quotes
    if k == 'csv':
        # valid CSV (RFC 4180): a field is quoted when the layout quotes everything or when it contains the
        # separator, a quote or outer spaces; inner quotes are doubled.
        d = L['sep'].strip()
        def q(s):
            s = one(s)
            if L['quote'] or d in s or '"' in s or s != s.strip():
                return '"' + s.replace('"', '""') + '"'
            return s
        head = [L['sep'].join((idk, tk, xk))] if L['header'] else []
        return '\n'.join(head + [L['sep'].join((str(i), q(x['title']), q(x['snippet']))) for i, x in rows])
    if k == 'ini':
        return '\n\n'.join(L['section'].format(i=i) + f"\n{tk}{L['eq']}{x['title']}\n{xk}{L['eq']}{x['snippet']}" for i, x in rows)
    if k == 'nested_json':
        def obj(i, x):
            o = {idk: i}
            if L['meta'] in ('score', 'both'):
                o['score'] = round(0.97 - 0.07 * (i % 9), 2)
            o[L['inner']] = {tk: x['title'], xk: x['snippet']}
            if L['meta'] in ('lang', 'both'):
                o['lang'] = 'en'
            return o
        objs = [obj(i, x) for i, x in rows]
        body = {'count': len(objs), L['container']: objs} if L['wrap'] else {L['container']: objs}
        return json.dumps(body, ensure_ascii=False, indent=L['indent'])
    if k == 'kvline':
        return '\n'.join(L['sep'].join((f"{idk}{L['eq']}{i}", f"{tk}{L['eq']}{one(x['title'])}", f"{xk}{L['eq']}{one(x['snippet'])}")) for i, x in rows)
    if k == 'headers':
        sep = '\n' + L['rule'] + '\n' if L['rule'] else '\n\n'
        return sep.join(f"{L['idkey']}: {i}\n{L['tkey']}: {x['title']}\n\n{x['snippet']}" for i, x in rows)
    if k == 'logfmt':
        return '\n'.join(f'{idk}={i} {tk}="{esc(x["title"])}" {xk}="{esc(x["snippet"])}"' for i, x in rows)
    if k == 'indent':
        return '\n'.join(L['mark'].format(i=i) + f" {x['title']}\n{L['pad']}{one(x['snippet'])}" for i, x in rows)
    if k == 'deflist':
        return '\n\n'.join(f"{x['title']} [{i}]\n: {x['snippet']}" for i, x in rows)
    if k == 'arrow':
        return '\n'.join(L['open'].format(i=i) + f" {x['title']}{L['mid']}{one(x['snippet'])}" for i, x in rows)
    if k == 'sexp':
        return '\n'.join(f'(result {i} ({tk} "{esc(x["title"])}") ({xk} "{esc(x["snippet"])}"))' for i, x in rows)
    if k == 'bbcode':
        return '\n'.join(f"[result={i}][{tk}]{x['title']}[/{tk}]{x['snippet']}[/result]" for i, x in rows)
    if k == 'wiki':
        b = L['bar']
        return '\n\n'.join(f"{b} " + L['with_n'].format(i=i, t=x['title']) + f" {b}\n{x['snippet']}" for i, x in rows)
    if k == 'trailing':
        return '\n'.join(L['mark'].format(i=i) + one(x['snippet']) + L['src'].format(t=x['title']) for i, x in rows)
    raise ValueError(k)


def sample_layout(r, heldout=False):
    if heldout:
        return {'kind': r.choice(HELDOUT_LAYOUT_KINDS)}
    if EXT_RATE and r.random() < EXT_RATE:
        return _sample_ext_layout(r)
    k = r.random()
    if k < .16:
        return {'kind': 'kenchi'}
    if k < .44:
        return {'kind': 'json', 'container': r.choice(_JSON_CONTAINERS), 'id': r.choice(_JSON_IDS), 'text': r.choice(_JSON_TEXTS),
                'title': r.choice(_JSON_TITLES), 'url': r.choice(_JSON_URLS), 'indent': r.choice((None, None, 2)),
                'lines': r.random() < .12}
    if k < .60:
        return {'kind': 'markdown', 'style': r.choice(_MD), 'url': r.random() < .5}
    if k < .74:
        return {'kind': 'xml', 'tag': r.choice(_XML_TAGS), 'nested': r.random() < .5, 'wrap': r.random() < .5}
    if k < .96:
        return {'kind': 'plain', 'style': r.choice(_PLAIN), 'url': r.random() < .4}
    return {'kind': 'tsv', 'header': r.random() < .5}


_EMPTY = {'kenchi': 'No results.', 'json': None, 'markdown': '_No results found._', 'xml': '<results></results>', 'plain': 'No results.',
          'tsv': 'No results.', 'yamlish': 'results: []', 'html_list': '<ol></ol>', 'md_table': 'No results.'}
_LEGACY = {'kenchi': {'kind': 'kenchi'}, 'yamlish': {'kind': 'yamlish'}, 'plain': {'kind': 'plain', 'style': 'numbered', 'url': False},
           'json': {'kind': 'json', 'container': 'results', 'id': 'id', 'text': 'text', 'title': 'title', 'url': 'url', 'indent': None, 'lines': False},
           'markdown': {'kind': 'markdown', 'style': 'bold', 'url': True}, 'xmlish': {'kind': 'xml', 'tag': 'result', 'nested': False, 'wrap': False}}


def render_results(results, layout, start=1):
    """Results in order, numbered from `start`, in the given layout (a dict from sample_layout, or one of the
    old layout names from sft_data)."""
    L = _LEGACY[layout] if isinstance(layout, str) else layout
    kind = L['kind']
    rows = list(enumerate(results, start))
    if kind == 'json':
        def one(i, x):
            o = {}
            if L.get('id'):
                o[L['id']] = i
            o[L['title']] = x['title']
            if L.get('url'):
                o[L['url']] = x['url']
            o[L['text']] = x['snippet']
            return o
        objs = [one(i, x) for i, x in rows]
        if L.get('lines') and objs:
            return '\n'.join(json.dumps(o, ensure_ascii=False) for o in objs)
        return json.dumps({L['container']: objs} if L.get('container') else objs, ensure_ascii=False, indent=L.get('indent'))
    if kind in EXT_LAYOUT_KINDS:
        if kind == 'nested_json' or rows:
            return _render_ext(rows, L)
        return 'No results.'
    if not rows:
        return _EMPTY[kind]
    if kind == 'kenchi':
        return '\n'.join(f"[{i}] {x['title']} - {x['url']}\n{x['snippet']}" for i, x in rows)
    if kind == 'markdown':
        s, u = L['style'], L.get('url')
        if s == 'bold':
            return '\n\n'.join(f"**[{i}] {x['title']}**" + (f" ({x['url']})" if u else '') + f"\n{x['snippet']}" for i, x in rows)
        if s == 'heading':
            return '\n\n'.join(f"### {i}. {x['title']}\n" + (f"{x['url']}\n" if u else '') + x['snippet'] for i, x in rows)
        if s == 'bullets':
            return '\n'.join(f"- **{x['title']}**: {x['snippet']}" for i, x in rows)
        if s == 'links':
            return '\n'.join(f"{i}. [{x['title']}]({x['url']}) — {x['snippet']}" for i, x in rows)
        return '\n\n'.join(f"> **{i}. {x['title']}**\n> {x['snippet']}" for i, x in rows)
    if kind == 'xml':
        t = L['tag']
        if L.get('nested'):
            body = '\n'.join(f'<{t} index="{i}">\n<title>{x["title"]}</title>\n<content>{x["snippet"]}</content>\n</{t}>' for i, x in rows)
        else:
            body = '\n'.join(f'<{t} id="{i}" title="{x["title"]}">{x["snippet"]}</{t}>' for i, x in rows)
        return f'<{t}s>\n{body}\n</{t}s>' if L.get('wrap') else body
    if kind == 'plain':
        s, u = L['style'], L.get('url')
        url = lambda x: (f"\n{x['url']}" if u else '')
        if s == 'numbered':
            return '\n'.join(f"{i}. {x['title']}: {x['snippet']}" for i, x in rows)
        if s == 'result_n':
            return '\n\n'.join(f"Result {i}: {x['title']}{url(x)}\n{x['snippet']}" for i, x in rows)
        if s == 'paren':
            return '\n'.join(f"({i}) {x['title']} — {x['snippet']}" for i, x in rows)
        if s == 'block':
            return '\n\n'.join(f"{x['title']}{url(x)}\n{x['snippet']}" for i, x in rows)
        if s == 'pipe':
            return '\n'.join(f"{i} | {x['title']} | {x['snippet']}" for i, x in rows)
        if s == 'hash':
            return '\n\n'.join(f"#{i} {x['title']}{url(x)}\n{x['snippet']}" for i, x in rows)
        if s == 'source_n':
            return '\n\n'.join(f"Source {i} ({x['title']}): {x['snippet']}" for i, x in rows)
        if s == 'record':
            return '\n\n'.join(f"--- Document {i} ---\nTitle: {x['title']}" + (f"\nURL: {x['url']}" if u else '') + f"\nText: {x['snippet']}" for i, x in rows)
        return '\n\n'.join(f"[{i}] {x['snippet']}" for i, x in rows)                      # passages only, no titles
    if kind == 'tsv':
        clean = lambda s: re.sub(r'\s+', ' ', s)
        return ('#\ttitle\ttext\n' if L.get('header') else '') + '\n'.join(f"{i}\t{clean(x['title'])}\t{clean(x['snippet'])}" for i, x in rows)
    if kind == 'yamlish':
        return '\n'.join(f"- id: {i}\n  title: {x['title']}\n  content: {x['snippet']}" for i, x in rows)
    if kind == 'html_list':
        return '<ol>\n' + '\n'.join(f"<li><b>{_esc(x['title'], quote=False)}</b> {_esc(x['snippet'], quote=False)}</li>" for i, x in rows) + '\n</ol>'
    if kind == 'md_table':
        cell = lambda s: re.sub(r'\s+', ' ', s).replace('|', '/')
        return '| # | Title | Text |\n|---|---|---|\n' + '\n'.join(f"| {i} | {cell(x['title'])} | {cell(x['snippet'])} |" for i, x in rows)
    raise ValueError(kind)


# ---------------------------------------------------------------- system prompts
_ABSTAIN = re.compile(r"don.?t know|do not know|unsure|not sure|say so|state so|uncertain|can.?t find|cannot|can.?t (answer|tell)|unknown|"
                      r"insufficient|limitation|not enough|missing|admit|honest|unable|no (answer|evidence|source)|lack|unavailable|silent|abstain", re.I)
_SYS_ROLE = ('You are a helpful assistant.', 'You are an AI assistant.', 'You are a concise assistant.', 'You are an assistant with access to tools.',
             'You are a helpful assistant inside a chat app.', 'You are a question-answering assistant.', 'You are a personal assistant.',
             'You are an assistant embedded in an internal company tool.', 'Assistant mode: on.', 'You are a helpful agent.')
_SYS_TOOLS = ('Use the available tools when they help.', 'Call a function when you need information you do not have.',
              'You have access to functions. Use them if required.', 'When a tool can do the job, use it; then answer from what it returns.',
              'Tools are listed below. Pick the one that fits the request.', 'Prefer calling a tool over guessing.', '')
_SYS_STYLE = ('Keep answers short.', 'Be brief and direct.', 'Answer in plain text.', 'Reply in one or two sentences unless asked for more.',
              'Do not pad your answers.', '', '')
_SYS_EXTRA = ('Today is a weekday.', 'The user is on a phone.', 'Current locale: en-US.', 'Session id: {n}.', 'Workspace: team-{n}.', '', '', '', '')


def sample_system(r, templates, heldout=False):
    """A system prompt, or '' (none). Never one that tells the model to say it does not know: the honesty head
    owns abstention and no reply target ever abstains."""
    fam = templates.get('system_families') or {}
    if heldout:
        k = r.choice([f for f in HELDOUT_SYSTEM_FAMILIES if fam.get(f)] or ['none'])
        return (k, r.choice(fam[k])) if k != 'none' else ('none', '')
    k = r.random()
    if k < .4:
        return 'none', ''
    if k < .75:
        ok = sorted(f for f in fam if f not in HELDOUT_SYSTEM_FAMILIES and f != 'empty')
        for _ in range(12):
            f = r.choice(ok)
            s = r.choice(fam[f])
            if s and not _ABSTAIN.search(s):
                return f, s
        return 'none', ''
    parts = [r.choice(_SYS_ROLE), r.choice(_SYS_TOOLS), r.choice(_SYS_STYLE), r.choice(_SYS_EXTRA).format(n=r.randint(100, 9999))]
    r.shuffle(parts) if r.random() < .25 else None
    return 'composed', (' ' if r.random() < .8 else '\n').join(p for p in parts if p)


# ---------------------------------------------------------------- whole harness
def canonical_harness(templates):
    """Exactly what run.py sends: no system message, web_search then calculator, the REPL's result layout."""
    st, ct = templates['search_tools'][0], templates['calculator_tools'][0]
    one = lambda s: {'type': 'function', 'function': {'name': s['name'], 'description': s['description'], 'parameters': {
        'type': 'object', 'properties': {s['arg']: {'type': 'string', 'description': s['arg_description']}}, 'required': [s['arg']]}}}
    return dict(system='', tools=[one(st), one(ct)], search=dict(st), calc=dict(ct), layout=dict(CANONICAL_LAYOUT),
                meta=dict(system_family='none', search_tool=st['name'], calc_tool=ct['name'], layout='kenchi', repl=True, unfamiliar=False))


def sample_harness(r, templates, canonical_rate=0.3, heldout=False, want_search=True, want_calc=None, other_tools=None, max_other=4):
    """One harness. `want_calc=None` offers a calculator 60% of the time. `other_tools` is a pool of OpenAI tools
    (or sft_data distractor specs) to offer next to the search and calculator tools; the caller's episode must not
    need them. Held-out harnesses always differ from the canonical one in tool name, layout and system prompt."""
    if not heldout and r.random() < canonical_rate:
        h = canonical_harness(templates)
        if not want_search:
            h['tools'], h['search'], h['meta']['search_tool'] = h['tools'][1:], None, None
        if want_calc is False:
            h['tools'], h['calc'], h['meta']['calc_tool'] = [t for t in h['tools'] if t['function']['name'] != 'calculator'], None, None
        return h
    fam, system = sample_system(r, templates, heldout)
    if want_calc is None:
        want_calc = r.random() < .6
    search = sample_search_spec(r, templates, heldout) if want_search else None
    calc = sample_calc_spec(r, templates, heldout) if want_calc else None
    if search and calc and search['name'] == calc['name']:
        calc = dict(templates['calculator_tools'][-1 if heldout else 0])
    tools = []
    if search:
        extra = None
        if r.random() < .15:
            extra = {r.choice(('limit', 'num_results', 'top_k', 'max_results', 'count')): {'type': 'integer', 'description': r.choice(('Optional number of results.', 'How many results to return.', ''))}}
            if not next(iter(extra.values()))['description']:
                next(iter(extra.values())).pop('description')
        tools.append(tool_schema(search, extra, r))
    if calc:
        tools.append(tool_schema(calc, None, r))
    pool = list(other_tools if other_tools is not None else (templates.get('distractor_tools') or []))
    taken = {t['function']['name'] for t in tools}
    if pool and r.random() < .45:
        for spec in r.sample(pool, r.randint(1, min(max_other, len(pool)))):
            t = spec if 'function' in spec else other_tool_schema(spec)
            if t['function']['name'] not in taken:
                tools.append(t)
                taken.add(t['function']['name'])
    r.shuffle(tools)
    layout = sample_layout(r, heldout)
    meta = dict(system_family=fam, search_tool=search and search['name'], search_arg=search and search['arg'], calc_tool=calc and calc['name'],
                calc_arg=calc and calc['arg'], layout=layout, n_tools=len(tools), repl=False, unfamiliar=bool(heldout))
    return dict(system=system, tools=tools, search=search, calc=calc, layout=layout, meta=meta)


def shown_number(layout, position, start=1):
    """The citation number for the result at 0-based `position` (the same in every layout)."""
    return start + position
