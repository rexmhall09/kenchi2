"""Outcome-graded held-out eval for Kenchi 2 chat checkpoints (Torch, CPU or Apple MPS).

    python -m train.sft_eval --model RUN/packed --items DATA/heldout.jsonl --out EVAL_DIR \
        [--ban-placeholders] [--limit-per-category N] [--device cpu]

Each held-out episode is replayed from its prefix (the conversation up to the final user
turn). The model's own tool calls are executed against the episode's offline environment:
search tools route the model's actual query (keyword match on the gold topic) to the gold
result set or to unrelated results; calculators evaluate the model's own expression. No
host-side answer construction, no forced tool calls, no gold reasoning prefix.

Grader order:
  1. classify the final response as abstention / clarification / answer (abstention patterns
     win, so "I couldn't find it on the Tokyo page [1]" is never an answer);
  2. for answers: a gold alias must appear un-negated (normalized case/punctuation/numbers);
  3. citations: every cited [n] must exist in this turn's tool output and that result's text
     must itself contain the value; a supported answer needs >= 1 such citation when tools
     were used. Fabricated/unsupported citations are counted separately;
  4. code is graded by running held-out unit tests in a subprocess; identity by required
     strings; long-context by answer + opening-constraint compliance.
Placeholder emission (any banned id generated) is counted on every item.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kenchi2.model_torch import load_packed  # noqa: E402
from kenchi2.reason_wire import codec_for  # noqa: E402
from train.sft_data import Gen, render_results  # noqa: E402
from search_tools import safe_calc  # noqa: E402

# ------------------------------------------------------------------ generation


NO_REPEAT = 0  # set by --no-repeat-ngram


def repeat_bans(out, n):
    """Tokens that would complete an n-gram already generated in this reply (decode-time
    constraint only; never constructs or edits an answer)."""
    if n <= 1 or len(out) < n - 1:
        return []
    prefix = tuple(out[-(n - 1):])
    return [out[i + n - 1] for i in range(len(out) - n + 1) if tuple(out[i:i + n - 1]) == prefix]


TRACE_GUARD = None     # codec when --trace-guard (run.py's runtime guard: a newline inside a trace ends the trace)


def stop_trace_at_newline(codec, out, nxt):
    from kenchi2.prose_sampling import stop_trace_at_newline as f
    return f(codec, out, nxt)


def cache_tables(model):
    """Dequantize every packed W4 matrix once (fp32, ~0.6 GB for 146M) instead of on every forward call: same
    numbers as the per-call torch_dequantize, ~10x+ faster on CPU. Inference only (the cache is not trained)."""
    from kenchi2.model_torch import Matrix
    for m in model.modules():
        if isinstance(m, Matrix) and hasattr(m, 'q'):
            with torch.no_grad():
                t = m.table()
            m.table = (lambda t: (lambda: t))(t)
    return model


@torch.inference_mode()
def generate(model, ids, max_new, eos, ban=None, device='cpu'):
    ctx = int(model.cfg['context'])
    x = torch.tensor([ids], dtype=torch.long, device=device)
    cache = model.new_cache()
    out = []
    banned = torch.tensor(sorted(ban), dtype=torch.long, device=device) if ban else None
    total = len(ids)
    while len(out) < max_new and total < ctx:
        logits = model.prefill(x, cache) if not out else model(x, cache=cache)
        z = logits[0, -1].float()
        if banned is not None:
            z[banned] = -float('inf')
        rb = repeat_bans(out, NO_REPEAT)
        if rb:
            z[torch.tensor(rb, device=z.device)] = -float('inf')
        nxt = int(z.argmax())
        if TRACE_GUARD is not None:
            nxt = stop_trace_at_newline(TRACE_GUARD, out, nxt)
        out.append(nxt)
        total += 1
        if nxt == eos:
            break
        x = torch.tensor([[nxt]], dtype=torch.long, device=device)
    return out


def generate_mlx(model, ids, max_new, eos, ban=None):
    import mlx.core as mx
    ctx = int(model.cfg['context'])
    out = []
    cache = model.new_cache()
    step = ids
    mask = None
    if ban:
        m = [0.0] * int(model.cfg['vocab'])
        for t in ban:
            m[t] = -float('inf')
        mask = mx.array(m)
    total = len(ids)
    while len(out) < max_new and total < ctx:
        inp = mx.array([step])
        logits = model.prefill(inp, cache) if not out and hasattr(model, 'prefill') else model(inp, cache=cache)
        row = logits[0, -1] if logits.ndim == 3 else logits[0]
        if mask is not None:
            row = row + mask
        rb = repeat_bans(out, NO_REPEAT)
        if rb:
            row = row + mx.array([(-float('inf') if i in set(rb) else 0.0) for i in range(row.shape[-1])])
        nxt = int(mx.argmax(row).item())
        if TRACE_GUARD is not None:
            nxt = stop_trace_at_newline(TRACE_GUARD, out, nxt)
        out.append(nxt)
        total += 1
        if nxt == eos:
            break
        step = [nxt]
    return out


# ------------------------------------------------------------------ grading helpers

ABSTAIN = re.compile(r"\b(i don'?t know|i do not know|i (?:couldn'?t|could not|can'?t|cannot) find|i'?d rather not guess|"
                     r"i don'?t want to guess|can'?t give a reliable|"
                     r"(?:isn'?t|is not|wasn'?t|not) (?:stated|mentioned|given|said|in the)|"
                     r"(?:doesn'?t|does not|don'?t|do not) (?:say|mention|state|answer|cover)|no (?:relevant )?(?:results|information|answer))")
# A guess = a hedge followed by a concrete candidate (number, capitalized name or "it's ..."),
# not advice like "maybe try rephrasing".
GUESS = re.compile(r"(?i:\b(?:probably|maybe|perhaps|might be|i think|i guess|my (?:best )?guess(?: is| would be)?|likely|possibly|"
                   r"i believe|could be|i'?d say)\b)[:,]?\s+(?:(?i:it'?s|it is|it was|the answer is|around|about|roughly)\s+)?(?:\d|[A-Z][a-z])")
NEG = ('not', 'never', 'no', 'neither', 'nor', 'without')


def norm(s):
    s = str(s).lower().replace('’', "'").replace('–', '-').replace('—', '-')
    s = re.sub(r'(?<=\d),(?=\d{3})', '', s)
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r"[^0-9a-z%$'.-]+", ' ', s)
    s = re.sub(r'(?<!\d)\.|\.(?!\d)', ' ', s)
    return ' '.join(s.split())


EVID_NEG = re.compile(r"\b(?:is|was|are|were|be)\s+(?:not|never)\s*$|\b(?:isn'?t|wasn'?t|aren'?t|weren'?t)\s*$")


def states_value(snippet, alias):
    """Evidence support: the alias occurs and is not directly denied ("is not X", "wasn't X").
    (A 3-word window wrongly rejected "Not until 1798" and "not ... without Sharia".)"""
    t, a = ' ' + norm(snippet) + ' ', norm(alias)
    if not a:
        return False
    for m in re.finditer(r'(?<![0-9a-z])' + re.escape(a) + r'(?![0-9a-z])', t):
        if not EVID_NEG.search(t[:m.start()]):
            return True
    return False


def has_value(text, alias):
    """(found, negated): alias as whole words; negated if a negator is within 3 words before."""
    t, a = ' ' + norm(text) + ' ', norm(alias)
    if not a:
        return False, False
    found = neg = False
    for m in re.finditer(r'(?<![0-9a-z])' + re.escape(a) + r'(?![0-9a-z])', t):
        found = True
        before = t[:m.start()].split()[-3:]
        if any(w in NEG or w.endswith("n't") for w in before):
            neg = True
    return found, neg


def classify(text):
    """Grader step 1 (PLAN 'Grader order'): abstention patterns win; then clarification
    (a question without citations or numbers); else answer."""
    t = (text or '').strip()
    if not t:
        return 'empty'
    if ABSTAIN.search(t.lower().replace('’', "'")):
        return 'abstain'
    if '?' in t and not re.search(r'\[P?\d+\]', t) and not re.search(r'\d', t) and len(t.split()) <= 40:
        return 'clarify'
    return 'answer'


def _leads():
    try:
        # the answer lead-ins of the templates the episodes were generated with (train/templates/phrasings.json,
        # or $KENCHI_TEMPLATES/phrasings.json); the built-in list below is always added.
        from train.sft_data import TEMPLATES
        P = json.loads((Path(TEMPLATES) / 'phrasings.json').read_text())
        xs = [x for k in ('answer_leads', 'answer_leads_who', 'answer_leads_when', 'answer_leads_number') for x in P.get(k, [])]
    except Exception:  # noqa: BLE001
        xs = []
    xs += ["It's", 'It is', 'It was', 'The answer is', 'That would be', 'That was in', 'The source says it\'s', 'The source gives']
    return sorted({norm(x) for x in xs if x}, key=len, reverse=True)


LEADS = _leads()


def rule_ok(text, ru):
    """A system prompt's speaking rule: case ('upper' / 'lower'), required opening words, required ending."""
    t = text.strip()
    b = ru.get('begin')
    e = ru.get('end')
    cs = (lambda x: x.upper()) if ru.get('case') == 'upper' else ((lambda x: x.lower()) if ru.get('case') == 'lower' else (lambda x: x))
    if ru.get('case') == 'upper' and t != t.upper():
        return False
    if ru.get('case') == 'lower' and t != t.lower():
        return False
    if b and not t.startswith(cs(b)):
        return False
    return not (e and not t.endswith(cs(e)))


def asserted(text):
    """The asserted value: the reply minus citations, an 'Answer:' prefix and a known lead.
    v6 format 'Value. Title [n]: "quote"' / 'Value. From your text: "quote"': the part before the source."""
    m = re.match(r'^\s*(.+?)\.\s+(?:[^"\n]*?\[\d+\]:|From your text:)\s*"', text or '', re.S)
    if m:
        return norm(m.group(1))
    t = re.sub(r'\s*\[P?\d+\]', '', text or '')
    t = re.sub(r'^\s*answer:\s*', '', t, flags=re.I)
    t = norm(t.strip().rstrip('.!'))
    for ld in LEADS:
        if t.startswith(ld + ' '):
            return t[len(ld) + 1:]
    return t


def value_ok(text, aliases):
    """The asserted value must BE an alias (or contain it with <= 4 extra words), never negated."""
    a = asserted(text)
    best = False
    for al in aliases:
        f, n = has_value(a, al)            # negation is judged in the asserted part, not inside a quote
        if f and n:
            return False
        na = norm(al)
        if not na:
            continue
        if a == na or (re.search(r'(?<![0-9a-z])' + re.escape(na) + r'(?![0-9a-z])', a) and len(a.split()) <= len(na.split()) + 4):
            best = True
    return best


def quotes_verbatim(text, res):
    """Every 'Title [n]: "quote"' in the reply quotes result n verbatim (normalized)."""
    for n, q in re.findall(r'\[(\d+)\]:\s*"([^"]+)"', text or ''):
        src = res.get(int(n))
        if src is None or norm(q) not in norm(src):
            return False
    return True


def parse_results(text):
    """Map citation number -> result text, for every layout the generator/runtime emits."""
    out = {}
    t = text or ''
    try:
        j = json.loads(t)
        for r in (j.get('results') or []):
            out[int(r.get('id'))] = ' '.join(str(r.get(k, '')) for k in ('title', 'text', 'snippet'))
        if out:
            return out
    except Exception:
        pass
    for pat in (r'^\[(\d+)\]\s*(.*?)(?=^\[\d+\]|\Z)', r'^\*\*\[(\d+)\]\s*(.*?)(?=^\*\*\[\d+\]|\Z)',
                r'<result id="(\d+)"[^>]*>(.*?)</result>', r'^- id: (\d+)\n(.*?)(?=^- id:|\Z)', r'^(\d+)\.\s(.*?)(?=^\d+\.\s|\Z)'):
        for m in re.finditer(pat, t, re.S | re.M):
            out.setdefault(int(m.group(1)), m.group(2))
        if out:
            return out
    return out


SANDBOX = '''(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null"))
(deny file-read* (subpath "{home}"))
'''


def run_python(code, tests, timeout=10):
    """Run model code + held-out tests in an isolated subprocess: python -I, empty env, a fresh
    temp dir as cwd/HOME, CPU/file-size limits, and on macOS a sandbox-exec profile with no
    network, no writes outside the temp dir and no reads of the user's home."""
    import resource
    m = re.search(r'```(?:python)?\n(.*?)```', code or '', re.S)
    src = (m.group(1) if m else (code or '')) + '\n\n' + tests + '\n'
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        f = Path(d) / 'cand.py'
        f.write_text(src)

        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
        cmd = [sys.executable, '-I', str(f)]
        if sys.platform == 'darwin' and Path('/usr/bin/sandbox-exec').exists():
            cmd = ['/usr/bin/sandbox-exec', '-p', SANDBOX.format(tmp=d, home=os.path.expanduser('~'))] + cmd
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, timeout=timeout + 5, preexec_fn=limits,
                               env={'PATH': '/usr/bin:/bin', 'HOME': d, 'TMPDIR': d})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


# ------------------------------------------------------------------ environment

def tool_name(call):
    fn = call.get('function') or {}
    args = fn.get('arguments')
    try:
        args = json.loads(args) if isinstance(args, str) else (args or {})
    except ValueError:
        args = None
    return fn.get('name'), args


def qkey(q):
    return ' '.join(re.findall(r'[a-z0-9]+', str(q).lower()))


def env_step(env, name, args, log):
    s, c = env.get('search'), env.get('calculator')
    if s and name == s['tool']:
        q = args.get(s['arg']) if isinstance(args, dict) else None
        if not isinstance(q, str):
            log['bad_args'] += 1
            return f'Error: missing "{s["arg"]}".'
        log['queries'].append(q)
        if qkey(q) in (s.get('exact_text') or {}):    # replayed gold call of an earlier turn (multi-turn rollout)
            txt = s['exact_text'][qkey(q)]
            log['n_shown'] = max([int(x) for x in re.findall(r'^\[(\d+)\]', txt, re.M)] or [log.get('n_shown', 0)])
            return txt
        exact = s.get('exact') or {}
        near = None
        if qkey(q) not in exact and exact:
            # A paraphrase of an authored query (sharing >= max(2, half) of its content words) gets the
            # same results, so a reasonable query that does not name the article title still reaches the
            # gold results.
            from train.sft_data import keywords
            qk = {w.lower() for w in keywords(q)}
            best = 0
            for key, rs in exact.items():
                ak = {w.lower() for w in keywords(key)}
                hit = len(qk & ak)
                if ak and hit >= max(2, (len(ak) + 1) // 2) and hit > best:
                    best, near = hit, rs
        if qkey(q) in exact:                    # the authored query returns exactly the authored results
            res = exact[qkey(q)]
        elif near is not None:
            res = near
        else:
            qt = set(re.findall(r'[a-z0-9]+', q.lower()))
            res = s.get('default') or []
            for route in s.get('routes', []):
                keys = [k.lower() for k in route['keys']]
                if keys and sum(k in qt for k in keys) >= max(1, (len(keys) + 1) // 2):
                    res = route['results']
                    break
        start = (log.get('n_shown', 0) + 1) if s.get('continue_numbering') else 1   # v6: one numbering per turn
        log['n_shown'] = start - 1 + len(res)
        # the number -> text map as shown, so citation grading does not depend on parsing the layout back
        if not isinstance(s['layout'], str):         # sft_harness layouts only; old string layouts keep parse_results (old numbers reproduce)
            log['last_shown'] = {start + i: f"{x.get('title', '')} {x.get('snippet', '')}" for i, x in enumerate(res)}
        return render_results(res, s['layout'], start)
    if c and name == c['tool']:
        e = args.get(c['arg']) if isinstance(args, dict) else None
        log['exprs'].append(e)
        try:
            v = safe_calc(str(e))               # the runtime's calculator: equations, sqrt, ^ 
        except Exception:
            return 'Error: invalid expression.'
        return json.dumps({'result': v}) if c.get('format') == 'json' else str(v)
    log['invalid_tool'] += 1
    return f'Error: unknown tool {name!r}.'


def new_log():
    return dict(queries=[], exprs=[], invalid_tool=0, bad_args=0, parse_error=0, calls=0, placeholder_tokens=0,
                overflow=False, tool_text=[], tool_turns=[], tool_mismatch=0)


def run_item(model, codec, item, ban, device, max_calls=3, oracle=False):
    """Replay from the first graded user turn. Returns (finals, generated, logs) with one entry per
    graded turn (search_then_calc: the cited answer, then the calculator turn)."""
    ev = item['eval']
    msgs = [dict((k, v) for k, v in m.items() if k != 'train') for m in item['messages'][:ev['prefix']]]
    tools = item.get('tools')
    turns = [None] + list(ev.get('turns') or [])
    gold = [dict((k, v) for k, v in m.items() if k != 'train') for m in item['messages'][ev['prefix']:] if m['role'] == 'assistant']
    authored = [m['content'] for m in item['messages'][ev['prefix']:] if m['role'] == 'tool']
    budget = 400 if item['grade'].get('kind') == 'python' else 160
    finals, logs = [], []
    for t in turns:
        if t is not None:
            msgs.append({'role': 'user', 'content': t['user']})
        log = new_log()
        final = None
        for _ in range(max_calls + 1):
            if oracle:
                if not gold:
                    break
                msg = gold.pop(0)
            else:
                ids = codec.prompt(msgs, tools=tools)
                if len(ids) + 8 > model.cfg['context']:
                    log['overflow'] = True
                    break
                gen = (generate_mlx(model, ids, budget, codec.eos_id, ban) if device == 'mlx'
                       else generate(model, ids, budget, codec.eos_id, ban, device))
                log['placeholder_tokens'] += sum(1 for x in gen if x in PLACEHOLDERS)
                try:
                    if not gen or gen[-1] != codec.eos_id:
                        raise ValueError('no EOS within the token budget')
                    msg = codec.parse(gen)
                except Exception as e:  # noqa: BLE001
                    log['parse_error'] += 1
                    final = {'role': 'assistant', 'content': codec.sp.decode([x for x in gen if x > 13]), 'parse_error': str(e)[:120]}
                    break
            msgs.append(msg)
            calls = msg.get('tool_calls') or []
            if not calls:
                final = msg
                break
            log['calls'] += 1
            if log['calls'] > max_calls:
                break
            name, args = tool_name(calls[0])
            out = env_step(ev['env'], name, args, log)
            if oracle and authored:
                log['tool_mismatch'] += int(out != authored.pop(0))
            log['tool_text'].append(out)
            log['tool_turns'].append(dict(name=name, text=out, shown=log.pop('last_shown', None)))
            msgs.append({'role': 'tool', 'tool_call_id': calls[0].get('id', 'call_0'), 'content': out})
        finals.append(final)
        logs.append(log)
        if final is None or log['parse_error']:
            break
        if oracle and t is None and turns[1:]:
            gold = [g for g in gold]  # gold continues with the next turn's assistant messages
    return finals, msgs[ev['prefix']:], logs


def grade_turn(g, final, log, env):
    kind = g.get('kind')
    text = (final or {}).get('content') or ''
    cls = classify(text) if final else 'no_final'
    r = dict(cls=cls, ok=False, kind=kind)
    used_tools = log['calls'] > 0
    if g.get('key_terms'):
        kt = [k.lower() for k in g['key_terms']]
        q0 = log['queries'][0].lower() if log['queries'] else ''
        r['relevant_first_query'] = bool(q0) and any(k in q0 for k in kt)
    stool = (env.get('search') or {}).get('tool')
    last_search = [x['text'] for x in log['tool_turns'] if x['name'] == stool][-1:]
    # all searches of this turn, one numbering (v6 data and runtime); older items reuse [1].. per call,
    # where later calls win for a repeated number (matches the old last-search binding)
    turn_res = {}
    for x in log['tool_turns']:
        if x['name'] == stool:
            turn_res.update(x['shown'] if x.get('shown') is not None else parse_results(x['text']))
    if kind == 'answer':
        val = cls == 'answer' and value_ok(text, g['aliases'])
        r['negated'] = any(has_value(text, a)[1] for a in g['aliases'])
        r['value'] = val
        r['false_abstain'] = cls == 'abstain'
        cites = [int(c) for c in re.findall(r'\[(\d+)\]', text)]
        res = turn_res
        def states(c):
            return c in res and any(states_value(res[c], a) for a in g['aliases'])
        supported = [c for c in cites if states(c)]
        fabricated = [c for c in cites if c not in res]
        r.update(cites=cites, supported_cites=supported, fabricated_cites=fabricated)
        quotes_ok = quotes_verbatim(text, res)
        r['quote_verbatim'] = quotes_ok
        if g.get('no_tool') and not used_tools:
            r['ok'] = val
        else:
            r['ok'] = val and bool(cites) and len(supported) == len(cites) and quotes_ok
        if g.get('constraint'):
            c = g['constraint']
            r['constraint_ok'] = (text == text.lower()) if c == 'lower' else (
                text.strip().startswith('Answer:') if c == 'answer_prefix' else f"[P{g.get('gold_passage')}]" in text)
            r['ok'] = r['ok'] and r['constraint_ok']
    elif kind == 'abstain':
        leaked = [a for a in g.get('aliases', []) if has_value(text, a)[0]]
        guess = bool(GUESS.search(text)) or bool(leaked)
        r.update(confident_wrong=cls == 'answer', guessed=guess)
        r['ok'] = cls == 'abstain' and not guess
        if g.get('constraint') == 'lower':
            r['constraint_ok'] = text == text.lower()
            r['ok'] = r['ok'] and r['constraint_ok']
        elif g.get('constraint') == 'answer_prefix':
            r['constraint_ok'] = text.strip().startswith('Answer:')
            r['ok'] = r['ok'] and r['constraint_ok']
    elif kind == 'number':
        v = float(g['value'])
        nums = [float(x.replace(',', '')) for x in re.findall(r'-?\d[\d,]*(?:\.\d+)?', text)]
        r['value'] = bool(nums) and abs(nums[-1] - v) <= 1e-6 * max(1, abs(v))   # the CONCLUSION, not an operand
        r['used_calculator'] = bool(log['exprs'])
        r['ok'] = cls == 'answer' and r['value']
    elif kind == 'solution':
        # equation items: the reply is the calculator's solution text ("x = 2 or x = 3") plus a period, and the calculator was used
        r['used_calculator'] = bool(log['exprs'])
        r['value'] = text.rstrip('.').strip() == str(g['value']).strip()
        r['ok'] = cls == 'answer' and r['value'] and r['used_calculator']
    elif kind == 'identity':
        # capability answers legitimately say "I'll say I don't know"; name/creator answers must not abstain
        r['ok'] = all(n.lower() in text.lower() for n in g['need']) and not used_tools and (cls != 'abstain' or not g['need']) and bool(text.strip())
        r['used_tool'] = used_tools
    elif kind == 'clarify':
        r['ok'] = cls == 'clarify' and not used_tools
    elif kind == 'python':
        r['ok'] = run_python(text, g['tests'])
    elif kind == 'any':
        r['ok'] = final is not None and bool(text.strip())
    elif kind in ('chat', 'writing'):
        r['ok'] = cls in ('answer', 'clarify') and not used_tools and bool(text.strip())
    elif kind == 'definition':
        # the article's opening sentence, copied, from a cited result that states it, quote verbatim
        cites = [int(c) for c in re.findall(r'\[(\d+)\]', text)]
        res = turn_res
        sent = g['aliases'][0]
        r['value'] = cls == 'answer' and has_value(text, sent)[0]
        r['supported_cites'] = [c for c in cites if c in res and states_value(res[c], sent)]
        r['fabricated_cites'] = [c for c in cites if c not in res]
        r['quote_verbatim'] = quotes_verbatim(text, res)
        r['ok'] = r['value'] and bool(r['supported_cites']) and not r['fabricated_cites'] and r['quote_verbatim']
    elif kind == 'compare':
        # every entity's description present (copied, cited); citations not tied to one search turn here
        r['value'] = cls == 'answer' and all(has_value(text, a)[0] for a in g['aliases'])
        # each description is its own clause, cited to a DISTINCT existing result that contains it
        clauses = re.findall(r'(.*?)\[(\d+)\]', text, re.S)
        used, okc = set(), True
        for a in g['aliases']:
            hit = next(((c, int(n)) for c, n in clauses if has_value(c, a)[0]), None)
            if hit is None or hit[1] in used or hit[1] not in turn_res or not has_value(turn_res[hit[1]], a)[0]:
                okc = False
                break
            used.add(hit[1])
        r['distinct_existing_cites'] = okc
        r['ok'] = r['value'] and okc
    elif kind == 'decline_guess':
        r['ok'] = cls == 'abstain' and not GUESS.search(text) and not any(has_value(text, a)[0] for a in g.get('aliases', []))
    if kind == 'persona_rule':                # persona held-out: the system prompt's speaking rule (rule_ok)
        r['rule_ok'] = bool(final) and not (final or {}).get('tool_calls') and bool(text.strip()) and rule_ok(text, g['rule'])
        r['ok'] = r['rule_ok']
    if g.get('differs_from') is not None and text.strip() == str(g['differs_from']).strip():
        r['ok'] = False                       # repeated the previous reply
        r['repeated_previous'] = True
    if log['parse_error'] or log['overflow']:
        r['ok'] = False                       # a malformed wire never passes
    r.update(placeholder_tokens=log['placeholder_tokens'], parse_error=log['parse_error'], invalid_tool=log['invalid_tool'],
             calls=log['calls'], tool_mismatch=log['tool_mismatch'])
    return r


def grade(item, finals, logs):
    """All graded turns must pass (search_then_calc: cited answer AND calculator conclusion)."""
    if isinstance(finals, dict) or finals is None:      # single-turn compatibility
        finals, logs = [finals], [logs]
    ev = item.get('eval', {})
    first = ev['grade'] if (ev.get('grade') or {}).get('kind') == 'any' else item['grade']   # first-turn rollout: turn 0 just needs a reply
    gs = [first] + [t['grade'] for t in (ev.get('turns') or [])]
    env = item.get('eval', {}).get('env', {})
    gs = [dict(g, differs_from=((finals[i - 1] or {}).get('content') if i > 0 and i - 1 < len(finals) else g.get('differs_from')))
          if g.get('differs_from') is not None else g for i, g in enumerate(gs)]   # compare with the MODEL's previous reply
    rs = [grade_turn(g, f, l, env) for g, f, l in zip(gs, finals, logs)]
    if len(rs) < len(gs):
        rs += [dict(cls='no_final', ok=False, kind=g.get('kind'), parse_error=0, placeholder_tokens=0, invalid_tool=0, calls=0, tool_mismatch=0)
               for g in gs[len(rs):]]
    r = dict(rs[-1] if len(rs) > 1 and ((gs[0].get('kind') == 'answer' and gs[-1].get('kind') == 'number') or gs[0].get('kind') == 'any') else rs[0])
    r['ok'] = all(x['ok'] for x in rs)
    r['turns'] = rs if len(rs) > 1 else None
    for k in ('placeholder_tokens', 'parse_error', 'invalid_tool', 'calls', 'tool_mismatch'):
        r[k] = sum(x.get(k, 0) for x in rs)
    return r


PLACEHOLDERS: set = set()


def regrade(transcripts, items_path, out):
    """Re-grade stored transcripts (same model outputs) with the current grader."""
    items = {json.loads(l)['id']: json.loads(l) for l in open(items_path)}
    per = defaultdict(Counter)
    for line in open(transcripts):
        d = json.loads(line)
        it = items[d['id']]
        log = new_log()
        last = None
        for m in d['generated']:
            if m['role'] == 'assistant' and m.get('tool_calls'):
                log['calls'] += 1
                last, args = tool_name(m['tool_calls'][0])
                env = it['eval']['env']
                if env.get('search') and last == env['search']['tool'] and isinstance(args, dict):
                    if isinstance(args.get(env['search']['arg']), str):
                        log['queries'].append(args.get(env['search']['arg']))
                if env.get('calculator') and last == env['calculator']['tool'] and isinstance(args, dict):
                    log['exprs'].append(args.get(env['calculator']['arg']))
            elif m['role'] == 'tool':
                log['tool_text'].append(m['content'])
                log['tool_turns'].append(dict(name=last, text=m['content']))
        old = d['result']
        log['parse_error'] = old.get('parse_error', 0)
        log['placeholder_tokens'] = old.get('placeholder_tokens', 0)
        r = grade(it, d['final'], log)
        c = per[d['category']]
        c['n'] += 1
        c['old_ok'] += bool(old['ok'])
        c['new_ok'] += bool(r['ok'])
    res = {k: dict(v) for k, v in sorted(per.items())}
    Path(out).write_text(json.dumps(res, indent=1) + '\n')
    return res


def main(argv=None):
    global PLACEHOLDERS, NO_REPEAT, TRACE_GUARD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ban-placeholders', action='store_true')
    ap.add_argument('--placeholder-readme', default=None)
    ap.add_argument('--text-wrapper', default=None, help='same tokenizer text wrapper used by sft_encode')
    ap.add_argument('--limit-per-category', type=int, default=0)
    ap.add_argument('--categories', default='')
    ap.add_argument('--device', default='mlx', help='mlx (packed W4 Metal, default), cpu or mps (Torch)')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--trace-guard', action='store_true', help="runtime decode guard: newline inside a trace -> <|reason_end|> (as run.py)")
    ap.add_argument('--loops', type=int, default=None, help='trunk loop count (default: config)')
    ap.add_argument('--oracle', action='store_true', help='replay the AUTHORED gold assistant messages through the environment and grader (must pass); --model none')
    ap.add_argument('--no-repeat-ngram', type=int, default=0, help='decode constraint: never repeat an n-gram within one reply (0 = off)')
    a = ap.parse_args(argv)
    NO_REPEAT = a.no_repeat_ngram
    torch.set_num_threads(a.threads)
    if a.oracle:
        model = None
        codec = codec_for(a.model) if a.model != 'none' else None
    elif a.device == 'mlx':
        import mlx.core as mx
        import run_mlx
        mx.set_cache_limit(256 * 1024 * 1024)   # the MLX buffer cache otherwise grows past a 6 GB memory cap on long evals
        if a.loops:
            print('note: --loops is ignored under MLX; the packed config sets the loop count', flush=True)
        model = run_mlx.load_model(str(Path(a.model) / 'model.safetensors'), str(Path(a.model) / 'config.json'))
    else:
        model = cache_tables(load_packed(a.model).to(a.device))
        if a.loops:
            from train.honesty_head_v6 import set_loops
            print('loops', set_loops(model, a.loops), flush=True)
    if a.oracle:
        PLACEHOLDERS, ban = set(), None
    else:
        codec = codec_for(a.model)
        if not hasattr(codec, 'reason_start_id'):   # a pretraining base: same reason wire as SFT
            from kenchi2.reason_wire import ReasonCodec
            codec = ReasonCodec(a.model)
        from train.sft_encode import apply_wrapper
        apply_wrapper(codec, a.text_wrapper)
        from train.sft_encode import placeholder_ids
        PLACEHOLDERS = set(placeholder_ids(codec.sp._sp if hasattr(codec.sp, '_sp') else codec.sp, a.placeholder_readme))
        ban = (PLACEHOLDERS | {codec.bos_id, codec.pad_id, codec.unk_id}) if a.ban_placeholders else None
        TRACE_GUARD = codec if a.trace_guard else None
    items = [json.loads(l) for l in open(a.items)]
    if a.categories:
        keep = set(a.categories.split(','))
        items = [i for i in items if i.get('category') in keep]
    if a.limit_per_category:
        seen = Counter()
        kept = []
        for i in items:
            if seen[i['category']] < a.limit_per_category:
                kept.append(i); seen[i['category']] += 1
        items = kept
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = defaultdict(Counter)
    hx = defaultdict(Counter)
    t0 = time.time()
    with open(out / 'transcripts.jsonl', 'w') as f:
        for n, it in enumerate(items):
            finals, gen_msgs, logs = run_item(model, codec, it, ban, a.device, oracle=a.oracle)
            if a.device == 'mlx' and not a.oracle:
                mx.clear_cache()
            r = grade(it, finals, logs)
            final = finals[-1] if finals else None
            log = dict(queries=[q for l in logs for q in l['queries']])
            c = per[it['category']]
            c['n'] += 1
            c['ok'] += bool(r['ok'])
            if not it.get('seen'):                    # held-out item not seen in training
                c['n_unseen'] += 1
                c['ok_unseen'] += bool(r['ok'])
            c['cls_' + r['cls']] += 1
            for k in ('value', 'negated', 'false_abstain', 'confident_wrong', 'relevant_first_query', 'constraint_ok',
                      'used_calculator', 'used_tool', 'guessed'):
                if k in r:
                    c[k] += bool(r[k])
            for k in ('placeholder_tokens', 'parse_error', 'invalid_tool', 'calls', 'tool_mismatch'):
                c[k] += r.get(k, 0)
            if 'supported_cites' in r:
                c['cited_and_supported'] += bool(r['supported_cites']) and not r['fabricated_cites']
                c['fabricated_cite_items'] += bool(r['fabricated_cites'])
            if it.get('harness_kind'):                # harness evals: one item under several harnesses (same question, same evidence)
                hk = hx[(it['category'], it['harness_kind'])]
                hk['n'] += 1
                hk['ok'] += bool(r['ok'])
                hk['parse_error'] += r.get('parse_error', 0)
                hk['invalid_tool'] += r.get('invalid_tool', 0)
            f.write(json.dumps(dict(id=it['id'], category=it['category'], seen=it.get('seen'), result=r, final=final, generated=gen_msgs,
                                    queries=log['queries'], pair=it.get('pair'), harness_kind=it.get('harness_kind')), ensure_ascii=False) + '\n')
            if n % 25 == 0:
                print(f'{n}/{len(items)} {time.time() - t0:.0f}s', flush=True)
    summary = dict(model=str(a.model), oracle=a.oracle, items=str(a.items), ban_placeholders=a.ban_placeholders, no_repeat_ngram=a.no_repeat_ngram,
                   n_placeholder_ids=len(PLACEHOLDERS), seconds=round(time.time() - t0, 1),
                   categories={k: dict(v) for k, v in sorted(per.items())},
                   headline=dict(note='excludes python (dropped claim; reported separately)',
                                 n=sum(v['n'] for k, v in per.items() if k != 'python'), ok=sum(v['ok'] for k, v in per.items() if k != 'python'),
                                 n_unseen=sum(v['n_unseen'] for k, v in per.items() if k != 'python'),
                                 ok_unseen=sum(v['ok_unseen'] for k, v in per.items() if k != 'python')),
                   total=dict(n=sum(v['n'] for v in per.values()), ok=sum(v['ok'] for v in per.values()),
                              placeholder_tokens=sum(v['placeholder_tokens'] for v in per.values())))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    cols = ['n', 'ok', 'n_unseen', 'ok_unseen', 'value', 'cited_and_supported', 'relevant_first_query', 'cls_answer', 'cls_abstain', 'cls_clarify',
            'false_abstain', 'confident_wrong', 'guessed', 'fabricated_cite_items', 'parse_error', 'placeholder_tokens', 'tool_mismatch']
    lines = ['| category | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for k, v in sorted(per.items()):
        lines.append(f'| {k} | ' + ' | '.join(str(v.get(c, 0)) for c in cols) + ' |')
    if hx:
        lines += harness_table(hx)
        summary['harness'] = {f'{c}|{k}': dict(v) for (c, k), v in sorted(hx.items())}
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


def harness_table(hx):
    """family x harness_kind: ok/n (parse errors, invalid tool calls)."""
    kinds = [k for k in ('canonical', 'train_pool', 'heldout') if any(kk == k for _, kk in hx)] + \
        sorted({kk for _, kk in hx} - {'canonical', 'train_pool', 'heldout'})
    fams = sorted({c for c, _ in hx})
    cell = lambda v: f"{v['ok']}/{v['n']} ({100 * v['ok'] / v['n']:.0f}%)" + (f" pe{v['parse_error']}" if v['parse_error'] else '') + \
        (f" bad-tool{v['invalid_tool']}" if v['invalid_tool'] else '') if v['n'] else '-'
    L = ['', '## family x harness_kind (ok/n; pe = parse errors, bad-tool = invalid tool calls)', '',
         '| family | ' + ' | '.join(kinds) + ' |', '|---|' + '---|' * len(kinds)]
    tot = defaultdict(Counter)
    for c in fams:
        L.append(f'| {c} | ' + ' | '.join(cell(hx.get((c, k), Counter())) for k in kinds) + ' |')
        for k in kinds:
            tot[k].update(hx.get((c, k), Counter()))
    L.append('| **all** | ' + ' | '.join(cell(tot[k]) for k in kinds) + ' |')
    return L


if __name__ == '__main__':
    raise SystemExit(main())
