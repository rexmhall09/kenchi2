"""Generate deterministic Kenchi 2 arithmetic / algebra conversations (a math environment; no outside data).

    python -m train.sft_math --out DIR [--drills 1500] [--chat CHAT.jsonl]

Writes DIR/train.jsonl, DIR/heldout.jsonl and DIR/stats.json. Multi-turn episodes can open with small-talk pairs
taken from an optional chat episode file (--chat or $KENCHI_MATH_CHAT; train.sft_data output with chat /
followup_thanks families); without it they open directly.

Routing rule (one rule, see the module-level `small3`):
  * mental range, answered directly with no tool call: + and - with both operands and the result whole numbers
    in 0-100, the multiplication table to 12x12, exact divisions inside that table;
  * everything else goes to the `calculator`: the model writes the expression, then states the tool's result;
  * algebra goes to the calculator too (the equation in calculator syntax, the tool returns text).
Every tool message is produced by calling `search_tools.safe_calc` on that episode's expression.
Replies are short and self-contained and carry no reasoning_content. Held-out items use phrasings and
numbers (non-mental turns) that never occur in train.
"""
import hashlib
import json
import os
import random
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from search_tools import safe_calc, CALC_TOOL_SCHEMA, SEARCH_TOOL_SCHEMA
from train.sft_data import A, CALL, Gen, TOOL, U, load_templates

OUT = Path(os.environ.get('KENCHI_MATH_OUT') or 'math-episodes')   # --out / $KENCHI_MATH_OUT overrides
PASS2 = Path(os.environ.get('KENCHI_MATH_CHAT') or '/nonexistent')  # --chat / $KENCHI_MATH_CHAT: optional chat episodes
# Live-probe questions (an eval): never emitted verbatim in train (compared after dropping case, spaces and punctuation).
PROBES = ['100 - 37', 'If x = 4, what is 3x - 5?', 'x + y = 10 and x - y = 2, what are x and y',
          'i bought 3 shirts at 18.50 each and paid with a 100, how much change', 'a train goes 240 miles in 3 hours, how fast is it']
probe_key = lambda t: re.sub(r'[\s?.!,$]+', '', t.lower())
PROBE_KEYS = {probe_key(t) for t in PROBES}
ENV = {'calculator': dict(tool='calculator', arg='expression', format='plain')}

# ---------------------------------------------------------------------------- the mental range
def small3(a, op, b):
    """True when the step is answered directly (identical rule to sft_v6_fix.small3)."""
    if not (float(a).is_integer() and float(b).is_integer()):
        return False
    a, b = int(a), int(b)
    if op == '+':
        return 0 <= a <= 100 and 0 <= b <= 100 and a + b <= 100
    if op == '-':
        return 0 <= a <= 100 and 0 <= b <= 100 and a - b >= 0
    if op == '*':
        return 0 <= a <= 12 and 0 <= b <= 12
    if op == '/':
        return 0 < b <= 12 and a >= 0 and a % b == 0 and a // b <= 12
    return False


ADD_SUB = [(a, op, b) for a in range(101) for b in range(101) for op in '+-' if small3(a, op, b)]
MULT = [(a, '*', b) for a in range(13) for b in range(13)]
DIV = [(a * b, '/', b) for a in range(13) for b in range(1, 13)]
FACTS = ADD_SUB + MULT + DIV                    # 10,627 ordered facts
assert len(FACTS) == 10627 and all(small3(*f) for f in FACTS)

OPW = {'+': ['plus'], '-': ['minus'], '*': ['times', 'multiplied by'], '/': ['divided by', 'over']}
SYM = {'+': ['+'], '-': ['-'], '*': ['*', 'x', '×'], '/': ['/', '÷']}
SHOW = {'+': '+', '-': '-', '*': '×', '/': '÷'}

SMALL = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()


def words(n):
    if n < 20:
        return SMALL[n]
    if n < 100:
        return TENS[n // 10] + ('-' + SMALL[n % 10] if n % 10 else '')
    h, rest = divmod(n, 100)
    return SMALL[h] + ' hundred' + (' ' + words(rest) if rest else '')


class Skip(Exception):
    pass


# ---------------------------------------------------------------------------- text helpers
TOK = re.compile(r'\d+(?:\.\d+)?|\*\*|[()+\-*/]|[a-z]+')


def disp(expr, slash=False):
    """Calculator expression -> the reply's display form: `17 * 23` -> `17 × 23`, `5 ** 3` -> `5^3`."""
    out, prev = [], None
    for t in TOK.findall(expr):
        binary = prev is not None and (prev[0].isdigit() or prev == ')')
        if t == '**':
            out.append('^')
        elif t in '+-*/' and binary:
            out.append('/' if (t == '/' and slash) else f' {SHOW[t]} ')
        else:
            out.append(t)
        prev = t
    return ''.join(out)


def fnum(x):
    """A float as typed: 45.0 -> 45, 3.50 -> 3.5."""
    s = f'{x:.6f}'.rstrip('0').rstrip('.')
    return s


def num(n, r, held=False):
    """A number as typed in a question; sometimes with thousands commas."""
    if isinstance(n, int) and abs(n) >= 1000 and r.random() < .25:
        return f'{n:,}'
    return str(n)


def lit(v, left=False):
    """A previous result as an operand: negative right operands and squared bases are parenthesised."""
    s = str(v)
    return f'({s})' if (s.startswith('-') and not left) else s


def val_str(v):
    s = str(v)
    if 'e' in s.lower():
        raise Skip('scientific')
    return s


def approx_sign(s):
    d = s.split('.')[1] if '.' in s else ''
    return '≈' if len(d) >= 6 else '='


def money(v):
    s = val_str(v)
    if '.' in s:
        if len(s.split('.')[1]) > 2:
            raise Skip('money')
        return f'${float(v):.2f}'
    return f'${s}'


def plain_money(v):
    s = val_str(v)
    if '.' in s and len(s.split('.')[1]) > 2:
        raise Skip('money')
    return f'{float(v):.2f}'


def mk(q, expr, tmpl, kind, direct=False, expect=None):
    """One turn: question, the expression, its value from safe_calc, and the reply (`{v}`, `{e}`, `{m}` filled)."""
    value = safe_calc(expr)
    if direct:
        assert isinstance(value, int)
    if expect is not None and value != expect:
        raise AssertionError((expr, value, expect))
    if isinstance(value, str):
        text = value
        reply = tmpl.replace('{v}', text)
    else:
        text = val_str(value)
        sign = approx_sign(text)
        reply = tmpl.replace('{v}', text).replace('{e}', sign).replace('{is}', 'is about' if sign == '≈' else 'is')
        if '{m}' in reply:
            reply = reply.replace('{m}', money(value))
        if '{m2}' in reply:
            reply = reply.replace('{m2}', plain_money(value))
    return dict(q=q, expr=expr, value=value, reply=reply, kind=kind, direct=direct, solution=isinstance(value, str))


def arith(expr, slash=False):
    return disp(expr, slash) + ' {e} {v}.'


# ---------------------------------------------------------------------------- mental facts
M_TRAIN = ['{s}', '{a}{c}{b}', '{a} {c} {b}?', 'what is {a} {w} {b}', 'What is {a} {w} {b}?', 'whats {a} {w} {b}?', "what's {a} {w} {b}",
           '{a} {w} {b}', 'how much is {a} {w} {b}', '{a} {c} {b} = ?', 'quick: {a} {c} {b}', 'calculate {a} {c} {b}',
           'what is {a} {c} {b}', '{a} {w} {b}?', 'whats {a} {c} {b}', 'tell me {a} {w} {b}']
M_HELD = ['Could you work out {a} {w} {b}?', '{a} {w} {b} equals?', 'give me {a} {w} {b}', 'please do {a} {c} {b}', "what's {a} {c} {b}, quickly"]
VERB_TRAIN = {'+': ['add {a} and {b}', 'Add {a} and {b}.'], '-': ['subtract {b} from {a}', '{a} take away {b}'],
              '*': ['multiply {a} by {b}', '{a} multiplied by {b}'], '/': ['divide {a} by {b}', 'Divide {a} by {b}.']}
VERB_HELD = {'+': ['sum of {a} and {b}', 'what do you get adding {a} and {b}?'], '-': ['take {b} away from {a}', 'what is {a} less {b}?'],
             '*': ['product of {a} and {b}', 'what do you get multiplying {a} and {b}?'], '/': ['{a} split into {b} equal parts?', 'how many {b}s in {a}?']}


def phrase(r, a, op, b, held, wordy=False):
    """Question text for one binary operation, in train or held-out phrasings."""
    sym, w = r.choice(SYM[op]), r.choice(OPW[op])
    if op == '+' and r.random() < .5:
        w = 'plus'
    if wordy and a < 1000 and b < 1000:
        aa, bb = words(a), words(b)
    else:
        aa, bb = num(a, r), num(b, r)
    if held:
        pool = M_HELD + VERB_HELD[op]
    else:
        pool = M_TRAIN * 4 + VERB_TRAIN[op]
    t = r.choice(pool)
    if t == '{s}':
        return f'{aa}{sym}{bb}' if not wordy else f'{aa} {w} {bb}'
    if wordy and ('{c}' in t or t == '{a}{c}{b}'):
        t = '{a} {w} {b}'
    return t.format(a=aa, b=bb, w=w, c=sym, s='')


def mental(r, fact, held, wordy=False):
    a, op, b = fact
    expr = f'{a} {op} {b}'
    return mk(phrase(r, a, op, b, held, wordy), expr, arith(expr), 'mental', direct=True)


# Extra weight for the mental-range subtraction / addition facts a small model tends to miss (`100 - 37`): every subtraction
# with a round minuend or a minuend in 50-100 and every sum-to-100 / sum-to-round-number fact appears again in each deck pass.
EXTRA_SUB = ([f for f in ADD_SUB if f[1] == '-' and (f[0] % 10 == 0 or f[0] >= 50)] +
             [f for f in ADD_SUB if f[1] == '-' and f[0] in (100, 90, 80, 70, 60, 50)] * 2 +
             [f for f in ADD_SUB if f[1] == '+' and f[0] + f[2] in (100, 90, 80, 70, 60, 50, 40, 30, 20)])


class Deck:
    """Every mental fact once (times table and divisions six extra times), shuffled; refilled when empty."""

    def __init__(self, r):
        self.r, self.cards = r, []
        self.refill(first=True)

    def refill(self, first=False):
        self.cards = FACTS + EXTRA_SUB + ((MULT + DIV) * 6 if first else [])
        self.r.shuffle(self.cards)

    def pop(self):
        if not self.cards:
            self.refill()
        return self.cards.pop()


# ---------------------------------------------------------------------------- calculator arithmetic
def c_add_big(r, held):
    a, b = r.randint(101, 99999), r.randint(101, 99999)
    k = r.random()
    if k < .4:
        a, b = r.randint(13, 999), r.randint(101, 5000)
    elif k < .65:
        a, b = r.randint(51, 100), r.randint(51, 100)           # sum above 100: not mental
    return mk(phrase(r, a, '+', b, held), f'{a} + {b}', arith(f'{a} + {b}'), 'add_big')


def c_sub_big(r, held):
    if r.random() < .7:
        a, b = r.randint(101, 99999), r.randint(13, 9999)
        if r.random() < .15:
            a, b = b, a                                          # negative result
    else:
        a = r.randint(0, 99)
        b = a + r.randint(1, 60)                                 # negative result, small operands
    return mk(phrase(r, a, '-', b, held), f'{a} - {b}', arith(f'{a} - {b}'), 'sub_big')


def c_mul(r, held):
    a, b = r.randint(13, 999), r.randint(2, 99)
    if r.random() < .3:
        a, b = r.randint(2, 12), r.randint(13, 99)
    if r.random() < .15:
        a, b = r.choice([25, 50, 75, 125, 250, 500, 1000]), r.randint(2, 40)
    if r.random() < .5:
        a, b = b, a
    return mk(phrase(r, a, '*', b, held), f'{a} * {b}', arith(f'{a} * {b}'), 'mul')


def c_div(r, held):
    if r.random() < .5:                                        # exact, bigger than the table
        b = r.randint(2, 60)
        qv = r.randint(13, 400) if b <= 12 else r.randint(2, 99)
        a = b * qv
        if small3(a, '/', b):
            raise Skip('mental')
    else:                                                      # not exact: terminating or repeating decimal
        b = r.choice([2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 20, 25])
        a = r.randint(7, 999)
        if a % b == 0:
            raise Skip('exact')
    return mk(phrase(r, a, '/', b, held), f'{a} / {b}', arith(f'{a} / {b}'), 'div')


def c_decimal(r, held):
    d = lambda: round(r.uniform(0.1, 99.9), r.choice([1, 1, 2]))
    a, b = d(), d()
    if r.random() < .3:
        a = r.randint(2, 50)
    a = int(a) if float(a).is_integer() else a
    op = r.choice('+-*+-*/')
    if op == '/':
        b = r.choice([2, 4, 5, 0.5, 0.25, 0.1, 10])
    if op == '*':
        b = r.choice([2, 3, 4, 5, 10, 0.5, 1.5, 2.5, 0.1, 12])
    a, b = (fnum(x) if isinstance(x, float) else x for x in (a, b))
    return mk(phrase(r, a, op, b, held), f'{a} {op} {b}', arith(f'{a} {op} {b}'), 'decimal')


def c_negative(r, held):
    a, b = r.randint(1, 60), r.randint(1, 60)
    k = r.randrange(6)
    if k == 0:
        return mk(phrase(r, a, '-', a + b, held), f'{a} - {a + b}', arith(f'{a} - {a + b}'), 'negative')     # negative result
    core, expr = [
        None,
        (r.choice(['-{a} + {b}', 'negative {a} plus {b}', '-{a}+{b}']), f'-{a} + {b}'),
        (r.choice(['-{a} times {b}', '-{a} * {b}', 'negative {a} times {b}', '-{a}x{b}']), f'-{a} * {b}'),
        (r.choice(['{a} - -{b}', '{a} minus negative {b}', '{a} - (-{b})']), f'{a} - (-{b})'),
        (r.choice(['-{p} / {b}', '-{p} divided by {b}', 'negative {p} divided by {b}']), f'-{a * b} / {b}'),
        (r.choice(['-{a} - {b}', '-{a} minus {b}', 'negative {a} minus {b}']), f'-{a} - {b}')][k]
    pre = r.choice(['Work out ', 'Can you do ', 'please compute ', 'tell me '] if held else ['what is ', 'what is ', '', 'whats ', 'calculate '])
    q = pre + core.format(a=a, b=b, p=a * b) + ('?' if r.random() < .3 else '')
    return mk(q, expr, arith(expr), 'negative')


def c_order(r, held):
    a, b, c, d = (r.randint(2, 60) for _ in range(4))
    k = r.randrange(7)
    expr = [f'{a} + {b} * {c}', f'({a} + {b}) * {c}', f'{a} * {b} - {c}', f'{a} - {b} * {c} + {d}', f'({a} - {b}) * ({c} + {d})',
            f'{a * b} / ({c} + {d}) + {a}', f'{a} + {b} * {c} - {d}'][k]
    if k == 5:
        c, d = (r.randint(1, 5), r.randint(1, 5))
        expr = f'{a * (c + d)} / ({c} + {d}) + {b}'
    pre = r.choice(['', '', 'what is ', 'What is ', 'whats ', 'calculate ', 'evaluate '] + (['Could you work out ', 'solve '] if held else []))
    q = pre + expr.replace('*', r.choice(['*', 'x', '×'])).replace('/', r.choice(['/', '÷']))
    if r.random() < .3 and not pre.startswith('solve'):
        q += '?'
    return mk(q, expr, arith(expr), 'order_of_ops')


def c_fraction(r, held):
    k = r.randrange(6)
    a, b = r.choice([(1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (1, 5), (2, 5), (3, 8), (5, 6), (1, 6), (7, 8)]), r.choice([(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (1, 5), (1, 6), (5, 8)])
    x = r.choice([12, 15, 20, 24, 30, 36, 40, 45, 48, 60, 80, 90, 100, 120, 150, 200, 240])
    if k == 0:
        expr = f'{a[0]}/{a[1]} + {b[0]}/{b[1]}'
        q = r.choice(['{} plus {}', 'what is {} + {}', 'add {} and {}', '{} + {}?'] + (['{} and {} added together', 'sum of {} and {}'] if held else [])).format(f'{a[0]}/{a[1]}', f'{b[0]}/{b[1]}')
        return mk(q, expr, arith(expr, slash=True), 'fraction_sum')
    if k == 1:
        expr = f'{a[0]}/{a[1]} * {b[0]}/{b[1]}'
        q = r.choice(['{} times {}', 'what is {} x {}', 'multiply {} by {}', '{} * {}?']).format(f'{a[0]}/{a[1]}', f'{b[0]}/{b[1]}')
        return mk(q, expr, arith(expr, slash=True), 'fraction_product')
    if k == 2:
        expr = f'{a[0]}/{a[1]} - {b[0]}/{b[1]}'
        if Fraction(*a) <= Fraction(*b):
            raise Skip('neg')
        q = r.choice(['{} minus {}', 'what is {} - {}', '{} - {}?']).format(f'{a[0]}/{a[1]}', f'{b[0]}/{b[1]}')
        return mk(q, expr, arith(expr, slash=True), 'fraction_sum')
    if k == 3:
        expr = f'{a[0]}/{a[1]} * {x}'
        q = r.choice(['what is {}/{} of {}', '{}/{} of {}?', 'whats {}/{} of {}', 'find {}/{} of {}'] + (['{}/{} of {}, please', 'take {}/{} of {}'] if held else [])).format(a[0], a[1], x)
        return mk(q, expr, f'{a[0]}/{a[1]} of {x} {{is}} {{v}}.', 'fraction_of')
    if k == 4:
        w, d = r.choice([('half', 2), ('a third', 3), ('a quarter', 4), ('a fifth', 5), ('a tenth', 10)])
        n = r.randint(13, 999)
        expr = f'{n} / {d}'
        q = r.choice(['what is {w} of {n}', '{w} of {n}?', 'whats {w} of {n}', 'find {w} of {n}'] + (["{w} of {n}, what's that?"] if held else [])).format(w=w, n=n)
        return mk(q, expr, f'{w.capitalize()} of {n} {{is}} {{v}}.', 'fraction_of')
    w, m = r.choice([('double', 2), ('triple', 3), ('twice', 2), ('three times', 3), ('quadruple', 4)])
    n = r.randint(13, 999)
    expr = f'{n} * {m}'
    q = r.choice(['{w} {n}', 'what is {w} {n}?', '{w} {n}?', 'whats {w} {n}'] + (['can you {w} {n}?'] if held and w in ('double', 'triple') else [])).format(w=w, n=n)
    return mk(q, expr, arith(expr), 'multiple_word')


def pct_dec(p):
    return str(Decimal(str(p)) / 100)


PCTS = [5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 8, 7.5, 2.5, 12.5, 18, 22]


def c_pct_of(r, held):
    p, x = r.choice(PCTS), r.choice([r.randint(20, 900), r.randint(20, 900), r.choice([40, 50, 60, 80, 120, 200, 250, 400, 500, 1000])])
    ps = f'{p:g}'
    q = r.choice(['what is {p}% of {x}', "what's {p}% of {x}", '{p}% of {x}?', '{p} percent of {x}', 'whats {p}% of {x}?', 'find {p}% of {x}', 'calculate {p}% of {x}'] +
                 (['Can you tell me {p}% of {x}?', 'work out {p} per cent of {x}'] if held else [])).format(p=ps, x=x)
    return mk(q, f'{pct_dec(p)} * {x}', f'{ps}% of {x} {{is}} {{v}}.', 'pct_of')


def c_pct_what(r, held):
    x = r.choice([20, 25, 40, 50, 60, 80, 120, 150, 200, 250, 300, 400, 500])
    p = r.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    part = x * p // 100 if x * p % 100 == 0 else None
    if part is None:
        raise Skip('np')
    q = r.choice(['what percent of {x} is {y}', 'what percentage of {x} is {y}?', '{y} is what percent of {x}', 'what % of {x} is {y}', '{y} out of {x} is what percent?'] +
                 (['{y} is what percentage of {x}?', 'how many percent is {y} of {x}'] if held else [])).format(x=x, y=part)
    return mk(q, f'{part} / {x} * 100', f'{part} out of {x} {{is}} {{v}}%.', 'pct_what')


def c_pct_change(r, held):
    x = r.choice([r.randint(20, 900), r.choice([40, 50, 60, 80, 100, 120, 200, 250, 400, 500])])
    p = r.choice([5, 10, 15, 20, 25, 30, 40, 50, 12, 8])
    ps = f'{p}'
    inc = r.random() < .5
    d = pct_dec(p)
    if inc:
        q = r.choice(['{x} increased by {p}%', 'increase {x} by {p}%', '{x} plus {p}%', 'what is {x} increased by {p} percent', 'add {p}% to {x}', 'a price of {x} goes up {p}%, new price?'] +
                     (['{x} raised by {p}%', 'what is {x} after a {p}% rise?'] if held else [])).format(x=x, p=ps)
        return mk(q, f'{x} * (1 + {d})', f'{x} increased by {ps}% {{is}} {{v}}.', 'pct_change')
    q = r.choice(['{x} decreased by {p}%', 'decrease {x} by {p}%', '{x} minus {p}%', 'what is {x} reduced by {p} percent', 'take {p}% off {x}', '{p}% discount on {x}'] +
                 (['{x} lowered by {p}%', 'what is {x} after a {p}% drop?'] if held else [])).format(x=x, p=ps)
    return mk(q, f'{x} * (1 - {d})', f'{x} decreased by {ps}% {{is}} {{v}}.', 'pct_change')


def c_power(r, held):
    k = r.randrange(4)
    if k == 0:
        x = r.randint(2, 99)
        n = r.choice([2, 2, 2, 3])
        w = {2: 'squared', 3: 'cubed'}[n]
        q = r.choice(['{x} {w}', 'what is {x} {w}', '{x} {w}?', 'whats {x} {w}', 'square {x}' if n == 2 else 'cube {x}'] +
                     (['{x} {w}, please'] if held else [])).format(x=x, w=w)
    elif k == 1:
        x, n = r.randint(2, 12), r.randint(2, 6)
        q = r.choice(['{x}^{n}', 'what is {x}^{n}', 'whats {x} to the power of {n}', '{x} to the {n}th power?', '{x}**{n}', '{x} raised to {n}'] +
                     (['what is {x} to the power {n}?'] if held else [])).format(x=x, n=n)
    elif k == 2:
        x, n = 2, r.randint(5, 16)
        q = r.choice(['2^{n}', 'what is 2 to the power of {n}', '2 to the {n}th?', 'whats 2^{n}']).format(n=n)
    else:
        x, n = r.randint(2, 30), r.choice([2, 3])
        q = r.choice(['what is {x}^{n}', '{x}^{n}?', '{x} to the power of {n}']).format(x=x, n=n)
    return mk(q, f'{x} ** {n}', arith(f'{x} ** {n}'), 'power')


def c_sqrt(r, held):
    if r.random() < .6:
        x = r.randint(2, 40) ** 2
    else:
        x = r.randint(2, 200)
    q = r.choice(['square root of {x}', 'what is the square root of {x}', 'sqrt({x})', 'sqrt {x}', 'whats the square root of {x}?', '√{x}', 'root of {x}'] +
                 (['what number squared gives {x}?', 'take the square root of {x}'] if held else [])).format(x=x)
    if held and 'squared gives' in q and int(x ** .5) ** 2 != x:
        raise Skip('np')
    return mk(q, f'sqrt({x})', f'sqrt({x}) {{e}} {{v}}.', 'sqrt')


def c_average(r, held):
    n = r.choice([2, 3, 3, 4, 5])
    xs = [r.randint(3, 99) for _ in range(n)]
    lst = ', '.join(map(str, xs[:-1])) + (' and ' if n > 1 else '') + str(xs[-1])
    q = r.choice(['average of {l}', 'what is the average of {l}', 'mean of {l}?', 'whats the average of {l}?', 'average {l}'] +
                 (['find the mean of {l}', 'what do {l} average out to?'] if held else [])).format(l=lst)
    return mk(q, f'({" + ".join(map(str, xs))}) / {n}', 'The average {is} {v}.', 'average')


def c_words(r, held):
    op = r.choice('+-**/')
    if op == '/':
        b = r.randint(2, 30); a = b * r.randint(13, 40)
    elif op == '*':
        a, b = r.randint(13, 99), r.randint(3, 99)
    elif op == '+':
        a, b = r.randint(20, 900), r.randint(51, 900)
    else:
        a, b = r.randint(120, 990), r.randint(13, 119)
    if small3(a, op, b):
        raise Skip('mental')
    q = phrase(r, a, op, b, held, wordy=True)
    if r.random() < .3 and not held:
        q = q[0].upper() + q[1:]
    return mk(q, f'{a} {op} {b}', arith(f'{a} {op} {b}'), 'number_words')


CALC_KINDS = [(c_add_big, 8), (c_sub_big, 7), (c_mul, 11), (c_div, 8), (c_decimal, 8), (c_negative, 6), (c_order, 9), (c_fraction, 9),
              (c_pct_of, 7), (c_pct_what, 3), (c_pct_change, 5), (c_power, 6), (c_sqrt, 4), (c_average, 4), (c_words, 5)]


# ---------------------------------------------------------------------------- word problems
def w_total(r, held):
    n, p, f = r.randint(2, 15), r.randint(3, 60), r.randint(2, 30)
    q = r.choice(['{n} tickets cost ${p} each plus a ${f} booking fee. What is the total?', 'I bought {n} shirts at ${p} each and paid ${f} for shipping. How much in total?',
                  'Tickets are ${p} each. I want {n} and there is a ${f} fee. Total cost?'] +
                 (['What do I pay for {n} items at ${p} each with ${f} delivery?'] if held else [])).format(n=n, p=p, f=f)
    return mk(q, f'{n} * {p} + {f}', 'The total is {m}.', 'wp_total')


def w_split(r, held):
    b, a = r.randint(2, 12), r.randint(40, 900)
    q = r.choice(['Split a bill of ${a} among {b} people.', 'We owe ${a} and there are {b} of us. How much each?', '{b} friends share ${a} equally. How much does each pay?'] +
                 (['A ${a} dinner is split {b} ways. What is each share?'] if held else [])).format(a=a, b=b)
    return mk(q, f'{a} / {b}', 'Each share is {m}.', 'wp_split')


def w_distance(r, held):
    s, t = r.randint(20, 120), r.randint(2, 12)
    q, unit = r.choice([('How far do you go in {t} hours at {s} km/h?', 'km'), ('A car drives at {s} km/h for {t} hours. How far does it go?', 'km'),
                        ('distance if I travel {s} mph for {t} hours?', 'miles'), ('A train goes {s} miles per hour for {t} hours. How far does it go?', 'miles'),
                        ('I cycle at {s} km/h for {t} hours. How far do I get?', 'km')] +
                       ([('At {s} km/h, how many kilometres do I cover in {t} hours?', 'kilometres')] if held else []))
    q = q.format(t=t, s=s)
    return mk(q, f'{s} * {t}', f'The distance is {{v}} {unit}.', 'wp_distance')


def w_tip(r, held):
    a, p = r.choice([r.randint(20, 400), r.randint(20, 400), 80, 120, 60, 200]), r.choice([10, 15, 18, 20, 25])
    q = r.choice(['How much is a {p}% tip on a bill of ${a}?', 'tip of {p}% on ${a}?', 'the meal was ${a}, what is a {p}% tip?'] +
                 (['What should I leave as a {p}% tip on ${a}?'] if held else [])).format(p=p, a=a)
    return mk(q, f'{a} * {pct_dec(p)}', 'The tip is {m}.', 'wp_tip')


def w_discount(r, held):
    a, p = r.choice([r.randint(20, 400), 80, 120, 60, 200, 250]), r.choice([10, 15, 20, 25, 30, 40, 50])
    q = r.choice(['A jacket costs ${a} and is {p}% off. What is the sale price?', '${a} item with {p}% discount, what do I pay?', 'price after a {p}% discount on ${a}?'] +
                 (['A ${a} coat is on sale for {p}% off. New price?'] if held else [])).format(p=p, a=a)
    return mk(q, f'{a} * (1 - {pct_dec(p)})', 'The sale price is {m}.', 'wp_discount')


def w_left(r, held):
    a, b, c = r.randint(3, 40), r.randint(3, 60), r.randint(2, 30)
    q = r.choice(['I have {a} boxes with {b} cans each and give away {c} cans. How many are left?', '{a} bags of {b} apples, and {c} apples are eaten. How many apples remain?'] +
                 (['There are {a} trays of {b} cookies and {c} cookies are sold. How many cookies are left?'] if held else [])).format(a=a, b=b, c=c)
    return mk(q, f'{a} * {b} - {c}', 'There are {v} left.', 'wp_left')


def w_change(r, held):
    paid, n, p = r.choice([20, 50, 100, 200]), r.randint(2, 8), r.randint(2, 12)
    if n * p >= paid:
        raise Skip('neg')
    q = r.choice(['I pay ${paid} for {n} items at ${p} each. What is my change?', 'I buy {n} books at ${p} each and hand over ${paid}. Change?'] +
                 (['{n} sandwiches at ${p} each, paid with ${paid}. How much change do I get?'] if held else [])).format(paid=paid, n=n, p=p)
    return mk(q, f'{paid} - {n} * {p}', 'Your change is {m}.', 'wp_change')


def w_wage(r, held):
    h, rate, bonus = r.randint(10, 60), r.randint(9, 45), r.randint(20, 200)
    q = r.choice(['I work {h} hours at ${rate} an hour and get a ${bonus} bonus. What do I earn?', '{h} hours at ${rate}/hour plus a ${bonus} bonus. Total pay?'] +
                 (['Pay is ${rate} per hour; I did {h} hours and earned a ${bonus} bonus. What is the total?'] if held else [])).format(h=h, rate=rate, bonus=bonus)
    return mk(q, f'{h} * {rate} + {bonus}', 'You earn {m}.', 'wp_wage')


def w_scores(r, held):
    xs = [r.randint(50, 100) for _ in range(r.choice([3, 4, 5]))]
    q = r.choice(['My test scores are {l}. What is my average?', 'Scores of {l}: what is the mean score?'] +
                 (['I got {l} on my quizzes. What do they average?'] if held else [])).format(l=', '.join(map(str, xs)))
    return mk(q, f'({" + ".join(map(str, xs))}) / {len(xs)}', 'The average score {is} {v}.', 'wp_average')


def w_recipe(r, held):
    base, srv, want = r.choice([2, 3, 4, 5, 6]), r.choice([2, 4, 6]), r.choice([8, 10, 12, 3, 5, 9, 15])
    q = r.choice(['A recipe uses {base} cups of flour for {srv} people. How much for {want} people?', '{base} cups serve {srv}. How many cups for {want}?'] +
                 (['If {srv} servings need {base} cups of rice, how many cups for {want} servings?'] if held else [])).format(base=base, srv=srv, want=want)
    return mk(q, f'{base} * {want} / {srv}', 'You need {v} cups.', 'wp_recipe')


def w_area(r, held):
    w, h = r.randint(3, 60), r.randint(3, 60)
    if r.random() < .5:
        q = r.choice(['What is the area of a {w} by {h} rectangle?', 'rectangle {w} m by {h} m, area?'] +
                     (['How much floor does a {w} m by {h} m room have?'] if held else [])).format(w=w, h=h)
        return mk(q, f'{w} * {h}', 'The area is {v}.', 'wp_geometry')
    q = r.choice(['What is the perimeter of a {w} by {h} rectangle?', 'perimeter of a rectangle {w} by {h}?'] +
                 (['A field is {w} m by {h} m. How long is the fence around it?'] if held else [])).format(w=w, h=h)
    return mk(q, f'2 * ({w} + {h})', 'The perimeter is {v}.', 'wp_geometry')


def w_rate(r, held):
    km, l = r.choice([300, 450, 480, 600, 360, 240]), r.choice([5, 6, 8, 10, 12, 15])
    q, unit = r.choice([('A car uses {l} liters per 100 km. How many liters for {km} km?', 'liters'), ('{l} L per 100 km. How much fuel for {km} km?', 'L'),
                        ('My car burns {l} liters per 100 km. How many liters does a {km} km trip take?', 'liters')] +
                       ([('Fuel use is {l} litres per 100 km; how much for a {km} km trip?', 'litres')] if held else []))
    q = q.format(l=l, km=km)
    return mk(q, f'{l} * {km} / 100', f'It uses {{v}} {unit}.', 'wp_rate')


def w_months(r, held):
    c, m = r.randint(5, 80), r.choice([6, 12, 18, 24])
    q = r.choice(['A subscription costs ${c} a month. What is the cost over {m} months?', '${c}/month for {m} months, total?'] +
                 (['I pay ${c} monthly. How much is that in {m} months?'] if held else [])).format(c=c, m=m)
    return mk(q, f'{c} * {m}', 'The cost is {m}.', 'wp_total')


def w_twice(r, held):
    a, b = r.randint(3, 40), r.randint(2, 30)
    q = r.choice(['Sam has {a} marbles and Ann has {k} times as many plus {b}. How many does Ann have?', 'Tom has {a} cards. Lee has {k} times that plus {b}. How many does Lee have?'] +
                 (['Mia has {a} stickers and Zoe has {k} times as many plus {b} more. How many does Zoe have?'] if held else [])).format(a=a, b=b, k=(k := r.choice([2, 3, 4])))
    return mk(q, f'{a} * {k} + {b}', 'They have {v}.', 'wp_two_step')


def price_txt(p, dollar, r):
    s = f'{p:.2f}' if (p != int(p) or r.random() < .3) else str(int(p))
    return ('$' if dollar else '') + s


def w_change_each(r, held):
    """n items at a decimal or whole price each, paid with a bigger note; change = paid - n * price (money as the user wrote it)."""
    n = r.randint(2, 9)
    p = r.choice([round(r.uniform(1.5, 40), 2), r.randint(2, 30) + r.choice([.5, .25, .75, .99, .95, .5]), r.randint(2, 30)])
    cost = n * p
    paid = r.choice([x for x in (10, 20, 50, 100, 200, 500) if x > cost] or [1000])
    dollar = r.random() < .5
    item = r.choice(['shirts', 'books', 'notebooks', 'tickets', 'mugs', 'pens', 'plants', 'sandwiches', 'tickets', 'hats'])
    P, D = price_txt(p, dollar, r), ('$' if dollar else '') + str(paid)
    q = r.choice(['I bought {n} {item} at {P} each and paid with a {D}. How much change do I get?', 'i bought {n} {item} at {P} each and handed over {D}, what is my change',
                  '{n} {item} at {P} each, I paid {D}. Change?', 'bought {n} {item} for {P} each, paid with a {D} note, how much change', 'How much change from {D} if I buy {n} {item} at {P} each?',
                  'each of the {n} {item} costs {P}. I give the cashier {D}. What change do I get back?'] +
                 (['Paying {D} for {n} {item} priced {P} apiece, what comes back?'] if held else [])).format(n=n, item=item, P=P, D=D)
    return mk(q, f'{paid} - {n} * {p}', 'Your change is {m}.' if dollar else 'Your change is {m2}.', 'wp_change')


def w_change_one(r, held):
    """One item with a decimal price paid with a note: change = paid - price."""
    price = round(r.uniform(1.1, 95), 2)
    paid = r.choice([x for x in (5, 10, 20, 50, 100) if x > price] or [200])
    dollar = r.random() < .6
    P, D = price_txt(price, dollar, r), ('$' if dollar else '') + str(paid)
    q = r.choice(['Something costs {P} and I pay {D}. What is the change?', 'I paid {D} for a {P} item. How much change?', 'the bill is {P}, i give {D}. change?',
                  'How much change do I get from {D} on a {P} purchase?'] + (['A {P} snack, paid with {D}. What do I get back?'] if held else [])).format(P=P, D=D)
    return mk(q, f'{paid} - {price}', 'Your change is {m}.' if dollar else 'Your change is {m2}.', 'wp_change')


def w_speed(r, held):
    """Average speed = distance / time, in the user's own distance unit (`miles` -> `miles per hour`, `km` -> `km per hour`)."""
    t, s = r.choice([2, 3, 4, 5, 6, 8, 10, 12, 2.5, 1.5]), r.randint(12, 130)
    d = round(s * t, 1)
    d = int(d) if float(d).is_integer() else d
    unit, vehicle = r.choice([('miles', 'train'), ('miles', 'car'), ('miles', 'bus'), ('km', 'train'), ('km', 'car'), ('kilometers', 'bus'), ('miles', 'cyclist'), ('km', 'cyclist')])
    tt = fnum(t)
    q = r.choice(['a {v} goes {d} {u} in {t} hours, how fast is it?', 'A {v} travels {d} {u} in {t} hours. What is its speed?', 'I drove {d} {u} in {t} hours. What was my average speed?',
                  'a {v} covers {d} {u} in {t} hours. how fast?', 'It took {t} hours to go {d} {u}. What speed is that?', 'what speed is {d} {u} in {t} hours?'] +
                 (['Over {t} hours a {v} moves {d} {u}. Average speed?'] if held else [])).format(v=vehicle, d=d, u=unit, t=tt)
    if r.random() < .2 and not held:
        q = q.replace('hours', 'h')
    return mk(q, f'{d} / {tt}', f'The speed is {{v}} {unit} per hour.', 'wp_distance')


def w_time(r, held):
    """Time = distance / speed, answered in hours (the unit the user's speed is per)."""
    s, t = r.randint(20, 120), r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 2.5, 3.5, 1.5])
    d = int(s * t) if float(s * t).is_integer() else s * t
    unit = r.choice(['miles', 'km', 'kilometers'])
    sp = {'miles': 'mph', 'km': 'km/h', 'kilometers': 'km/h'}[unit]
    q = r.choice(['How long does it take to go {d} {u} at {s} {sp}?', 'A trip is {d} {u} and I drive {s} {sp}. How many hours is that?', 'how many hours to cover {d} {u} at {s} {sp}'] +
                 (['At {s} {sp}, how much time does {d} {u} take?'] if held else [])).format(d=d, u=unit, s=s, sp=sp)
    return mk(q, f'{d} / {s}', 'It takes {v} hours.', 'wp_distance')


def w_unit_price(r, held):
    """Price of one item from a total, or the cost of k items from a price for n."""
    n, p = r.randint(2, 12), r.choice([r.randint(2, 40), round(r.uniform(1, 30), 2)])
    t = round(n * p, 2)
    t = int(t) if float(t).is_integer() else t
    item = r.choice(['apples', 'pens', 'notebooks', 'tickets', 'bottles', 'cupcakes'])
    if r.random() < .5:
        q = r.choice(['{n} {item} cost ${t}. How much is each one?', '${t} for {n} {item}. What is the price of one?', 'I paid ${t} for {n} {item}. What did each cost?'] +
                     (['What is the price per item if {n} {item} come to ${t}?'] if held else [])).format(n=n, item=item, t=f'{t:.2f}' if t != int(t) else int(t))
        return mk(q, f'{t} / {n}', 'Each one costs {m}.', 'wp_split')
    k = r.randint(2, 20)
    q = r.choice(['{n} {item} cost ${t}. How much do {k} cost?', 'If {n} {item} are ${t}, what do {k} {item} cost?'] +
                 (['{n} {item} for ${t}: what is the price of {k}?'] if held else [])).format(n=n, item=item, t=f'{t:.2f}' if t != int(t) else int(t), k=k)
    return mk(q, f'{t} / {n} * {k}', 'The cost is {m}.', 'wp_total')


WORD_KINDS = [w_total, w_split, w_distance, w_tip, w_discount, w_left, w_change, w_wage, w_scores, w_recipe, w_area, w_rate, w_months, w_twice,
              w_change_each, w_change_one, w_speed, w_time, w_unit_price]
# train sampling weights: the harder rate / speed / change kinds are drawn more often
WORD_TRAIN = WORD_KINDS + [w_change_each] * 3 + [w_change_one] + [w_speed] * 4 + [w_time] * 1 + [w_unit_price] + [w_distance] + [w_change] * 2


# ---------------------------------------------------------------------------- algebra
def poly(coefs, v='x'):
    """[c_n, ..., c_0] -> calculator text: `2*x^2 - 3*x + 5`."""
    parts, n = [], len(coefs) - 1
    for i, c in enumerate(coefs):
        p = n - i
        if c == 0:
            continue
        mag = abs(c)
        term = (str(mag) if (p == 0 or mag != 1) else '') + ('*' if (p and mag != 1) else '') + (v + (f'^{p}' if p > 1 else '') if p else '')
        parts.append(('-' if c < 0 else '+', term))
    if not parts:
        return '0'
    s = ('-' if parts[0][0] == '-' else '') + parts[0][1]
    for sign, t in parts[1:]:
        s += f' {sign} {t}'
    return s


def human(s, r=None):
    """Calculator syntax -> how people type it: `2*x + 3` -> `2x + 3`, `3*(x - 2)` -> `3(x - 2)`."""
    return re.sub(r'([xy])\*([xy])', r'\1\2', re.sub(r'(\d)\*([xy(])', r'\1\2', s))


def tight(s):
    return re.sub(r'\s+', '', s)


SOLVE_TRAIN = ['Solve for x: {h}', 'solve {h}', 'Solve {h}', 'find x: {h}', 'what is x if {h}', 'Solve the equation {h}', 'solve for x {h}', '{h}', 'x if {h}?',
               'can you solve {h}', 'solve {h} for x', 'Find x. {h}', 'if {h}, what is x?']
SOLVE_HELD = ['please solve {h}', 'What value of x satisfies {h}?', 'Work out x: {h}', 'find the value of x when {h}']


def eq_q(r, h, held, allow_bare=True):
    t = r.choice(SOLVE_HELD if held else SOLVE_TRAIN)
    if t == '{h}' and not allow_bare:
        t = 'Solve {h}'
    s = t.format(h=h)
    return s[0].upper() + s[1:] if r.random() < .3 and not s.startswith(('x ', 'if ')) and t != '{h}' else s


SUBST_MORE = ['if x = {x}, what is {he}?', 'If x is {x}, what is {he}?', 'if x = {x}, what does {he} equal?', 'when x = {x}, what is {he}?', 'Let x = {x}. What is {he}?',
              'x is {x}, so what is {he}', 'given x = {x}, what is {he}', 'what is the value of {he} when x = {x}?', 'If x = {x}, find {he}.', 'with x = {x}, compute {he}',
              'If x = {x} what is {he}', 'say x = {x}. {he} = ?', 'x equals {x}. what is {he}?', 'if x equals {x}, what is {he}?']


def a_subst(r, held):
    k = r.randrange(10)
    x = r.randint(-9, 25)
    xs = f'({x})' if x < 0 else str(x)
    if k < 6:
        a, b = r.randint(2, 12), r.randint(1, 30)
        form = r.choice(['{a}*x - {b}', '{a}*x + {b}', '{b} + {a}*x', '{a}*(x + {b})', '{a}*(x - {b})', '{b} - {a}*x'])
        e = form.format(a=a, b=b)
        he = human(e)
        q = r.choice(['if x = {x}, what is {he}', 'If x = {x}, what is {he}?', 'x = {x}. what is {he}', 'what is {he} when x is {x}', 'evaluate {he} for x = {x}',
                      'plug in x = {x}: {he}', 'find {he} if x={x}'] + ([] if held else SUBST_MORE) + (['Given x = {x}, compute {he}.', 'what does {he} equal at x = {x}?'] if held else [])).format(x=x, he=he)
        expr = re.sub(r'\bx\b', xs, e)
        return mk(q, expr, f'When x = {x}, {he} = {{v}}.', 'subst_x')
    if k < 8:
        a, b, c = r.randint(2, 9), r.randint(2, 9), r.randint(0, 20)
        y = r.randint(-5, 15)
        ys = f'({y})' if y < 0 else str(y)
        e = r.choice([f'{a}*x + {b}*y', f'{a}*x - {b}*y', f'x*y + {c}', f'{a}*x + y - {c}'])
        he = human(e)
        q = r.choice(['if x = {x} and y = {y}, what is {he}', 'x={x}, y={y}. what is {he}?', 'what is {he} when x is {x} and y is {y}', 'Evaluate {he} for x = {x}, y = {y}'] +
                     (['Given x = {x} and y = {y}, find {he}.'] if held else [])).format(x=x, y=y, he=he)
        expr = re.sub(r'\bx\b', xs, re.sub(r'\by\b', ys, e))
        return mk(q, expr, f'When x = {x} and y = {y}, {he} = {{v}}.', 'subst_xy')
    a, b = r.randint(1, 5), r.randint(1, 20)
    xx = r.randint(-6, 12)
    xxs = f'({xx})' if xx < 0 else str(xx)
    e = r.choice([f'x^2 + {b}', f'{a}*x^2 - {b}', f'x^2 - {b}*x', f'x^2 + {a}*x + {b}'])
    he = human(e)
    q = r.choice(['if x = {x}, what is {he}', 'what is {he} when x = {x}?', 'x = {x}: {he}?'] + (['Substitute x = {x} into {he}.'] if held else [])).format(x=xx, he=he)
    expr = re.sub(r'\bx\b', xxs, e).replace('^', '**')
    return mk(q, expr, f'When x = {xx}, {he} = {{v}}.', 'subst_power')


def lin_sol(r, small=False):
    return r.randint(-12, 20) if small else r.randint(-30, 40)


def a_lin_basic(r, held):
    a, x = r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, -2, -3, -4, -5]), lin_sol(r)
    if r.random() < .15:
        b = r.randint(1, 20); rhs = r.randint(-30, 60)
        eqs = f'{poly([a, b])} = {rhs}'
        return mk(eq_q(r, human(eqs), held), eqs, '{v}.'.replace('{v}', '{v}'), 'lin_basic')   # non-integer allowed
    b = r.randint(-30, 30)
    eqs = f'{poly([a, b])} = {a * x + b}'
    return mk(eq_q(r, human(eqs), held), eqs, '{v}.', 'lin_basic', expect=f'x = {x}')


def a_lin_nospace(r, held):
    a, x, b = r.choice([2, 3, 4, 5, 6, 7, 9]), lin_sol(r), r.randint(-20, 20)
    eqs = f'{poly([a, b])} = {a * x + b}'
    q = r.choice(['{h}', '{h}', 'solve {h}', 'x: {h}'] + (['{h}, x?', 'what is x in {h}'] if held else [])).format(h=tight(human(eqs)))
    return mk(q, eqs, '{v}.', 'lin_nospace', expect=f'x = {x}')


def a_lin_both(r, held):
    for _ in range(50):
        a, c = r.randint(2, 12), r.randint(1, 11)
        if a == c:
            continue
        x, b, d = lin_sol(r, True), r.randint(-20, 30), None
        d = a * x + b - c * x
        if abs(d) > 60:
            continue
        lhs, rhs = poly([a, b]), poly([c, d])
        eqs = f'{lhs} = {rhs}'
        return mk(eq_q(r, human(eqs), held), eqs, '{v}.', 'lin_both', expect=f'x = {x}')
    raise Skip('both')


def a_lin_paren(r, held):
    a, x, b = r.randint(2, 9), lin_sol(r, True), r.randint(1, 15)
    sgn = r.choice('+-')
    inner = f'x {sgn} {b}'
    val = a * (x + (b if sgn == '+' else -b))
    if r.random() < .5:
        eqs = f'{a}*({inner}) = {val}'
    else:
        c = r.randint(1, 8)
        if c == a:
            c += 1
        rhs_c = val - c * x
        eqs = f'{a}*({inner}) = {poly([c, rhs_c])}'
    return mk(eq_q(r, human(eqs), held), eqs, '{v}.', 'lin_paren', expect=f'x = {x}')


def a_lin_frac(r, held):
    k = r.randrange(5)
    if k == 0:
        a, c = r.randint(2, 9), r.randint(1, 12); x = a * r.randint(-8, 14)
        eqs = f'x/{a} + {c} = {x // a + c}'
        return mk(eq_q(r, eqs, held), eqs, '{v}.', 'lin_frac', expect=f'x = {x}')
    if k == 1:
        a, c = r.randint(2, 9), r.randint(1, 12); x = a * r.randint(-8, 14)
        eqs = f'x/{a} - {c} = {x // a - c}'
        return mk(eq_q(r, eqs, held), eqs, '{v}.', 'lin_frac', expect=f'x = {x}')
    if k == 2:
        n, d = r.choice([(1, 2), (2, 3), (3, 4), (1, 3), (2, 5), (3, 5), (1, 4)]); x = d * r.randint(-6, 15)
        eqs = f'({n}/{d})*x = {x * n // d}'
        hq = f'({n}/{d})x = {x * n // d}' if r.random() < .6 else f'{n}x/{d} = {x * n // d}'
        eqs2 = eqs if hq.startswith('(') else f'{n}*x/{d} = {x * n // d}'
        return mk(eq_q(r, hq, held), eqs2, '{v}.', 'lin_frac', expect=f'x = {x}')
    if k == 3:
        a, b = r.choice([(2, 3), (2, 4), (3, 6), (2, 5), (3, 4), (4, 6)]); x = a * b * r.randint(1, 6)
        eqs = f'x/{a} + x/{b} = {x // a + x // b}'
        return mk(eq_q(r, eqs, held), eqs, '{v}.', 'lin_frac', expect=f'x = {x}')
    a, d, b = r.randint(2, 9), r.randint(2, 7), r.randint(1, 15); x = d * r.randint(-6, 12)
    eqs = f'{a}*x/{d} + {b} = {a * x // d + b}'
    return mk(eq_q(r, human(eqs), held), eqs, '{v}.', 'lin_frac', expect=f'x = {x}')


WORD_EQ = [('Twice a number plus {b} is {c}. What is the number?', '2*x + {b} = {c}', 2), ('I think of a number, triple it and add {b}, and get {c}. What is it?', '3*x + {b} = {c}', 3),
           ('A number minus {b} is {c}. Find the number.', 'x - {b} = {c}', 1), ('Four times a number is {c}. What is the number?', '4*x = {c}', 4),
           ('If you add {b} to a number you get {c}. What is the number?', 'x + {b} = {c}', 1), ('five times a number minus {b} is {c}, what is the number?', '5*x - {b} = {c}', 5)]
WORD_EQ_HELD = [('Double my number and subtract {b} to get {c}. What is my number?', '2*x - {b} = {c}', 2), ('Half of a number plus {b} is {c}. Find the number.', 'x/2 + {b} = {c}', None)]


def a_lin_word(r, held):
    tpl, eq, m = r.choice(WORD_EQ_HELD if held else WORD_EQ)
    b, x = r.randint(2, 30), r.randint(1, 30)
    if m is None:
        x *= 2
        c = x // 2 + b
    else:
        c = m * x + (b if '+' in eq else -b if '- {b}' in eq else 0)
    q = tpl.format(b=b, c=c)
    return mk(q, eq.format(b=b, c=c), '{v}.', 'lin_word', expect=f'x = {x}')


def a_quad_int(r, held):
    r1, r2 = r.randint(-12, 12), r.randint(-12, 15)
    if r1 == r2 or (r1 == 0 and r2 == 0):
        raise Skip('same')
    a = r.choice([1, 1, 1, 1, 1, 1, 2, 3])
    c = [a, -a * (r1 + r2), a * r1 * r2]
    form = r.randrange(5)
    if form == 4 and a == 1:                                     # move the constant to the right: x^2 + 2x = 15
        lhs = poly(c[:2] + [0]); eqs = f'{lhs} = {-c[2]}'
    else:
        eqs = f'{poly(c)} = 0'
    h = human(eqs)
    if r.random() < .15:
        h = tight(h)
    return mk(eq_q(r, h, held), eqs, '{v}.', 'quad_int', expect=' or '.join(f'x = {v}' for v in sorted({r1, r2})))


def a_quad_other(r, held):
    k = r.randrange(6)
    if k == 0:
        n = r.randint(2, 20); eqs = f'x^2 = {n * n}'
    elif k == 1:
        n = r.randint(2, 15); eqs = f'x^2 - {n * n} = 0'
    elif k == 2:
        n = r.randint(1, 12); eqs = f'x^2 {r.choice("+-")} {2 * n}*x + {n * n} = 0'
    elif k == 3:
        b, c = r.randint(1, 9), r.randint(1, 9)
        eqs = f'x^2 - {2 * b}*x - {c} = 0' if r.random() < .5 else f'x^2 + {b}*x - {c} = 0'
        if int((b * b + 4 * c) ** .5) ** 2 == b * b + 4 * c or int(((2 * b) ** 2 + 4 * c) ** .5) ** 2 == (2 * b) ** 2 + 4 * c:
            raise Skip('rational')
    elif k == 4:
        n = r.randint(1, 15); eqs = f'x^2 {r.choice("+-")} {n}*x = 0'
    else:
        # rational roots: (p x - q)(s x - t)
        p, q2 = r.choice([2, 3, 4, 5]), r.choice([1, 2, 3])
        s = r.choice([1, 2])
        t = r.randint(1, 9)
        eqs = f'{poly([p * s, -(p * t + q2 * s), q2 * t])} = 0'
    return mk(eq_q(r, human(eqs), held), eqs, '{v}.', 'quad_other')


def lin2(a, b):
    """a*x + b*y with unit coefficients dropped and signs folded in: `x - 3*y`, `-2*x + y`."""
    def term(c, v, first):
        body = (str(abs(c)) + '*' if abs(c) != 1 else '') + v
        return ('-' if c < 0 else '') + body if first else f' {"-" if c < 0 else "+"} {body}'
    return term(a, 'x', True) + term(b, 'y', False)


def a_system(r, held):
    for _ in range(100):
        x, y = r.randint(-9, 15), r.randint(-9, 15)
        if r.random() < .3:
            a, b, c, d = 1, 1, 1, -1
        else:
            a, b, c, d = r.randint(1, 6), r.choice([1, 1, 2, 3, 4, 5, 6]), r.randint(1, 6), r.choice([-6, -5, -4, -3, -2, -1, 1, 1, 2, 3, 4, 5, 6])
            if r.random() < .12:
                a = -a
        if a * d == b * c:
            continue
        e1, e2 = f'{lin2(a, b)} = {a * x + b * y}', f'{lin2(c, d)} = {c * x + d * y}'
        eq = f'{e1}; {e2}'
        h1, h2 = human(e1), human(e2)
        if r.random() < .5:
            q = r.choice(['solve {a} and {b}', 'Solve {a}, {b}', '{a}, {b}. find x and y', 'solve the system {a}, {b}', 'solve for x and y: {a} and {b}', 'find x and y: {a}; {b}'] +
                         (['What are x and y if {a} and {b}?', 'Solve the system: {a} and {b}'] if held else [])).format(a=h1, b=h2)
        else:
            q = r.choice(['Solve the system: {a} and {b}', 'if {a} and {b}, what are x and y?', 'solve simultaneously: {a} and {b}', 'x and y: {a} and {b}'] +
                         (['Find x and y given {a} and {b}.'] if held else [])).format(a=h1, b=h2)
        return mk(q, eq, '{v}.', 'system', expect=f'x = {x}, y = {y}')
    raise Skip('sys')


def a_system_words(r, held):
    """Systems stated in words (or with 'and' / spelled-out operators). The calculator gets the system `x + y = 10; x - y = 2`
    (the form `safe_calc` solves); the reply is the tool's `x = 6, y = 4`."""
    for _ in range(100):
        form = r.randrange(5)
        if form == 0:                                           # sum and difference
            y = r.randint(-5, 20); x = y + r.randint(1, 15)
            s_, d_ = x + y, x - y
            tr = ['x + y = {s} and x - y = {d}, what are x and y', 'x + y = {s}, x - y = {d}. what are x and y?', 'if x + y = {s} and x - y = {d}, what are x and y',
                  'x plus y is {s} and x minus y is {d}. find x and y', 'x+y={s} and x-y={d}. solve for x and y', 'the sum of x and y is {s} and their difference x - y is {d}. what are x and y?']
            hl = ['Find x and y if x plus y equals {s} and x minus y equals {d}.', 'x and y add up to {s}, and x minus y is {d}. What are they?']
            q = r.choice(tr + (hl if held else [])).format(s=s_, d=d_)
            eq = f'x + y = {s_}; x - y = {d_}'
        elif form == 1:                                         # two numbers add to / differ by
            y = r.randint(-5, 25); x = y + r.randint(1, 20)
            s_, d_ = x + y, x - y
            tr = ['two numbers add to {s} and differ by {d}. what are they', 'Two numbers add up to {s} and their difference is {d}. Find them.',
                  'two numbers have a sum of {s} and a difference of {d}, what are the numbers?', 'The sum of two numbers is {s} and the bigger minus the smaller is {d}. What are the numbers?',
                  'two numbers sum to {s} and differ by {d}']
            hl = ['I am thinking of two numbers: they total {s} and are {d} apart. Which numbers?', 'Which two numbers add to {s} and differ by {d}?']
            q = r.choice(tr + (hl if held else [])).format(s=s_, d=d_)
            eq = f'x + y = {s_}; x - y = {d_}'
        elif form == 2:                                         # one is k times the other
            k, y = r.randint(2, 6), r.randint(1, 15)
            x = k * y
            tr = ['x is {k} times y and x + y = {s}. what are x and y?', 'x = {k}y and together x and y make {s}. find x and y', 'if x is {k} times y and they add to {s}, what are x and y',
                  'two numbers x and y: x is {k} times as big as y and the total is {s}. find them']
            hl = ['The sum of x and y is {s} and x is {k} times y. Solve for x and y.']
            q = r.choice(tr + (hl if held else [])).format(k=k, s=x + y)
            eq = f'x - {k}*y = 0; x + y = {x + y}'
        elif form == 3:                                         # x is d more than y, total s
            y = r.randint(1, 25); d_ = r.randint(1, 12); x = y + d_
            tr = ['x is {d} more than y and x + y = {s}. what are x and y?', 'x + y = {s} and x is {d} bigger than y. find x and y', 'x is {d} greater than y, and together they are {s}. what are x and y?',
                  'x and y total {s}; x exceeds y by {d}. find x and y']
            hl = ['The total of x and y is {s}, and x is {d} larger than y. What are x and y?']
            q = r.choice(tr + (hl if held else [])).format(d=d_, s=x + y)
            eq = f'x - y = {d_}; x + y = {x + y}'
        else:                                                   # a*x + b*y = c with x + y = n (e.g. 2x + 3y)
            x, y = r.randint(0, 15), r.randint(0, 15)
            a, b = r.randint(1, 5), r.randint(1, 5)
            if a == b:
                continue
            tr = ['x + y = {n} and {a}x + {b}y = {c}. what are x and y?', 'x and y add to {n}, and {a}x + {b}y = {c}. find x and y', 'if x + y = {n} and {a}x + {b}y = {c}, what are x and y?']
            hl = ['Given x + y = {n} and {a}x + {b}y = {c}, find x and y.']
            q = r.choice(tr + (hl if held else [])).format(a=a, b=b, n=x + y, c=a * x + b * y)
            eq = f'x + y = {x + y}; {lin2(a, b)} = {a * x + b * y}'
        return mk(q, eq, '{v}.', 'system', expect=f'x = {x}, y = {y}')
    raise Skip('sys')


ALG_KINDS = [(a_subst, 900), (a_lin_basic, 450), (a_lin_nospace, 150), (a_lin_both, 400), (a_lin_paren, 350), (a_lin_frac, 350), (a_lin_word, 150),
             (a_quad_int, 450), (a_quad_other, 150), (a_system, 400), (a_system_words, 400)]


# ---------------------------------------------------------------------------- multi-turn
def small_talk_pool():
    """Greeting / how-are-you / thanks / bye pairs taken verbatim from an optional chat episode file (PASS2)."""
    pools = dict(greet=[], how=[], thanks=[], bye=[], other=[])
    if not PASS2.exists():
        return pools
    seen = set()
    for line in PASS2.open():
        if '"family": "chat' not in line[:200] and '"family": "followup_thanks' not in line[:200]:
            continue
        e = json.loads(line)
        m = e['messages']
        if e['family'] == 'followup_thanks':
            u, a = m[-2], m[-1]
        elif len(m) == 2:
            u, a = m
        else:
            continue
        ut, at = (u.get('content') or '').strip(), (a.get('content') or '').strip()
        if not ut or not at or len(ut) > 40 or len(at) > 110 or '[' in at or a.get('tool_calls') or (ut, at) in seen:
            continue
        seen.add((ut, at))
        low = ut.lower()
        if re.search(r'\bthank|\bthx\b|\bty\b|got it|that works|perfect|great, thanks', low) and not re.search(r'\b(bye|goodbye|night)\b', low):
            pools['thanks'].append((ut, at))
        elif re.match(r'(hi|hello|hey|yo|hiya|good (morning|evening|afternoon)|morning|sup)\b', low) and len(ut.split()) <= 4:
            pools['greet'].append((ut, at))
        elif re.search(r'how are you|how.s it going|what.s up|how do you do', low):
            pools['how'].append((ut, at))
        elif re.search(r'\bbye\b|goodbye|see you|good night|gotta go|heading out', low):
            pools['bye'].append((ut, at))
    return pools


def held_split(pair):
    return hashlib.md5(pair[0].encode()).digest()[0] % 5 == 0


SIMPLE = [c_add_big, c_sub_big, c_mul, c_div, c_decimal, c_order, c_pct_of, c_power, c_sqrt, c_average, c_words, c_negative]
Q_OP = {'+': ['+{b}', 'plus {b}', 'and add {b}', 'then add {b}', 'add {b} more', 'now add {b}', 'add {b}', '+ {b}', 'and {b} more?', 'now plus {b}'],
        '-': ['-{b}', 'minus {b}', 'subtract {b}', 'now subtract {b}', 'take away {b}', '- {b}', 'then minus {b}', 'and take {b} off'],
        '*': ['times {b}', 'x {b}', '*{b}', 'multiply by {b}', 'and times {b}?', 'now multiply that by {b}', '×{b}', 'then times {b}'],
        '/': ['divided by {b}', '/{b}', 'divide that by {b}', 'now divide that by {b}', 'and divide by {b}?', '÷{b}', 'then divide by {b}']}
Q_OP_HELD = {'+': ['now +{b}', 'and {b} on top?', 'increase it by {b}'], '-': ['less {b}', 'now -{b}', 'and then {b} less?'], '*': ['now *{b}', 'then multiply that by {b}', 'and {b} times that?'],
             '/': ['now /{b}', 'then split it by {b}', 'and divided by {b}?']}


def finite_dec(p, op, b):
    f = Fraction(str(p)) / Fraction(str(b))
    d = f.denominator
    for q in (2, 5):
        while d % q == 0:
            d //= q
    return d == 1 and (f * 10000).denominator == 1


def follow(r, prev, held):
    """An operator-and-number follow-up on the previous result: direct when the whole step is mental, else the calculator."""
    kind = r.choices(['op', 'sq', 'pct', 'dbl'], [80, 8, 6, 6])[0]
    p = prev
    if kind == 'sq':
        if abs(float(p)) > 3000:
            raise Skip('big')
        q = r.choice(['and squared?', 'now square that', 'squared?', 'and then squared'] + (['what about squared?'] if held else []))
        expr = f'{lit(p)} ** 2'
        return mk(q, expr, arith(expr), 'follow_square')
    if kind == 'pct':
        pc = r.choice([10, 20, 25, 50, 5, 15])
        up = r.random() < .5
        if up:
            q = r.choice(['now add {p}%', 'increase that by {p}%', 'and {p}% more']).format(p=pc)
            expr = f'{lit(p, True)} * (1 + {pct_dec(pc)})'
            return mk(q, expr, f'{p} increased by {pc}% {{is}} {{v}}.', 'follow_percent')
        q = r.choice(['and {p}% of that?', 'what is {p}% of that', "{p}% of that"]).format(p=pc)
        expr = f'{pct_dec(pc)} * {lit(p, True)}'
        return mk(q, expr, f'{pc}% of {p} {{is}} {{v}}.', 'follow_percent')
    if kind == 'dbl':
        w, op, b = r.choice([('double it', '*', 2), ('triple it', '*', 3), ('halve it', '/', 2), ('half of that?', '/', 2), ('and double?', '*', 2)] +
                            ([('cut it in half', '/', 2), ('and triple that?', '*', 3)] if held else []))
        expr = f'{lit(p, True)} {op} {b}'
        return mk(w, expr, arith(expr), 'follow_op', direct=small3(p, op, b))
    op = r.choice('+-*/*+-')
    if op in '+-':
        b = r.choice([r.randint(2, 12), r.randint(2, 50), r.randint(2, 200)])
    elif op == '*':
        b = r.choice([r.randint(2, 12), r.randint(2, 12), r.randint(13, 50), 2, 3, 10, 100])
    else:
        b = r.choice([2, 3, 4, 5, 6, 8, 10, 12, 4, 5, 25])
        if float(p).is_integer() and int(p) % b != 0 and r.random() < .6:
            ps = [d for d in (2, 3, 4, 5, 6, 8, 10, 12) if int(p) % d == 0]
            if ps:
                b = r.choice(ps)
        if not finite_dec(p, '/', b):
            raise Skip('repeating')
    if op == '/' and b == 0:
        raise Skip('zero')
    q = r.choice(Q_OP_HELD[op] if held else Q_OP[op]).format(b=b)
    expr = f'{lit(p, True)} {op} {lit(b)}'
    return mk(q, expr, arith(expr), 'follow_op', direct=small3(p, op, b))


def first_turn(r, deck, held):
    if r.random() < .42:
        return mental(r, deck.pop(), held)
    return r.choice(SIMPLE)(r, held)


def numeric(t):
    return not t['solution'] and abs(float(t['value'])) < 2e6 and 'e' not in str(t['value'])


def ok_start(t):
    return numeric(t) and finite_dec(t['value'], '/', 1)


def chain_op(r, deck, held, pools):
    for _ in range(100):
        t = first_turn(r, deck, held)
        if ok_start(t):
            break
    seq = [t]
    for _ in range(r.choices([1, 2, 3], [50, 35, 15])[0]):
        for _ in range(50):
            try:
                n = follow(r, seq[-1]['value'], held)
            except Skip:
                continue
            if numeric(n) and finite_dec(n['value'], '/', 1):
                seq.append(n)
                break
        else:
            raise Skip('chain')
    return seq


CORR_TRAIN = ['no what is {q}', 'no, what is {q}', 'sorry, I meant {q}', 'oops i meant {q}', 'wait, {q}', 'no i meant {q}', 'actually {q}', 'no, {q}']
CORR_HELD = ['my bad, {q}', 'I mean {q}', 'not that, {q}']


def strip_q(q):
    q = re.sub(r"^(what is|whats|what's|how much is|calculate|quick:|tell me|compute|could you work out|give me|please do|work out|can you do|please compute)\s+", '', q, flags=re.I)
    return re.sub(r'\s*(=\s*)?\??$', '', q.strip()).strip()


def chain_correct(r, deck, held, pools):
    a = first_turn(r, deck, held)
    for _ in range(100):
        b = mental(r, deck.pop(), held) if r.random() < .55 else r.choice(SIMPLE)(r, held)
        if b['reply'] != a['reply']:
            break
    core = strip_q(b['q'])
    if len(core) > 60 or core.startswith(('add ', 'subtract ', 'multiply ', 'divide ', 'sum of', 'product of', 'how many', 'take ')) and r.random() < 0:
        raise Skip('long')
    b['q'] = r.choice(CORR_HELD if held else CORR_TRAIN).format(q=core)
    return [a, b]


def any_turn(r, deck, held):
    c = r.random()
    if c < .35:
        return mental(r, deck.pop(), held)
    if c < .85:
        return r.choice([f for f, _ in CALC_KINDS])(r, held)
    return r.choice(WORD_TRAIN)(r, held)


def chain_new(r, deck, held, pools):
    seq = [first_turn(r, deck, held)]
    for _ in range(r.choice([1, 1, 1, 2])):
        for _ in range(50):
            t = any_turn(r, deck, held)
            if t['reply'] != seq[-1]['reply']:
                seq.append(t)
                break
    return seq


def talk(pools, kind, r, held):
    pool = [p for p in pools[kind] if held_split(p) == held] or pools[kind]
    return r.choice(pool) if pool else None          # no chat file: no small-talk turn


def chat_turn(pair):
    if pair is None:
        return None
    return dict(q=pair[0], expr=None, value=None, reply=pair[1], kind='chat', direct=True, solution=False, chat=True)


def chain_talk(r, deck, held, pools, where):
    return [t for t in _chain_talk(r, deck, held, pools, where) if t is not None]


def _chain_talk(r, deck, held, pools, where):
    m = [first_turn(r, deck, held)]
    if r.random() < .3:
        m.append(follow(r, m[0]['value'], held)) if numeric(m[0]) and finite_dec(m[0]['value'], '/', 1) else None
    if where == 'before':
        return [chat_turn(talk(pools, r.choice(['greet', 'greet', 'how']), r, held))] + m
    if where == 'after_thanks':
        return m + [chat_turn(talk(pools, 'thanks', r, held))]
    if where == 'after':
        return m + [chat_turn(talk(pools, r.choice(['how', 'bye', 'greet']), r, held))]
    return [chat_turn(talk(pools, 'greet', r, held))] + m + [chat_turn(talk(pools, 'thanks', r, held))]


def chain_drill(r, deck, held, pools):
    n = 4 if held else r.randint(4, 8)
    seq = []
    while len(seq) < n:
        t = mental(r, deck.pop(), held, wordy=r.random() < .04)
        if not seq or t['reply'] != seq[-1]['reply']:
            seq.append(t)
    return seq


# ---------------------------------------------------------------------------- assembling episodes
def generate(held, banned=None, drills=1500):
    split = 'heldout' if held else 'train'
    r = random.Random(9751 + held)
    banned = banned if banned is not None else set()
    used = set()
    g = Gen({s: dict(articles=[], hops=[]) for s in ('train', 'heldout')}, split, 751, load_templates(), [])
    g.v6 = True
    h, _, tools, _, _ = g.harness(default=True, want_calc=True)
    assert [t['function']['name'] for t in tools] == ['web_search', 'calculator']
    pools = small_talk_pool()
    deck = Deck(r)
    rows, counts, tkinds, seen = [], Counter(), Counter(), set()
    ekey = lambda e: re.sub(r'\s+', '', e)

    def add(family, sub, turns):
        for t in turns:
            if t.get('expr') and not t['direct']:
                mm = re.fullmatch(r'(\d+) ([+\-*/]) (\d+)', t['expr'])
                if mm and small3(int(mm[1]), mm[2], int(mm[3])):
                    raise Skip('mental op sent to calculator')
                k = ekey(t['expr'])
                if held:
                    used.add(k)
                elif k in banned:
                    raise Skip('held-out expression')
        if not held and any(probe_key(t['q']) in PROBE_KEYS for t in turns):
            raise Skip('live probe string')
        msgs = []
        prev = None
        for t in turns:
            msgs.append(U(t['q']))
            if t.get('chat'):
                msgs.append(A(t['reply']))
            else:
                if not t['direct']:
                    msgs += [CALL('calculator', {'expression': t['expr']}), TOOL(str(t['value']))]
                msgs.append(A(t['reply']))
            if prev is not None and t['reply'] == prev['reply']:
                raise Skip('repeated reply')
            prev = t
        grades = []
        for i, t in enumerate(turns):
            if t.get('chat'):
                gr = dict(kind='chat')
            elif t['solution']:
                gr = dict(kind='solution', value=t['value'])
            else:
                gr = dict(kind='number', value=t['value'])
            if t.get('expr') and not t['direct']:
                gr['expr'] = t['expr']
            if i and not t.get('chat') and turns[i - 1]['reply'] != t['reply']:
                gr['differs_from'] = turns[i - 1]['reply']
            grades.append(gr)
        e = g.ep(family, h, msgs, tools, grades[0], ENV, prefix=1)
        n = counts[(family, sub)]
        e['id'] = f'{split}-{family}-{sub}-{n:06d}'
        counts[(family, sub)] += 1
        for t in turns:
            mm = t.get('direct') and not t.get('chat') and re.fullmatch(r'(\d+) ([+\-*/]) (\d+)', t['expr'])
            if mm:
                seen.add((int(mm[1]), mm[2], int(mm[3])))
        for t in turns:
            tkinds[(family, t['kind'], 'direct' if t['direct'] else 'calculator')] += 1
        if held:
            e['category'] = family
            e['eval'] = dict(prefix=1, grade=grades[0], env=ENV, turns=[dict(user=t['q'], grade=gr) for t, gr in zip(turns[1:], grades[1:])])
        rows.append(e)

    def build(family, sub, fn):
        for _ in range(200):
            try:
                turns = fn()
                if family != 'math_chain':
                    turns = [turns]
                add(family, sub or turns[0]['kind'], turns)
                return
            except Skip:
                continue
        raise RuntimeError(f'could not build {family}/{sub}')

    if held:
        plan = dict(mental=40, drill=6, calc=50, word=len(WORD_KINDS), alg=40, op=24, corr=6, new=8, bef=3, aft=4, aft2=3, mix=2)
    else:
        plan = dict(mental=3300, drill=drills, calc=3700, word=2800, alg=3300 + 450 + 400, op=1700, corr=350, new=550, bef=250, aft=150, aft2=150, mix=150)
    for _ in range(plan['mental']):
        build('math_mental', 'fact', lambda: mental(r, deck.pop(), held, wordy=r.random() < .05))
    calc_fns = [f for f, w in CALC_KINDS for _ in range(w)]
    pick = (lambda fns, i, uniq: uniq[i % len(uniq)]) if held else (lambda fns, i, uniq: r.choice(fns))    # held-out: every kind, round robin
    for i in range(plan['calc']):
        f = pick(calc_fns, i, [f for f, _ in CALC_KINDS])
        build('math_calc', None, lambda: f(r, held))
    for i in range(plan['word']):
        f = pick(WORD_TRAIN, i, WORD_KINDS)
        build('math_word', None, lambda: f(r, held))
    alg_fns = [f for f, w in ALG_KINDS for _ in range(w)]
    for i in range(plan['alg']):
        f = pick(alg_fns, i, [f for f, _ in ALG_KINDS])
        build('math_algebra', None, lambda: f(r, held))
    for sub, key, fn in [('drill', 'drill', chain_drill), ('operator_followup', 'op', chain_op), ('correction', 'corr', chain_correct), ('new_after_old', 'new', chain_new)]:
        for _ in range(plan[key]):
            build('math_chain', sub, lambda: fn(r, deck, held, pools))
    for sub, key, where in [('talk_before', 'bef', 'before'), ('talk_after', 'aft', 'after'), ('thanks_after', 'aft2', 'after_thanks'), ('talk_around', 'mix', 'around')]:
        for _ in range(plan[key]):
            build('math_chain', sub, lambda: chain_talk(r, deck, held, pools, where))
    if not held:                                      # every mental fact appears at least once
        for f in FACTS:
            if f not in seen:
                build('math_mental', 'fact', lambda: mental(r, f, held))
    r.shuffle(rows)
    return rows, used, tkinds


def main(drills=1500, out=None, chat=None):
    global OUT, PASS2
    if out:
        OUT = Path(out)
    if chat:
        PASS2 = Path(chat)
    OUT.mkdir(parents=True, exist_ok=True)
    held_rows, held_keys, held_tk = generate(True)
    train_rows, _, train_tk = generate(False, banned=held_keys, drills=drills)
    for name, rows in (('train', train_rows), ('heldout', held_rows)):
        with (OUT / f'{name}.jsonl').open('w') as f:
            for e in rows:
                print(json.dumps(e, ensure_ascii=False), file=f)
    stats = {}
    for name, rows, tk in (('train', train_rows, train_tk), ('heldout', held_rows, held_tk)):
        eps = Counter(e['id'].split('-', 1)[1].rsplit('-', 1)[0] for e in rows)
        fam = Counter(e['family'] for e in rows)
        turns = Counter()
        for (family, kind, route), n in tk.items():
            turns[f'{family}/{kind}/{route}'] += n
        stats[name] = dict(episodes=len(rows), by_family=dict(sorted(fam.items())), by_subkind=dict(sorted(eps.items())),
                           turns_total=sum(tk.values()), turns_by_family_kind_route=dict(sorted(turns.items())))
    (OUT / 'stats.json').write_text(json.dumps(stats, indent=1, ensure_ascii=False) + '\n')
    print(len(train_rows), len(held_rows))


if __name__ == '__main__':
    import sys
    main(int(sys.argv[sys.argv.index('--drills') + 1]) if '--drills' in sys.argv else 1500,
         sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None,
         sys.argv[sys.argv.index('--chat') + 1] if '--chat' in sys.argv else None)
