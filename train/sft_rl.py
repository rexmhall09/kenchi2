"""Outcome-rewarded RL for Kenchi 2 after SFT: batched cached rollouts, verified reward, RLOO + exact KL.

    python -m train.sft_rl --init SFT_MASTERS_OR_PACKED --pool POOL.jsonl --heldout HELDOUT.jsonl --out RL_DIR \
        [--device cuda] [--rule rloo|rft] [--prompts-per-step 32 --group-size 8] [--lr 1e-5 --kl 0.05] \
        [--minutes 45 --snapshot-every 40 --eval-every 40]

What one update does
  1. Draw `prompts_per_step` episodes from the RL prompt pool (TRAIN split only: for example
     train-episodes.jsonl from `python -m train.sft_rl_env build`, or answerable train episodes from
     train.sft_data whose gold oracle-replays through train.sft_eval).
  2. Sample `group_size` complete attempts per episode with ONE batched, KV-cached, left-padded
     decode over all attempts (rollout()). The policy is exactly the QAT grid of the FP32 masters
     (the model that export() writes). Tool calls are executed offline by train.sft_eval.env_step,
     follow-up user turns as in train.sft_eval.run_item. Every (prompt ids, sampled ids) pair is
     kept verbatim; the gradient is computed on those ids, never on a re-tokenisation.
  3. Reward = train.sft_eval.grade(...)['ok'] (1/0) minus `format_penalty` for a broken turn
     (parse error, no EOS, overflow, unknown tool, bad tool arguments, call cap without a reply).
     Abstentions are never paid: answerable items only; a refusal on an answerable
     item is graded a failure (0, like a wrong answer). v6 leaves "I don't know" to the honesty head. The grader is called through its public functions only, so the reply
     wording can change underneath (v6) without touching this file.
  4. rule=rloo: advantage_i = r_i - mean_{j!=i} r_j (leave-one-out, per question).
     rule=rft:  weight_i = 1 if graded correct else 0 (fine-tune on own correct samples).
     loss = -sum_i w_i * sum_t log pi(a_t) / (n_traj * 100)  +  kl * sum_t KL(pi || pi_SFT)(s_t) / (n_traj * 100)
     The KL is exact over the vocabulary at every sampled position (the copy head yields full
     log-probabilities), against the frozen starting policy.
  5. AdamW (beta 0.9/0.95, no decay), clip 1.0, constant LR after a short warmup.

Snapshots (packed + FP32 masters) every `snapshot_every` updates and at the end; a batched greedy
held-out eval (train.sft_rl_eval) of the start model and of each snapshot, so an earlier snapshot
can be shipped. State is checkpointed atomically (resume with --resume).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kenchi2.model_torch import AttentionLayout, Matrix, pointer_output  # noqa: E402
from kenchi2.packing import _torch_grid, torch_qat  # noqa: E402
from train import sft_eval as EV  # noqa: E402

LP_NORM = 100.0      # constant token normaliser (unbiased w.r.t. length, unlike a per-sequence mean)


# ------------------------------------------------------------------ policy snapshot

NO_QAT = False   # learning-check mode only: masters used as-is (no 4-bit grid) in sampling and training


def flip_fraction(a, b):
    """Fraction of 4-bit cell indices that differ between two policies built from masters (how many
    weights RL has actually moved to another cell). Float tables are NOT compared: moving a group's
    extreme weight rescales all 32 entries without changing any cell index."""
    n = d = 0
    for ma, mb in zip(a.mats, b.mats):
        if getattr(ma, '_nib', None) is None or getattr(mb, '_nib', None) is None:
            return float('nan')
        n += ma._nib.numel()
        d += int((ma._nib != mb._nib).sum())
    return d / max(1, n)


class FrozenTables:
    """Make `snap` (a deep copy of a master Decoder) compute with fixed weight tables: the QAT grid
    of the masters is computed once per refresh instead of once per decode step."""

    def __init__(self, snap):
        self.snap = snap.eval().requires_grad_(False)
        self.mats = [m for m in snap.modules() if isinstance(m, Matrix)]
        for m in self.mats:
            m._frozen = None
            m.table = (lambda m=m: m._frozen)

    @torch.no_grad()
    def refresh(self, net):
        src = dict(net.named_modules())
        for name, m in self.snap.named_modules():
            if isinstance(m, Matrix):
                s = src[name]
                m._frozen = ((s.weight.detach().clone() if NO_QAT else torch_qat(s.weight).detach().clone())
                             if hasattr(s, 'weight') else EV_dequant(s))
                m._nib = (_torch_grid(s.weight)[0].to(torch.uint8) if hasattr(s, 'weight') and not NO_QAT else None)
        src_p = dict(net.named_parameters())
        for n, p in self.snap.named_parameters():
            if p.ndim <= 1:                           # norms, ptr_induction (not quantised)
                p.copy_(src_p[n].detach())
        return self.snap


def EV_dequant(m):
    from kenchi2.packing import torch_dequantize
    return torch_dequantize(m.q, m.scales, m.biases)


SAMPLE_TEMP = 1.0   # rollout temperature; _rows_logp scores the same tempered policy (--temperature)
LOOPS = 2   # recurrent-core loop count for rollouts, the KL reference, the gradient and every eval (--loops)


def pin_loops(m, loops=None):
    """Set the model's loop schedule explicitly (never rely on a config default: variable-loop training makes the
    loop count a run-time choice). Rebuilds Decoder.schedule from (pre, core, coda, loops) with the model's own
    packing.order and checks its length. Every forward in this file (cached decode and training) walks
    model.schedule, so this pins all of them. Returns the model."""
    from kenchi2.packing import order
    loops = LOOPS if loops is None else int(loops)
    c = m.cfg
    c['loops'] = loops
    m.schedule = order(c)
    want = c['pre'] + c['core'] * loops + c['coda']
    if len(m.schedule) != want:
        raise SystemExit(f'loop pin failed: schedule has {len(m.schedule)} blocks, expected {want} for loops={loops}')
    return m


def make_policy(net):
    return FrozenTables(copy.deepcopy(net)).refresh(net)


def load_policy(path, device):
    """Inference policy for eval: a packed dir is used bit-exactly (its own 4-bit tables, no
    re-quantisation); a masters file is used through its QAT grid (what export() would write)."""
    p = Path(path)
    if p.is_dir():
        from kenchi2.model_torch import load_packed
        m = pin_loops(load_packed(p))           # dequantise on CPU (MPS lacks integer shifts)
        ft = FrozenTables(m)
        ft.refresh(m)
        m.to(device)
        for mat in ft.mats:
            mat._frozen = mat._frozen.to(device)
        return m
    from train.sft_run import load_init
    net, _ = load_init(str(p), 'cpu')
    return make_policy(pin_loops(net).to(device))


# ------------------------------------------------------------------ batched cached decode

def _forward_cached(model, ids, cache, valid):
    """Decoder.forward for a left-padded batch with a KV cache: `valid` [B, past+t] marks real tokens.
    RoPE positions count real tokens only, so every row sees exactly the positions of an unbatched
    decode. Returns next-token log-probs [B, V] for the last column."""
    b, t = ids.shape
    off = 0 if cache[0] is None else cache[0][0].shape[2]
    cfg = model.cfg
    mask = AttentionLayout(off, None, valid)
    mask.dense_max = 0
    pos = (valid.long().cumsum(1) - 1).clamp_min(0)[:, off:off + t]
    d = cfg['width'] // cfg['heads']
    inv = cfg.get('rope_theta', 10000.) ** (-torch.arange(0, d, 2, device=ids.device, dtype=torch.float32) / d)
    theta = pos[:, None, :, None].float() * inv
    cos, sin = theta.cos(), theta.sin()
    table = model.emb.table()
    x = F.embedding(ids, table)
    none = (None,) * 5
    from kenchi2.packing import order
    sched = order(dict(cfg, loops=LOOPS))        # explicit loop count (variable-loop models accept 1..10)
    for i, j in enumerate(sched):
        x, kv = model.blocks[j](x, none, mask, cos, sin, cache[i])
        cache[i] = kv
    h = model.norm(x)
    rows = torch.full((b, 1), t - 1, device=ids.device, dtype=torch.long)
    out, kv = pointer_output(model, h, table, ids, mask, None, cache[-1], rows)
    cache[-1] = kv
    return out[:, -1].float()


def _take(cache, keep):
    return [None if c is None else tuple(x.index_select(0, keep) for x in c) for c in cache]


@torch.no_grad()
def generate_batch(model, prompts, *, max_new, eos, pad, ban_mask, temperature=1.0, greedy=False, gen=None):
    """Sample one reply per prompt with a single left-padded cached decode. Finished rows are
    dropped from the batch (cache compaction), so cost tracks the live rows.
    Returns the sampled ids per prompt (ending in EOS unless the budget/context ran out)."""
    device = ban_mask.device
    ctx = int(model.cfg['context'])
    B = len(prompts)
    out = [[] for _ in range(B)]
    if not B:
        return out
    L = max(len(p) for p in prompts)
    ids = torch.full((B, L), pad, dtype=torch.long, device=device)
    valid = torch.zeros((B, L), dtype=torch.bool, device=device)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p, device=device)
        valid[i, L - len(p):] = True
    lens = [len(p) for p in prompts]
    cache = model.new_cache(loops=LOOPS)
    logp = _forward_cached(model, ids, cache, valid)
    live = list(range(B))
    for _ in range(max_new):
        z = logp + ban_mask
        if greedy:
            nxt = z.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(z / temperature, -1), 1, generator=gen).squeeze(-1)
        nl = nxt.tolist()
        keep = []
        for r, (i, tkn) in enumerate(zip(live, nl)):
            out[i].append(tkn)
            if tkn != eos and lens[i] + len(out[i]) < ctx - 1:
                keep.append(r)
        if not keep:
            break
        if len(keep) < len(live):
            kt = torch.tensor(keep, device=device)
            cache = _take(cache, kt)
            valid = valid.index_select(0, kt)
            nxt = nxt.index_select(0, kt)
            live = [live[r] for r in keep]
        valid = torch.cat([valid, torch.ones((len(live), 1), dtype=torch.bool, device=device)], 1)
        logp = _forward_cached(model, nxt[:, None], cache, valid)
    return out


# ------------------------------------------------------------------ query-sensitive search (RL only)

def bm25_rank(query, docs, k1=1.2, b=0.75):
    """Okapi BM25 over the episode's own candidate passages (title counted twice). Returns doc
    indices best-first; ties keep corpus order."""
    from train.sft_data import STOP
    import re as _re

    def toks(t):
        return [w for w in _re.findall(r'[a-z0-9]+', t.lower()) if w not in STOP]
    D = [toks(d['title'] + ' ' + d['title'] + ' ' + d['snippet']) for d in docs]
    q = set(toks(query))
    if not q:
        return list(range(len(docs)))
    N = len(D)
    avg = sum(map(len, D)) / max(1, N)
    df = {w: sum(1 for d in D if w in d) for w in q}
    sc = []
    for i, d in enumerate(D):
        tf = {}
        for w in d:
            if w in q:
                tf[w] = tf.get(w, 0) + 1
        s = sum(math.log(1 + (N - df[w] + .5) / (df[w] + .5)) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg))
                for w, f in tf.items())
        sc.append((-s, i))
    return [i for _, i in sorted(sc)]


INDEX_ROOT = '.'     # directory holding <name>-index/ (set by --index-dir)


def env_step_rl(env, name, args, log):
    """train.sft_eval.env_step, except that a search whose env carries `rl_corpus` (built by
    train.sft_rl_env) ranks that corpus by BM25 on the model's ACTUAL query and returns
    the top k. The gold passage is one candidate among the question's BM25 negatives and passages of
    other questions, so a poor query really loses the evidence. Never returns an empty list."""
    s = env.get('search') or {}
    if s.get('index') and name == s.get('tool'):
        q = args.get(s['arg']) if isinstance(args, dict) else None
        if not isinstance(q, str):
            log['bad_args'] += 1
            return f'Error: missing "{s["arg"]}".'
        log['queries'].append(q)
        from train.sft_data import render_results
        from train.sft_rl_env import get_index
        res = get_index(str(Path(INDEX_ROOT) / f"{s['index']}-index")).results(q, 5)
        start = (log.get('n_shown', 0) + 1) if s.get('continue_numbering') else 1   # v6: one numbering per turn
        log['n_shown'] = start - 1 + len(res)
        titles = log.setdefault('rl_titles', {})
        for i, x in enumerate(res):
            titles[start + i] = x['title']
        log.setdefault('rl_pids', []).extend(x['pid'] for x in res)
        return render_results(_norm_results(res), s['layout'], start) if start != 1 else render_results(_norm_results(res), s['layout'])
    corpus = s.get('rl_corpus')
    if not corpus or name != s.get('tool'):
        return EV.env_step(env, name, args, log)
    q = args.get(s['arg']) if isinstance(args, dict) else None
    if not isinstance(q, str):
        log['bad_args'] += 1
        return f'Error: missing "{s["arg"]}".'
    log['queries'].append(q)
    from train.sft_data import render_results
    top = [corpus[i] for i in bm25_rank(q, corpus)[:s.get('rl_k', 5)]]
    return render_results(_norm_results(top), s['layout'])


def _norm_results(res):
    """Titles and snippets exactly as the runtime shows them (search_tools.format_results: whitespace
    collapsed, normalize_text) and as v6 pass 3 rewrote every training tool result."""
    from search_tools import normalize_text as N
    return [dict(x, title=N(str(x['title'])), snippet=N(' '.join(str(x['snippet']).split()))) for x in res]


# ------------------------------------------------------------------ rollouts (mirror sft_eval.run_item)

class Traj:
    __slots__ = ('item', 'msgs', 'tools', 'turns', 'tidx', 'log', 'logs', 'finals', 'final', 'done', 'acts', 'calls_this_turn', 'n_gen')

    def __init__(self, item):
        ev = item['eval']
        self.item = item
        self.msgs = [{k: v for k, v in m.items() if k != 'train'} for m in item['messages'][:ev['prefix']]]
        self.tools = item.get('tools')
        self.turns = [None] + list(ev.get('turns') or [])
        self.tidx = -1
        self.logs, self.finals = [], []
        self.acts = []          # [(prompt ids, sampled ids)] exactly as decoded
        self.done = False
        self.n_gen = 0
        self._next_turn()

    def _next_turn(self):
        self.tidx += 1
        if self.tidx >= len(self.turns):
            self.done = True
            return
        t = self.turns[self.tidx]
        if t is not None:
            self.msgs.append({'role': 'user', 'content': t['user']})
        self.log = EV.new_log()
        self.final = None
        self.calls_this_turn = 0

    def _close_turn(self, stop):
        self.finals.append(self.final)
        self.logs.append(self.log)
        if stop or self.final is None or self.log['parse_error']:
            self.done = True
        else:
            self._next_turn()


def rollout(model, codec, items, *, ban_mask, placeholders, temperature=1.0, greedy=False, max_calls=3,
            max_new=160, gen=None, max_batch=512, answer_temperature=None):
    """Run every item to completion (all graded turns), batching all pending generations of a round.
    Returns the list of Traj (with .finals/.logs for train.sft_eval.grade and .acts for the gradient).
    answer_temperature: generations that follow a tool result use this temperature instead (0 = greedy);
    None = the same as `temperature` (training default)."""
    trs = [Traj(it) for it in items]
    ctx = int(model.cfg['context'])
    while True:
        pend = []
        for tr in trs:
            if tr.done:
                continue
            ids = codec.prompt(tr.msgs, tools=tr.tools)
            if len(ids) + 8 > ctx:
                tr.log['overflow'] = True
                tr._close_turn(stop=True)
                continue
            pend.append((tr, ids))
        if not pend:
            break
        # long prompts first so each chunk pads little
        pend.sort(key=lambda x: -len(x[1]))
        def mode(tr):
            if answer_temperature is None or not tr.msgs or tr.msgs[-1].get('role') != 'tool':
                return (temperature, greedy)
            return (max(answer_temperature, 1e-6), answer_temperature <= 0 or greedy)
        res = {}
        for md in sorted({mode(tr) for tr, _ in pend}):
            part = [(k, x) for k, x in enumerate(pend) if mode(x[0]) == md]
            for s in range(0, len(part), max_batch):
                chunk = part[s:s + max_batch]
                gs = generate_batch(model, [x[1] for _, x in chunk], max_new=max_new, eos=codec.eos_id, pad=codec.pad_id,
                                    ban_mask=ban_mask, temperature=md[0], greedy=md[1], gen=gen)
                res.update({k: g for (k, _), g in zip(chunk, gs)})
        outs = [res[k] for k in range(len(pend))]
        for (tr, ids), g in zip(pend, outs):
            tr.n_gen += len(g)
            tr.acts.append((ids, g))
            tr.log['placeholder_tokens'] += sum(1 for x in g if x in placeholders)
            try:
                if not g or g[-1] != codec.eos_id:
                    raise ValueError('no EOS within the token budget')
                msg = codec.parse(g)
            except Exception as e:  # noqa: BLE001
                tr.log['parse_error'] += 1
                tr.final = {'role': 'assistant', 'content': codec.sp.decode([x for x in g if x > 13]), 'parse_error': str(e)[:120]}
                tr._close_turn(stop=True)
                continue
            tr.msgs.append(msg)
            calls = msg.get('tool_calls') or []
            if not calls:
                tr.final = msg
                tr._close_turn(stop=False)
                continue
            tr.log['calls'] += 1
            if tr.log['calls'] > max_calls:
                tr._close_turn(stop=True)
                continue
            name, args = EV.tool_name(calls[0])
            out = env_step_rl(tr.item['eval']['env'], name, args, tr.log)
            tr.log['tool_text'].append(out)
            tr.log['tool_turns'].append(dict(name=name, text=out))
            tr.msgs.append({'role': 'tool', 'tool_call_id': calls[0].get('id', 'call_0'), 'content': out})
    return trs


def trace_quotes(trace):
    """[(n, sentence)] from a v6 evidence trace `[n] "sentence"` (a copy of run.py trace_quotes, kept here
    because run.py is not needed on a training machine); context traces `"sentence"` give n = None."""
    import re
    t = str(trace or '').strip()
    out = []
    for seg in re.split(r'(?=\[\d+\]\s*")', t):
        m = re.match(r'\[(\d+)\]\s*"(.*)"\s*$', seg.strip(), re.S)
        if m:
            out.append((int(m.group(1)), m.group(2).strip()))
    if not out:
        m = re.match(r'^"(.*)"$', t, re.S)
        if m:
            out.append((None, m.group(1).strip()))
    return out


def support_check(final, log, user_text):
    """The v6 evidence invariants that run.py.support_problem enforces at runtime, as reward conditions:
    (a) every quoted trace sentence occurs verbatim (whitespace-normalised) in the result it cites
        (for a no-tool context answer: in the user's text);
    (b) the reply's cited [n] is a quoted result, and the reply span occurs in that quoted sentence.
    Returns (ok, reason). A reply with no trace fails when it cites a search result (v6 always quotes)."""
    import re
    if not final:
        return False, 'no_final'
    content = (final.get('content') or '').strip()
    quotes = trace_quotes(final.get('reasoning_content'))
    ws = lambda x: ' '.join(str(x).split())  # noqa: E731
    res = {}
    for x in log.get('tool_turns') or []:
        res.update({n: ws(t) for n, t in EV.parse_results(x['text']).items()})
    if not quotes:
        return (False, 'no_trace') if res and re.search(r'\[\d+\]', content) else (True, 'no_trace_no_cite')
    for n, q in quotes:
        src = ws(user_text) if n is None else res.get(n)
        if src is None or ws(q) not in src:
            return False, 'quote_not_in_source'
    span = re.sub(r'\s*\[\d+\]', '', content).strip().rstrip('.').strip()
    cited = [int(c) for c in re.findall(r'\[(\d+)\]', content)]
    qd = dict(quotes)
    if res:
        if not cited or any(c not in qd for c in cited):
            return False, 'cites_unquoted_result'
        qs = [qd[c] for c in cited]
    else:
        qs = [q for _, q in quotes]
    if not span or not any(span.lower() in ws(q).lower() for q in qs):
        return False, 'span_not_in_quote'
    return True, 'ok'


def score(tr, format_penalty=0.5, dup_penalty=0.1):
    """Grade with the eval's own grader. Returns (reward, grade dict, format_ok).
    Shared-index items (item['rl']['gold_titles']) also need a cited result whose title is an
    annotated positive passage title (r['source_ok']); a value stated by a distractor does not pay.
    Each repeated identical query costs dup_penalty."""
    r = dict(EV.grade(tr.item, tr.finals, tr.logs))
    meta = tr.item.get('rl') or {}
    if meta.get('gold_titles') and r.get('kind') == 'answer':
        titles = (tr.logs[0].get('rl_titles') or {}) if tr.logs else {}
        cites = r.get('cites') or []
        r['source_ok'] = any(titles.get(c) in meta['gold_titles'] for c in cites)
        r['grader_ok'] = r['ok']
        r['ok'] = bool(r['ok'] and r['source_ok'])
        pids = (tr.logs[0].get('rl_pids') or []) if tr.logs else []
        r['retrieved_gold'] = any(p in meta.get('gold_pids', []) for p in pids)
    # v6 evidence invariants on every graded short-answer turn (kind 'answer'): quote verbatim in the cited
    # result, reply span inside the quote. Definitions/compare are judged by the grader's sentence checks.
    ev = tr.item.get('eval') or {}
    first = ev['grade'] if (ev.get('grade') or {}).get('kind') == 'any' else tr.item.get('grade') or {}
    kinds = [first.get('kind')] + [t['grade'].get('kind') for t in (ev.get('turns') or [])]
    users = [m['content'] for m in tr.msgs if m.get('role') == 'user']
    off = len(users) - len(tr.finals)
    sup = [support_check(f, l, users[off + i] if 0 <= off + i < len(users) else '')
           for i, (k, f, l) in enumerate(zip(kinds, tr.finals, tr.logs)) if k == 'answer']
    if sup:
        r['support_ok'] = all(ok for ok, _ in sup)
        r['support_reason'] = next((why for ok, why in sup if not ok), 'ok')
        r['grader_ok_pre_support'] = r['ok']
        r['ok'] = bool(r['ok'] and r['support_ok'])
    qs = [EV.qkey(q) for l in tr.logs for q in l['queries']]
    r['dup_queries'] = len(qs) - len(set(qs))
    broken = (r.get('parse_error', 0) > 0 or r.get('invalid_tool', 0) > 0 or any(l.get('bad_args') for l in tr.logs)
              or any(l.get('overflow') for l in tr.logs) or any(f is None for f in tr.finals) or len(tr.finals) < len(tr.turns)
              # an empty visible reply is broken (same -0.5 as a cut-off: no EOS within --max-new); a refusal is
              # NOT broken: it scores 0 like any other wrong answer, so refusing is never better than trying
              or any(f is not None and not (f.get('content') or '').strip() and not f.get('tool_calls') for f in tr.finals))
    fmt_ok = not broken and r.get('format_ok', True) is not False
    reward = (1.0 if r['ok'] else 0.0) - (format_penalty if not fmt_ok else 0.0) - dup_penalty * r['dup_queries']
    return reward, r, fmt_ok


# ------------------------------------------------------------------ gradient on the exact sampled ids

def _rows_logp(net, batch, device, ban_mask, autocast):
    """batch: list of (prompt ids, sampled ids). One right-padded causal forward; returns the
    full log-prob rows [N, V] at every sampled position (ban applied, renormalised) and the targets."""
    seqs = [p + s for p, s in batch]
    T = max(len(x) for x in seqs) - 1
    R = max(len(s) for _, s in batch)
    ids = torch.full((len(seqs), T), 3, dtype=torch.long, device=device)
    rows = torch.zeros((len(seqs), R), dtype=torch.long, device=device)
    tgt = torch.zeros((len(seqs), R), dtype=torch.long, device=device)
    m = torch.zeros((len(seqs), R), dtype=torch.bool, device=device)
    for j, ((p, s), q) in enumerate(zip(batch, seqs)):
        ids[j, :len(q) - 1] = torch.tensor(q[:-1], device=device)
        n = len(s)
        rows[j, :n] = torch.arange(len(p) - 1, len(p) - 1 + n, device=device)
        rows[j, n:] = len(p) - 1
        tgt[j, :n] = torch.tensor(s, device=device)
        m[j, :n] = True
    with autocast():
        out = net(ids, active_rows=rows, loops=LOOPS)
    # the policy that is sampled AND scored is softmax(logp / SAMPLE_TEMP) (generate_batch samples softmax(z / T)):
    # at T < 1 this keeps RLOO on-policy for the tempered policy; greedy decoding is unchanged by T
    lp = ((out.float() + ban_mask) / SAMPLE_TEMP).log_softmax(-1)
    return lp[m], tgt[m], m.sum(1)


def train_step(net, ref, opt, samples, *, rule, kl, device, ban_mask, autocast, tok_budget, n_traj,
               replay=None, replay_coef=0.0, codec=None):
    """samples: list of (weight, [(prompt, sampled), ...]) per trajectory. Accumulates gradient over
    micro-batches of <= tok_budget tokens. Returns diagnostics."""
    net.train()
    opt.zero_grad(set_to_none=True)
    flat = [(w, p, s) for w, acts in samples for p, s in acts if s]
    flat.sort(key=lambda x: -(len(x[1]) + len(x[2])))
    stats = dict(pg_tokens=0, kl_sum=0.0, lp_sum=0.0, tokens=0)
    i = 0
    denom = n_traj * LP_NORM
    while i < len(flat):
        j = i
        width = 0
        while j < len(flat) and (j - i + 1) * max(width, len(flat[j][1]) + len(flat[j][2])) <= tok_budget or j == i:
            width = max(width, len(flat[j][1]) + len(flat[j][2]))
            j += 1
        mb = flat[i:j]
        i = j
        need_pg = any(w != 0 for w, _, _ in mb)
        if not need_pg and kl <= 0:
            continue
        pairs = [(p, s) for _, p, s in mb]
        lp, tgt, counts = _rows_logp(net, pairs, device, ban_mask, autocast)
        w = torch.cat([torch.full((int(c),), float(wt), device=device) for (wt, _, _), c in zip(mb, counts.tolist())])
        tok_lp = lp.gather(-1, tgt[:, None]).squeeze(-1)
        loss = -(w * tok_lp).sum() / denom
        if kl > 0:
            with torch.no_grad():
                ref.train()                     # same numerics as the policy forward (no fp16 KV)
                ref_lp, _, _ = _rows_logp(ref, pairs, device, ban_mask, autocast)
                ref.eval()
            banned = torch.isinf(ban_mask)[None, :]
            p = lp.exp()                                               # exactly 0 at banned ids
            d = lp.masked_fill(banned, 0.0) - ref_lp.masked_fill(banned, 0.0)
            k = (p * d).sum(-1)                                        # exact KL(pi || ref) per position, finite grads
            loss = loss + kl * k.sum() / denom
            stats['kl_sum'] += float(k.detach().sum())
        loss.backward()
        stats['tokens'] += int(tgt.numel())
        stats['lp_sum'] += float(tok_lp.detach().sum())
    if replay and replay_coef > 0:
        for p in net.parameters():                 # scale existing grads instead of the replay loss
            if p.grad is not None:
                p.grad.mul_(1.0 / replay_coef)
        nll, n = replay_loss(net, codec, replay, device, autocast, tok_budget)
        for p in net.parameters():
            if p.grad is not None:
                p.grad.mul_(replay_coef)
        stats['replay_nll'], stats['replay_tokens'] = nll, n
    gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
    if math.isfinite(gn):
        opt.step()
    stats['grad_norm'] = gn
    return stats


def replay_loss(net, codec, eps, device, autocast, tok_budget):
    """Mean next-token NLL on the supervised (assistant) tokens of gold direct-chat episodes
    (train.sft_encode.render), backpropagated per micro-batch. Returns (mean nll, tokens)."""
    from train.sft_encode import render
    rows = []
    for e in eps:
        ids, sup, _ = render(codec, e)
        ids = ids[:int(net.cfg['context'])]
        pos = [t - 1 for t in range(1, len(ids)) if sup[t]]
        if pos:
            rows.append((ids, pos))
    total = sum(len(p) for _, p in rows)
    if not total:
        return 0.0, 0
    nll_sum = 0.0
    i = 0
    while i < len(rows):
        j, w = i, 0
        while j < len(rows) and ((j - i + 1) * max(w, len(rows[j][0])) <= tok_budget or j == i):
            w = max(w, len(rows[j][0]))
            j += 1
        mb = rows[i:j]
        i = j
        T = max(len(x) for x, _ in mb) - 1
        R = max(len(p) for _, p in mb)
        ids = torch.full((len(mb), T), 3, dtype=torch.long, device=device)
        act = torch.zeros((len(mb), R), dtype=torch.long, device=device)
        tgt = torch.zeros((len(mb), R), dtype=torch.long, device=device)
        m = torch.zeros((len(mb), R), dtype=torch.bool, device=device)
        for b, (x, p) in enumerate(mb):
            ids[b, :len(x) - 1] = torch.tensor(x[:-1], device=device)
            act[b, :len(p)] = torch.tensor(p, device=device)
            act[b, len(p):] = p[-1]
            tgt[b, :len(p)] = torch.tensor([x[t + 1] for t in p], device=device)
            m[b, :len(p)] = True
        with autocast():
            out = net(ids, active_rows=act, loops=LOOPS)
        lp = out.float().log_softmax(-1).gather(-1, tgt[..., None]).squeeze(-1)[m]
        loss = -lp.sum() / total
        loss.backward()
        nll_sum += float(-lp.detach().sum())
    return nll_sum / total, total


def advantages(rewards, oks, rule, acts=None):
    """rloo: r_i - mean of the other samples of the same question.
    rft:  imitate verified successes only; identical successful samples are counted once and each
          question's successes share a total weight of 1, so easy questions do not dominate."""
    G = len(rewards)
    if rule == 'rft':
        seen, w = set(), []
        for i, o in enumerate(oks):
            key = tuple(tuple(s) for _, s in acts[i]) if acts else i
            w.append(1.0 if (o and key not in seen) else 0.0)
            if o:
                seen.add(key)
        n = sum(w)
        return [x / n if n else 0.0 for x in w]
    s = sum(rewards)
    return [r - (s - r) / max(1, G - 1) for r in rewards]


def choose_rule(probe_row, min_mixed=0.15, min_success=0.10):
    """--rule auto, decided from the start probe (group_size samples on fixed TRAIN prompts):
    enough groups with both a success and a failure -> rloo; else enough groups with any success ->
    rft (reward-filtered imitation); else no outcome signal at this model -> stop (skip the stage)."""
    g = max(1, probe_row['groups'])
    if probe_row['mixed_groups_G'] / g >= min_mixed:
        return 'rloo'
    if probe_row['groups_with_a_success'] / g >= min_success:
        return 'rft'
    return 'stop'


# ------------------------------------------------------------------ setup helpers

def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


def load_codec(init, tokenizer=None):
    from kenchi2.reason_wire import ReasonCodec, codec_for
    p = Path(init)
    if tokenizer:
        return ReasonCodec(tokenizer)
    d = p if p.is_dir() else p.parent
    if (d / 'config.json').exists() and (d / 'tokenizer.model').exists():
        c = codec_for(d)
        return c if hasattr(c, 'reason_start_id') else ReasonCodec(d / 'tokenizer.model')
    raise SystemExit('pass --tokenizer for a masters file without a sibling tokenizer.model')


def ban_setup(codec, vocab, device):
    from train.sft_encode import placeholder_ids
    sp = codec.sp._sp if hasattr(codec.sp, '_sp') else codec.sp
    ph = set(placeholder_ids(sp))
    ban = sorted(ph | {codec.bos_id, codec.pad_id, codec.unk_id})
    mask = torch.zeros(vocab, device=device)
    mask[ban] = -float('inf')
    return ph, ban, mask


CONTINUE_NUMBERING = False   # v6 wire: results numbered across a turn's searches ([6]-[10] for the second)


def load_pool(path, families=None):
    items = [json.loads(l) for l in open(path)]
    for it in items:
        s = ((it.get('eval') or {}).get('env') or {}).get('search')
        if s and s.get('index') and CONTINUE_NUMBERING:
            s['continue_numbering'] = True
    if families:
        keep = set(families.split(','))
        items = [i for i in items if i.get('category') in keep]
    return items


def atomic_save(obj, path):
    tmp = Path(str(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_masters(net, path):
    from safetensors.torch import save_file
    tmp = Path(str(path) + '.tmp')
    save_file({k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp),
              metadata={'format': 'kenchi2-sft-masters-v1', 'config': json.dumps(net.cfg)})
    os.replace(tmp, path)


# ------------------------------------------------------------------ main loop

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--init', required=True, help='FP32 masters .safetensors (preferred) or packed model dir')
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--pool', required=True, help='RL prompt pool jsonl (e.g. train-episodes.jsonl from train.sft_rl_env build)')
    ap.add_argument('--families', default='', help='restrict the pool to these categories')
    ap.add_argument('--heldout', default=None, help='(legacy) one held-out file evaluated as set "heldout"')
    ap.add_argument('--eval-dev', default=None, help='dev set: snapshot selection (train.sft_rl_env dev-episodes.jsonl)')
    ap.add_argument('--eval-locked', default=None, help='locked comparison set (ship rule; never used for selection)')
    ap.add_argument('--eval-direct', default=None, help='direct-answer/conversation set (train.sft_rl_eval make-direct)')
    ap.add_argument('--eval-categories', default='')
    ap.add_argument('--eval-limit-per-category', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--rule', choices=['rloo', 'rft', 'auto'], default='auto',
                    help='auto: decided from the start probe (choose_rule); may stop the run if there is no signal')
    ap.add_argument('--kl-target', type=float, default=0.05, help='adaptive KL target per token (0 = fixed --kl)')
    ap.add_argument('--steps', type=int, default=10 ** 9)
    ap.add_argument('--minutes', type=float, default=0, help='stop starting new updates after this many minutes')
    ap.add_argument('--prompts-per-step', type=int, default=32)
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--kl', type=float, default=0.05)
    ap.add_argument('--format-penalty', type=float, default=0.5)
    ap.add_argument('--max-new', type=int, default=160)
    ap.add_argument('--tok-budget', type=int, default=0, help='tokens per gradient micro-batch (0 = device default)')
    ap.add_argument('--max-batch', type=int, default=0, help='rows per decode batch (0 = device default)')
    ap.add_argument('--snapshot-every', type=int, default=0)
    ap.add_argument('--eval-every', type=int, default=0, help='held-out eval every N updates (0 = start and end only)')
    ap.add_argument('--skip-start-eval', action='store_true')
    ap.add_argument('--fixed-prompts', type=int, default=0, help='debug: cycle over the first N pool items only')
    ap.add_argument('--train-probe', type=int, default=0, help='sampled reward on N fixed TRAIN prompts x group at start/end')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--allow-packed-qat', action='store_true', help='override the packed-init refusal (not recommended)')
    ap.add_argument('--no-qat', action='store_true', help='learning check only: train/sample the FP32 masters without the 4-bit grid')
    ap.add_argument('--continue-numbering', action='store_true', help='v6: shared-index searches continue numbering within a turn')
    ap.add_argument('--loops', type=int, default=2, help='recurrent loops for sampling, KL reference, gradient and evals (pinned)')
    ap.add_argument('--index-dir', default='.', help='directory with <name>-index/ for shared-index episodes (train.sft_rl_env)')
    ap.add_argument('--replay', default='', help='direct-chat gold episodes (jsonl) for an interleaved supervised loss')
    ap.add_argument('--replay-coef', type=float, default=0.0, help='weight of the replay cross-entropy per update')
    ap.add_argument('--replay-per-step', type=int, default=16)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--no-export', action='store_true')
    ap.add_argument('--no-final-eval', action='store_true')
    ap.add_argument('--stop-file', default='', help='unix time in this file = stop, snapshot and eval (vm_launch STOP_AT)')
    a = ap.parse_args(argv)

    global INDEX_ROOT, CONTINUE_NUMBERING
    INDEX_ROOT = a.index_dir
    CONTINUE_NUMBERING = a.continue_numbering
    global NO_QAT, LOOPS, SAMPLE_TEMP
    NO_QAT, LOOPS, SAMPLE_TEMP = a.no_qat, a.loops, a.temperature
    if __name__ == '__main__':      # `python -m train.sft_rl` runs as __main__; train.sft_rl_eval imports train.sft_rl
        import train.sft_rl as _mod
        _mod.INDEX_ROOT, _mod.CONTINUE_NUMBERING, _mod.NO_QAT, _mod.LOOPS, _mod.SAMPLE_TEMP = INDEX_ROOT, CONTINUE_NUMBERING, NO_QAT, LOOPS, SAMPLE_TEMP
    device = pick_device(a.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1) + '\n')
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=device) if device.type != 'mps' else None
    if gen is not None:
        gen.manual_seed(a.seed)

    from train.sft_run import load_init, export
    if Path(a.init).is_dir() and not a.no_qat and not a.allow_packed_qat:
        raise SystemExit('refusing QAT RL from a packed model: its dequantised weights sit near 4-bit cell centres, '
                         'so updates below ~1e-3 per weight change almost no cell (measured on v4: +-1e-4 moves the same '
                         '0.6% of cells as +-1e-5; FP32 masters: 1.6%). Start from FP32 masters, or pass --no-qat / '
                         '--allow-packed-qat.')
    net, info = load_init(a.init, 'cpu')
    net = net.to(device)
    if a.no_qat:
        for m in net.modules():
            if isinstance(m, Matrix):
                m.table = (lambda m=m: m.weight)
    if device.type == 'cuda':
        net.dense_attention_max_t, net.pointer_chunk = 8192, 512
    codec = load_codec(a.init, a.tokenizer)
    ph, ban, ban_mask = ban_setup(codec, net.cfg['vocab'], device)
    EV.PLACEHOLDERS = ph
    tok_budget = a.tok_budget or (65536 if device.type == 'cuda' else 6000)
    max_batch = a.max_batch or (512 if device.type == 'cuda' else 32)
    autocast = ((lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16)) if device.type == 'cuda'
                else (lambda: torch.autocast(device_type='cpu', enabled=False)))

    pin_loops(net, a.loops)                  # policy, reference and evals all inherit this schedule (deepcopies)
    print(json.dumps(dict(loops=net.cfg['loops'], schedule_len=len(net.schedule))), flush=True)
    ref = make_policy(net)                   # frozen starting policy (never refreshed; KL reference + flip diagnostic)
    FT_REF = FrozenTables.__new__(FrozenTables)
    FT_REF.snap, FT_REF.mats = ref, [m for m in ref.modules() if isinstance(m, Matrix)]
    pol = FrozenTables(copy.deepcopy(net))   # sampling policy, refreshed after every update
    pol.refresh(net)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    pool = load_pool(a.pool, a.families)
    replay_eps = [json.loads(l) for l in open(a.replay)] if a.replay else []
    rrep = random.Random(a.seed + 99)
    if a.fixed_prompts:
        pool = pool[:a.fixed_prompts]
    logf = out / 'rl-log.jsonl'
    step = 0
    order = list(range(len(pool)))
    random.Random(a.seed).shuffle(order)
    cursor = 0
    st_path = out / 'state.pt'
    if a.resume and st_path.exists():
        st = torch.load(st_path, map_location='cpu', weights_only=False)
        net.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        step, cursor, order = st['step'], st['cursor'], st['order']
        pol.refresh(net)
        print(json.dumps(dict(resumed=step)), flush=True)

    rk = dict(ban_mask=ban_mask, placeholders=ph, max_new=a.max_new, max_batch=max_batch)

    def heldout_eval(tag, model):
        """Greedy eval of every configured set at start, at each snapshot and at the end. Selection
        uses dev only; the locked numbers are recorded for the ship rule, never for selection."""
        from train.sft_rl_eval import evaluate
        res = {}
        for name, path in (('dev', a.eval_dev), ('locked', a.eval_locked), ('direct', a.eval_direct), ('heldout', a.heldout)):
            if not path:
                continue
            d = out / 'evals' / tag / name
            if (d / 'summary.json').exists():
                res[name] = json.loads((d / 'summary.json').read_text())
                continue
            t = time.time()
            res[name] = evaluate(model, codec, path, d, categories=a.eval_categories, limit=a.eval_limit_per_category, **rk)
            print(json.dumps(dict(eval=tag, set=name, step=step, seconds=round(time.time() - t, 1), **res[name]['groups'])), flush=True)
        with open(out / 'evals.jsonl', 'a') as f:
            f.write(json.dumps(dict(tag=tag, step=step, **{k: v['groups'] for k, v in res.items()})) + '\n')
        return res

    def probe(tag):
        if not a.train_probe:
            return
        items = [pool[order[i % len(order)]] for i in range(a.train_probe)]
        t = time.time()
        trs = rollout(pol.snap, codec, [it for it in items for _ in range(a.group_size)], temperature=a.temperature, gen=gen, **rk)
        rs = [score(tr, a.format_penalty) for tr in trs]
        g_ok = sum(1 for _, r, _ in rs if r['ok'])
        G = a.group_size
        oks = [r['ok'] for _, r, _ in rs]
        groups = [oks[i * G:(i + 1) * G] for i in range(len(items))]
        mixed8 = sum(1 for g in groups if any(g) and not all(g))
        mixed4 = sum(1 for g in groups if any(g[:4]) and not all(g[:4]))
        any_ok = sum(1 for g in groups if any(g))
        retr = sum(1 for _, r, _ in rs if r.get('retrieved_gold'))
        gtr = rollout(pol.snap, codec, items, greedy=True, **rk)
        gok = sum(1 for tr in gtr if score(tr)[1]['ok'])
        row = dict(probe=tag, step=step, sampled_ok=g_ok, sampled_n=len(rs), greedy_ok=gok, greedy_n=len(items),
                   mixed_groups_G=mixed8, mixed_groups_first4=mixed4, groups_with_a_success=any_ok, groups=len(items),
                   sampled_retrieved_gold=retr,
                   mean_reward=round(sum(r for r, _, _ in rs) / len(rs), 4), s=round(time.time() - t, 1))
        print(json.dumps(row), flush=True)
        with open(out / 'probe.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        return row

    if step == 0 and not a.skip_start_eval:
        heldout_eval('start', pol.snap)
    rule, kl_coef, lr_scale = a.rule, a.kl, 1.0
    if step == 0:
        row0 = probe('start')
        if a.rule == 'auto':
            if not row0:
                raise SystemExit('--rule auto needs --train-probe N')
            rule = choose_rule(row0)
            (out / 'rule.json').write_text(json.dumps(dict(rule=rule, probe=row0)) + '\n')
            print(json.dumps(dict(rule_chosen=rule)), flush=True)
            if rule == 'stop':
                (out / 'NO_SIGNAL').write_text(json.dumps(row0) + '\n')
                (out / 'DONE').write_text(json.dumps(dict(step=0, stopped='no outcome signal at start')) + '\n')
                return 0
    elif a.rule == 'auto':
        rule = json.loads((out / 'rule.json').read_text())['rule']

    ckdir = out / 'checkpoints'
    ckdir.mkdir(exist_ok=True)

    def snapshot(tag):
        """packed tar + FP32 masters + latest.json in train.sft_run's schema, so train.vm_launch's
        A controller can copy every snapshot off the training machine while the run continues. All snapshots are kept."""
        import shutil
        from train import state as ST
        masters = ckdir / f'masters-step-{step:08d}.safetensors'
        save_masters(net, masters)
        rec = dict(step=step, tag=tag, config=net.cfg, masters_file=masters.name, masters_sha256=ST.sha256(masters),
                   masters_bytes=masters.stat().st_size)
        if not a.no_export:
            tokf = a.tokenizer or str(Path(a.init if Path(a.init).is_dir() else Path(a.init).parent) / 'tokenizer.model')
            cpu = copy.deepcopy(net).float().cpu()
            pdir = ckdir / f'packed-step-{step:08d}'
            rep = export(cpu, pdir, tokf, dict(kenchi_reasoning_format='short-trace-v1', kenchi_suppress_token_ids=ban,
                                               kenchi_rl=dict(init=info, step=step, rule=a.rule)), ckdir / f'{pdir.name}.export.json')
            del cpu
            # one .safetensors per snapshot (+ small sidecars): the Controller pulls it by name while the run
            # continues, and its end-of-run results tarball skips *.safetensors, so it stays small
            st_file = ckdir / f'{pdir.name}.safetensors'
            os.replace(pdir / 'model.safetensors', st_file)
            for side in ('config.json', 'generation_config.json'):
                if (pdir / side).exists():
                    os.replace(pdir / side, ckdir / f'{pdir.name}.{side}')
            shutil.rmtree(pdir)
            sha = ST.sha256(st_file)
            rec.update(file=st_file.name, sha256=sha, packed_file=st_file.name, packed_sha256=sha, packed_bytes=st_file.stat().st_size,
                       packed_weights_sha256=rep['packed_sha256'], parity_max_abs_logp_err=rep['parity_max_abs_logp_err'])
        tmp = ckdir / '.latest.tmp'
        tmp.write_text(json.dumps(rec) + '\n')
        os.replace(tmp, ckdir / 'latest.json')
        with open(out / 'snapshots.jsonl', 'a') as f:
            f.write(json.dumps({k: v for k, v in rec.items() if k != 'config'}) + '\n')

    def stop_requested():
        if a.stop_file and Path(a.stop_file).exists():
            try:
                return time.time() >= float(Path(a.stop_file).read_text().split()[0])
            except (ValueError, IndexError):
                return False
        return False

    t0 = time.time()
    while step < a.steps:
        if (a.minutes and time.time() - t0 > a.minutes * 60) or stop_requested():
            break
        ts = time.time()
        items = []
        for _ in range(a.prompts_per_step):
            if cursor >= len(order):
                random.Random(a.seed + step).shuffle(order)
                cursor = 0
            items.append(pool[order[cursor]])
            cursor += 1
        batch = [it for it in items for _ in range(a.group_size)]
        trs = rollout(pol.snap, codec, batch, temperature=a.temperature, gen=gen, **rk)
        t_roll = time.time() - ts
        scored = [score(tr, a.format_penalty) for tr in trs]
        samples = []
        n_flat = 0
        fams = {}
        for g in range(a.prompts_per_step):
            sl = slice(g * a.group_size, (g + 1) * a.group_size)
            rws = [s[0] for s in scored[sl]]
            oks = [s[1]['ok'] for s in scored[sl]]
            adv = advantages(rws, oks, rule, [tr.acts for tr in trs[sl]])
            if all(abs(x) < 1e-9 for x in adv):
                n_flat += 1
            cat = items[g].get('category', '?')
            f = fams.setdefault(cat, [0, 0])
            f[0] += sum(oks)
            f[1] += len(oks)
            for tr, w in zip(trs[sl], adv):
                samples.append((w, tr.acts))
        tg = time.time()
        stats = train_step(net, ref if kl_coef > 0 else None, opt, samples, rule=rule, kl=kl_coef, device=device, ban_mask=ban_mask,
                           autocast=autocast, tok_budget=tok_budget, n_traj=len(trs), codec=codec, replay_coef=a.replay_coef,
                           replay=rrep.sample(replay_eps, min(a.replay_per_step, len(replay_eps))) if replay_eps else None)
        # adaptive KL toward a per-token target; a KL spike or a format collapse also halves the LR
        kl_tok = stats['kl_sum'] / max(1, stats['tokens'])
        fmt_frac = sum(1 for x in scored if not x[2]) / max(1, len(scored))
        if a.kl_target > 0 and kl_coef > 0:
            if kl_tok > 2 * a.kl_target:
                kl_coef = min(1.0, kl_coef * 1.5)
            elif kl_tok < a.kl_target / 2:
                kl_coef = max(0.005, kl_coef / 1.5)
        if (a.kl_target > 0 and kl_tok > 6 * a.kl_target) or fmt_frac > 0.3:
            lr_scale *= 0.5
            with open(out / 'guard.jsonl', 'a') as f:
                f.write(json.dumps(dict(step=step + 1, kl_per_tok=kl_tok, format_bad_frac=fmt_frac, lr_scale=lr_scale)) + '\n')
        for gparam in opt.param_groups:
            gparam['lr'] = a.lr * lr_scale * min(1.0, (step + 2) / max(1, a.warmup))
        pol.refresh(net)
        flips = flip_fraction(pol, FT_REF)
        step += 1
        t_grad = time.time() - tg
        ok = sum(1 for s in scored if s[1]['ok'])
        row = dict(step=step, ok=ok, n=len(trs), mean_reward=round(sum(s[0] for s in scored) / len(scored), 4),
                   format_bad=sum(1 for s in scored if not s[2]), refusals=sum(1 for s in scored if s[1].get('cls') == 'abstain'),
                   flat_groups=n_flat, groups=a.prompts_per_step,
                   gen_tokens=sum(tr.n_gen for tr in trs), weights_moved=round(flips, 6), rule=rule,
                   kl_coef=round(kl_coef, 4), lr=a.lr * lr_scale,
                   mixed_groups=a.prompts_per_step - n_flat, kl_per_tok=round(stats['kl_sum'] / max(1, stats['tokens']), 5),
                   lp_per_tok=round(stats['lp_sum'] / max(1, stats['tokens']), 4), replay_nll=round(stats.get('replay_nll', 0.0), 4),
                   retrieved_gold=sum(1 for s in scored if s[1].get('retrieved_gold')), grad_norm=round(stats['grad_norm'], 4),
                   t_roll=round(t_roll, 1), t_grad=round(t_grad, 1), s=round(time.time() - t0, 1),
                   fams={k: f'{v[0]}/{v[1]}' for k, v in sorted(fams.items())})
        print(json.dumps(row), flush=True)
        with open(logf, 'a') as f:
            f.write(json.dumps(row) + '\n')
        (out / 'progress.json').write_text(json.dumps(dict(step=step, of=a.steps if a.steps < 10 ** 8 else None,
                                                           loss=row['mean_reward'], targets_per_s=None)) + '\n')
        atomic_save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, cursor=cursor, order=order), st_path)
        if a.snapshot_every and step % a.snapshot_every == 0:
            snapshot(f'step{step:04d}')
        if a.eval_every and step % a.eval_every == 0:
            heldout_eval(f'step{step:04d}', pol.snap)
    probe('end')
    snapshot('final')
    if not a.no_final_eval:
        heldout_eval('final', pol.snap)
    (out / 'DONE').write_text(json.dumps(dict(step=step, minutes=round((time.time() - t0) / 60, 2))) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
