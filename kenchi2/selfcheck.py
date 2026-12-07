"""Detached honesty head ("self-check") at inference.

Files next to the model (written by the fine-tuning side, format kenchi2-honesty-head-v1):
  honesty_head.safetensors  w1 [64,W], b1 [64], w2 [1,64], b2 [1], mean [W], std [W] (float32)
  honesty_head.json         format, threshold, default_on, trunk_sha256, abstain_text

Feature: the final RMSNorm output (``Decoder.norm``) at the last token of the final
assistant message, i.e. the position whose next-token prediction is EOS, computed over
``prompt + codec.target(message)``.
Score: p = sigmoid(w2 . gelu(w1 . ((h - mean) / std) + b1) + b2).
Decision: only when the final message is an answer (no tool call, not an abstention or
clarification) and p < threshold, its content becomes abstain_text; the reasoning and
tool trace are kept. Nothing else is changed, retrieved or routed.

Default: on only when the export enables it: config.json ``kenchi_self_check`` if present
(true/false), else honesty_head.json ``default_on``. ``enabled=False`` (``--no-self-check``)
always disables; ``enabled=True`` forces it on when a valid head exists. A head whose
trunk_sha256 differs from the loaded model.safetensors is refused.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

FORMAT = 'kenchi2-honesty-head-v1'
# v2: optional runtime evidence features, answers after a tool result only.
FORMATS = (FORMAT, 'kenchi2-honesty-head-v2')
ABSTAIN = re.compile(r"\b(i don'?t know|i do not know|i (?:couldn'?t|could not|can'?t|cannot) find|"
                     r"(?:isn'?t|is not|wasn'?t|not) (?:stated|mentioned|given|said|in the)|"
                     r"(?:doesn'?t|does not|don'?t|do not) (?:say|mention|state|answer|cover)|no (?:relevant )?(?:results|information|answer))")


def classify(text):
    """answer / abstain / clarify / empty (same rules as the fine-tuning grader)."""
    t = (text or '').strip()
    if not t:
        return 'empty'
    if ABSTAIN.search(t.lower().replace('’', "'")):
        return 'abstain'
    last = re.split(r'(?<=[.!?])\s+', t)[-1]
    if last.endswith('?') and not re.search(r'\[\d+\]', t):
        return 'clarify'
    return 'answer'


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


class SelfCheck:
    def __init__(self, directory, check_trunk=True, model_dir=None, threshold=None):
        from safetensors.numpy import load_file
        d = Path(directory)
        self.meta = json.loads((d / 'honesty_head.json').read_text())
        if self.meta.get('format') not in FORMATS:
            raise ValueError(f'unknown honesty head format {self.meta.get("format")!r}')
        t = load_file(str(d / 'honesty_head.safetensors'))
        self.w1, self.b1, self.w2, self.b2 = (t[k].astype(np.float64) for k in ('w1', 'b1', 'w2', 'b2'))
        self.mean, self.std = t['mean'].astype(np.float64), t['std'].astype(np.float64)
        if check_trunk:
            got = _sha256(Path(model_dir or d) / 'model.safetensors')
            if got != self.meta.get('trunk_sha256'):
                raise ValueError('honesty head was fitted on different weights (trunk_sha256 mismatch)')
        self.threshold = float(self.meta['threshold'] if threshold is None else threshold)
        self.evidence = bool(self.meta.get('evidence_names'))
        self.v2 = self.meta.get('format') != FORMAT
        self.abstain_text = self.meta.get('abstain_text') or "I don't know."

    def score(self, h):
        z = (np.asarray(h, dtype=np.float64) - self.mean) / self.std
        a = self.w1 @ z + self.b1
        a = 0.5 * a * (1 + np.vectorize(math.erf)(a / math.sqrt(2)))        # exact GELU (torch default)
        logit = float((self.w2 @ a + self.b2).reshape(-1)[0])
        return 1 / (1 + math.exp(-logit))

    def apply(self, msg, hidden_fn, history=None):
        """Return msg, with content replaced by abstain_text only when it is an answer
        scored below threshold. hidden_fn() is called only for answers. v2 heads also read
        evidence_features(msg, history) (history = the conversation before the reply)."""
        if msg.get('tool_calls') or classify(msg.get('content')) != 'answer':
            return msg
        h = hidden_fn()
        if self.evidence:
            h = np.concatenate([np.asarray(h, dtype=np.float64), evidence_features(msg, history or [])])
        p = self.score(h)
        out = dict(msg, kenchi_self_check_p=p)
        if p < self.threshold:
            out['content'] = self.abstain_text
            out['kenchi_self_check'] = 'abstained'
        else:
            out['kenchi_self_check'] = 'kept'
        return out


def load_for(directory, enabled=None, head_dir=None, threshold=None):
    """The SelfCheck for a model directory, or None (absent, disabled or not default-on).
    head_dir: the head lives elsewhere (e.g. a rehearsal fit); the trunk check still uses `directory`."""
    d = Path(directory)
    hd = Path(head_dir) if head_dir else d
    if enabled is False or not (hd / 'honesty_head.json').exists():
        return None
    if enabled is None:
        meta = json.loads((hd / 'honesty_head.json').read_text())
        cfg = json.loads((d / 'config.json').read_text()) if (d / 'config.json').exists() else {}
        enabled = bool(cfg['kenchi_self_check']) if 'kenchi_self_check' in cfg else bool(meta.get('default_on'))
    return SelfCheck(hd, model_dir=d, threshold=threshold) if enabled else None     # loads (and checks the trunk) only when on


STOP = set('the a an of in on at to for and or is was are were be by with from as what who when where which how did '
           'does do its it that this his her their whose'.split())


def evidence_features(final, history):
    """Text-only features of a cited reply, computable at reply time (the v2 head's evidence block; the fitter,
    train.honesty_head_v6, uses this same function). `history` = the messages before the reply."""
    import run as R
    content = (final.get('content') or '').strip()
    quotes = R.trace_quotes(final.get('reasoning_content'))
    res = R._turn_results(history)
    prob = R.support_problem(final, history) or ''
    user = next((m.get('content') or '' for m in reversed(history) if m.get('role') == 'user'), '')
    qw = {w for w in re.findall(r"[a-z0-9]+", user.lower()) if w not in STOP and len(w) > 2}
    sw = set(re.findall(r"[a-z0-9]+", ' '.join(q for _, q in quotes).lower()))
    n_tool = 0
    for m in reversed(history):
        if m.get('role') == 'user':
            break
        n_tool += m.get('role') == 'tool'
    return np.array([float(bool(quotes)), float(prob.startswith('quote not in')), float(prob.startswith('reply span not')),
                     float(prob.startswith('reply cites')), float(prob.startswith('sentence not')),
                     len(qw & sw) / max(1, len(qw)), float(n_tool), float(len(res)), min(len(content), 400) / 100.0,
                     float(bool(re.search(r'\[\d+\]', content)))], dtype=np.float32)


def hidden_torch(model, ids):
    """Decoder.norm output at the position predicting the final EOS (ids end with EOS)."""
    import torch
    cap = {}
    hook = model.norm.register_forward_hook(lambda m, i, o: cap.__setitem__('h', o.detach()))
    try:
        with torch.no_grad():
            model(torch.tensor([list(ids)]))
    finally:
        hook.remove()
    return cap['h'][0, len(ids) - 2].float().numpy()


def hidden_mlx(model, ids):
    """Same feature from the MLX decoder (norm output captured by wrapping model.norm)."""
    import mlx.core as mx
    cap = {}
    orig = model.norm

    class Tap:
        def __call__(self, x):
            y = orig(x)
            cap['h'] = y
            return y
    object.__setattr__(model, 'norm', Tap())      # instance attribute shadows the module entry
    try:
        model(mx.array([list(ids)]))
    finally:
        if 'norm' in vars(model):
            object.__delattr__(model, 'norm')
    return np.array(cap['h'][0, len(ids) - 2].astype(mx.float32))
