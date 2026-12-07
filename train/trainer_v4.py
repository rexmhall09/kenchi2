"""Kenchi 2 pretraining backend, manifest version 4 (single model, one GPU or CPU).

    python -m train.trainer_v4 pretrain --manifest PRETRAIN.json [--resume]
    python -m train.trainer_v4 calibrate --manifest M      # timed steps to size a run
    python -m train.trainer_v4 verify CKPT.pt              # reload a checkpoint on CPU and check its digest
    python -m train.trainer_v4 export CKPT.pt --out DIR --tokenizer tokenizer/tokenizer.model   # packed 4-bit model
    python -m train.trainer_v4 synth --out DIR --rows N --width W                             # synthetic smoke data

The packed data directories come from ``python -m train.typed_corpus_pack pack`` (or any producer of the
contract below). Every weight matrix is trained with 4-bit quantization-aware training (group 32) on FP32
masters; ``export`` writes the packed 4-bit model the runtimes load.

Data contract (one directory per physical width, produced by the data side):
  train.scrambled.u16   little-endian uint16, rows x width; PAD=3 only at the right,
                        documents are [BOS=1 ... EOS=2] runs.
  train.lossmask.u8     optional; np.packbits(mask.reshape(-1), bitorder='little')
                        over the same rows x width positions. bit 1 = the token at this
                        position may be a prediction target, bit 0 = it must not be.
  metrics.json          {"width": W, "sha256": {file: hex, ...}, "loss_mask": "train.lossmask.u8"?}

Labels: y[t] = x[t+1], set to -100 when x[t+1] is BOS (new document), PAD,
in another segment, or has mask bit 0. The loss is the summed NLL of the v2ptr1
log-mixture over valid labels divided by the number of valid labels in the whole
optimizer step (all micro-batches), so masked tokens leave both the generator and
the pointer mixture unsupervised and do not count in the normalizer.

Dtypes on CUDA: FP32 masters, AdamW moments and QAT metadata; hidden projections
and attention under BF16 autocast; v2ptr1 pointer scores, mixture and loss in FP32
(enforced by model_torch). There is no CPU fallback: device "cuda" without CUDA is an
error, and attention kernels are restricted to the fused SDPA backends unless the
manifest sets "allow_math_sdpa": true.

Checkpoints: <checkpoint_dir>/step-XXXXXXXX.pt written to a temp file, fsynced and
renamed, then <checkpoint_dir>/latest.json (sha256, bytes, step, cursor) is replaced
atomically. Two generations are kept. ``restore(path)`` returns (model, optimizer,
state); ``verify_checkpoint(path)`` reloads on CPU and checks the stored digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FORMAT = 'kenchi2-pretrain-v4'
PAD, BOS, EOS = 3, 1, 2
VOCAB = 16384
PHASES = ('calibration', 'pretrain', 'rehearsal')
MASK_FILE = 'train.lossmask.u8'


# --------------------------------------------------------------------------- utils

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + '\n')
    os.replace(tmp, path)


def log(out, row):
    row = dict(row, unix=round(time.time(), 3))
    print(json.dumps(row), flush=True)
    if out is not None:
        with open(Path(out) / 'train-log.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')


def production_config():
    from kenchi2.packing import gqa32k_config
    return gqa32k_config()


def model_config(m):
    spec = m.get('model', 'production')
    if spec == 'production':
        return production_config()
    if not isinstance(spec, dict):
        raise ValueError('model must be "production" or a config dict')
    cfg = dict(production_config(), **spec)
    if m['phase'] == 'pretrain' and cfg != production_config() and not m.get('allow_custom_model'):
        raise ValueError('pretrain uses the production shape unless allow_custom_model is set')
    return cfg


def param_digest(model):
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(memoryview(p.detach().float().cpu().contiguous().numpy()).cast('B'))
    return h.hexdigest()


# --------------------------------------------------------------------------- data

class PackedStage:
    """Memory-mapped rows of one physical width, plus the optional loss mask."""

    def __init__(self, directory, width=None, verify_hashes=True):
        self.root = Path(directory)
        meta = json.loads((self.root / 'metrics.json').read_text())
        self.meta = meta
        self.width = int(meta.get('width', meta.get('shard_width')))
        if width is not None and int(width) != self.width:
            raise ValueError(f'{self.root}: metrics width {self.width} != manifest width {width}')
        shard = self.root / 'train.scrambled.u16'
        size = shard.stat().st_size
        if size % (2 * self.width):
            raise ValueError(f'{shard}: partial row')
        self.rows = size // (2 * self.width)
        self.ids = np.memmap(shard, dtype='<u2', mode='r').reshape(self.rows, self.width)
        hashes = meta.get('sha256', {})
        mask_name = meta.get('loss_mask')
        if not mask_name and (MASK_FILE in hashes or (self.root / MASK_FILE).exists()):
            # Review finding 1: a mask file that metrics.json does not declare would be ignored.
            raise ValueError(f'{self.root}: {MASK_FILE} present but metrics.json has no "loss_mask" field; '
                             'refusing to train without the mask')
        self.mask_bits = None
        if mask_name:
            mpath = self.root / mask_name
            if mpath.stat().st_size != math.ceil(self.rows * self.width / 8):
                raise ValueError(f'{mpath}: size does not cover rows x width')
            if self.width % 8:
                raise ValueError('loss mask requires width divisible by 8')
            self.mask_bits = np.memmap(mpath, dtype='u1', mode='r')
        if verify_hashes:
            names = ['train.scrambled.u16'] + ([mask_name] if mask_name else [])
            for name in names:
                if name not in hashes:
                    raise ValueError(f'{self.root}/metrics.json lacks sha256 for {name}')
                if sha256(self.root / name) != hashes[name]:
                    raise ValueError(f'SHA-256 mismatch: {self.root / name}')

    def mask_stats(self, sample_rows=None):
        """Fraction of non-pad positions whose mask bit is 0 (whole stage, or the first
        sample_rows rows)."""
        n = self.rows if sample_rows is None else min(self.rows, sample_rows)
        nonpad = masked = 0
        for r0 in range(0, n, 4096):
            r1 = min(n, r0 + 4096)
            ids = np.asarray(self.ids[r0:r1])
            keep = ids != PAD
            nonpad += int(keep.sum())
            masked += int((keep & ~self.mask(r0, r1)).sum())
        return dict(rows=n, nonpad=nonpad, masked=masked, masked_fraction=masked / max(1, nonpad),
                    has_mask=self.mask_bits is not None)

    def mask(self, r0, r1):
        if self.mask_bits is None:
            return np.ones((r1 - r0, self.width), dtype=bool)
        per = self.width // 8
        raw = np.asarray(self.mask_bits[r0 * per:r1 * per])
        return np.unpackbits(raw, bitorder='little').reshape(r1 - r0, self.width).astype(bool)

    def batch(self, r0, r1):
        """Inputs, segment ids, labels for rows [r0, r1). Labels already masked."""
        if not 0 <= r0 < r1 <= self.rows:
            raise ValueError(f'row range {r0}:{r1} outside 0:{self.rows} (no repeats)')
        ids = np.asarray(self.ids[r0:r1]).astype(np.int64)
        return make_batch(ids, self.mask(r0, r1))


def make_batch(ids, mask):
    """ids [B,W] int64 with right padding; mask [B,W] bool (True = may be a target)."""
    if ids.max() >= VOCAB or ids.min() < 0:
        raise ValueError('token id outside vocabulary')
    pad = ids == PAD
    # padding must be a suffix of each row
    if np.any(pad[:, :-1] & ~pad[:, 1:]):
        raise ValueError('interior padding')
    seg = np.cumsum(ids == BOS, axis=1)
    seg[pad] = -1
    nxt = ids[:, 1:]
    ok = (nxt != BOS) & (nxt != PAD) & (seg[:, 1:] == seg[:, :-1]) & mask[:, 1:]
    y = np.full_like(ids, -100)
    y[:, :-1] = np.where(ok, nxt, -100)
    return torch.from_numpy(ids), torch.from_numpy(seg), torch.from_numpy(y)


# --------------------------------------------------------------------------- model / step

def setup_device(m):
    want = m.get('device', 'cuda')
    if want == 'cpu':
        torch.use_deterministic_algorithms(True)
        return torch.device('cpu')
    if want != 'cuda':
        raise ValueError('device must be cuda or cpu')
    if not torch.cuda.is_available():
        raise RuntimeError('manifest asks for CUDA but torch.cuda.is_available() is False; no CPU fallback')
    d = torch.device('cuda:0')
    name = torch.cuda.get_device_name(d)
    if m.get('expect_gpu') and m['expect_gpu'] not in name:
        raise RuntimeError(f'expected GPU {m["expect_gpu"]!r}, got {name!r}')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(f'{name} lacks native BF16')
    torch.backends.cuda.matmul.allow_tf32 = bool(m.get('allow_tf32', True))
    torch.backends.cudnn.allow_tf32 = bool(m.get('allow_tf32', True))
    return d


def build(m, d):
    from kenchi2.model_torch import Decoder
    cfg = model_config(m)
    torch.manual_seed(m.get('seed', 41))
    net = Decoder(cfg).to(d)
    net.dense_attention_max_t = int(m.get('dense_attention_max_t', 8192 if d.type == 'cuda' else 0))
    return cfg, net, make_optimizer(net, m, d)


def make_optimizer(net, m, d):
    """AdamW with two groups in a fixed order: matrices (ndim >= 2) decayed, norm gains
    and the ptr_induction scalar not decayed. restore() uses this same function."""
    params = list(net.named_parameters())
    decay = [p for _, p in params if p.ndim >= 2]
    keep = [p for _, p in params if p.ndim < 2]
    return torch.optim.AdamW([dict(params=decay, weight_decay=m.get('weight_decay', 0.1)),
                              dict(params=keep, weight_decay=0.0)],
                             lr=m.get('lr', 6e-4), betas=tuple(m.get('betas', (0.9, 0.95))), eps=1e-8,
                             fused=(d.type == 'cuda' and m.get('fused_adamw', True)))


def lr_at(m, step, total):
    peak = m.get('lr', 6e-4)
    warm = m.get('lr_warmup_steps')
    if warm is None:   # review: hand-written manifests used to get zero warmup
        warm = min(500, max(1, total // 20))
    floor = peak * m.get('min_lr_ratio', 0.1)
    if warm and step < warm:
        return peak * (step + 1) / warm
    if total <= warm:
        return peak
    frac = min(1.0, (step - warm) / max(1, total - warm))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * frac))


def sdpa_context(m, d):
    if d.type != 'cuda' or m.get('allow_math_sdpa'):
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


def apply_kernels(net, m, stage, d):
    """Per-stage attention/pointer execution settings (numerically equivalent paths)."""
    spec = getattr(stage, 'spec', {}) or {}
    # Defaults from an A/B at 8192 tokens: dense 3.0x, dense + chunk 512 3.3x vs tiled.
    net.dense_attention_max_t = int(spec.get('dense_attention_max_t', m.get('dense_attention_max_t', 8192 if d.type == 'cuda' else 0)))
    net.pointer_chunk = int(spec.get('pointer_chunk', m.get('pointer_chunk', 512 if d.type == 'cuda' else 128)))


def train_step(net, opt, stage, r0, micro, accum, m, d, lr):
    """One optimizer update over rows [r0, r0+micro*accum). Returns metrics."""
    t0 = time.perf_counter()
    apply_kernels(net, m, stage, d)
    batches = [stage.batch(r0 + i * micro, r0 + (i + 1) * micro) for i in range(accum)]
    n = sum(int((y != -100).sum()) for _, _, y in batches)
    nonpad = sum(int((x != PAD).sum()) for x, _, _ in batches)
    for g in opt.param_groups:
        g['lr'] = lr
    opt.zero_grad(set_to_none=True)
    total = 0.0
    seen = {}

    def check(mod, args, out):
        seen['qkv'] = out.dtype

    hook = net.blocks[0].qkv.register_forward_hook(check)
    try:
        for x, seg, y in batches:
            x, seg, y = x.to(d, non_blocking=True), seg.to(d, non_blocking=True), y.to(d, non_blocking=True)
            if n == 0:
                continue
            with sdpa_context(m, d), torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == 'cuda'):
                lp = net(x, segment_ids=seg)
            if lp.dtype != torch.float32:
                raise RuntimeError('v2ptr1 log mixture must be FP32')
            summed = F.nll_loss(lp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum')
            (summed / n).backward()
            total += float(summed.detach())
            del lp, summed
    finally:
        hook.remove()
    if d.type == 'cuda' and n > 0 and seen.get('qkv') != torch.bfloat16:
        raise RuntimeError(f'hidden projection ran in {seen.get("qkv")}, expected bfloat16')
    if not math.isfinite(total):
        raise FloatingPointError(f'nonfinite loss {total}; optimizer step not taken')
    if n == 0:
        norm = 0.0
    else:
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), m.get('grad_clip', 1.0), error_if_nonfinite=True))
        opt.step()
    if d.type == 'cuda':
        torch.cuda.synchronize(d)
    loss = total / n if n else 0.0
    if not math.isfinite(loss):
        raise FloatingPointError('nonfinite loss')
    return dict(loss=loss, targets=n, nonpad=nonpad, rows=micro * accum,
                positions=micro * accum * stage.width, grad_norm=norm, step_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------- held-out loss

@torch.no_grad()
def heldout_loss(net, ev, m, d, rows, micro):
    """Mean NLL per supervised target over the first `rows` rows of a held-out stage."""
    was = net.training
    net.eval()
    total, n = 0.0, 0
    try:
        for r0 in range(0, min(rows, ev.rows), micro):
            x, seg, y = ev.batch(r0, min(min(rows, ev.rows), r0 + micro))
            x, seg, y = x.to(d), seg.to(d), y.to(d)
            with sdpa_context(m, d), torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == 'cuda'):
                lp = net(x, segment_ids=seg)
            total += float(F.nll_loss(lp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum'))
            n += int((y != -100).sum())
    finally:
        net.train(was)
    return dict(loss=total / max(1, n), targets=n, rows=min(rows, ev.rows))


# --------------------------------------------------------------------------- checkpoints

def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else [])


def save_checkpoint(ckdir, net, opt, cfg, st, manifest_sha, keep=2, heldout=None):
    """Atomic write + latest.json pointer. st holds step/cursor/counters."""
    ckdir = Path(ckdir)
    ckdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    st['saves'] = st.get('saves', 0) + 1          # unique file names: a re-save never reuses a name
    tag = f'{st["step"]:08d}-{st["saves"]:04d}'
    name = f'step-{tag}.pt'
    final = ckdir / name
    tmp = ckdir / ('.' + name + '.tmp')
    digest = param_digest(net)
    payload = dict(format=FORMAT, config=cfg, state=st, manifest_sha256=manifest_sha, param_digest=digest,
                   model={k: v.detach().cpu() for k, v in net.state_dict().items()},
                   optimizer=_cpu(opt.state_dict()), rng=rng_state(), torch=torch.__version__)
    with open(tmp, 'wb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    fd = os.open(ckdir, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    write_s = time.perf_counter() - t0
    info = dict(format=FORMAT, file=name, sha256=sha256(final), bytes=final.stat().st_size, step=st['step'],
                cursor=st['cursor'], counters=st['counters'], param_digest=digest, manifest_sha256=manifest_sha,
                write_s=write_s, unix=time.time(), state=st, config=cfg)
    # Small artifacts for slow off-VM links: FP32 masters only, and the packed W4 model.
    info.update(write_light(ckdir, net, cfg, st['step'], tag))
    if heldout is not None:
        info['heldout'] = heldout
    dump(ckdir / 'latest.json', info)
    for pattern, k in (('step-*.pt', keep), ('masters-*.safetensors', 1), ('packed-*.safetensors', 1)):
        for old in sorted(ckdir.glob(pattern))[:-k]:
            old.unlink()
    return info


def write_light(ckdir, net, cfg, step, tag=None):
    tag = tag or f'{step:08d}'
    from safetensors.torch import save_file
    from kenchi2.packing import torch_quantize
    out = {}
    masters = {k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()}
    mpath = ckdir / f'masters-{tag}.safetensors'
    save_file(masters, str(mpath.with_name('.' + mpath.name)), metadata={'format': FORMAT + '-masters', 'step': str(step)})
    os.replace(mpath.with_name('.' + mpath.name), mpath)
    packed = {}
    with torch.no_grad():
        for k, v in net.state_dict().items():
            if k.endswith('.weight') and v.ndim == 2:
                for suffix, t in zip(('q', 'scales', 'biases'), torch_quantize(v.float())):
                    packed[k[:-6] + suffix] = t.cpu().contiguous()
            else:
                packed[k] = v.detach().cpu().contiguous()
    ppath = ckdir / f'packed-{tag}.safetensors'
    save_file(packed, str(ppath.with_name('.' + ppath.name)), metadata={'format': 'pt', 'step': str(step)})
    os.replace(ppath.with_name('.' + ppath.name), ppath)
    return dict(masters_file=mpath.name, masters_sha256=sha256(mpath), masters_bytes=mpath.stat().st_size,
                packed_file=ppath.name, packed_sha256=sha256(ppath), packed_bytes=ppath.stat().st_size)


def packed_dir_from(packed_file, config, out):
    """Turn a pulled packed-*.safetensors + its config into a load_packed / HF / MLX folder."""
    import shutil
    from kenchi2.packing import write_hf_config
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(packed_file, out / 'model.safetensors')
    write_hf_config(out, config)
    return out


def _cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu(v) for v in obj]
    return obj


def restore(path, device='cpu', m=None):
    """Load a v4 checkpoint into a fresh Decoder + AdamW. Returns (net, opt, payload)."""
    from kenchi2.model_torch import Decoder
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format') != FORMAT:
        raise ValueError(f'{path}: not a {FORMAT} checkpoint')
    d = torch.device(device)
    net = Decoder(payload['config']).to(d)
    net.load_state_dict(payload['model'], strict=True)
    m = m or {}
    opt = make_optimizer(net, m, d)
    opt.load_state_dict(payload['optimizer'])
    return net, opt, payload


def restore_rng(s):
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if s.get('cuda') and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])


def verify_checkpoint(path, expected_sha=None):
    """Off-VM check: hash matches, file loads into model+optimizer, digest recomputes."""
    t0 = time.perf_counter()
    digest = sha256(path)
    if expected_sha and digest != expected_sha:
        raise ValueError(f'sha256 {digest} != expected {expected_sha}')
    net, opt, payload = restore(path)
    again = param_digest(net)
    if again != payload['param_digest']:
        raise ValueError('parameter digest mismatch after restore')
    nparams = sum(p.numel() for p in net.parameters())
    return dict(ok=True, sha256=digest, step=payload['state']['step'], params=nparams, param_digest=again,
                optimizer_states=len(opt.state), seconds=time.perf_counter() - t0)


# --------------------------------------------------------------------------- manifest

def load_manifest(path, overrides=None):
    path = Path(path).resolve()
    m = json.loads(path.read_text())
    if m.get('version') != 4:
        raise ValueError('trainer_v4 needs "version": 4')
    m.update(overrides or {})
    base = path.parent

    def absolute(p):
        p = Path(os.path.expanduser(str(p)))
        return str(p if p.is_absolute() else (base / p).resolve())

    if m.get('phase') not in PHASES:
        raise ValueError(f'phase must be one of {PHASES}')
    for k in ('output', 'checkpoint_dir', 'init_masters', 'init_state'):
        if k in m:
            m[k] = absolute(m[k])
    if m.get('eval'):
        m['eval']['packed'] = absolute(m['eval']['packed'])
    m.setdefault('checkpoint_dir', str(Path(m['output']) / 'checkpoints'))
    if not m.get('stages'):
        raise ValueError('manifest needs at least one stage')
    for s in m['stages']:
        if 'tranches_dir' in s:
            s['tranches_dir'] = absolute(s['tranches_dir'])
            if type(s.get('planned_steps')) is not int or s['planned_steps'] < 1:
                raise ValueError('a tranche stage needs a positive integer planned_steps')
        else:
            s['packed'] = absolute(s['packed'])
        for k in ('rows_per_step',):
            if type(s.get(k)) is not int or s[k] < 1:
                raise ValueError(f'stage needs positive integer {k}')
    if not 0 < float(m.get('checkpoint_minutes', 25)) <= 30:
        raise ValueError('checkpoint_minutes must be in (0, 30]')
    m['manifest_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return m


# --------------------------------------------------------------------------- micro-batch

def pick_micro(net, opt, stage, m, d, rows_per_step):
    """Largest micro-batch (dividing rows_per_step) that fits; restores weights after probing."""
    want = stage.spec.get('micro_batch', 'auto')
    if want != 'auto':
        if rows_per_step % int(want):
            raise ValueError(f'micro_batch {want} does not divide rows_per_step {rows_per_step}')
        return int(want), []
    if d.type != 'cuda':
        return 1, []
    snapshot = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tried = []
    cands = [c for c in (64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1) if rows_per_step % c == 0 and c <= stage.rows]
    chosen = None
    for c in cands:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(d)
            probe_opt = make_optimizer(net, m, d)      # disposable: the live optimizer is never touched
            r = train_step(net, probe_opt, stage, 0, c, 1, m, d, 0.0)
            del probe_opt
            peak = torch.cuda.max_memory_reserved(d)
            total = torch.cuda.get_device_properties(d).total_memory
            tried.append(dict(micro=c, ok=True, peak_reserved=peak, step_s=r['step_s']))
            if peak <= m.get('vram_headroom', 0.90) * total:
                chosen = c
                break
        except torch.cuda.OutOfMemoryError:
            tried.append(dict(micro=c, ok=False))
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    if chosen is None:
        raise RuntimeError(f'no micro-batch fits at width {stage.width}: {tried}')
    net.load_state_dict(snapshot)
    torch.cuda.empty_cache()
    return chosen, tried


# --------------------------------------------------------------------------- tranches

def seq_of(name):
    """Tranche sequence number = trailing digits of the directory name (t0001 -> 1)."""
    import re
    mt = re.search(r'(\d+)$', str(name))
    if not mt:
        raise ValueError(f'tranche name {name!r} must end in its sequence number')
    return int(mt.group(1))


class TrancheStream:
    """A bulk stage whose data arrives as tranche directories under tranches_dir.
    A tranche is usable once it contains READY (written by the controller after the
    copy). Tranches are consumed in sorted name order, each from row 0, in whole steps;
    the leftover rows (< rows_per_step) at a tranche's end are skipped and counted.
    tranches_dir/END means no more tranches will come."""

    def __init__(self, spec, verify_hashes=True):
        self.spec = spec
        self.dir = Path(spec['tranches_dir'])
        self.width = int(spec['width'])
        self.verify = verify_hashes
        self._name = None
        self._stage = None

    def ready(self):
        if not self.dir.is_dir():
            return []
        return sorted(p.name for p in self.dir.iterdir() if p.is_dir() and (p / 'READY').exists())

    def ended(self):
        return (self.dir / 'END').exists()

    def final_seq(self):
        """END holds the final tranche's sequence number (or name); None if absent."""
        p = self.dir / 'END'
        if not p.exists():
            return None
        text = p.read_text().strip()
        try:
            return int(json.loads(text)['final']) if text.startswith('{') else seq_of(text)
        except (ValueError, KeyError):
            raise ValueError(f'{p}: END must name the final tranche sequence') from None

    def get(self, name):
        if name != self._name:
            st = PackedStage(self.dir / name, self.width, verify_hashes=self.verify)
            st.spec = self.spec
            st.tranche = name
            self._name, self._stage = name, st
        return self._stage

    def next_after(self, name):
        """The tranche with sequence seq(name)+1 (the lowest sequence at start), if READY.
        A missing number is waited for, never skipped (review finding 7)."""
        ready = {seq_of(n): n for n in self.ready()}
        if not ready:
            return None
        want = min(ready) if name is None else seq_of(name) + 1
        return ready.get(want)

    def exhausted(self, name):
        f = self.final_seq()
        return f is not None and name is not None and seq_of(name) >= f


# --------------------------------------------------------------------------- runs

class Run:
    def __init__(self, m):
        self.m = m
        self.out = Path(m['output'])
        self.out.mkdir(parents=True, exist_ok=True)
        self.d = setup_device(m)
        self.stages = []
        for s in m['stages']:
            if 'tranches_dir' in s:
                st = TrancheStream(s, verify_hashes=m.get('verify_hashes', True))
            else:
                st = PackedStage(s['packed'], s.get('width'), verify_hashes=m.get('verify_hashes', True))
                st.spec = s
            self.stages.append(st)

    def plan_steps(self):
        """Steps per stage. 'steps' explicit, else as many as unique rows allow;
        a tranche stage plans 'planned_steps' (data may arrive later)."""
        out = []
        for st in self.stages:
            if isinstance(st, TrancheStream):
                out.append(int(st.spec['planned_steps']))
                continue
            n = st.spec.get('steps')
            avail = st.rows // st.spec['rows_per_step']
            if n is None:
                n = avail
            if n > avail and not self.m.get('allow_repeat'):
                raise ValueError(f'stage width {st.width}: {n} steps need {n * st.spec["rows_per_step"]} rows, have {st.rows}')
            out.append(int(n))
        return out


def device_info(d):
    if d.type != 'cuda':
        return dict(device='cpu', torch=torch.__version__)
    p = torch.cuda.get_device_properties(d)
    return dict(device=torch.cuda.get_device_name(d), capability=f'{p.major}.{p.minor}', memory=p.total_memory,
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())


def pretrain(m, resume=False, stop_at=None, stop_after_step=None):
    run = Run(m)
    d = run.d
    out = run.out
    cfg, net, opt = build(m, d)
    steps = run.plan_steps()
    total = sum(steps)
    ckdir = Path(m['checkpoint_dir'])
    st = dict(step=0, cursor=dict(stage=0, row=0), counters=dict(targets=0, nonpad=0, rows=0, positions=0),
              micro={}, total_steps=total)
    has_full = (ckdir / 'latest.json').exists()
    if m.get('init_masters') and not (resume and has_full):
        # Continue on a new machine from pulled FP32 masters + the latest.json written with
        # them. AdamW moments restart from zero (documented degradation). A later --resume
        # with a full checkpoint present takes precedence (review finding 2).
        from safetensors.torch import load_file
        info = json.loads(Path(m['init_state']).read_text())
        if Path(m['init_masters']).name != info.get('masters_file') or sha256(m['init_masters']) != info.get('masters_sha256'):
            raise ValueError('init_masters does not match the masters named in init_state')
        net.load_state_dict(load_file(m['init_masters']), strict=True)
        net.to(d)
        st = info['state']
        log(out, dict(event='init_from_masters', step=st['step'], file=m['init_masters']))
    elif resume:
        latest = json.loads((ckdir / 'latest.json').read_text())
        path = ckdir / latest['file']
        if sha256(path) != latest['sha256']:
            raise ValueError('latest checkpoint hash mismatch')
        net, opt, payload = restore(path, d, m)
        net.dense_attention_max_t = int(m.get('dense_attention_max_t', 8192 if d.type == 'cuda' else 0))
        st = payload['state']
        restore_rng(payload['rng'])
        log(out, dict(event='resumed', step=st['step'], file=str(path)))
    if not resume:
        if has_full:
            raise FileExistsError(f'{ckdir} has checkpoints; pass --resume')
        dump(out / 'run-info.json', dict(manifest=m, device=device_info(d), steps=steps, config=cfg,
                                        params=sum(p.numel() for p in net.parameters())))
    interval = float(m.get('checkpoint_minutes', 25)) * 60
    last_save = time.monotonic()
    last_saved_step = st['step']
    ev = None
    if m.get('eval'):
        ev = PackedStage(m['eval']['packed'], verify_hashes=m.get('verify_hashes', True))
        ev.spec = {}

    def held():
        if ev is None:
            return None
        h = heldout_loss(net, ev, m, d, m['eval'].get('rows', 256), max(1, min(st['micro'].values() or [8])))
        log(out, dict(event='heldout', step=st['step'], **h))
        return h

    def current_stop():
        # The controller may move the stop earlier at runtime (measured pull speed).
        f = m.get('stop_at_file')
        try:
            v = float(Path(f).read_text()) if f and Path(f).exists() else None
        except ValueError:
            v = None
        return min(x for x in (stop_at, v) if x) if (stop_at or v) else None
    step_times = []
    stopping = []

    import signal
    def on_signal(sig, frame):
        stopping.append(sig)
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        stop_reason = None
        while st['cursor']['stage'] < len(run.stages):
            si = st['cursor']['stage']
            stage = run.stages[si]
            rps = stage.spec['rows_per_step']
            done_in_stage = st.setdefault('stage_steps', {}).get(str(si), st['cursor']['row'] // rps
                                                               if not isinstance(stage, TrancheStream) else 0)
            if done_in_stage >= steps[si]:
                st['cursor'] = dict(stage=si + 1, row=0)
                continue
            if stopping or (stop_after_step is not None and st['step'] >= stop_after_step):
                stop_reason = 'signal' if stopping else 'stop_after_step'
                break
            if isinstance(stage, TrancheStream):
                name = st['cursor'].get('tranche')
                if name is None or st['cursor']['row'] + rps > stage.get(name).rows:
                    nxt = stage.next_after(name)
                    if nxt is None:
                        if '_wait_start' not in st and st['step'] != last_saved_step:
                            # Data gap: commit progress so the controller can pull it while we wait.
                            info = save_checkpoint(ckdir, net, opt, cfg, {k: v for k, v in st.items() if k != '_wait_start'},
                                                   m['manifest_sha256'], heldout=held())
                            last_saved_step = st['step']
                            last_save = time.monotonic()
                            log(out, dict(event='checkpoint', reason='waiting_for_tranche', **{k: info[k] for k in ('file', 'step', 'bytes', 'write_s')}))
                        waited = st.setdefault('_wait_start', time.time())
                        if stage.exhausted(name) or time.time() - waited > m.get('tranche_wait_s', 2700) or \
                                (current_stop() and time.time() + m.get('save_reserve_s', 120) > current_stop()):
                            stop_reason = 'data_exhausted'
                            log(out, dict(event='data_exhausted', step=st['step'], last_tranche=name, final=stage.final_seq()))
                            break
                        if time.time() - waited < 1 or int(time.time() - waited) % 300 < m.get('tranche_poll_s', 20):
                            log(out, dict(event='waiting_for_tranche', after=name, waited_s=round(time.time() - waited)))
                        time.sleep(m.get('tranche_poll_s', 20))
                        continue
                    st.pop('_wait_start', None)
                    if name is not None:
                        left = stage.get(name).rows - st['cursor']['row']
                        st['counters']['skipped_rows'] = st['counters'].get('skipped_rows', 0) + left
                    t = stage.get(nxt)
                    hs = t.meta.get('sha256', {})
                    ms = t.mask_stats(sample_rows=m.get('mask_stats_rows', 20000))
                    st.setdefault('tranches', []).append(dict(name=nxt, rows=t.rows, sha256=hs.get('train.scrambled.u16'),
                                                              mask_sha256=hs.get(t.meta.get('loss_mask') or ''),
                                                              masked_fraction=ms['masked_fraction']))
                    st['cursor'] = dict(stage=si, tranche=nxt, row=0)
                    log(out, dict(event='tranche_start', tranche=nxt, rows=t.rows, step=st['step'], mask=ms))
                stage = stage.get(st['cursor']['tranche'])
                rec = next((x for x in st.get('tranches', []) if x['name'] == st['cursor']['tranche']), None)
                hs = stage.meta.get('sha256', {})
                if rec is None or rec['sha256'] != hs.get('train.scrambled.u16') or \
                        rec.get('mask_sha256') != hs.get(stage.meta.get('loss_mask') or ''):
                    raise ValueError(f'tranche {st["cursor"]["tranche"]} differs from the one recorded in the checkpoint')
            key = str(stage.width)
            if key not in st['micro']:
                micro, tried = pick_micro(net, opt, stage, m, d, rps)
                st['micro'][key] = micro
                log(out, dict(event='micro_batch', width=stage.width, micro=micro, tried=tried))
            micro = st['micro'][key]
            if rps % micro:
                raise ValueError(f'cached micro-batch {micro} does not divide rows_per_step {rps}')
            mean = (sum(step_times[-20:]) / len(step_times[-20:])) if step_times else 0
            sa = current_stop()
            if sa and time.time() + 2 * mean + m.get('save_reserve_s', 120) > sa:
                log(out, dict(event='deadline_stop', step=st['step']))
                break
            r0 = st['cursor']['row']
            r = train_step(net, opt, stage, r0, micro, rps // micro, m, d, lr_at(m, st['step'], total))
            st['step'] += 1
            st['cursor']['row'] += rps
            st['stage_steps'][str(si)] = done_in_stage + 1
            for k in ('targets', 'nonpad', 'rows', 'positions'):
                st['counters'][k] += r[k]
            step_times.append(r['step_s'])
            if st['step'] % m.get('log_every', 10) == 0 or st['step'] <= 3:
                row = dict(event='step', step=st['step'], of=total, width=stage.width, tranche=st['cursor'].get('tranche'), loss=round(r['loss'], 5),
                           lr=lr_at(m, st['step'] - 1, total), grad_norm=round(r['grad_norm'], 4),
                           step_s=round(r['step_s'], 4), targets_per_s=round(r['targets'] / r['step_s'], 1),
                           targets=st['counters']['targets'])
                if d.type == 'cuda':
                    row['peak_reserved'] = torch.cuda.max_memory_reserved(d)
                log(out, row)
                dump(out / 'progress.json', dict(row, eta_s=(total - st['step']) * (sum(step_times[-50:]) / len(step_times[-50:]))))
            if time.monotonic() - last_save >= interval:
                info = save_checkpoint(ckdir, net, opt, cfg, st, m['manifest_sha256'], heldout=held())
                log(out, dict(event='checkpoint', **{k: info[k] for k in ('file', 'step', 'bytes', 'write_s')}))
                last_save = time.monotonic()
                last_saved_step = st['step']
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    st.pop('_wait_start', None)
    info = save_checkpoint(ckdir, net, opt, cfg, st, m['manifest_sha256'], heldout=held())
    complete = st['cursor']['stage'] >= len(run.stages)
    summary = dict(complete=complete, stop_reason=stop_reason, tranches=st.get('tranches'), step=st['step'], total_steps=total, counters=st['counters'],
                   checkpoint=info, device=device_info(d), stopped_by_signal=bool(stopping))
    dump(out / 'pretrain-summary.json', summary)
    log(out, dict(event='done', complete=complete, step=st['step']))
    return summary


def calibrate(m):
    """Per stage: pick micro-batch, warm up, time steps; then checkpoint, fresh-process
    restore and next-step match. Writes <output>/calibration.json."""
    run = Run(m)
    d = run.d
    out = run.out
    cfg, net, opt = build(m, d)
    result = dict(device=device_info(d), config=cfg, params=sum(p.numel() for p in net.parameters()),
                  manifest_sha256=m['manifest_sha256'], stages=[], started_unix=time.time())
    row = 0
    stage_rows = {}
    for stage in run.stages:
        rps = stage.spec['rows_per_step']
        warm = int(stage.spec.get('warmup_steps', 2))
        timed = int(stage.spec.get('timed_steps', 10))
        need = (warm + timed + 2) * rps
        if need > stage.rows:
            raise ValueError(f'width {stage.width}: calibration needs {need} rows, have {stage.rows}')
        t0 = time.perf_counter()
        micro, tried = pick_micro(net, opt, stage, m, d, rps)
        probe_s = time.perf_counter() - t0
        rows = []
        r0 = 0
        if d.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(d)
        for i in range(warm + timed):
            r = train_step(net, opt, stage, r0, micro, rps // micro, m, d, m.get('lr', 6e-4))
            r0 += rps
            r['warmup'] = i < warm
            rows.append(r)
            log(out, dict(event='calib_step', width=stage.width, i=i, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}))
        timed_rows = [r for r in rows if not r['warmup']]
        secs = sum(r['step_s'] for r in timed_rows)
        info = dict(width=stage.width, rows_per_step=rps, micro_batch=micro, accum=rps // micro, micro_probe=tried,
                    micro_probe_s=probe_s, warmup_steps=warm, timed_steps=timed,
                    step_s_mean=secs / timed, step_s_max=max(r['step_s'] for r in timed_rows),
                    targets_per_s=sum(r['targets'] for r in timed_rows) / secs,
                    nonpad_per_s=sum(r['nonpad'] for r in timed_rows) / secs,
                    positions_per_s=sum(r['positions'] for r in timed_rows) / secs,
                    utilization=sum(r['nonpad'] for r in timed_rows) / sum(r['positions'] for r in timed_rows),
                    loss_first=rows[0]['loss'], loss_last=rows[-1]['loss'],
                    peak_reserved=torch.cuda.max_memory_reserved(d) if d.type == 'cuda' else None,
                    peak_allocated=torch.cuda.max_memory_allocated(d) if d.type == 'cuda' else None,
                    hidden_dtype='bfloat16' if d.type == 'cuda' else 'float32')
        result['stages'].append(info)
        stage_rows[stage.width] = r0
        dump(out / 'calibration.json', result)
    # checkpoint + fresh-process restore + next-step match on the last stage
    last = run.stages[-1]
    st = dict(step=sum(s['warmup_steps'] + s['timed_steps'] for s in result['stages']),
              cursor=dict(stage=len(run.stages) - 1, row=stage_rows[last.width]),
              counters={}, micro={str(s['width']): s['micro_batch'] for s in result['stages']})
    ckdir = Path(m['checkpoint_dir'])
    info = save_checkpoint(ckdir, net, opt, cfg, st, m['manifest_sha256'])
    expected = next_step_probe(net, opt, last, st, m, d)
    del net, opt
    if d.type == 'cuda':
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, '-m', 'train.trainer_v4', 'probe', '--manifest-json', json.dumps(m),
                           '--checkpoint', str(ckdir / info['file'])], capture_output=True, text=True,
                          cwd=str(Path(__file__).resolve().parents[1]))
    fresh_s = time.perf_counter() - t0
    if proc.returncode:
        raise RuntimeError('fresh-process restore failed:\n' + proc.stderr[-4000:])
    observed = json.loads(proc.stdout.strip().splitlines()[-1])
    tol = 0.0 if d.type == 'cpu' else float(m.get('restore_loss_rtol', 2e-3))
    match = (abs(observed['loss'] - expected['loss']) <= tol * max(1.0, abs(expected['loss']))
             and observed['pre_param_digest'] == expected['pre_param_digest']
             and observed['pre_opt_digest'] == expected['pre_opt_digest'])
    result['checkpoint'] = dict(file=info['file'], bytes=info['bytes'], write_s=info['write_s'], sha256=info['sha256'])
    result['restore_probe'] = dict(expected=expected, observed=observed, fresh_process_s=fresh_s, rtol=tol,
                                   loss_match=match, digest_match=observed['digest'] == expected['digest'])
    result['finished_unix'] = time.time()
    dump(out / 'calibration.json', result)
    if not match:
        raise RuntimeError(f'restore probe mismatch: {result["restore_probe"]}')
    log(out, dict(event='calibration_done', stages=[(s['width'], round(s['targets_per_s'])) for s in result['stages']]))
    return result


def opt_digest(opt):
    """Hash of AdamW state: per-parameter step counters and both moments."""
    h = hashlib.sha256()
    sd = opt.state_dict()
    for k in sorted(sd['state']):
        for name in sorted(sd['state'][k]):
            v = sd['state'][k][name]
            h.update(f'{k}/{name}'.encode())
            h.update(memoryview(v.detach().float().cpu().contiguous().numpy()).cast('B') if torch.is_tensor(v) else repr(v).encode())
    return h.hexdigest()


def next_step_probe(net, opt, stage, st, m, d):
    """Exact pre-step digests (masters + AdamW state, must match bit for bit after a
    restore) and the post-step loss / parameter digest."""
    pre = dict(pre_param_digest=param_digest(net), pre_opt_digest=opt_digest(opt))
    micro = st['micro'][str(stage.width)]
    rps = stage.spec['rows_per_step']
    r = train_step(net, opt, stage, st['cursor']['row'], micro, rps // micro, m, d, m.get('lr', 6e-4))
    return dict(pre, loss=r['loss'], digest=param_digest(net), targets=r['targets'])


def probe_main(m, checkpoint):
    d = setup_device(m)
    net, opt, payload = restore(checkpoint, d, m)
    net.dense_attention_max_t = int(m.get('dense_attention_max_t', 8192 if d.type == 'cuda' else 0))
    restore_rng(payload['rng'])
    st = payload['state']
    sp = m['stages'][st['cursor']['stage']]
    stage = PackedStage(sp['packed'], sp.get('width'), verify_hashes=False)
    stage.spec = sp
    print(json.dumps(next_step_probe(net, opt, stage, st, m, d)))


def verify_light(latest_json, directory):
    """Off-VM check of pulled masters/packed files named in latest.json: hashes, strict
    load into Decoder / load_packed, and agreement of the two on a probe."""
    from safetensors.torch import load_file
    from kenchi2.model_torch import Decoder, load_packed
    info = json.loads(Path(latest_json).read_text())
    directory = Path(directory)
    rep = dict(step=info['step'])
    have_m = (directory / info['masters_file']).exists()
    have_p = (directory / info['packed_file']).exists()
    ids = torch.tensor([[BOS, 20, 31, 47, 58, 69, EOS]])
    lp_m = lp_p = None
    if have_m:
        f = directory / info['masters_file']
        if sha256(f) != info['masters_sha256']:
            raise ValueError('masters sha256 mismatch')
        net = Decoder(info['config'])
        net.load_state_dict(load_file(str(f)), strict=True)
        if param_digest(net) != info['param_digest']:
            raise ValueError('masters param digest mismatch')
        with torch.no_grad():
            lp_m = net.eval()(ids)
        rep['masters'] = 'ok'
    if have_p:
        f = directory / info['packed_file']
        if sha256(f) != info['packed_sha256']:
            raise ValueError('packed sha256 mismatch')
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            packed_dir_from(f, info['config'], tmp)
            with torch.no_grad():
                lp_p = load_packed(tmp)(ids)
        rep['packed'] = 'ok'
    if lp_m is not None and lp_p is not None:
        rep['masters_vs_packed_max_abs'] = float((lp_m - lp_p).abs().max())
        if rep['masters_vs_packed_max_abs'] > 0.5:  # integrity is the SHA-256 and param digest above; cross-device (GPU export vs CPU re-quantization) flips a few 4-bit ties; a wrong file differs by >0.1
            raise ValueError('packed export disagrees with masters')
    if not (have_m or have_p):
        raise FileNotFoundError('neither masters nor packed file present')
    return rep


# --------------------------------------------------------------------------- export

def export(checkpoint, out, tokenizer=None):
    """Checkpoint -> packed W4 directory (config.json + model.safetensors [+ tokenizer.model]).
    Loads with kenchi2.model_torch.load_packed, kenchi2-hf (trust_remote_code) and run_mlx."""
    from kenchi2.model_torch import export_packed, load_packed
    net, _, payload = restore(checkpoint)
    out = Path(out)
    export_packed(net.eval(), out)
    if tokenizer:
        import shutil
        shutil.copyfile(tokenizer, out / 'tokenizer.model')
    reload = load_packed(out)
    ids = torch.tensor([[BOS, 20, 31, 47, 58, 69, EOS]])
    with torch.no_grad():
        err = float((net(ids) - reload(ids)).abs().max())
    report = dict(source=str(checkpoint), step=payload['state']['step'], packed_bytes=(out / 'model.safetensors').stat().st_size,
                  packed_sha256=sha256(out / 'model.safetensors'), max_abs_logprob_diff_vs_master=err)
    dump(out / 'export-report.json', report)
    return report


# --------------------------------------------------------------------------- synthetic data

def synthesize(out, rows, width, seed=0, mean_doc=600, mask_fraction=0.0, utilization=0.97):
    """Synthetic packed stage (random Zipf tokens, real document/padding layout) for
    calibration and rehearsal only. Contains no text from any source."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    data = np.full((rows, width), PAD, dtype='<u2')
    mask = np.ones((rows, width), dtype=bool)
    for r in range(rows):
        pos = 0
        limit = int(width * utilization)
        while pos < limit - 4:
            n = int(min(limit - pos, max(4, rng.exponential(mean_doc))))
            body = np.minimum(14 + rng.zipf(1.2, n - 2), VOCAB - 1)
            data[r, pos:pos + n] = np.concatenate(([BOS], body, [EOS]))
            pos += n
        if mask_fraction:
            mask[r] = rng.random(width) >= mask_fraction
    shard = out / 'train.scrambled.u16'
    data.tofile(shard)
    meta = dict(width=width, rows=rows, synthetic=True, seed=seed, sha256={'train.scrambled.u16': sha256(shard)})
    if mask_fraction:
        mp = out / 'train.lossmask.u8'
        np.packbits(mask.reshape(-1), bitorder='little').tofile(mp)
        meta['loss_mask'] = mp.name
        meta['sha256'][mp.name] = sha256(mp)
    dump(out / 'metrics.json', meta)
    return meta


# --------------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('calibrate', 'pretrain'):
        p = sub.add_parser(name)
        p.add_argument('--manifest', required=True)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--stop-at', type=float, help='unix time; stop with a checkpoint before it')
        p.add_argument('--stop-after-step', type=int, help='checkpoint and exit at this global step')
    p = sub.add_parser('probe')
    p.add_argument('--manifest-json', required=True)
    p.add_argument('--checkpoint', required=True)
    p = sub.add_parser('verify')
    p.add_argument('checkpoint')
    p.add_argument('--sha256')
    p = sub.add_parser('mask-stats')
    p.add_argument('dir')
    p.add_argument('--rows', type=int, default=20000)
    p = sub.add_parser('verify-light')
    p.add_argument('latest_json')
    p.add_argument('--dir', required=True)
    p = sub.add_parser('packed-dir')
    p.add_argument('latest_json')
    p.add_argument('--packed', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tokenizer')
    p = sub.add_parser('export')
    p.add_argument('checkpoint')
    p.add_argument('--out', required=True)
    p.add_argument('--tokenizer')
    p = sub.add_parser('synth')
    p.add_argument('--out', required=True)
    p.add_argument('--rows', type=int, required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mask-fraction', type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.cmd == 'synth':
        print(json.dumps(synthesize(a.out, a.rows, a.width, a.seed, mask_fraction=a.mask_fraction)))
    elif a.cmd == 'probe':
        probe_main(json.loads(a.manifest_json), a.checkpoint)
    elif a.cmd == 'verify':
        print(json.dumps(verify_checkpoint(a.checkpoint, a.sha256), indent=2))
    elif a.cmd == 'mask-stats':
        print(json.dumps(PackedStage(a.dir, verify_hashes=False).mask_stats(sample_rows=a.rows)))
    elif a.cmd == 'verify-light':
        print(json.dumps(verify_light(a.latest_json, a.dir), indent=2))
    elif a.cmd == 'packed-dir':
        d = packed_dir_from(a.packed, json.loads(Path(a.latest_json).read_text())['config'], a.out)
        if a.tokenizer:
            import shutil
            shutil.copyfile(a.tokenizer, d / 'tokenizer.model')
        print(d)
    elif a.cmd == 'export':
        print(json.dumps(export(a.checkpoint, a.out, a.tokenizer), indent=2))
    else:
        m = load_manifest(a.manifest)
        if a.cmd == 'calibrate':
            calibrate(m)
        else:
            pretrain(m, resume=a.resume, stop_at=a.stop_at or m.get('stop_at_unix'), stop_after_step=a.stop_after_step)


def dispatch(argv, cmd):
    """Programmatic entry point: dispatch(argv, "pretrain") runs the CLI command with argv."""
    main([cmd] + list(argv))


if __name__ == '__main__':
    main()
