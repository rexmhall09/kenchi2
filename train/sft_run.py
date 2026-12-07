"""Kenchi 2 SFT: assistant-target-only fine-tuning of a pretraining checkpoint.

    python -m train.sft_run --data ENC/train --tokenizer TOK/tokenizer.model \
        --init BASE --out RUN [--device auto] [--time-budget-min 150] [--epochs 2]

--init accepts
  * a pretraining master `state.pt` (train.state format: {'model': state_dict, 'recipe': {'model': cfg}})
    -- the base's FP32 masters, preferred;
  * a packed bundle directory (config.json + model.safetensors), dequantized to FP32 masters
    (works for intermediate exported checkpoints);
  * `scratch:<json config>` for rehearsals only.
Data is the output of train.sft_encode (tokens.u16 / mask.u8 / index.i64). Episodes are
packed into rows of --pack-width with segment ids (attention, positions and the pointer
prior are reset per episode); episodes longer than the width get a row of their own.
Loss = summed NLL over supervised (assistant target) tokens / number of supervised
tokens in the optimizer step. Only supervised positions are projected (active_rows), so
the [rows, vocab] output is never materialized for prompt tokens.

The step count is planned from --epochs and, when --time-budget-min is set, from the
measured step time after --calib-steps (cosine schedule fixed at that point and stored).
Checkpoints: RUN/state.pt (train.state format, FP32 masters + AdamW + cursor), atomic,
every --save-every-min and at the end; --sync-cmd runs after each save with {path} and
{sha} substituted (for example to copy the checkpoint elsewhere). Export: RUN/packed/
(W4 packed, tokenizer, config with kenchi_reasoning_format=short-trace-v1) plus a
packed-vs-master parity probe in RUN/export-report.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # cummax in segment positions
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kenchi2.model_torch import Decoder, Matrix, export_packed, load_packed  # noqa: E402
from train import state  # noqa: E402


def log(path, **kw):
    kw['t'] = round(time.time(), 3)
    line = json.dumps(kw)
    print(line, flush=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


# ------------------------------------------------------------------ data

class Encoded:
    def __init__(self, d):
        d = Path(d)
        self.dir = d
        self.tokens = np.memmap(d / 'tokens.u16', dtype='<u2', mode='r')
        self.mask = np.memmap(d / 'mask.u8', dtype='u1', mode='r')
        self.index = np.fromfile(d / 'index.i64', dtype='<i8').reshape(-1, 2)
        self.summary = json.loads((d / 'encode.json').read_text())

    def __len__(self):
        return len(self.index)

    def get(self, i):
        o, n = self.index[i]
        return self.tokens[o:o + n].astype(np.int64), self.mask[o:o + n].astype(bool)


def elastic_buckets(directory):
    """Read and validate the same contract during local preflight and VM training."""
    root = Path(directory)
    summary = json.loads((root / 'encode.json').read_text())
    widths = (2048, 8192, 16384, 32768)
    shares = json.loads((root / 'buckets.json').read_text())['shares']
    weights = [float(shares[str(w)]) for w in widths]
    if min(weights) <= 0 or not math.isclose(sum(weights), 1.0):
        raise ValueError('elastic shares must be positive and sum to one')
    required = {'episodes','tokens','supervised','max_len','tokenizer_sha256','episodes_sha256'}
    if required.difference(summary) or summary['max_len'] != max(widths):
        raise ValueError('incomplete elastic encode.json or wrong maximum width')
    buckets = {}
    for width in widths:
        data = Encoded(root / f'w{width}')
        info = data.summary
        if (required.difference(info) or info['max_len'] != width
                or info['tokenizer_sha256'] != summary['tokenizer_sha256']):
            raise ValueError(f'invalid manifest for w{width}')
        starts, lengths = data.index.T
        if (not len(data) or len(data) != info['episodes'] or min(lengths) < 1
                or max(lengths) > width or starts[0] != 0
                or not np.array_equal(starts[1:], starts[:-1]+lengths[:-1])
                or starts[-1]+lengths[-1] != len(data.tokens)
                or len(data.tokens) != len(data.mask) or len(data.tokens) != info['tokens']):
            raise ValueError(f'truncated or inconsistent training files for w{width}')
        buckets[width] = data
    for key in ('tokens','episodes','supervised'):
        if summary[key] != sum(d.summary[key] for d in buckets.values()):
            raise ValueError(f'elastic root {key} does not match bucket totals')
    return summary, buckets, weights


ELASTIC_CAPS = {2048: 10, 8192: 6, 16384: 4, 32768: 3}
ELASTIC_WEIGHTS = {1: 10, 2: 35, 3: 18, 4: 12, 6: 10, 8: 8, 10: 7}
ELASTIC_DEPTHS = tuple(ELASTIC_WEIGHTS)


def probe_index(directory):
    """Choose the longest supervised example using metadata only."""
    directory = Path(directory)
    if (directory / "probe.json").is_file():
        return json.loads((directory / "probe.json").read_text())["index"]
    best = None
    with (directory / "meta.jsonl").open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            rank = (row.get("tokens", 0), row.get("supervised", 0))
            if rank[1] > 0 and (best is None or rank > best[0]):
                best = rank, index
    if best is None:
        raise ValueError(f"no supervised probe example in {directory}")
    return best[1]


def reduce_capacity(caps, micro_rows, width, failed_depth):
    lower = [d for d in ELASTIC_DEPTHS if d < min(caps[width], failed_depth)]
    if lower:
        caps[width] = lower[-1]
    elif micro_rows[width] > 1:
        caps[width] = 1
        micro_rows[width] = max(1, micro_rows[width] // 2)
    else:
        caps[width] = 0  # exclude an irreducible bucket


def preflight_workers(argv, out, logf, micro_rows):
    """A stuck CUDA kernel can only be timed out safely from another process."""
    started = time.monotonic()
    caps = dict.fromkeys(ELASTIC_CAPS, 0)
    for index, width in enumerate(caps):
        report = out / f"preflight-w{width}.json"
        report.unlink(missing_ok=True)
        seconds = max(0, 120 - (time.monotonic() - started)) / (len(caps) - index)
        command = [
            sys.executable,
            "-m",
            "train.sft_run",
            *argv,
            "--probe-width",
            str(width),
        ]
        try:
            subprocess.run(command, check=True, timeout=seconds)
        except subprocess.TimeoutExpired:
            log(
                logf,
                event="preflight_timeout",
                width=width,
                seconds=round(seconds, 2),
                cap=0,
            )
            continue
        result = json.loads(report.read_text())
        caps[width], micro_rows[width] = result["cap"], result["micro_rows"]
    log(
        logf,
        event="preflight_complete",
        caps=caps,
        micro_rows=micro_rows,
        seconds=round(time.monotonic() - started, 3),
    )
    return caps


def guarded_update(update, recover, cuda):
    try:
        return update()
    except torch.cuda.OutOfMemoryError:
        if not cuda:
            raise
    # Release the traceback and its activations before emptying the allocator cache.
    recover()
    return {"oom": True}


def atomic_cuda_step(opt):
    """AdamW can allocate or fail after modifying a prefix of its parameters."""
    params = [
        p for group in opt.param_groups for p in group["params"] if p.grad is not None
    ]
    backup = [
        (
            p.detach().to("cpu", copy=True),
            {
                k: v.detach().to("cpu", copy=True)
                for k, v in opt.state.get(p, {}).items()
            },
        )
        for p in params
    ]
    try:
        opt.step()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        with torch.no_grad():
            for p, (old, states) in zip(params, backup):
                p.copy_(old)
                if states:
                    for key, value in states.items():
                        opt.state[p][key].copy_(value)
                else:
                    opt.state.pop(p, None)
        raise


def pack_rows(data, order, width):
    """Greedy first-fit in the given order; returns list of rows = lists of episode ids."""
    rows, cur, used = [], [], 0
    for i in order:
        n = int(data.index[i, 1])
        if n > width:
            rows.append([i])
            continue
        if used + n > width:
            rows.append(cur)
            cur, used = [], 0
        cur.append(i)
        used += n
    if cur:
        rows.append(cur)
    return rows


def row_tensors(data, row, width, pad):
    ids, seg, sup = [], [], []
    for s, i in enumerate(row):
        t, m = data.get(i)
        ids.append(t); sup.append(m); seg.append(np.full(len(t), s))
    ids, sup, seg = np.concatenate(ids), np.concatenate(sup), np.concatenate(seg)
    w = max(width, len(ids))
    x = np.full(w, pad, dtype=np.int64); x[:len(ids)] = ids
    sg = np.full(w, -1, dtype=np.int64); sg[:len(ids)] = seg
    # target at position t is token t+1; supervised iff token t+1 is a supervised token of the same episode
    lab = np.full(w, -100, dtype=np.int64)
    ok = sup[1:] & (seg[1:] == seg[:-1])
    lab[:len(ids) - 1] = np.where(ok, ids[1:], -100)
    return x, sg, lab


def steps_for(data, order, width, tokens_per_step):
    rows = pack_rows(data, order, width)
    steps, cur, cur_tok = [], [], 0
    for r in rows:
        w = max(width, sum(int(data.index[i, 1]) for i in r))
        cur.append(r); cur_tok += w
        if cur_tok >= tokens_per_step:
            steps.append(cur); cur, cur_tok = [], 0
    if cur:
        steps.append(cur)
    return steps


# ------------------------------------------------------------------ model init

def masters_config(p):
    """Config for an FP32 masters .safetensors: its metadata (sft_run), else a sidecar
    <stem>.config.json, else latest.json / config.json next to it (trainer_v4 + pull-latest)."""
    from safetensors import safe_open
    p = Path(p)
    with safe_open(str(p), 'pt') as f:
        meta = f.metadata() or {}
    if 'config' in meta:
        return json.loads(meta['config'])
    for side in (p.with_suffix('.config.json'), p.parent / 'latest.json', p.parent / 'config.json', p.parent / 'model' / 'config.json'):
        if side.exists():
            d = json.loads(side.read_text())
            d = d.get('config', d)
            if 'width' in d and 'vocab' in d:
                return {k: d[k] for k in ('vocab', 'width', 'heads', 'kv_heads', 'hidden', 'rope_theta', 'pre', 'core', 'coda',
                                          'loops', 'context', 'kenchi_copy_head') if k in d}
    raise ValueError(f'no model config found for {p} (metadata, sidecar, latest.json or config.json)')


def load_init(spec, device):
    if spec.startswith('scratch:'):
        cfg = json.loads(spec[len('scratch:'):])
        state.seed_all(cfg.pop('seed', 1234))
        return Decoder(cfg), dict(kind='scratch', cfg=cfg)
    p = Path(spec).expanduser()
    if p.is_dir():
        packed = load_packed(p)
        net = Decoder(dict(packed.cfg))
        sd = {}
        for name, mod in packed.named_modules():
            if isinstance(mod, Matrix):
                sd[name + '.weight'] = mod.table().detach().float()
        for k, v in packed.state_dict().items():
            if not (k.endswith('.q') or k.endswith('.scales') or k.endswith('.biases')):
                sd[k] = v.float()
        net.load_state_dict(sd, strict=True)
        return net, dict(kind='packed', path=str(p), sha256=state.sha256(p / 'model.safetensors'))
    if p.suffix == '.safetensors':   # FP32 masters written by sft_run (masters-step-N.safetensors)
        from safetensors import safe_open
        from safetensors.torch import load_file
        cfg = masters_config(p)
        net = Decoder(dict(cfg))
        net.load_state_dict(load_file(str(p)), strict=True)
        return net, dict(kind='masters', path=str(p), sha256=state.sha256(p))
    ws = torch.load(p, map_location='cpu', weights_only=True)
    cfg = ws.get('config') or (ws.get('recipe') or {}).get('model') or ws.get('cfg')  # v4 | train.state | other
    if cfg is None:
        raise ValueError('state.pt has no recipe.model config')
    net = Decoder(dict(cfg))
    net.load_state_dict(ws['model'], strict=True)
    st = ws.get('state') or ws.get('counters') or {}
    return net, dict(kind='master', path=str(p), sha256=state.sha256(p), format=ws.get('format'),
                     recipe_stage=(ws.get('recipe') or {}).get('stage'), steps=st.get('step', st.get('steps')))


# ------------------------------------------------------------------ export

@torch.no_grad()
def export(net, out_dir, tokenizer, extra_cfg, report_path):
    net = net.float().cpu().eval()
    tmp = Path(str(out_dir) + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    export_packed(net, tmp)
    shutil.copyfile(tokenizer, tmp / 'tokenizer.model')
    cfg = json.loads((tmp / 'config.json').read_text())
    cfg.update(extra_cfg)
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    gen = dict(bos_token_id=1, eos_token_id=2, pad_token_id=3, do_sample=False,
               suppress_tokens=extra_cfg.get('kenchi_suppress_token_ids', []))
    (tmp / 'generation_config.json').write_text(json.dumps(gen, indent=2) + '\n')
    re = load_packed(tmp)
    ids = torch.tensor([[1, 8, 20, 31, 47, 9, 2, 6, 12, 60, 13, 75]], dtype=torch.long)
    ids = ids.clamp(max=net.cfg['vocab'] - 1)
    a, b = net(ids), re(ids)
    err = float((a - b).abs().max())
    match = bool(torch.equal(a.argmax(-1), b.argmax(-1)))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)
    rep = dict(packed_dir=str(out_dir), packed_sha256=state.sha256(out_dir / 'model.safetensors'),
               packed_bytes=(out_dir / 'model.safetensors').stat().st_size, parity_max_abs_logp_err=err,
               parity_argmax_match=match, params=sum(p.numel() for p in net.parameters()))
    Path(report_path).write_text(json.dumps(rep, indent=2) + '\n')
    return rep


# ------------------------------------------------------------------ training

def selftest(spec, width, device):
    """One packed forward/backward at the base's real config and the chosen pack width:
    two segments, active supervised rows, pointer loss. Run before paying for training."""
    net, info = load_init(spec, device)
    net = net.to(device).train()
    if device.type == 'cuda':
        net.dense_attention_max_t, net.pointer_chunk = 8192, 512
    if width > net.cfg['context']:
        raise SystemExit(f"pack width {width} > model context {net.cfg['context']}")
    g = torch.Generator().manual_seed(0)
    x = torch.randint(538, net.cfg['vocab'], (1, width), generator=g)
    x[0, 0] = 1; x[0, width // 2] = 1
    seg = torch.zeros(1, width, dtype=torch.long); seg[0, width // 2:] = 1
    rows = torch.tensor([[width // 2 - 9 + i for i in range(8)] + [width - 9 + i for i in range(8)]])
    y = x[0, rows[0] + 1][None]
    t0 = time.time()
    ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    with ctx:
        out = net(x.to(device), segment_ids=seg.to(device), active_rows=rows.to(device))
    loss = F.nll_loss(out.float().flatten(0, 1), y.to(device).flatten()) if net.pointer else F.cross_entropy(out.float().flatten(0, 1), y.to(device).flatten())
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1e9))
    res = dict(selftest='ok', init=info.get('kind'), width=width, context=net.cfg['context'], loss=round(float(loss), 4),
               grad_norm=round(gn, 4), finite=math.isfinite(gn) and math.isfinite(float(loss)), seconds=round(time.time() - t0, 2),
               params=sum(p.numel() for p in net.parameters()))
    if not res['finite']:
        raise SystemExit(f'selftest nonfinite: {res}')
    print(json.dumps(res), flush=True)
    return res


def apply_kernels(net, a, dev):
    """Numerically equivalent execution settings, as train.trainer_v4.apply_kernels: one fused
    dense segment-causal SDPA per layer for rows <= dense_attention_max_t (CUDA default 8192,
    measured ~3x the 128-row tiled path) and 512-row pointer chunks on CUDA."""
    net.dense_attention_max_t = a.dense_attention_max_t if a.dense_attention_max_t >= 0 else (8192 if dev == 'cuda' else 0)
    net.pointer_chunk = a.pointer_chunk if a.pointer_chunk > 0 else (512 if dev == 'cuda' else 128)


def lr_at(step, total, warmup, peak, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * p))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=None)
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--time-budget-min', type=float, default=0, help='wall budget for training steps (excl. export)')
    ap.add_argument('--calib-steps', type=int, default=12)
    ap.add_argument('--probe-width',type=int,choices=ELASTIC_CAPS,help=argparse.SUPPRESS)
    ap.add_argument('--elastic-smoke-widths',help='one-row local probe updates at depths 1, 2, 3 and width cap; comma-separated widths')
    ap.add_argument('--elastic', action='store_true', help='sample context width and core depth per update')
    ap.add_argument('--elastic-weights', help='JSON {depth: weight} overriding the depth sampling weights (same depths)')
    ap.add_argument('--pack-width', type=int, default=2048, help='<= the context the BASE WAS TRAINED AT (2048 for the Dec-1 base)')
    ap.add_argument('--tokens-per-step', type=int, default=131072)
    ap.add_argument('--micro-tokens', type=int, default=16384)
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--min-lr-ratio', type=float, default=0.1)
    ap.add_argument('--warmup-frac', type=float, default=0.03)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=20261201)
    ap.add_argument('--save-every-min', type=float, default=20)
    ap.add_argument('--snapshot-at', default='', help='comma list of step fractions to export extra packed snapshots, e.g. 0.25,0.5')
    ap.add_argument('--sync-cmd', default='', help='shell command run after each save; {path} {sha} substituted')
    ap.add_argument('--suppress-ids', default='', help='JSON file with a list of token ids to record as banned at decode')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--stop-file', default='', help='unix time in this file = stop, save and export (vm_launch STOP_AT)')
    ap.add_argument('--dense-attention-max-t', type=int, default=-1, help='-1 = auto (8192 on CUDA, 0 = tiled elsewhere)')
    ap.add_argument('--pointer-chunk', type=int, default=0, help='0 = auto (512 on CUDA, 128 elsewhere)')
    ap.add_argument('--selftest', action='store_true', help='one packed forward/backward at --init config and --pack-width, then exit')
    a = ap.parse_args(argv)
    if a.elastic_weights:
        # JSON {"depth": weight} or the quote-free form 1:8,2:50,... (safe inside a shell job string)
        ew = (json.loads(a.elastic_weights) if a.elastic_weights.lstrip().startswith('{')
              else dict(p.split(':') for p in a.elastic_weights.split(',')))
        unknown = [k for k in ew if int(k) not in ELASTIC_WEIGHTS]
        if unknown:
            ap.error(f'--elastic-weights: unknown depths {unknown}')
        ELASTIC_WEIGHTS.update({int(k): float(v) for k, v in ew.items()})
    if a.elastic_smoke_widths and (not a.elastic or a.device != 'cpu' or a.resume):
        ap.error('--elastic-smoke-widths requires --elastic --device cpu and a fresh output')
    if a.selftest:
        dev = a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
        selftest(a.init, a.pack_width, torch.device(dev))
        return 0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = out / 'train-log.jsonl'
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device
    if dev == 'auto':
        dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(dev)
    if dev == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True

    if a.elastic:
        summary, buckets, weights = elastic_buckets(a.data)
        widths = tuple(buckets)
        data = buckets[2048]
    else:
        data = Encoded(a.data)
        summary = data.summary
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    if data.summary['tokenizer_sha256'] != state.sha256(a.tokenizer):
        raise ValueError('encoded data was tokenized with a different tokenizer; re-run train.sft_encode')
    caps = dict(ELASTIC_CAPS)
    micro_rows = {w:max(1,min(a.micro_tokens,a.tokens_per_step)//w) for w in caps}
    if a.elastic and dev == 'cuda' and not a.probe_width:
        caps = preflight_workers(sys.argv[1:] if argv is None else argv,out,logf,micro_rows)
    net, init_info = load_init(a.init, device)
    if net.cfg['vocab'] != len(sp):
        raise ValueError(f"model vocab {net.cfg['vocab']} != tokenizer {len(sp)}")
    if summary['max_len'] > net.cfg['context']:
        raise ValueError('encoded max_len exceeds model context')
    if a.elastic and not any(caps.values()):
        device = torch.device('cpu')  # all probes failed: save the incoming masters
    try:
        net = net.to(device).train()
    except torch.cuda.OutOfMemoryError:
        if not a.elastic or a.probe_width:
            raise
        caps = dict.fromkeys(caps,0)
        net = net.cpu().train()
        device = torch.device('cpu')
        log(logf,event='elastic_startup_oom',action='save incoming masters')
    apply_kernels(net, a, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95))
    pad = sp.pad_id()

    recipe = dict(stage='sft', init=init_info, model=net.cfg, data=str(Path(a.data).resolve()),
                  data_episodes_sha256=summary['episodes_sha256'], tokenizer_sha256=data.summary['tokenizer_sha256'],
                  pack_width=a.pack_width, tokens_per_step=a.tokens_per_step, lr=a.lr, min_lr_ratio=a.min_lr_ratio,
                  warmup_frac=a.warmup_frac, weight_decay=a.weight_decay, epochs=a.epochs, seed=a.seed, device=dev)
    if a.elastic:
        recipe.update(stage='elastic',width_shares=dict(zip(widths,weights)),
                      bucket_sha256={w:d.summary['episodes_sha256'] for w,d in buckets.items()})
    ckdir = out / 'checkpoints' 
    ckdir.mkdir(exist_ok=True)
    latest_json = ckdir / 'latest.json'
    ck = Path(json.loads(latest_json.read_text())['full']) if latest_json.exists() else None
    counters = dict(steps=0, epoch=0, epoch_step=0, supervised=0, tokens=0, total_steps=0, warmup=0)
    if a.resume and ck is not None and ck.exists():
        cursor, counters = state.load(ck, net, opt, recipe=recipe if a.elastic else None)
        log(logf, event='resumed', **{k: counters[k] for k in ('steps', 'epoch', 'epoch_step', 'total_steps')})
    elif ck is not None:
        raise FileExistsError(f'{ck} exists; pass --resume')


    def epoch_plan(ep):
        rng = random.Random(a.seed + ep)
        if a.elastic_smoke_widths:
            result = []
            for w in map(int,a.elastic_smoke_widths.split(',')):
                index = probe_index(buckets[w].dir)
                depths = tuple(dict.fromkeys((1,2,3,ELASTIC_CAPS[w])))
                if buckets[w].index[index,1] > 2048:
                    # One genuine long backward per CPU bucket; depth coverage also comes from 2K.
                    depths = (3,) if w == 8192 else (1,)
                for depth in depths:
                    result.append((w,depth,[[index]]))
            return result
        if a.elastic:
            pools = {}
            for w,d in buckets.items():
                ids = list(range(len(d)))
                rng.shuffle(ids)
                pools[w] = pack_rows(d, ids, w)
            offsets = dict.fromkeys(widths, 0)
            result = []
            for _ in range(max(1,math.ceil(summary['tokens']/a.tokens_per_step))):
                w = rng.choices(widths,weights)[0]
                cap = ELASTIC_CAPS[w]
                depths = [n for n in ELASTIC_DEPTHS if n <= cap]
                depth = rng.choices(depths,[ELASTIC_WEIGHTS[n] for n in depths])[0]
                rows = []
                for _ in range(max(1,a.tokens_per_step//w)):
                    if offsets[w] == len(pools[w]):
                        rng.shuffle(pools[w])
                        offsets[w] = 0
                    rows.append(pools[w][offsets[w]])
                    offsets[w] += 1
                result.append((w,depth,rows))
            return result
        order = list(range(len(data)))
        rng.shuffle(order)
        return steps_for(data, order, a.pack_width, a.tokens_per_step)

    plan = [None] if a.probe_width else epoch_plan(counters['epoch'])
    per_epoch = len(plan)
    planned = max(1, int(round(per_epoch * a.epochs)))
    if a.max_steps:
        planned = min(planned, a.max_steps)
    if not counters['total_steps']:
        counters['total_steps'] = planned
        counters['warmup'] = max(5, int(a.warmup_frac * planned))
    log(logf, event='plan', episodes=summary.get('episodes',len(data)), steps_per_epoch=per_epoch, planned_steps=planned,
        supervised_tokens=summary['supervised'], tokens=summary['tokens'], device=dev,
        params=sum(p.numel() for p in net.parameters()), init=init_info)

    autocast = (torch.autocast(device_type='cuda', dtype=torch.bfloat16) if dev == 'cuda' else nullcontext())
    if dev == 'cuda':
        from torch.nn.attention import SDPBackend, sdpa_kernel
        attn_ctx = lambda: sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])  # noqa: E731
    else:
        attn_ctx = nullcontext
    pointer = net.pointer is not None

    def run_step(rows, width=None, depth=None, probe=False):
        """rows: list of episode-id lists for one optimizer step."""
        built = [row_tensors(buckets[width] if width else data, r, width or a.pack_width, pad) for r in rows]
        n_sup = sum(int((lab != -100).sum()) for _, _, lab in built)
        if not n_sup:
            return None
        # group rows of equal width into micro-batches of <= micro_tokens
        by_w = {}
        for x, sg, lab in built:
            by_w.setdefault(len(x), []).append((x, sg, lab))
        opt.zero_grad(set_to_none=True)
        total = 0.0
        forward_tokens = max_forward_width = 0
        for w, items in sorted(by_w.items()):
            per = micro_rows[width] if width else max(1, a.micro_tokens // w)
            for j in range(0, len(items), per):
                if a.elastic and not probe and a.time_budget_min and time.time()-start >= a.time_budget_min*60:
                    opt.zero_grad(set_to_none=True)
                    return {'budget_stop':True}
                chunk = items[j:j + per]
                x = torch.tensor(np.stack([c[0] for c in chunk]), device=device)
                sg = torch.tensor(np.stack([c[1] for c in chunk]), device=device)
                lab = np.stack([c[2] for c in chunk])
                rows_idx = [np.nonzero(l != -100)[0] for l in lab]
                R = max(1, max(len(r) for r in rows_idx))
                act = np.zeros((len(chunk), R), dtype=np.int64)
                y = np.full((len(chunk), R), -100, dtype=np.int64)
                for b, r in enumerate(rows_idx):
                    act[b, :len(r)] = r
                    y[b, :len(r)] = lab[b, r]
                act_t = torch.tensor(act, device=device)
                y_t = torch.tensor(y, device=device)
                if depth and not probe:
                    # Right padding is invisible to every supervised causal query.
                    end = int(act.max()) + 1
                    x, sg = x[:,:end], sg[:,:end]
                forward_tokens += x.numel()
                max_forward_width = max(max_forward_width,x.size(1))
                with attn_ctx():
                    with autocast:
                        outputs = (net(x,segment_ids=sg,active_rows=act_t,loops=depth,elastic_exits=True)
                                   if depth else [net(x,segment_ids=sg,active_rows=act_t)])
                    criterion = F.nll_loss if pointer else F.cross_entropy
                    loss_sum = sum(criterion(out.float().flatten(0,1),y_t.flatten(),ignore_index=-100,
                                             reduction='sum') for out in outputs) / len(outputs)
                    (loss_sum / n_sup).backward()
                total += float(loss_sum.detach())
                del outputs, loss_sum
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not math.isfinite(float(norm)):
            opt.zero_grad(set_to_none=True)
            return dict(skipped=True, n_sup=n_sup)
        if not probe:
            if a.elastic and dev == "cuda":
                atomic_cuda_step(opt)
            else:
                opt.step()
        return dict(loss=total / n_sup, n_sup=n_sup, grad_norm=float(norm),
                    forward_tokens=forward_tokens,max_forward_width=max_forward_width,
                    tokens=sum(len(b[0]) for b in built))

    def attempt(rows, width, depth, probe=False):
        started = time.monotonic()
        def update():
            result = run_step(rows,width,depth,probe)
            if dev == 'cuda':
                torch.cuda.synchronize()
            return result
        def recover():
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            reduce_capacity(caps,micro_rows,width,depth)
            log(logf,event='cuda_oom',width=width,loops=depth,probe=probe,
                next_cap=caps[width],next_micro_rows=micro_rows[width],
                seconds=round(time.monotonic()-started,3),
                peak_gb=torch.cuda.max_memory_allocated()/1e9 if dev == "cuda" else None)
        return guarded_update(update,recover,dev == 'cuda')

    if a.probe_width:
        width = a.probe_width
        index = probe_index(buckets[width].dir)
        if not opt.state:
            for param in net.parameters():
                opt.state[param].update(step=torch.zeros(()),exp_avg=torch.zeros_like(param),
                                        exp_avg_sq=torch.zeros_like(param))
        while caps[width]:
            depth = caps[width]
            count = micro_rows[width]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            log(logf,event="preflight_start",width=width,loops=depth,micro_rows=count,
                real_tokens=int(buckets[width].index[index,1]))
            probe_result = attempt([[index]]*count,width,depth,True)
            opt.zero_grad(set_to_none=True)
            log(logf,event='preflight',width=width,loops=depth,micro_rows=count,
                seconds=round(time.monotonic()-t0,3),peak_gb=torch.cuda.max_memory_allocated()/1e9,
                ok=bool(probe_result and 'loss' in probe_result))
            if probe_result and probe_result.get('oom'):
                continue
            if not probe_result or 'loss' not in probe_result:
                raise ValueError(f'nonfinite or unsupervised preflight for w{width}')
            break
        (out/f'preflight-w{width}.json').write_text(json.dumps(dict(cap=caps[width],micro_rows=micro_rows[width])))
        return 0

    saved_at = {'step': -1}

    def save(tag='periodic'):
        """Full state (masters + AdamW + cursor) stays on this machine for --resume; the
        off-machine artifact named by latest.json is a ~110 MB packed bundle tar
        (chat/eval-ready, and a valid --init), because the full state is large to copy off a rented GPU machine."""
        if saved_at['step'] == counters['steps']:
            return
        t0 = time.time()
        step = counters['steps']
        full = ckdir / f'step-{step:08d}.pt'
        state.save(full, net, opt, recipe=recipe, cursor=dict(epoch=counters['epoch'], epoch_step=counters['epoch_step']), counters=counters)
        from safetensors.torch import save_file
        masters = ckdir / f'masters-step-{step:08d}.safetensors'
        save_file({k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()}, str(masters),
                  metadata={'format': 'kenchi2-sft-masters-v1', 'config': json.dumps(net.cfg)})
        pdir = ckdir / f"packed-step-{counters['steps']:08d}"
        rep = export(net, pdir, a.tokenizer, extra_cfg, pdir.with_name(pdir.name + '.export.json'))
        if tag != 'final' or not a.elastic:
            net.to(device).train()
        path = ckdir / f"packed-step-{counters['steps']:08d}.tar"
        with tarfile.open(path, 'w') as t:
            t.add(pdir, arcname=pdir.name)
        shutil.rmtree(pdir)
        sha = state.sha256(path)
        # Schema of train.vm_launch.Controller (pull by kind): file/sha256 = full state (resume),
        # packed_file = chat/eval-ready packed bundle tar, masters_file = FP32 masters (re-init).
        rec = dict(step=step, file=full.name, sha256=state.sha256(full), bytes=full.stat().st_size, full=str(full),
                   packed_file=path.name, packed_sha256=sha, packed_bytes=path.stat().st_size,
                   packed_weights_sha256=rep['packed_sha256'],
                   masters_file=masters.name, masters_sha256=state.sha256(masters), masters_bytes=masters.stat().st_size,
                   config=net.cfg, cursor=dict(epoch=counters['epoch'], epoch_step=counters['epoch_step']), counters=dict(counters))
        tmp = ckdir / '.latest.tmp'
        tmp.write_text(json.dumps(rec) + '\n')
        os.replace(tmp, latest_json)
        for pat in ('step-*.pt', 'packed-step-*.tar', 'masters-step-*.safetensors'):
            for old in sorted(ckdir.glob(pat))[:-2]:
                old.unlink()
        saved_at['step'] = counters['steps']
        info = dict(event='checkpoint', tag=tag, step=counters['steps'], sha256=sha, bytes=path.stat().st_size,
                    full_bytes=full.stat().st_size, save_s=round(time.time() - t0, 2))
        if a.sync_cmd:
            cmd = a.sync_cmd.format(path=shlex.quote(str(path)), sha=sha)
            for attempt in (1, 2):
                r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1800)
                if r.returncode == 0:
                    break
            info.update(sync_rc=r.returncode, sync_err=r.stderr[-300:])
        log(logf, **info)

    snapshots = sorted({max(1, int(float(f) * counters['total_steps'])) for f in a.snapshot_at.split(',') if f.strip()})
    start = time.time()
    last_save = time.time()
    step_times = []
    suppress = json.loads(Path(a.suppress_ids).read_text()) if a.suppress_ids else []
    extra_cfg = dict(kenchi_reasoning_format='short-trace-v1', kenchi_suppress_token_ids=suppress,
                     kenchi_sft=dict(init=init_info, data_episodes_sha256=summary['episodes_sha256']))
    attempts = oom_steps = 0
    retry_rng = random.Random(a.seed + counters['steps'])
    with state.stop_on_signal() as sig:
        while counters['steps'] < counters['total_steps'] and not sig:
            if a.elastic and (not any(caps.values()) or
                    (a.time_budget_min and time.time()-start >= a.time_budget_min*60)):
                log(logf,event='elastic_stop',caps=caps,oom_steps=oom_steps)
                break
            if counters['epoch_step'] >= len(plan):
                counters['epoch'] += 1
                counters['epoch_step'] = 0
                plan = epoch_plan(counters['epoch'])
            lr = lr_at(counters['steps'], counters['total_steps'], counters['warmup'], a.lr, a.lr * a.min_lr_ratio)
            for g in opt.param_groups:
                g['lr'] = lr
            t0 = time.time()
            entry = plan[counters['epoch_step']]
            if a.elastic:
                if dev == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                width, depth, rows = entry
                if not caps[width]:
                    counters['epoch_step'] += 1
                    # A short epoch can contain only disabled widths. Build a new epoch on exhaustion.
                    continue
                if depth > caps[width]:
                    eligible = [d for d in ELASTIC_DEPTHS if d <= caps[width]]
                    depth = retry_rng.choices(eligible,[ELASTIC_WEIGHTS[n] for n in eligible])[0]
                attempts += 1
                r = attempt(rows,width,depth)
                if r and r.get('budget_stop'):
                    log(logf,event='budget_stop',step=counters['steps'],partial_gradients_discarded=True)
                    break
                if r and r.get('oom'):
                    oom_steps += 1
                    counters['epoch_step'] += 1
                    if oom_steps >= 3 and oom_steps/attempts > 0.03:
                        log(logf,event='oom_stop',attempts=attempts,oom_steps=oom_steps,caps=caps)
                        break
                    continue
            else:
                r = run_step(entry)
            if dev == 'cuda' and not a.elastic:
                torch.cuda.synchronize()
            dt = time.time() - t0
            counters['epoch_step'] += 1
            if r is None or r.get('skipped'):
                log(logf, event='skip', step=counters['steps'], info=r)
                continue
            counters['steps'] += 1
            counters['supervised'] += r['n_sup']
            counters['tokens'] += r['tokens']
            step_times.append(dt)
            row = dict(event='step', step=counters['steps'], total=counters['total_steps'], epoch=counters['epoch'],
                       loss=round(r['loss'], 4), lr=lr, grad_norm=round(r['grad_norm'], 3), sup=r['n_sup'],
                       tok=r['tokens'], step_s=round(dt, 3), tok_per_s=round(r['tokens'] / dt))
            if a.elastic:
                row.update(width=width,loops=depth,forward_tokens=r["forward_tokens"],
                           max_forward_width=r["max_forward_width"])
            if dev == 'cuda':
                row['peak_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if counters['steps'] % 5 == 0 or counters['steps'] <= 3:
                log(logf, **row)
                (out / 'progress.json').write_text(json.dumps(dict(step=counters['steps'], of=counters['total_steps'], loss=row['loss'],
                                                                   targets_per_s=round(r['n_sup'] / dt), tok_per_s=row['tok_per_s'])) + '\n')
            else:
                with open(logf, 'a') as f:
                    f.write(json.dumps(row) + '\n')
            # Fit the schedule to the time budget once, after calibration steps.
            if a.time_budget_min and counters['steps'] == a.calib_steps and not counters.get('budget_fixed'):
                mean = float(np.mean(step_times[2:])) if len(step_times) > 3 else float(np.mean(step_times))
                remaining = a.time_budget_min * 60 - (time.time() - start)
                fit = counters['steps'] + int(remaining / (mean * 1.05))
                counters['total_steps'] = max(counters['steps'] + 1, min(counters['total_steps'], fit))
                counters['warmup'] = min(counters['warmup'], max(5, int(a.warmup_frac * counters['total_steps'])))
                counters['budget_fixed'] = True
                snapshots[:] = sorted({max(1, int(float(f) * counters['total_steps'])) for f in a.snapshot_at.split(',') if f.strip()})
                log(logf, event='budget', mean_step_s=round(mean, 3), total_steps=counters['total_steps'],
                    planned_epochs=round(counters['total_steps'] / per_epoch, 3))
            if counters['steps'] in snapshots:
                sdir = out / f"packed-step{counters['steps']}"
                rep = export(net, sdir, a.tokenizer, extra_cfg, out / f"export-report-step{counters['steps']}.json")
                with tarfile.open(out / f"snapshot-step{counters['steps']}.tar", 'w') as t:   # collect() skips *.safetensors
                    t.add(sdir, arcname=sdir.name)
                net.to(device).train()
                log(logf, event='snapshot', **rep)
            if time.time() - last_save > a.save_every_min * 60:
                save()
                last_save = time.time()
            if a.stop_file and Path(a.stop_file).exists():
                try:
                    stop_at = float(Path(a.stop_file).read_text().split()[0])
                except (ValueError, IndexError):
                    stop_at = None
                if stop_at and time.time() > stop_at:
                    log(logf, event='stop_file', step=counters['steps'], stop_at=stop_at)
                    break
            if a.time_budget_min and time.time() - start > a.time_budget_min * 60 * 1.10:
                log(logf, event='budget_stop', step=counters['steps'])
                break
    save('final')
    rep = export(net, out / 'packed', a.tokenizer, extra_cfg, out / 'export-report.json')
    with tarfile.open(out / 'packed-final.tar', 'w') as t:      # vm_launch collect() skips *.safetensors; tars come back
        t.add(out / 'packed', arcname='packed')
    log(logf, event='exported', **rep, train_wall_s=round(time.time() - start, 1))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except torch.cuda.OutOfMemoryError:
        if '--probe-width' not in sys.argv:
            raise
        width = int(sys.argv[sys.argv.index('--probe-width')+1])
        out = Path(sys.argv[sys.argv.index('--out')+1])
        log(out/'train-log.jsonl',event='preflight_startup_oom',width=width,cap=0,
            peak_gb=torch.cuda.max_memory_allocated()/1e9)
        (out/f'preflight-w{width}.json').write_text(json.dumps(dict(cap=0,micro_rows=1)))
