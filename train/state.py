"""Local training state. Snapshots contain FP32 masters, never the packed inference copy."""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import tempfile

import numpy as np
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    alg, keys, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(alg, keys.tolist(), pos, gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(s):
    random.setstate(s['python'])
    alg, keys, pos, gauss, cached = s['numpy']
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(s['torch'])
    if s['cuda']:
        torch.cuda.set_rng_state_all(s['cuda'])


def save(path, model, optimizer, *, recipe, cursor, counters):
    """Sync and replace in the destination directory; keep last good snapshot on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format=1, recipe=recipe, cursor=cursor, counters=dict(counters),
                   model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state())
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.snapshot-', delete=False) as f:
        tmp = f.name
        try:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(tmp)
            raise
    try:
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load(path, model, optimizer=None, *, recipe=None):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data.get('format') != 1 or (recipe is not None and data['recipe'] != recipe):
        raise ValueError('Checkpoint format, data, tokenizer, model or training recipe mismatch')
    model.load_state_dict(data['model'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(data['optimizer'])
        restore_rng(data['rng'])
    return data['cursor'], data['counters']


@contextlib.contextmanager
def stop_on_signal():
    """SIGTERM/SIGINT finish this bounded step then exit; second signal aborts."""
    seen = []
    def handler(sig, frame):
        if seen:
            raise KeyboardInterrupt
        seen.append(sig)
    old = {s: signal.signal(s, handler) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield seen
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)


def local_manifest(path, stage):
    """Deliberately NOT a paid launcher. No implicit fallback from a locked production manifest."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get('phase') != 'local_smoke' or manifest.get('device', 'cpu') != 'cpu' or manifest['stage'] != stage:
        raise ValueError('Phase 0 runner requires phase=local_smoke, device=cpu and matching stage')
    cfg = manifest['model']; limits = {'width':128, 'vocab':16384, 'context':2048,
                                      'pre':2, 'core':4, 'coda':2, 'loops':2}
    if any(not isinstance(cfg.get(k), int) or not 0 <= cfg[k] <= cap for k,cap in limits.items()):
        raise ValueError('Unsafe local smoke model size')
    if not 1 <= cfg.get('hidden', 4*cfg['width']) <= 512 or not 1 <= cfg.get('heads', 0) <= 16:
        raise ValueError('Unsafe hidden/head size')
    if not 1 <= manifest['steps'] <= 32 or not 1 <= manifest.get('batch_size',1) <= 8:
        raise ValueError('Unsafe local smoke step or batch cap')
    multiplicity=manifest.get('batch_size',1)
    if stage=='rl':
        multiplicity=manifest.get('group_size',4)*manifest.get('max_turns',3)
    if multiplicity*cfg['context']*cfg['vocab']>20_000_000:
        raise ValueError('Local smoke forward/replay exceeds 20M logits safety cap')
    return manifest


def initialize(m, recipe, stage):
    from kenchi2 import model_torch,packing
    from kenchi2.model_torch import Decoder
    paths=[Path(__file__),Path(__file__).with_name(stage+'_run.py'),Path(model_torch.__file__),Path(packing.__file__)]
    if stage in ('sft','rl'):
        from kenchi2 import codec
        paths.extend([Path(codec.__file__),Path(__file__).with_name('pretrain_run.py')])
    recipe['implementation_sha256']={p.name:sha256(p) for p in paths}
    recipe['torch_version']=str(torch.__version__)
    seed_all(m['seed']); torch.set_num_threads(min(2, torch.get_num_threads()))
    model = Decoder(m['model']); opt = torch.optim.AdamW(model.parameters(), lr=m.get('lr', 0.0003))
    recipe.update(stage=stage, model=m['model'], seed=m['seed'], lr=m.get('lr', 0.0003),
                  batch_size=m.get('batch_size',1), tokenizer_sha256=sha256(m['tokenizer']))
    if m.get('init'):
        if Path(m['init']).resolve()==Path(m['checkpoint']).resolve():
            raise ValueError('Stage checkpoint may not overwrite initialization checkpoint')
        recipe['init_sha256'] = sha256(m['init'])
        init = torch.load(m['init'], map_location='cpu', weights_only=True)
        if init['recipe']['model']!=m['model'] or init['recipe']['tokenizer_sha256']!=recipe['tokenizer_sha256']:
            raise ValueError('Stage initialization configuration/tokenizer mismatch')
        if stage=='rl' and init['recipe']['stage']!='sft':
            raise ValueError('RL must start from SFT')
        model.load_state_dict(init['model'], strict=True)
    if stage=='rl' and not m.get('init'):
        raise ValueError('RL requires a frozen SFT reference checkpoint')
    return model, opt


def start_cursor(m, model, opt, recipe):
    if m.get('resume'):
        return load(m['checkpoint'], model, opt, recipe=recipe)
    if Path(m['checkpoint']).exists():
        raise FileExistsError('Checkpoint exists: set resume=true or choose a new output')
    return 0, {}


def local_codec(path):
    # Require an already-frozen artifact. The renderer must not train/create a
    # fallback tokenizer implicitly on a misspelled path during an experiment.
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    from kenchi2.codec import Codec
    return Codec(str(path))
