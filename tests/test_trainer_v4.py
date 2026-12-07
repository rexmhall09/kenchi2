"""Version-4 pretraining backend: loss mask, dense/tiled attention parity, calibration
restore probe, checkpoint/resume parity and export. CPU only, tiny GQA shape."""
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from train import trainer_v4 as T

TINY = dict(width=64, heads=4, kv_heads=2, hidden=128, pre=1, core=1, coda=1, loops=2, context=256)


def manifest(tmp, stages, phase='rehearsal', **kw):
    m = dict(version=4, phase=phase, run_id='t', device='cpu', model=TINY, seed=3, lr=1e-3, lr_warmup_steps=2,
             output=str(tmp / 'out'), stages=stages, checkpoint_minutes=30, log_every=1)
    m.update(kw)
    p = tmp / 'manifest.json'
    p.write_text(json.dumps(m))
    return p


def test_mask_labels_and_loss_match_manual(tmp_path):
    ids = np.array([[1, 20, 21, 22, 2, 1, 30, 31, 2, 3, 3, 3],
                    [1, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 2]], dtype=np.int64)
    mask = np.ones_like(ids, dtype=bool)
    mask[0, 2] = False          # token 21 may not be predicted
    mask[0, 7] = False          # token 31
    mask[1, :] = False          # fully masked row
    x, seg, y = T.make_batch(ids, mask)
    # row 0: targets are 20,22,2,30,2 (21,31 masked; BOS and PAD never targets)
    assert y[0].tolist() == [20, -100, 22, 2, -100, 30, -100, 2, -100, -100, -100, -100]
    assert (y[1] == -100).all()
    # loss over the batch equals manual sum over the 5 valid targets / 5
    torch.manual_seed(0)
    lp = torch.randn(2, 12, T.VOCAB).log_softmax(-1)
    got = F.nll_loss(lp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum') / int((y != -100).sum())
    pos = [(0, 0, 20), (0, 2, 22), (0, 3, 2), (0, 5, 30), (0, 7, 2)]
    manual = -sum(float(lp[b, t, v]) for b, t, v in pos) / 5
    assert math.isclose(float(got), manual, rel_tol=1e-6)


def test_mask_file_roundtrip_and_fully_masked_rows_contribute_zero(tmp_path):
    T.synthesize(tmp_path / 's', rows=4, width=64, seed=1, mean_doc=20, mask_fraction=0.3)
    st = T.PackedStage(tmp_path / 's')
    assert st.mask_bits is not None
    # rebuild a stage where rows 2..3 are fully masked; their loss contribution must be zero
    d = tmp_path / 'm'
    d.mkdir()
    ids = np.asarray(st.ids)
    ids.tofile(d / 'train.scrambled.u16')
    mask = np.ones_like(ids, dtype=bool)
    mask[2:] = False
    np.packbits(mask.reshape(-1), bitorder='little').tofile(d / 'train.lossmask.u8')
    (d / 'metrics.json').write_text(json.dumps(dict(width=64, loss_mask='train.lossmask.u8', sha256={
        'train.scrambled.u16': T.sha256(d / 'train.scrambled.u16'), 'train.lossmask.u8': T.sha256(d / 'train.lossmask.u8')})))
    st2 = T.PackedStage(d)
    assert np.array_equal(st2.mask(0, 4), mask)
    _, _, y = st2.batch(0, 4)
    assert (y[2:] == -100).all() and (y[:2] != -100).any()
    # same train step with or without the masked rows gives the same gradient
    from kenchi2.model_torch import Decoder
    cfg = dict(T.production_config(), **TINY)
    torch.manual_seed(0)
    net = Decoder(cfg)
    m = dict(device='cpu')
    def grads(r1):
        net.zero_grad()
        x, s, y = st2.batch(0, r1)
        n = int((y != -100).sum())
        lp = net(x, segment_ids=s)
        (F.nll_loss(lp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum') / n).backward()
        return [p.grad.clone() for p in net.parameters()]
    g2, g4 = grads(2), grads(4)
    for a, b in zip(g2, g4):
        assert torch.allclose(a, b, atol=1e-6)


def test_no_mask_file_means_all_ones(tmp_path):
    T.synthesize(tmp_path / 's', rows=2, width=64, seed=2, mean_doc=20)
    st = T.PackedStage(tmp_path / 's')
    assert st.mask_bits is None and st.mask(0, 2).all()


def test_hash_mismatch_rejected(tmp_path):
    T.synthesize(tmp_path / 's', rows=2, width=64, seed=2, mean_doc=20)
    with open(tmp_path / 's' / 'train.scrambled.u16', 'r+b') as f:
        f.seek(10)
        f.write(b'\x05\x00')
    with pytest.raises(ValueError, match='SHA-256'):
        T.PackedStage(tmp_path / 's')


def test_dense_attention_matches_tiled():
    from kenchi2.model_torch import Decoder
    cfg = dict(T.production_config(), **TINY)
    torch.manual_seed(0)
    a = Decoder(cfg)
    b = Decoder(cfg)
    b.load_state_dict(a.state_dict())
    b.dense_attention_max_t = 1024
    ids = np.full((2, 200), 3, dtype=np.int64)
    rng = np.random.default_rng(0)
    ids[0, :190] = rng.integers(14, 1000, 190); ids[0, [0, 70, 150]] = 1; ids[0, [69, 149, 189]] = 2
    ids[1, :] = rng.integers(14, 1000, 200); ids[1, 0] = 1; ids[1, 199] = 2
    x, s, y = T.make_batch(ids, np.ones_like(ids, dtype=bool))
    la, lb = a(x, segment_ids=s), b(x, segment_ids=s)
    assert torch.allclose(la, lb, atol=2e-5)
    F.nll_loss(la.flatten(0, 1), y.flatten(), ignore_index=-100).backward()
    F.nll_loss(lb.flatten(0, 1), y.flatten(), ignore_index=-100).backward()
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-5, rtol=1e-4)


def test_calibrate_restore_probe_exact_on_cpu(tmp_path):
    T.synthesize(tmp_path / 'd', rows=40, width=64, seed=5, mean_doc=20, mask_fraction=0.1)
    p = manifest(tmp_path, [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=2, micro_batch=1,
                                 warmup_steps=1, timed_steps=3)], phase='calibration')
    r = T.calibrate(T.load_manifest(p))
    assert r['restore_probe']['loss_match'] and r['restore_probe']['digest_match']
    assert r['stages'][0]['targets_per_s'] > 0
    assert json.loads((tmp_path / 'out' / 'calibration.json').read_text())['restore_probe']['loss_match']


def test_resume_matches_uninterrupted(tmp_path):
    T.synthesize(tmp_path / 'd', rows=24, width=64, seed=6, mean_doc=20, mask_fraction=0.1)
    T.synthesize(tmp_path / 'd2', rows=8, width=128, seed=7, mean_doc=50)
    stages = [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=4, micro_batch=2, steps=5),
              dict(packed=str(tmp_path / 'd2'), width=128, rows_per_step=2, micro_batch=1, steps=2)]
    full = T.pretrain(T.load_manifest(manifest(tmp_path, stages, output=str(tmp_path / 'full'))))
    assert full['complete'] and full['step'] == 7
    # interrupted: stop after 3 steps via a stop_at in the past-ish, then resume
    m = T.load_manifest(manifest(tmp_path, stages, output=str(tmp_path / 'part')))
    part = T.pretrain(m, stop_after_step=3)
    assert part['step'] == 3 and not part['complete']
    # resume with the full plan from the step-3 checkpoint
    res = T.pretrain(m, resume=True)
    assert res['complete'] and res['step'] == 7
    a = torch.load(tmp_path / 'full' / 'checkpoints' / full['checkpoint']['file'], weights_only=False)
    b = torch.load(tmp_path / 'part' / 'checkpoints' / res['checkpoint']['file'], weights_only=False)
    assert a['param_digest'] == b['param_digest']
    assert a['state']['counters'] == b['state']['counters']


def test_verify_and_export(tmp_path):
    T.synthesize(tmp_path / 'd', rows=8, width=64, seed=8, mean_doc=20)
    out = T.pretrain(T.load_manifest(manifest(tmp_path, [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=2, micro_batch=1, steps=2)])))
    ck = tmp_path / 'out' / 'checkpoints' / out['checkpoint']['file']
    v = T.verify_checkpoint(ck, out['checkpoint']['sha256'])
    assert v['ok'] and v['step'] == 2
    with pytest.raises(ValueError):
        T.verify_checkpoint(ck, '0' * 64)
    rep = T.export(ck, tmp_path / 'packed')
    assert rep['max_abs_logprob_diff_vs_master'] < 1e-3
    from kenchi2.model_torch import load_packed
    assert load_packed(tmp_path / 'packed') is not None


def test_existing_checkpoints_require_resume(tmp_path):
    T.synthesize(tmp_path / 'd', rows=8, width=64, seed=9, mean_doc=20)
    p = manifest(tmp_path, [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=2, micro_batch=1, steps=1)])
    T.pretrain(T.load_manifest(p))
    with pytest.raises(FileExistsError):
        T.pretrain(T.load_manifest(p))


def test_cuda_request_without_cuda_fails_closed(tmp_path):
    if torch.cuda.is_available():
        pytest.skip('has CUDA')
    with pytest.raises(RuntimeError, match='no CPU fallback'):
        T.setup_device(dict(device='cuda'))


def test_too_few_rows_refused(tmp_path):
    T.synthesize(tmp_path / 'd', rows=4, width=64, seed=9, mean_doc=20)
    p = manifest(tmp_path, [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=2, micro_batch=1, steps=5)])
    with pytest.raises(ValueError, match='rows'):
        T.pretrain(T.load_manifest(p))


def test_light_artifacts_verify_and_masters_continue(tmp_path):
    T.synthesize(tmp_path / 'd', rows=24, width=64, seed=11, mean_doc=20, mask_fraction=0.1)
    stages = [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=4, micro_batch=2, steps=5)]
    m = T.load_manifest(manifest(tmp_path, stages, output=str(tmp_path / 'a')))
    T.pretrain(m, stop_after_step=3)
    ck = tmp_path / 'a' / 'checkpoints'
    latest = json.loads((ck / 'latest.json').read_text())
    assert latest['packed_bytes'] < latest['masters_bytes'] < latest['bytes']
    rep = T.verify_light(ck / 'latest.json', ck)
    assert rep['masters'] == rep['packed'] == 'ok' and rep['masters_vs_packed_max_abs'] < 1e-3
    # continue on a "new machine" from masters + latest.json: same cursor/step, finishes the plan
    m2 = T.load_manifest(manifest(tmp_path, stages, output=str(tmp_path / 'b'),
                                  init_masters=str(ck / latest['masters_file']), init_state=str(ck / 'latest.json')))
    res = T.pretrain(m2)
    assert res['complete'] and res['step'] == 5
    assert res['counters']['rows'] == 20
    d = T.packed_dir_from(ck / latest['packed_file'], latest['config'], tmp_path / 'pk')
    from kenchi2.model_torch import load_packed
    assert load_packed(d) is not None


def test_pointer_chunk_is_exact():
    from kenchi2.model_torch import Decoder
    cfg = dict(T.production_config(), **TINY)
    torch.manual_seed(0)
    a = Decoder(cfg)
    ids = np.full((1, 250), 3, dtype=np.int64)
    rng = np.random.default_rng(1)
    ids[0, :240] = rng.integers(14, 500, 240); ids[0, [0, 100]] = 1; ids[0, [99, 239]] = 2
    x, s, y = T.make_batch(ids, np.ones_like(ids, dtype=bool))
    la = a(x, segment_ids=s)
    a.pointer_chunk = 512
    lb = a(x, segment_ids=s)
    assert torch.allclose(la, lb, atol=1e-6)


def _tranche(root, name, rows, seed, ready=True):
    T.synthesize(root / name, rows=rows, width=64, seed=seed, mean_doc=20, mask_fraction=0.1)
    if ready:
        (root / name / 'READY').write_text('')


def test_tranche_handover_resume_exact(tmp_path):
    """Run stops cleanly when tranche two is missing, resumes when it arrives, and ends
    identical to a run that had both tranches from the start (same planned LR schedule)."""
    def stages(d):
        return [dict(tranches_dir=str(d), width=64, rows_per_step=4, micro_batch=2, planned_steps=9)]
    full = tmp_path / 'full'
    _tranche(full, 't01', 18, 1); _tranche(full, 't02', 22, 2)
    a = T.pretrain(T.load_manifest(manifest(tmp_path, stages(full), output=str(tmp_path / 'A'))))
    # t01 = 4 steps (2 rows skipped), t02 = 5 steps -> plan of 9 complete
    assert a['complete'] and a['step'] == 9 and [t['name'] for t in a['tranches']] == ['t01', 't02']
    assert a['counters']['skipped_rows'] == 2
    part = tmp_path / 'part'
    _tranche(part, 't01', 18, 1); _tranche(part, 't02', 22, 2, ready=False)
    m = T.load_manifest(manifest(tmp_path, stages(part), output=str(tmp_path / 'B'), tranche_wait_s=0, tranche_poll_s=0))
    b1 = T.pretrain(m)
    assert not b1['complete'] and b1['stop_reason'] == 'data_exhausted' and b1['step'] == 4
    latest = json.loads((tmp_path / 'B' / 'checkpoints' / 'latest.json').read_text())
    assert latest['state']['cursor']['tranche'] == 't01' and latest['state']['tranches'][0]['name'] == 't01'
    (part / 't02' / 'READY').write_text('')
    b2 = T.pretrain(m, resume=True)
    assert b2['complete'] and b2['step'] == 9
    pa = json.loads((tmp_path / 'A' / 'checkpoints' / 'latest.json').read_text())
    pb = json.loads((tmp_path / 'B' / 'checkpoints' / 'latest.json').read_text())
    assert pa['param_digest'] == pb['param_digest'] and pa['counters'] == pb['counters']


def test_tranche_end_marker_and_planned_stop(tmp_path):
    d = tmp_path / 'd'
    _tranche(d, 't01', 12, 3)
    (d / 'END').write_text('{"final": 1}')
    r = T.pretrain(T.load_manifest(manifest(tmp_path, [dict(tranches_dir=str(d), width=64, rows_per_step=4, micro_batch=2,
                                                           planned_steps=100)], tranche_wait_s=3600)))
    assert r['stop_reason'] == 'data_exhausted' and r['step'] == 3
    # planned steps reached before the data ends: stops at the plan
    _tranche(d, 't02', 40, 4)
    (d / 'END').write_text('t02')
    r2 = T.pretrain(T.load_manifest(manifest(tmp_path, [dict(tranches_dir=str(d), width=64, rows_per_step=4, micro_batch=2,
                                                            planned_steps=5)], output=str(tmp_path / 'o2'))))
    assert r2['complete'] and r2['step'] == 5


def test_nonfinite_loss_stops_without_saving(tmp_path, monkeypatch):
    T.synthesize(tmp_path / 'd', rows=12, width=64, seed=5, mean_doc=20)
    m = T.load_manifest(manifest(tmp_path, [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=2, micro_batch=1, steps=5)]))
    real = T.train_step
    calls = []
    def bad(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise FloatingPointError('nonfinite loss')
        return real(*a, **k)
    monkeypatch.setattr(T, 'train_step', bad)
    with pytest.raises(FloatingPointError):
        T.pretrain(m)
    assert not (tmp_path / 'out' / 'checkpoints' / 'latest.json').exists()


def test_weight_decay_groups():
    from kenchi2.model_torch import Decoder
    net = Decoder(dict(T.production_config(), **TINY))
    opt = T.make_optimizer(net, dict(weight_decay=0.1), torch.device('cpu'))
    g0, g1 = opt.param_groups
    assert g0['weight_decay'] == 0.1 and g1['weight_decay'] == 0.0
    assert all(p.ndim >= 2 for p in g0['params']) and all(p.ndim < 2 for p in g1['params'])
    assert any(p is net.ptr_induction for p in g1['params']) and any(p is net.norm.weight for p in g1['params'])
    assert len(g0['params']) + len(g1['params']) == len(list(net.parameters()))


def test_undeclared_mask_file_refused(tmp_path):
    T.synthesize(tmp_path / 's', rows=2, width=64, seed=1, mean_doc=20, mask_fraction=0.2)
    meta = json.loads((tmp_path / 's' / 'metrics.json').read_text())
    del meta['loss_mask']
    (tmp_path / 's' / 'metrics.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='loss_mask'):
        T.PackedStage(tmp_path / 's')
    st = T.PackedStage(tmp_path / 's', verify_hashes=False) if False else None
    T.synthesize(tmp_path / 'm', rows=4, width=64, seed=2, mean_doc=20, mask_fraction=0.25)
    ms = T.PackedStage(tmp_path / 'm').mask_stats()
    assert ms['has_mask'] and 0.15 < ms['masked_fraction'] < 0.35


def test_tranche_gap_is_waited_for_not_skipped(tmp_path):
    d = tmp_path / 'd'
    _tranche(d, 't01', 8, 1); _tranche(d, 't03', 8, 3)
    r = T.pretrain(T.load_manifest(manifest(tmp_path, [dict(tranches_dir=str(d), width=64, rows_per_step=4, micro_batch=2,
                                                           planned_steps=20)], tranche_wait_s=0, tranche_poll_s=0)))
    assert r['stop_reason'] == 'data_exhausted' and [t['name'] for t in r['tranches']] == ['t01']


def test_resume_rejects_changed_tranche(tmp_path):
    d = tmp_path / 'd'
    _tranche(d, 't01', 16, 1)
    m = T.load_manifest(manifest(tmp_path, [dict(tranches_dir=str(d), width=64, rows_per_step=4, micro_batch=2,
                                                 planned_steps=4)]))
    T.pretrain(m, stop_after_step=2)
    import shutil
    shutil.rmtree(d / 't01'); _tranche(d, 't01', 16, 99)
    with pytest.raises(ValueError, match='differs'):
        T.pretrain(m, resume=True)


def test_resume_beats_init_masters(tmp_path):
    T.synthesize(tmp_path / 'd', rows=24, width=64, seed=11, mean_doc=20)
    stages = [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=4, micro_batch=2, steps=5)]
    T.pretrain(T.load_manifest(manifest(tmp_path, stages, output=str(tmp_path / 'a'))), stop_after_step=2)
    ck = tmp_path / 'a' / 'checkpoints'
    latest = json.loads((ck / 'latest.json').read_text())
    m2 = T.load_manifest(manifest(tmp_path, stages, output=str(tmp_path / 'b'),
                                  init_masters=str(ck / latest['masters_file']), init_state=str(ck / 'latest.json')))
    T.pretrain(m2, stop_after_step=4)            # migrated, then advanced to step 4
    r = T.pretrain(m2, resume=True)              # restart: must continue from 4, not rewind to 2
    log = [json.loads(l) for l in open(tmp_path / 'b' / 'train-log.jsonl')]
    assert [e['step'] for e in log if e['event'] == 'resumed'] == [4] and r['step'] == 5
    bad = dict(m2); bad['init_state'] = str(ck / 'latest.json'); bad['init_masters'] = str(tmp_path / 'd' / 'metrics.json')
    with pytest.raises(ValueError, match='init_masters'):
        T.pretrain(dict(bad, output=str(tmp_path / 'c'), checkpoint_dir=str(tmp_path / 'c' / 'ck')))


def test_explicit_micro_must_divide():
    st = type('S', (), {})(); st.spec = dict(micro_batch=3)
    with pytest.raises(ValueError, match='divide'):
        T.pick_micro(None, None, st, {}, torch.device('cpu'), 4)


def test_heldout_logged_and_stop_file_respected(tmp_path):
    T.synthesize(tmp_path / 'd', rows=40, width=64, seed=1, mean_doc=20, mask_fraction=0.1)
    T.synthesize(tmp_path / 'h', rows=6, width=64, seed=9, mean_doc=20, mask_fraction=0.1)
    stop = tmp_path / 'STOP_AT'
    m = T.load_manifest(manifest(tmp_path, [dict(packed=str(tmp_path / 'd'), width=64, rows_per_step=4, micro_batch=2, steps=10)],
                                 eval=dict(packed=str(tmp_path / 'h'), rows=4), stop_at_file=str(stop), checkpoint_minutes=0.0001))
    stop.write_text(str(time.time() - 1))          # controller already pulled the stop earlier
    r = T.pretrain(m)
    assert r['step'] == 0 and not r['complete']
    stop.unlink()
    r = T.pretrain(m, resume=True)
    assert r['complete'] and r['step'] == 10
    latest = json.loads((tmp_path / 'out' / 'checkpoints' / 'latest.json').read_text())
    log = [json.loads(l) for l in open(tmp_path / 'out' / 'train-log.jsonl')]
    assert any(e['event'] == 'heldout' and e['targets'] > 0 for e in log)
    assert 'heldout' in latest and latest['file'].count('-') == 2     # step-XXXXXXXX-SSSS.pt
