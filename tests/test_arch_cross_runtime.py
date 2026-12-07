"""Isolated cross-version regression; set KENCHI_MLX_PYTHON to a Metal 0.32.4
interpreter, KENCHI_LEGACY_MLX_PYTHON to a 0.29.4 interpreter. Optionally
pass KENCHI_ARCH_PILOT_CHECKPOINT=/path/to/opt-41-adamw-0.0003 for testing
an actual trained master against its immutable packed snapshot. No writes to it.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def worker(mode,root,ckpt):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from kenchi2.model_mlx import Decoder,export_packed,load_packed
    rows=[np.tile(np.arange(16)[::-1],2), np.tile([0,15,.5,1.5,2.5,3.5,4.5,5.5],4),
          *[np.linspace(p,q,32) for p,q in [(-2,-1),(-2,-2),(2,2),(-1e-10,0),(1e20,1e20),(-1e20,-1e20),(-1,1),(0,0)]]]
    edges=np.concatenate([np.asarray(rows),-np.abs(np.random.default_rng(99).normal(size=(256,32)))],axis=0).astype('f')
    words,s,b=mx.quantize(mx.array(edges),32,4)
    np.savez(root/(mode+'-edges.npz'),weights=edges,q=np.array(words).view('i'),s=np.array(s),b=np.array(b))
    if mode=='modern':
        assert mx.__version__=='0.32.4'
        cfg=dict(vocab=1024,width=192,heads=3,context=512,pre=1,core=2,coda=1,loops=2)
        if ckpt: cfg=json.loads((ckpt/'packed/config.json').read_text())
        mx.random.seed(887); model=Decoder(cfg)
        if ckpt:
            state=mx.load(str(ckpt/'state.safetensors'))
            model.load_weights([(k[6:],v) for k,v in state.items() if k.startswith('model.')],strict=True)
        mx.save_safetensors(str(root/'master.safetensors'),dict(tree_flatten(model.parameters())),metadata={'format':'pt'})
        export_packed(model,root/'native');ids=np.random.default_rng(953).integers(0,cfg['vocab'],size=(2,64),dtype='i')
        np.save(root/'ids.npy',ids);np.save(root/'qat.npy',np.array(model(mx.array(ids))))
    else:
        assert mx.__version__=='0.29.4'
        cfg=json.loads((root/'native/config.json').read_text())
        try: Decoder(cfg)
        except RuntimeError as e: assert '0.32.4' in str(e)
        else: raise AssertionError('legacy QAT not guarded')
        # Deliberately probe the installed primitive OUTSIDE the guarded training API.
        state=mx.load(str(root/'master.safetensors')); packed=mx.load(str(root/'native/model.safetensors'))
        for k,v in state.items():
            if v.ndim!=2: continue
            for suffix,a in zip(('q','scales','biases'),mx.quantize(v,32,4)):
                ref=packed[k[:-6]+suffix];a=a.view(mx.int32) if suffix=='q' else a
                np.testing.assert_array_equal(np.array(a),np.array(ref),err_msg=k+':'+suffix)
    model=load_packed(root/'native');ids=mx.array(np.load(root/'ids.npy')); full=np.array(model(ids)); np.save(root/(mode+'-full.npy'),full)
    cache=model.new_cache();parts=[]
    for lo,hi in ((0,55),(55,63),(63,64)): parts.append(np.array(model(ids[:,lo:hi],cache=cache)))
    cached=np.concatenate(parts,axis=1); assert np.max(abs(cached-full))<1e-3
    np.testing.assert_array_equal(cached.argmax(-1),full.argmax(-1))


def test_master_export_across_installed_mlx_subprocesses(tmp_path):
    import pytest
    from safetensors.torch import load_file
    import torch
    from kenchi2.model_torch import Decoder,export_packed,load_packed
    from kenchi2.packing import torch_quantize
    py=os.getenv('KENCHI_MLX_PYTHON');old=os.getenv('KENCHI_LEGACY_MLX_PYTHON')
    if not py or not old: pytest.skip('set KENCHI_MLX_PYTHON and KENCHI_LEGACY_MLX_PYTHON for dual-runtime regression')
    ckpt=os.getenv('KENCHI_ARCH_PILOT_CHECKPOINT','')
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    for mode,it in [('modern',py),('legacy',old)]:
        subprocess.run([it,__file__,mode,str(tmp_path),ckpt],env=env,check=True)
    a=np.load(tmp_path/'modern-edges.npz'); legacy=np.load(tmp_path/'legacy-edges.npz');q,s,b=torch_quantize(torch.tensor(a['weights']))
    for k,v in [('q',q),('s',s),('b',b)]:
        np.testing.assert_array_equal(v.numpy(),a[k]);np.testing.assert_array_equal(legacy[k],a[k])
    src=tmp_path/'native'; native=load_file(str(src/'model.safetensors'));model=Decoder(json.loads((src/'config.json').read_text()))
    model.load_state_dict(load_file(str(tmp_path/'master.safetensors')),strict=True);ids=torch.tensor(np.load(tmp_path/'ids.npy')).long()
    with torch.no_grad(): tq=model(ids).numpy()
    export_packed(model,tmp_path/'torch'); packed=load_file(str(tmp_path/'torch/model.safetensors'))
    assert set(native)==set(packed)
    for k,v in native.items(): torch.testing.assert_close(v,packed[k],rtol=0,atol=0,msg=k)
    if ckpt:
        original=load_file(str(Path(ckpt)/'packed/model.safetensors'));assert set(original)==set(native)
        for k,v in original.items(): torch.testing.assert_close(v,native[k],rtol=0,atol=0,msg=k)
    ref=np.load(tmp_path/'qat.npy');mq=np.load(tmp_path/'modern-full.npy');lq=np.load(tmp_path/'legacy-full.npy')
    with torch.no_grad():tp=load_packed(tmp_path/'torch')(ids).numpy()
    for name,z in [('MLX32 packed',mq),('MLX29 packed',lq),('Torch QAT',tq),('Torch packed',tp)]:
        print(name+':',float(np.max(np.abs(ref-z))),'max absolute logit error,',int((ref.argmax(-1)==z.argmax(-1)).sum()),'same argmax')
        np.testing.assert_allclose(ref,z,rtol=0,atol=1e-3);np.testing.assert_array_equal(ref.argmax(-1),z.argmax(-1))


if __name__=='__main__': worker(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]) if sys.argv[3] else None)
