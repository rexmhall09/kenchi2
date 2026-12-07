"""GQA numerical/shape checks. Heavy CPU-only smoke is opt-in, single-lane guarded.
Run KENCHI_GQA_LONG_SMOKE=1 python -m pytest -s tests/test_arch_gqa32k.py.
"""
import os
import tempfile
import math
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from kenchi2.packing import gqa32k_config
from kenchi2.model_torch import Decoder,export_packed,load_packed,grouped_attention,AttentionLayout


def small():return dict(gqa32k_config(),vocab=128,width=96,heads=6,kv_heads=3,hidden=256)


def test_size_and_incompatible_legacy_same_count():
    cfg=gqa32k_config(); old=dict(cfg,hidden=3072,context=1024);old.pop('kv_heads');old.pop('rope_theta')
    with torch.device('meta'):
        m=Decoder(cfg);l=Decoder(old)
    assert sum(p.numel() for p in m.parameters())==146444545==sum(p.numel() for p in l.parameters())
    assert m.blocks[0].qkv.weight.shape==(1536,1152) and l.blocks[0].qkv.weight.shape==(3456,1152)
    assert m.blocks[0].up.weight.shape==(3712,1152) and len(m.schedule)==12
    with pytest.raises(RuntimeError,match='size mismatch'):m.load_state_dict(l.state_dict())


def test_grouped_sdpa_vs_repeated_kv_and_gradients():
    torch.manual_seed(81);b,h,n,t,d=2,18,3,137,8
    q,k,v=[torch.randn(b,N,t,d,requires_grad=True) for N in (h,n,n)];seg=torch.arange(t)[None,:].expand(b,-1)//39
    layout=AttentionLayout(0,seg);out=grouped_attention(q,k,v,layout)
    mask=layout.tile(torch.arange(t)[None,:].expand(b,-1),t)
    # Independent reference: make full K/V copies, materialize all scores; only in the test.
    att=(q@k.repeat_interleave(h//n,1).transpose(-1,-2))/math.sqrt(d)
    ref=att.masked_fill(~mask[:,None],-float('inf')).softmax(-1)@v.repeat_interleave(h//n,1)
    torch.testing.assert_close(out,ref,atol=2e-6,rtol=1e-5);up=torch.randn_like(out)
    for a,b in zip(torch.autograd.grad(out,(q,k,v),up),torch.autograd.grad(ref,(q,k,v),up)):
        torch.testing.assert_close(a,b,atol=5e-6,rtol=5e-5)


@torch.inference_mode()
def test_gqa_incremental_segment_mlx_hf(tmp_path):
    import shutil
    from transformers import AutoModelForCausalLM
    mx=pytest.importorskip('mlx.core');from kenchi2.model_mlx import load_packed as apple,Decoder as Native
    old=mx.default_device();mx.set_default_device(mx.cpu)
    try:
        torch.manual_seed(58);n=Decoder(small()).eval();ids=torch.randint(0,128,(2,147));x=mx.array(ids.numpy())
        export_packed(n,tmp_path);m=load_packed(tmp_path);k=apple(tmp_path);assert hasattr(Native(small(),packed=True),'ptr_gate')
        full=m(ids);ss=torch.zeros_like(ids);ss[:,77:]=1
        torch.testing.assert_close(m(ids,segment_ids=ss)[:,77:],m(ids[:,77:]),rtol=0,atol=2e-3)
        for name in ('modeling_kenchi.py','configuration_kenchi.py'):
            shutil.copy(Path(__file__).resolve().parents[1]/'hf'/name,tmp_path/name)
        hf,info=AutoModelForCausalLM.from_pretrained(tmp_path,local_files_only=True,trust_remote_code=True,output_loading_info=True)
        assert not any(info.values());assert (hf.config.num_key_value_heads,hf.config.num_attention_heads,hf.config.rope_theta)==(3,6,500000.)
        mask=torch.ones_like(ids);vals=[torch.from_numpy(np.array(k(x))),hf(ids,attention_mask=mask).logits]
        for model,a in ((k,x),(m,ids)):
            c=model.new_cache();z=model.prefill(a[:,:140],c);r=model(a[:,140:],cache=c);arr=lambda y:y if isinstance(y,torch.Tensor) else torch.from_numpy(np.array(y))
            torch.testing.assert_close(arr(z),full[:,139:140],rtol=0,atol=2e-3);torch.testing.assert_close(arr(r),full[:,140:],rtol=0,atol=2e-3)
            assert len(c)==13 and all(pair[0].shape==(2,3,147,16) for pair in c[:-1]) and c[-1][1].shape==(2,147)
        h1=hf(ids[:,:135],attention_mask=mask[:,:135],last_only=True);h2=hf(ids[:,135:],past_key_values=h1.past_key_values,attention_mask=mask)
        assert h1.logits.shape[1]==1;torch.testing.assert_close(h2.logits,full[:,135:],atol=2e-3,rtol=0)
        for y in vals:
            torch.testing.assert_close(y,full,atol=2e-3,rtol=0);torch.testing.assert_close(y.exp(),full.exp(),atol=1.5e-4,rtol=0)
        print('three runtime max abs logp',max((y-full).abs().max().item() for y in vals),'max abs p',max((y.exp()-full.exp()).abs().max().item() for y in vals))
    finally:mx.set_default_device(old)


def test_optional_real_32k_cpu(tmp_path):
    if os.environ.get('KENCHI_GQA_LONG_SMOKE')!='1':pytest.skip('opt-in CPU 32k smoke; shared lane + AC/thermal required')
    import time,fcntl,resource
    from train.local_guard import poll,guard
    def safe():
        tel=poll(); assert tel['ac_plugged'] and tel['thermal']=='nominal' and guard(tel) is None,tel
    safe(); lock=(tmp_path/'trainer.lock').open('a')
    import signal
    timeout=int(os.getenv('KENCHI_GQA_WAIT_LANE_SECONDS','0'))
    if timeout:
        def expired(*_):raise TimeoutError('shared lane did not become available in time')
        prev=signal.signal(signal.SIGALRM,expired); signal.alarm(min(timeout,1200))
        try:fcntl.flock(lock,fcntl.LOCK_EX)
        finally:signal.alarm(0);signal.signal(signal.SIGALRM,prev)
    else:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    safe()
    # Single-thread, no training/optimizer. Release file lock and CPU thread policy even on failure.
    threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            cfg=gqa32k_config();t=32768;w=cfg['width'];kvh=cfg['kv_heads'];d=w//cfg['heads'];torch.manual_seed(127)
            # Full-size packed-format structural fixture; zero preallocated words/scales, NOT trained.
            production=Decoder(cfg,packed=True).eval();export_packed(production,tmp_path);wb=(tmp_path/'model.safetensors').stat().st_size
            c=production.new_cache();
            for j in range(len(c)-1):c[j]=tuple(torch.zeros(1,kvh,t-1,d,dtype=torch.float16) for _ in range(2))
            c[-1]=(torch.zeros(1,t-1,64,dtype=torch.float16),torch.ones((1,t-1),dtype=torch.int32));z=production.prefill(torch.tensor([[7]]),c)
            cache_bytes=sum(a.numel()*a.element_size() for pair in c for a in pair);assert cache_bytes==306315264 and torch.isfinite(z).all()
            assert all(p[0].shape==(1,3,t,64) for p in c[:-1]);print('production file bytes',wb,'measured cache bytes',cache_bytes,'distinct tensors',len({p.data_ptr() for pair in c for p in pair}))
            del c,production;safe()
            # Real end-to-end 32768-token prefill and incremental decode on a scaled GQA model;
            # no pre-populated KV in this part, synthetic input only. Not a quality/latency claim.
            c=dict(cfg,width=32,heads=4,kv_heads=1,hidden=64,pre=0,core=1,loops=1,coda=0,vocab=64)
            probe=Decoder(c).eval().pack();ids=torch.randint(0,64,(1,t));cache=probe.new_cache();ts=time.perf_counter()
            for i in range(0,t-8,512):
                if i%4096==0:safe()
                z=probe.prefill(ids[:,i:min(i+512,t-8)],cache)
            z=probe(ids[:,-8:],cache=cache);safe();assert cache[-1][1].size(1)==t and torch.isfinite(z).all()
            assert torch.allclose(z.exp().sum(-1),torch.ones_like(z[...,0]),atol=1e-5)
            print('scaled true 32768 prefill + tail decode sec',time.perf_counter()-ts,'process peak RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            with pytest.raises(ValueError,match='context'):probe(ids[:,:1],cache=cache)
    finally: torch.set_num_threads(threads);lock.close()


@torch.inference_mode()
def test_high_position_keys_follow_500k_split_half_rope():
    torch.manual_seed(813);c=small();net=Decoder(c).eval();b=net.blocks[0];ids=torch.tensor([[22,8,65,24]])
    # Direct RoPE expectation, including near the 32k cap (small memory), compared
    # to first applied block's physically stored FP16 K. No lookup of model theta.
    x=net.emb.table()[ids];qkv=b.qkv(b.n1(x),b.qkv.table());raw=qkv[...,96:144].view(1,4,3,16).transpose(1,2)
    p=torch.arange(32764,32768,dtype=torch.float32);ang=p[:,None]*(500000.**(-torch.arange(0,16,2)/16.))
    lo,hi=raw.chunk(2,-1);expected=torch.cat((lo*ang.cos()-hi*ang.sin(),lo*ang.sin()+hi*ang.cos()),-1)
    class Capture(Exception):pass
    saved=[]
    def hook(mod,args,out):saved.append(out[1][0]);raise Capture()
    handle=b.register_forward_hook(hook)
    try:
        with pytest.raises(Capture):net(ids,position_ids=p.long()[None])
    finally:handle.remove()
    torch.testing.assert_close(saved[0],expected.half(),atol=0,rtol=0)
    assert torch.isfinite(saved[0]).all()


def test_checkpointed_pointer_tiles_match_selected_response_gradients():
    torch.manual_seed(10);cfg=dict(small(),width=32,heads=4,kv_heads=1,hidden=64,pre=0,core=1,coda=0,loops=1)
    net=Decoder(cfg);ids=torch.randint(0,32,(2,139));ids[:,127:135]=ids[:,119:127];sg=torch.zeros_like(ids);sg[:,50:]=5
    rows=torch.tensor([[120,127,130,136],[115,125,129,134]]);labels=ids.gather(1,rows+1)
    full=net(ids,segment_ids=sg)[torch.arange(2)[:,None],rows];sel=net(ids,segment_ids=sg,active_rows=rows)
    torch.testing.assert_close(full,sel,atol=1e-5,rtol=0)
    loss=lambda lp: -lp.gather(-1,labels[:,:,None]).mean(); ps=dict(net.named_parameters())
    for k,a,b in zip(ps,torch.autograd.grad(loss(full),ps.values()),torch.autograd.grad(loss(sel),ps.values())):
        assert torch.isfinite(a).all() and torch.isfinite(b).all(),k
        torch.testing.assert_close(a,b,atol=3e-5,rtol=1e-4,msg=k)
