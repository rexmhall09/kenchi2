"""Probe real tiny decoders with the entire 2/4/2 loop schedule. No rental or text downloads."""
from pathlib import Path
import shutil
import numpy as np
import pytest
import torch
from kenchi2.model_torch import Decoder as Torch, from_mlx, to_mlx
from kenchi2.packing import torch_quantize,torch_dequantize,torch_qat,shape

CFG=dict(vocab=480,width=64,heads=4,pre=2,core=4,coda=2,loops=2,context=96)


def native():
    mx=pytest.importorskip('mlx.core'); from kenchi2.model_mlx import Decoder
    if mx.__version__!='0.32.4': pytest.skip('master tests need pinned MLX 0.32.4; packed inference is version-independent')
    mx.random.seed(1199);return mx,Decoder(CFG)


def test_production_shape_counts_without_allocating_weights():
    for w,heads,h,n in [(384,6,1024,20453760),(640,10,1728,50145920)]:
        c=dict(CFG,vocab=16384,width=w,heads=heads); assert shape(c)['hidden']==h
        with torch.device('meta'): model=Torch(c)
        assert len(model.blocks)==8 and model.schedule==[0,1,2,3,4,5,2,3,4,5,6,7]
        assert sum(p.numel() for p in model.parameters())==n


def test_w4_edge_groups_words_scales_ste():
    mx=pytest.importorskip('mlx.core')
    # Include upper < 0, asymmetric, zero, exact half bins, positive/negative constant,
    # 8 nibbles with known byte order, finite extrema and values below grid epsilon.
    x=np.concatenate([np.full((1,32),c,'f') for c in [0.,2.,-2.,1e-10,-1e-10,1e20,-1e20]]+
        [np.linspace(l,r,32,dtype='f')[None] for l,r in [(-2,-1),(-1,1),(-7,3),(0,1e-6)]]+
        [np.tile(np.arange(16)[::-1],2)[None],np.tile([0,15,.5,1.5,2.5,3.5,4.5,5.5],4)[None],
         np.random.default_rng(2026).normal(size=(600,32))]).astype('f')
    t=torch.from_numpy(x).requires_grad_();q,s,b=torch_quantize(t); mq,ms,mb=mx.quantize(mx.array(x),32,4)
    np.testing.assert_array_equal(q.numpy(),np.array(mq).view('int32'));assert q[11,0].item()==0x76543210
    np.testing.assert_allclose(s.numpy(),np.array(ms),rtol=1e-7);np.testing.assert_array_equal(b.numpy(),np.array(mb))
    np.testing.assert_allclose(torch_dequantize(q,s,b).numpy(),np.array(mx.dequantize(mq,ms,mb,32,4)),rtol=1e-5,atol=1e-6)
    torch_qat(t).sum().backward();assert (t.grad==1).all()


def test_master_conversion_and_full_gradient():
    mx,m=native();n=from_mlx(m);p=to_mlx(n);a=np.random.default_rng(929).integers(0,480,(2,9),dtype=np.int32)
    ids=torch.LongTensor(a);mlx_ids=mx.array(a)
    logits=n(ids); np.testing.assert_array_equal(np.array(m(mlx_ids)),np.array(p(mlx_ids)))
    np.testing.assert_allclose(np.array(m(mlx_ids)),logits.detach().numpy(),atol=1e-3,rtol=0)
    # Probe the complete backward graph (including the twice-applied core and tied table).
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    def loss(model): return nn.losses.cross_entropy(model(mlx_ids)[:,:-1],mlx_ids[:,1:],reduction='mean')
    _,grads=nn.value_and_grad(m,loss)(m);torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,480),ids[:,1:].reshape(-1)).backward()
    for name,g in tree_flatten(grads):
        a=np.array(g);b=dict(n.named_parameters())[name].grad.numpy()
        assert np.isfinite(a).all() and np.linalg.norm(a)>0
        np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-3,err_msg=name)


def test_segment_isolation_both_engines():
    mx,m=native();n=from_mlx(m); a=np.random.default_rng(65).integers(0,480,(2,15));seg=np.repeat([[41,16,8]],5,axis=1).repeat(2,0)
    for model,arr,get in [(m,mx.array,np.array),(n,torch.tensor,lambda x:x.detach().numpy())]:
        y=get(model(arr(a),segment_ids=arr(seg)))
        for i in (0,5,10):
            np.testing.assert_allclose(y[:,i:i+5],get(model(arr(a[:,i:i+5]))),atol=1e-4,rtol=0)


def test_export_cache_hf_offline(tmp_path,monkeypatch):
    mx,m=native(); from kenchi2.model_mlx import export_packed,load_packed
    from kenchi2.model_torch import load_packed as load_torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    folder=tmp_path/'offline_copy'; export_packed(m,folder)
    assert 'weight' in m.emb
    with safe_open(folder/'model.safetensors',framework='pt') as f:
        assert f.metadata()=={'format':'pt'};assert f.get_tensor('emb.q').dtype==torch.int32
        assert 'emb.weight' not in f.keys()
    hf_src=Path(__file__).resolve().parents[1]/'hf'
    for file in ('configuration_kenchi.py','modeling_kenchi.py'): shutil.copyfile(hf_src/file,folder/file)
    monkeypatch.setenv('HF_HUB_OFFLINE','1');monkeypatch.setenv('TRANSFORMERS_OFFLINE','1')
    hf,info=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,trust_remote_code=True,output_loading_info=True)
    assert not any(info[k] for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    a=np.random.default_rng(99).integers(0,480,(2,23));ids=torch.tensor(a); gold=np.array(m(mx.array(a)))
    m.pack(); n=load_packed(folder);t=load_torch(folder)
    for model,arr,get in [(m,mx.array,np.array),(n,mx.array,np.array),(t,torch.tensor,lambda y:y.detach().numpy())]:
        full=get(model(arr(a))); cache=model.new_cache(); ys=[]
        for lo,hi in [(0,3),(3,9),(9,10),(10,23)]: ys.append(get(model(arr(a[:,lo:hi]),cache=cache)))
        assert len(cache)==12 and cache[2] is not cache[6] and cache[-1][0].shape[2]==23
        chunk=np.concatenate(ys,axis=1);np.testing.assert_allclose(chunk,full,rtol=0,atol=1e-3)
        np.testing.assert_array_equal(chunk.argmax(-1),full.argmax(-1));np.testing.assert_allclose(gold,full,atol=1e-3,rtol=0)
    with torch.no_grad():
        full=hf(ids).logits; cache=hf(ids[:,:9]).past_key_values;part=hf(ids[:,9:],past_key_values=cache).logits
        torch.testing.assert_close(part,full[:,9:],rtol=0,atol=1e-4);np.testing.assert_allclose(full.numpy(),gold,rtol=0,atol=1e-3)
        g=hf.generate(ids,max_new_tokens=3,do_sample=False,pad_token_id=0,eos_token_id=None)
        for i in range(3): assert torch.equal(hf(g[:,:23+i]).logits[:,-1].argmax(-1),g[:,23+i])


def test_real_pilot_shape_torch_export(tmp_path):
    mx,_=native(); from kenchi2.model_mlx import Decoder,load_packed
    from kenchi2.model_torch import export_packed
    cfg=dict(width=192,heads=3,pre=1,core=2,coda=1,loops=2,context=512,vocab=1024)
    mx.random.seed(687);m=Decoder(cfg);n=from_mlx(m); assert sum(p.numel() for p in n.parameters())==1967808
    ids=mx.array(np.random.default_rng(97).integers(0,1024,(2,64)))
    gold=np.array(m(ids)); export_packed(n,tmp_path); assert hasattr(n.emb,'weight')
    out=np.array(load_packed(tmp_path)(ids));np.testing.assert_allclose(out,gold,atol=1e-3,rtol=0)
    np.testing.assert_array_equal(out.argmax(-1),gold.argmax(-1))


def test_segment_equivalence_past_cpu_sdpa_tile_boundary():
    torch.manual_seed(6); cfg=dict(vocab=256,width=32,heads=1,pre=0,core=1,coda=0,loops=1,context=1024)
    net=Torch(cfg); ids=torch.randint(0,256,(1,1023));seg=(torch.arange(1023)//137)[None]
    logits=net(ids,segment_ids=seg); assert torch.isfinite(logits).all()
    for i in range(0,1023,137):
        torch.testing.assert_close(logits[:,i:i+137],net(ids[:,i:i+137]),atol=1e-4,rtol=0)
    logits.square().mean().backward(); assert all(torch.isfinite(p.grad).all() for p in net.parameters())
