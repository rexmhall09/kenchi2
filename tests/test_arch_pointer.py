"""v2ptr1 CPU equivalence tests; KENCHI_PTR_CHECKPOINT enables a real candidate.

The HF adapter is loaded from a temporary standalone copy, using real
AutoTokenizer and model.chat. Neither a direct-codec fallback nor a downloaded
model is accepted. MLX is explicitly set to CPU here, even during training.
"""
import hashlib
import os
from pathlib import Path
import shutil
import numpy as np
import pytest
import torch
from kenchi2.model_torch import Decoder,export_packed,load_packed

C=dict(vocab=128,width=64,heads=4,pre=1,core=1,coda=1,loops=2,context=128,kenchi_copy_head='v2ptr1')


def test_pointer_qat_overlap_gradients_and_segment_isolation(tmp_path):
    torch.manual_seed(73);m=Decoder(C);ids=torch.tensor([[11,24,8,18,24,8,9,33],[8,18,24,8,24,11,8,8]])
    full,gen,mass=m(ids,return_aux=True);torch.testing.assert_close(full.exp().sum(-1),torch.ones_like(gen[...,0]))
    torch.testing.assert_close(mass.sum(-1),torch.ones_like(gen[...,0]));assert (mass[:,0].count_nonzero(-1)==1).all()
    # In a one-token prefix, ALL pointer probability must land on that token.
    assert torch.equal(mass[:,0].argmax(-1),ids[:,0]);rows=torch.tensor([[1,4,6],[2,4,5]])
    nextids=ids.gather(1,rows+1);ind=torch.arange(2)[:,None];dense=full[ind,rows];sel=m(ids,active_rows=rows)
    torch.testing.assert_close(sel,dense); params=dict(m.named_parameters()); fn=lambda p: -p.gather(-1,nextids[...,None]).mean()
    a=torch.autograd.grad(fn(dense),params.values());b=torch.autograd.grad(fn(sel),params.values())
    for (name,_),x,y in zip(params.items(),a,b):
        assert torch.isfinite(x).all() and x.abs().max()>0,name
        torch.testing.assert_close(x,y,rtol=3e-4,atol=1e-5,msg=name)
    with torch.inference_mode():
        seg=torch.zeros_like(ids); seg[:,3:]=8;seg[:,:3]=4
        joint=m(ids,segment_ids=seg);torch.testing.assert_close(joint[:,3:],m(ids[:,3:]),rtol=0,atol=1e-5)
        ids2=ids.clone();ids2[:,4:]=91;torch.testing.assert_close(m(ids2)[:,:4],full[:,:4],rtol=0,atol=1e-5)
        export_packed(m,tmp_path);p=load_packed(tmp_path);assert hasattr(p.ptr_q,'q') and not hasattr(p.ptr_k,'weight')
        torch.testing.assert_close(full,p(ids),rtol=0,atol=1e-5);c=p.new_cache()
        pieces=[p(ids[:,:3],cache=c),p(ids[:,3:6],cache=c),p(ids[:,6:],cache=c)]
        torch.testing.assert_close(torch.cat(pieces,1),full,rtol=0,atol=1e-5);assert torch.equal(c[-1][1],ids)


def sample_path():
    name=os.getenv('KENCHI_PTR_CHECKPOINT');return Path(name).resolve() if name else None


def standalone(folder,tmp_path,need_tokenizer):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    dest=tmp_path/'isolated';dest.mkdir();hf=Path(__file__).resolve().parents[1]/'hf'
    for f in ['configuration_kenchi.py','modeling_kenchi.py','tokenization_kenchi.py','tokenizer_config.json']:
        shutil.copyfile(hf/f,dest/f)
    for f in ['model.safetensors','config.json']+(['tokenizer.model'] if need_tokenizer else []):
        shutil.copyfile(folder/f,dest/f)
    load=dict(local_files_only=True,trust_remote_code=True)
    model,info=AutoModelForCausalLM.from_pretrained(dest,output_loading_info=True,**load)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    tokenizer=AutoTokenizer.from_pretrained(dest,**load) if need_tokenizer else None
    if tokenizer: assert tokenizer.__class__.__name__=='Kenchi2Tokenizer'
    return model,tokenizer


@pytest.mark.parametrize('real',[False,True])
@torch.inference_mode()
def test_packed_pointer_three_runtimes_and_real_chat(tmp_path,monkeypatch,real):
    folder=sample_path() if real else tmp_path/'random'
    if folder is None: pytest.skip('set KENCHI_PTR_CHECKPOINT for candidate check')
    mx=pytest.importorskip('mlx.core');old=mx.default_device()
    mx.set_default_device(mx.cpu)
    try: _three_runtimes(tmp_path,monkeypatch,real,folder,mx)
    finally: mx.set_default_device(old)


def _three_runtimes(tmp_path,monkeypatch,real,folder,mx):
    from kenchi2.model_mlx import load_packed as apple
    from kenchi2.codec import Codec
    from torch_app import generate
    from run_mlx import generate as mlx_generate
    if not real:
        torch.manual_seed(733);export_packed(Decoder(C),folder)
    monkeypatch.setenv('HF_HUB_OFFLINE','1');monkeypatch.setenv('TRANSFORMERS_OFFLINE','1')
    hf,tok=standalone(folder,tmp_path,real);m=load_packed(folder);n=apple(folder);rng=np.random.default_rng(717)
    assert len(n.new_cache())==len(m.new_cache())==len(hf.schedule)+1
    a=rng.integers(0,m.cfg['vocab'],(2,31)).astype('i');a[:,12:20]=a[:,1:9];x=torch.tensor(a).long()
    gold=m(x); others=[hf(x).logits,torch.from_numpy(np.array(n(mx.array(a))))]
    for model,arr in [(m,lambda z:torch.tensor(z).long()),(n,mx.array)]:
        c=model.new_cache();ys=[]
        for i,j in [(0,4),(4,19),(19,30),(30,31)]:
            y=model(arr(a[:,i:j]),cache=c);ys.append(y if isinstance(y,torch.Tensor) else torch.from_numpy(np.array(y)))
        others.append(torch.cat(ys,1));assert c[-1][0].shape==(2,31,64)
    h=hf(x[:,:4]); h1=hf(x[:,4:19],past_key_values=h.past_key_values);h2=hf(x[:,19:],past_key_values=h1.past_key_values)
    others.append(torch.cat((h.logits,h1.logits,h2.logits),dim=1))
    sg=torch.ones_like(x);sg[:,:11]=0
    for y in [m(x,segment_ids=sg),hf(x,segment_ids=sg).logits,torch.from_numpy(np.array(n(mx.array(a),segment_ids=mx.array(sg.numpy()))))]:
        torch.testing.assert_close(y[:,11:],m(x[:,11:]),atol=1e-3,rtol=0)
    mask=torch.ones_like(x);mask[:,:11]=0
    torch.testing.assert_close(hf(x,attention_mask=mask).logits[:,11:],m(x[:,11:]),atol=1e-3,rtol=0)
    for y in others:
        torch.testing.assert_close(y,gold,atol=1e-3,rtol=0);torch.testing.assert_close(y.exp().sum(-1),torch.ones_like(y[...,0]),atol=1e-5,rtol=0)
        assert torch.equal(y.argmax(-1),gold.argmax(-1))
    print('weights',hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest(),'max abs logp',max(float((y-gold).abs().max()) for y in others),
          'max abs prob',max(float((y.exp()-gold.exp()).abs().max()) for y in others),'argmax positions',gold.shape[0]*gold.shape[1])
    if real:
        codec=Codec(folder)
        for prompt in ['Please repeat this word: trunk','Copy this label: willow','Read back the tag: bridge']:
            msgs=[dict(role='user',content=prompt)];ids=codec.prompt(msgs);assert tok.prompt(msgs)==ids
            tg=generate(m,ids,16,codec.eos_id); mg=mlx_generate(n,codec,ids,16)
            ht=hf.chat(tok,msgs,max_new_tokens=16);expected=codec.parse(tg)
            assert ht==expected==codec.parse(mg);print(prompt,'=>',ht)


def test_real_master_active_response_rows():
    folder=sample_path()
    if folder is None: pytest.skip('set KENCHI_PTR_CHECKPOINT for real master gradient check')
    from safetensors import safe_open
    import json
    path=folder.parent/'state.safetensors'
    if not path.is_file(): pytest.skip('no master adjacent to this packed artifact')
    m=Decoder(json.loads((folder/'config.json').read_text()))
    with safe_open(path,framework='pt') as f:
        step=str(f.metadata().get('step',''));expected=folder.name.split('-')[-1]
        if step!=expected: pytest.skip(f'adjacent master step {step} does not match packed step {expected}')
        m.load_state_dict({k[6:]:f.get_tensor(k) for k in f.keys() if k.startswith('model.')},strict=True)
    ids=torch.tensor([[17,23,19,23,19,32,23,19,7,4],[39,8,9,8,9,5,8,9,10,39]])
    rows=torch.tensor([[3,5,6],[1,4,6]]); labels=ids.gather(1,rows+1)
    zs=m(ids);p=load_packed(folder)
    with torch.no_grad(): torch.testing.assert_close(zs,p(ids),atol=1e-3,rtol=0)
    a=zs[torch.arange(len(ids))[:,None],rows];b=m(ids,active_rows=rows)
    torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    loss=lambda x: -x.gather(-1,labels[...,None]).mean();pg=dict(m.named_parameters());ga=torch.autograd.grad(loss(a),pg.values());gb=torch.autograd.grad(loss(b),pg.values())
    for k,x,y in zip(pg.keys(),ga,gb):
        assert torch.isfinite(x).all() and torch.isfinite(y).all(),k
        torch.testing.assert_close(x,y,rtol=2e-4,atol=2e-5,msg=k)
    assert all(x.norm()>0 for k,x in zip(pg,ga) if k.startswith('ptr_'))
