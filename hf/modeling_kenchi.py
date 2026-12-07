"""Standalone HF packed inference. Unpacks one block's projections at a time.

The tied word table is unpacked once per forward; Metal's native path does not
need to unpack it. Legacy KV tuple is indexed by application of a stored block.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from contextlib import nullcontext
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from .configuration_kenchi import KenchiConfig


class Matrix(nn.Module):
    def __init__(self,o,i):
        super().__init__(); self.register_buffer('q',torch.zeros(o,i//8,dtype=torch.int32))
        self.register_buffer('scales',torch.zeros(o,i//32));self.register_buffer('biases',torch.zeros(o,i//32))

    def table(self):
        shift=torch.arange(0,32,4,dtype=torch.int32,device=self.q.device)
        n=((self.q.unsqueeze(-1)>>shift)&15).reshape(*self.scales.shape,32)
        return (n*self.scales.unsqueeze(-1)+self.biases.unsqueeze(-1)).flatten(-2)

    def forward(self,x):
        return F.linear(x,self.table())


class Norm(nn.Module):
    def __init__(self,w):
        super().__init__();self.weight=nn.Parameter(torch.ones(w))
    def forward(self,x):
        y=x.float(); return (self.weight*(y*(y.square().mean(-1,keepdim=True)+1e-5).rsqrt())).to(x.dtype)


# Never instantiate a [T,T] mask for GQA. Keep layouts as [B,T]; generate
# only tiles actually consumed by the attention kernel or pointer mixture.
class AttentionLayout:
    def __init__(self, off, seg=None, valid=None):
        self.off,self.seg,self.valid=off,seg,valid

    def tile(self, rows, end):
        pos=rows[:,:,None]+self.off
        j=torch.arange(end,device=rows.device)
        ok=j<=pos
        if self.seg is not None:
            ok=ok & (self.seg.gather(1,rows)[:,:,None]==self.seg[:,None,:end])
        if self.valid is not None:
            ok=ok & self.valid[:,None,:end].bool()
            ok=ok | (~ok.any(-1,keepdim=True) & (j==pos))
        return ok


def grouped_attention(q,k,v,layout):
    """True Hq/Hkv grouping on Torch 2.3 (no enable_gqa kwarg). No repeated K/V cache.

    A query tile uses only its visible key prefix. CPU mask tiles with all-masked
    subregions use math SDPA (2.3 flash bug). Checkpoint long training tiles to
    avoid retaining all O(T²) softmax/score intermediates for backward.
    """
    from torch.utils.checkpoint import checkpoint
    b,h,t,d=q.shape; n=k.size(1); group=h//n; out=[];tile=128
    def attend(qt,ks,vs,rows):
        allowed=layout.tile(rows,ks.shape[2])[:,None]; pieces=[]
        backend=sdpa_kernel(SDPBackend.MATH) if q.device.type=='cpu' else nullcontext()
        with backend:
            for i in range(n):
                # expand along group is stride zero, never stored in the returned cache.
                kk=ks[:,i:i+1].to(q.dtype).expand(-1,group,-1,-1)
                vv=vs[:,i:i+1].to(q.dtype).expand(-1,group,-1,-1)
                pieces.append(F.scaled_dot_product_attention(qt[:,i*group:(i+1)*group],kk,vv,attn_mask=allowed))
        return torch.cat(pieces,dim=1)
    for i in range(0,t,tile):
        e=min(t,i+tile); end=layout.off+e
        args=(q[:,:,i:e],k[:,:,:end],v[:,:,:end],torch.arange(i,e,device=q.device)[None,:].expand(b,-1))
        out.append(checkpoint(attend,*args,use_reentrant=False) if t>tile and torch.is_grad_enabled() else attend(*args))
    return torch.cat(out,dim=2)


class Block(nn.Module):
    def __init__(self,c):
        super().__init__();w,h=c.width,c.hidden;self.heads=c.heads;self.kv_heads=c.kv_heads
        self.qkv=Matrix(w+2*self.kv_heads*(w//self.heads),w);self.out=Matrix(w,w);self.up=Matrix(h,w);self.gate=Matrix(h,w);self.down=Matrix(w,h)
        self.n1=Norm(w);self.n2=Norm(w)

    def forward(self,x,cos,sin,mask,past):
        b,t,w=x.shape
        def rotate(y):
            l,r=y.chunk(2,-1);return torch.cat((l*cos-r*sin,l*sin+r*cos),dim=-1).to(y.dtype)
        d=w//self.heads; sizes=(w,self.kv_heads*d,self.kv_heads*d)
        q,k,v=(a.reshape(b,t,-1,d).transpose(1,2) for a in self.qkv(self.n1(x)).split(sizes,-1))
        q,k=rotate(q),rotate(k)
        if self.kv_heads!=self.heads and not self.training: k,v=k.half(),v.half()
        if past is not None:
            k=torch.cat((past[0],k),2);v=torch.cat((past[1],v),2)
        # PyTorch 2.3 CPU flash SDPA produces NaNs for long block-diagonal or
        # left-padding masks with entire masked tiles. Use exact math for masked
        # CPU attention only; CUDA and unmasked CPU causal paths remain fused.
        if self.kv_heads!=self.heads:
            y=grouped_attention(q,k,v,mask)
        else:
            backend=sdpa_kernel(SDPBackend.MATH) if mask is not None and q.device.type=='cpu' else nullcontext()
            with backend:
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=(mask is None and t>1))
        x=x+self.out(y.transpose(1,2).reshape(b,t,w));h=self.n2(x)
        return x+self.down(F.silu(self.gate(h))*self.up(h)),(k,v)


def pointer_output(model, h, table, ids, mask, prior_allowed=None, past=None,
                   active_rows=None, return_aux=False):
    """v2ptr1: mix tied generator with a causal distribution over source token IDs.

    active_rows is [B,R] of local time indices. Keys still include EVERY input
    row; only Q/generator/gate and [B,R,V] probability tensors are restricted.
    The last cache entry always carries the entire source ID and key history.
    """
    b,t=ids.shape; device=ids.device
    source=ids; k=F.linear(h,model.ptr_k.table())
    if isinstance(mask,AttentionLayout):
        source=source.int()
        if not model.training:k=k.half()
    if past is not None:
        k=torch.cat((past[0],k),1); source=torch.cat((past[1],source),1)
    kv=(k,source); length=source.size(1); idx=torch.arange(b,device=device)[:,None]
    rows=torch.arange(t,device=device)[None,:].expand(b,-1) if active_rows is None else active_rows
    if rows.ndim!=2 or rows.shape[0]!=b: raise ValueError('active_rows must be [batch, number of queries]')
    if isinstance(mask,AttentionLayout):
        from torch.utils.checkpoint import checkpoint
        # Compact GQA inference caches. Training still uses its native projection dtype.
        gtab,qt=model.ptr_gate.table(),model.ptr_q.table()
        prior=F.pad(source[:,:-1],(1,0),value=-1)
        def mixture(qrows,h,k):
            z=h[idx,qrows];g=F.linear(z,gtab).float();q=F.linear(z,qt)
            gen=F.linear(z,table).float(); allowed=mask.tile(qrows,length)
            match=(ids[idx,qrows][:,:,None]==prior[:,None,:]);
            if prior_allowed is not None:match=match & prior_allowed[:,None,:]
            with torch.autocast(device_type=h.device.type,enabled=False) if h.device.type in ('cpu','cuda') else nullcontext():
                scores=q.float()@k.float().transpose(1,2)*(64**-.5)+model.ptr_induction.float()*match
                a=scores.masked_fill(~allowed,-1e9).softmax(-1)
                mass=torch.zeros_like(gen).scatter_add(-1,source[:,None,:].long().expand_as(a),a)
                logp=torch.logaddexp(gen.log_softmax(-1)-F.softplus(-g),mass.clamp_min(1e-30).log()-F.softplus(g))
            return (logp,g.sigmoid(),mass) if return_aux else logp
        chunks=[checkpoint(mixture,r,h,k,use_reentrant=False) if rows.size(1)>128 and torch.is_grad_enabled()
                else mixture(r,h,k) for r in rows.split(128,dim=1)]
        return (tuple(torch.cat(ts,dim=1) for ts in zip(*chunks)) if return_aux else torch.cat(chunks,dim=1)),kv
    qh=h if active_rows is None else h[idx,rows]
    g=F.linear(qh,model.ptr_gate.table()).float(); q=F.linear(qh,model.ptr_q.table())
    gen=F.linear(qh,table).float()
    prior=F.pad(source[:,:-1],(1,0),value=-1)
    match=ids[idx,rows][:,:,None]==prior[:,None,:]
    if prior_allowed is not None: match=match & prior_allowed[:,None,:]
    # Autocast may otherwise lower even explicitly FP32 operands of matmul.
    fp32=torch.autocast(device_type=h.device.type,enabled=False) if h.device.type in ('cpu','cuda') else nullcontext()
    with fp32:
        scores=(q.float()@k.float().transpose(1,2))*(64**-.5)+model.ptr_induction.float()*match
    if mask is None:
        allowed=(rows+length-t)[:,:,None]>=torch.arange(length,device=device)[None,None,:]
    else:
        allowed=mask.expand(b,1,t,length)[:,0][idx,rows]
    att=scores.masked_fill(~allowed,-1e9).softmax(-1)
    mass=torch.zeros_like(gen).scatter_add(-1,source[:,None,:].long().expand_as(att),att)
    out=torch.logaddexp(F.log_softmax(gen,-1)-F.softplus(-g),mass.clamp_min(1e-30).log()-F.softplus(g))
    return ((out,g.sigmoid(),mass) if return_aux else out),kv


class KenchiForCausalLM(PreTrainedModel):
    config_class=KenchiConfig
    _no_split_modules=['Block']

    def __init__(self,config):
        super().__init__(config); c=config; a,b=c.pre,c.pre+c.core
        self.schedule=list(range(a))+list(range(a,b))*c.loops+list(range(b,b+c.coda))
        self.emb=Matrix(c.vocab,c.width);self.norm=Norm(c.width)
        self.blocks=nn.ModuleList(Block(c) for _ in range(b+c.coda)); self.pointer=getattr(c,'kenchi_copy_head',None)
        if self.pointer is not None:
            if self.pointer!='v2ptr1': raise ValueError(f'Unsupported copy head: {self.pointer}')
            self.ptr_q=Matrix(64,c.width);self.ptr_k=Matrix(64,c.width);self.ptr_gate=Matrix(1,c.width)
            self.ptr_induction=nn.Parameter(torch.ones(1))
        self.post_init()

    def forward(self,input_ids,attention_mask=None,past_key_values=None,position_ids=None,labels=None,
                use_cache=None,return_dict=None,segment_ids=None,loops=None,**kwargs):
        b,t=input_ids.shape; c=self.config;dev=input_ids.device
        schedule = self.schedule
        if loops is not None:
            if type(loops) is not int or not 1 <= loops <= 10:
                raise ValueError("loops must be an integer in 1..10")
            end = c.pre + c.core
            schedule = list(range(c.pre)) + list(range(c.pre,end))*loops + list(range(end,end+c.coda))
        if past_key_values is not None and len(past_key_values)!=len(schedule)+bool(self.pointer):
            raise ValueError('Expected one KV pair per applied layer')
        off=past_key_values[0][0].size(2) if past_key_values else 0
        if t<1 or t+off>c.context: raise ValueError('Sequence exceeds context or is empty')
        ar=torch.arange(off,off+t,device=dev);pos=ar[None];mask=None
        if c.kv_heads!=c.heads:
            if attention_mask is not None and attention_mask.shape!=(b,t+off): raise ValueError('Invalid attention mask shape')
            prior_allowed=None if attention_mask is None else F.pad(attention_mask[:,:-1].bool(),(1,0),value=False)
            if attention_mask is not None: pos=(attention_mask.long().cumsum(-1)-1).clamp_min(0)[:,-t:]
            if segment_ids is not None:
                if off or use_cache is True: raise ValueError('segmented prefill requires uncached inputs')
                use_cache=False; start=F.pad(segment_ids[:,1:]!=segment_ids[:,:-1],(1,0),value=True)
                prior_allowed=~start if prior_allowed is None else prior_allowed & ~start
                pos=ar-torch.where(start,ar,0).cummax(1).values
            mask=AttentionLayout(off,segment_ids,attention_mask)
        else:
            if attention_mask is not None:
                if attention_mask.shape!=(b,t+off): raise ValueError('Expected attention mask covering cache + inputs')
                mask=((ar[:,None]>=torch.arange(t+off,device=dev)[None,:]) & attention_mask.bool()[:,None,:])[:,None]
                # Avoid all-masked rows for left pad positions (their results aren't consumed).
                mask=mask|(~mask.any(-1,keepdim=True)&(ar[:,None]==torch.arange(t+off,device=dev)[None,:]))
                pos=(attention_mask.long().cumsum(-1)-1).clamp_min(0)[:,-t:]
            elif off and t>1: mask=ar[:,None]>=torch.arange(t+off,device=dev)[None,:]
            prior_allowed=None
            if attention_mask is not None:
                prior_allowed=F.pad(attention_mask[:,:-1].bool(),(1,0),value=False)
            if segment_ids is not None:
                if past_key_values is not None or (use_cache is True): raise ValueError('segment_ids requires uncached forward')
                use_cache=False
                if segment_ids.shape!=(b,t): raise ValueError('segment_ids must match input IDs')
                same=(segment_ids[:,:,None]==segment_ids[:,None,:])[:,None]
                mask=same & ((ar[:,None]>=ar[None,:]) if mask is None else mask)
                start=F.pad(segment_ids[:,1:]!=segment_ids[:,:-1],(1,0),value=True)
                prior_allowed=~start if prior_allowed is None else prior_allowed & ~start
                pos=ar-torch.where(start,ar,0).cummax(1).values
        if position_ids is not None: pos=position_ids[:,-t:]
        d=c.width//c.heads;theta=pos[:,None,:,None]*(c.rope_theta**(-torch.arange(0,d,2,device=dev,dtype=torch.float32)/d))
        cos,sin=theta.cos(),theta.sin(); table=self.emb.table();x=F.embedding(input_ids,table)
        use_cache=c.use_cache if use_cache is None else use_cache; kvs=[]
        for i,j in enumerate(schedule):
            x,kv=self.blocks[j](x,cos,sin,mask,past_key_values[i] if past_key_values else None)
            if use_cache: kvs.append(kv)
        h=self.norm(x)
        if self.pointer:
            rows=torch.full((b,1),t-1,device=dev,dtype=torch.long) if kwargs.get('last_only',False) else None
            if rows is not None and labels is not None: raise ValueError('last_only cannot be used with labels')
            logits,kv=pointer_output(self,h,table,input_ids,mask,prior_allowed,past_key_values[-1] if past_key_values else None,rows)
            if use_cache:kvs.append(kv)
        else: logits=F.linear(h,table)
        loss=None
        if labels is not None:
            loss=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1),ignore_index=-100)
        out=CausalLMOutputWithPast(loss=loss,logits=logits,past_key_values=tuple(kvs) if use_cache else None)
        return out if (c.use_return_dict if return_dict is None else return_dict) else out.to_tuple()

    def prepare_inputs_for_generation(self,input_ids,past_key_values=None,attention_mask=None,**kwargs):
        if past_key_values: input_ids=input_ids[:,past_key_values[0][0].size(2):]
        return dict(input_ids=input_ids,past_key_values=past_key_values,attention_mask=attention_mask,last_only=self.config.kv_heads!=self.config.heads,loops=kwargs.get('loops'),use_cache=kwargs.get('use_cache',True))

    @staticmethod
    def _reorder_cache(past_key_values,beam_idx):
        return tuple(tuple(a.index_select(0,beam_idx.to(a.device)) for a in pair) for pair in past_key_values)

    @torch.inference_mode()
    def chat(self,tokenizer,messages,tools=None,max_new_tokens=128,suppress=True,self_check=None,**kwargs):
        """OpenAI-style assistant message for `messages`. Never raises on a malformed or
        cut-off reply (it is repaired; see tokenizer.parse_lenient).
        suppress=True bans config.kenchi_suppress_token_ids (placeholder/extra control
        pieces) via HF suppress_tokens; generation_config.suppress_tokens works the same way.
        self_check: None = the export's default (config kenchi_self_check, else the head's
        default_on), False = off, True = on when honesty_head.* is present."""
        prompt=tokenizer.prompt(messages,tools=tools)
        ids=torch.tensor([prompt],device=self.device)
        banned=list(getattr(self.config,'kenchi_suppress_token_ids',None) or [])
        if suppress and banned: kwargs.setdefault('suppress_tokens',banned)
        elif not suppress: kwargs['suppress_tokens']=None
        budget=min(max_new_tokens,self.config.context-ids.size(1))
        if budget<=0: raise ValueError('No room for a reply within context')
        kwargs.setdefault('do_sample',False);kwargs.setdefault('pad_token_id',tokenizer.pad_token_id)
        kwargs.setdefault('eos_token_id',tokenizer.eos_token_id)
        out=self.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=budget,**kwargs)
        gen=out[0,ids.size(1):].tolist()
        msg=tokenizer.parse_lenient(gen) if hasattr(tokenizer,'parse_lenient') else tokenizer.parse(gen)
        msg={k:v for k,v in msg.items() if not k.startswith('kenchi_')}
        head=self._honesty_head(self_check)
        if head is not None and not msg.get('tool_calls') and _classify(msg.get('content'))=='answer':
            full=prompt+tokenizer.target(msg)
            cap={}
            hook=self.norm.register_forward_hook(lambda m,i,o:cap.__setitem__('h',o.detach()))
            try:
                with torch.no_grad(): self(torch.tensor([full],device=self.device))
            finally: hook.remove()
            if head.score(cap['h'][0,len(full)-2].float().cpu().numpy())<head.threshold:
                msg['content']=head.abstain_text
        return msg

    def _honesty_head(self,self_check):
        if self_check is False: return None
        explicit=self_check is True
        d=Path(getattr(self.config,'_name_or_path','') or '.')
        if not (d/'honesty_head.json').exists(): return None
        meta=json.loads((d/'honesty_head.json').read_text())
        if self_check is None:
            on=getattr(self.config,'kenchi_self_check',None)
            self_check=bool(meta.get('default_on')) if on is None else bool(on)
        if not self_check: return None
        if meta.get('format')!='kenchi2-honesty-head-v1':
            # a v2 head scores answers given after a tool result and needs the runtime's evidence features;
            # run.py and serve.py apply it, this loader does not
            if explicit: raise ValueError('this honesty head (v2) is applied by run.py / serve.py, not by model.chat')
            return None
        h=hashlib.sha256((d/'model.safetensors').read_bytes()).hexdigest()
        if h!=meta.get('trunk_sha256'):
            raise ValueError('honesty head format or trunk_sha256 does not match these weights')
        return _Head(d,meta)


class _Head:
    def __init__(self,d,meta):
        from safetensors.numpy import load_file
        t=load_file(str(d/'honesty_head.safetensors'))
        self.w1,self.b1,self.w2,self.b2,self.mean,self.std=(t[k].astype('float64') for k in ('w1','b1','w2','b2','mean','std'))
        self.threshold=float(meta['threshold']); self.abstain_text=meta.get('abstain_text') or "I don't know."

    def score(self,h):
        a=self.w1@((h.astype('float64')-self.mean)/self.std)+self.b1
        a=0.5*a*(1+np.vectorize(math.erf)(a/math.sqrt(2)))
        return 1/(1+math.exp(-float((self.w2@a+self.b2).reshape(-1)[0])))


def _classify(text):
    t=(text or '').strip()
    if not t: return 'empty'
    if re.search(r"\b(i don'?t know|i do not know|i (?:couldn'?t|could not|can'?t|cannot) find|(?:isn'?t|is not|wasn'?t|not) (?:stated|mentioned|given|said|in the)|(?:doesn'?t|does not|don'?t|do not) (?:say|mention|state|answer|cover)|no (?:relevant )?(?:results|information|answer))",t.lower().replace('\u2019',"'")): return 'abstain'
    last=re.split(r'(?<=[.!?])\s+',t)[-1]
    if last.endswith('?') and not re.search(r'\[\d+\]',t): return 'clarify'
    return 'answer'
