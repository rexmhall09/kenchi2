"""PyTorch FP32-master STE training and reference packed inference (no uint32 I/O)."""
import json
from pathlib import Path
import torch
from contextlib import nullcontext
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch import nn
from torch.nn import functional as F
from .packing import shape, order, torch_quantize, torch_dequantize, torch_qat


class Matrix(nn.Module):
    def __init__(self,rows,cols,packed):
        super().__init__()
        if packed:
            self.register_buffer('q',torch.zeros(rows,cols//8,dtype=torch.int32))
            self.register_buffer('scales',torch.zeros(rows,cols//32))
            self.register_buffer('biases',torch.zeros(rows,cols//32))
        else:
            self.weight=nn.Parameter(torch.randn(rows,cols)*(cols**-.5))

    def table(self):
        if hasattr(self,'weight'): return torch_qat(self.weight)
        return torch_dequantize(self.q,self.scales,self.biases)

    def pack(self):
        if hasattr(self,'weight'):
            for name,t in zip(('q','scales','biases'),torch_quantize(self.weight)):
                self.register_buffer(name,t)
            del self.weight

    def forward(self,x,table):
        return F.linear(x, self.table() if table is None else table)


class Norm(nn.Module):
    def __init__(self,w):
        super().__init__();self.weight=nn.Parameter(torch.ones(w))
    def forward(self,x):
        y=x.float();return (self.weight*(y*(y.square().mean(-1,keepdim=True)+1e-5).rsqrt())).to(x.dtype)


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
    if getattr(layout,'spans',None) is not None:
        # Independent causal SDPA calls preserve packed boundaries without a T*T mask.
        kk=k.to(q.dtype).repeat_interleave(group,dim=1)
        vv=v.to(q.dtype).repeat_interleave(group,dim=1)
        batch=[]
        for row, boundaries in enumerate(layout.spans):
            parts=[]
            for start,end in zip(boundaries,boundaries[1:]):
                sl=(slice(row,row+1),slice(None),slice(start,end))
                # An unfused CUDA math fallback would materialize quadratic scores at 32K.
                kernels = (sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION])
                           if q.is_cuda else nullcontext())
                with kernels:
                    parts.append(F.scaled_dot_product_attention(q[sl],kk[sl],vv[sl],is_causal=True))
            batch.append(torch.cat(parts,dim=2))
        return torch.cat(batch,dim=0)
    if layout.off==0 and k.size(2)==t and 0<t<=getattr(layout,'dense_max',0):
        # Training fast path (opt-in via Decoder.dense_attention_max_t): one fused SDPA
        # call with the full [B,1,T,T] segment-causal mask instead of 128-row tiles.
        # Same mask as the tiles; K/V repeated per query group (training only).
        allowed=layout.tile(torch.arange(t,device=q.device)[None,:].expand(b,-1),t)[:,None]
        kk=k.to(q.dtype).repeat_interleave(group,dim=1); vv=v.to(q.dtype).repeat_interleave(group,dim=1)
        backend=sdpa_kernel(SDPBackend.MATH) if q.device.type=='cpu' else nullcontext()
        with backend:
            return F.scaled_dot_product_attention(q,kk,vv,attn_mask=allowed)
    def attend(qt,ks,vs,rows):
        allowed=layout.tile(rows,ks.shape[2])[:,None]; pieces=[]
        backend=sdpa_kernel(SDPBackend.MATH) if q.device.type=='cpu' else nullcontext()
        with backend:
            for i in range(n):
                # expand along group is stride zero, never stored in the returned cache.
                kk=ks[:,i:i+1].to(q.dtype).expand(-1,group,-1,-1)
                vv=vs[:,i:i+1].to(q.dtype).expand(-1,group,-1,-1)
                if q.is_cuda: kk,vv=kk.contiguous(),vv.contiguous()  # fused CUDA kernels reject stride-0 heads
                pieces.append(F.scaled_dot_product_attention(qt[:,i*group:(i+1)*group],kk,vv,attn_mask=allowed))
        return torch.cat(pieces,dim=1)
    for i in range(0,t,tile):
        e=min(t,i+tile); end=layout.off+e
        args=(q[:,:,i:e],k[:,:,:end],v[:,:,:end],torch.arange(i,e,device=q.device)[None,:].expand(b,-1))
        out.append(checkpoint(attend,*args,use_reentrant=False) if t>tile and torch.is_grad_enabled() else attend(*args))
    return torch.cat(out,dim=2)


class Block(nn.Module):
    def __init__(self,w,h,heads,packed,kv_heads=None):
        super().__init__(); self.heads=heads;self.kv_heads=kv_heads or heads
        self.qkv=Matrix(w+2*self.kv_heads*(w//heads),w,packed); self.out=Matrix(w,w,packed)
        self.gate=Matrix(h,w,packed); self.up=Matrix(h,w,packed); self.down=Matrix(w,h,packed)
        self.n1=Norm(w); self.n2=Norm(w)

    def matrices(self):
        return self.qkv,self.out,self.gate,self.up,self.down

    def forward(self,x,tables,mask,cos,sin,past):
        b,t,w=x.shape
        def rope(a):
            lo,hi=a.chunk(2,-1)
            return torch.cat((lo*cos-hi*sin,lo*sin+hi*cos),dim=-1).to(a.dtype)
        d=w//self.heads; sizes=(w,self.kv_heads*d,self.kv_heads*d)
        q,k,v=(z.reshape(b,t,-1,d).transpose(1,2) for z in self.qkv(self.n1(x),tables[0]).split(sizes,-1))
        q,k=rope(q),rope(k)
        if self.kv_heads!=self.heads and not self.training: k,v=k.half(),v.half()
        if past is not None:
            k=torch.cat([past[0],k],dim=2); v=torch.cat([past[1],v],dim=2)
        # PyTorch 2.3 CPU flash SDPA produces NaNs for long block-diagonal or
        # left-padding masks with entire masked tiles. Use exact math for masked
        # CPU attention only; CUDA and unmasked CPU causal paths remain fused.
        if self.kv_heads!=self.heads:
            y=grouped_attention(q,k,v,mask)
        else:
            backend=sdpa_kernel(SDPBackend.MATH) if mask is not None and q.device.type=='cpu' else nullcontext()
            with backend:
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=(mask is None and t>1))
        x=x+self.out(y.transpose(1,2).reshape(b,t,w),tables[1]);h=self.n2(x)
        return x+self.down(F.silu(self.gate(h,tables[2]))*self.up(h,tables[3]),tables[4]),(k,v)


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
        step=getattr(model,'pointer_chunk',128)  # query rows per pointer chunk (exact for any value)
        chunks=[checkpoint(mixture,r,h,k,use_reentrant=False) if rows.size(1)>step and torch.is_grad_enabled()
                else mixture(r,h,k) for r in rows.split(step,dim=1)]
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


class Decoder(nn.Module):
    def __init__(self,cfg,packed=False):
        super().__init__(); self.cfg=c=shape(cfg); self.schedule=order(c)
        self.emb=Matrix(c['vocab'],c['width'],packed)
        self.blocks=nn.ModuleList(Block(c['width'],c['hidden'],c['heads'],packed,c.get('kv_heads')) for _ in range(c['pre']+c['core']+c['coda']))
        self.norm=Norm(c['width']); self.pointer=cfg.get('kenchi_copy_head')
        if self.pointer is not None:
            if self.pointer!='v2ptr1': raise ValueError(f'Unsupported copy head: {self.pointer}')
            c['kenchi_copy_head']=self.pointer;w=c['width']
            self.ptr_q=Matrix(64,w,packed);self.ptr_k=Matrix(64,w,packed);self.ptr_gate=Matrix(1,w,packed)
            self.ptr_induction=nn.Parameter(torch.ones(1))

    def new_cache(self,loops=None):
        if loops is not None and (type(loops) is not int or not 1 <= loops <= 10):
            raise ValueError('loops must be an integer in 1..10')
        schedule = self.schedule if loops is None else order(dict(self.cfg,loops=loops))
        return [None]*(len(schedule)+bool(self.pointer))

    def prefill(self,ids,cache,loops=None):
        """Populate all applied-layer KV slots but project only the final query."""
        rows=torch.full((ids.shape[0],1),ids.shape[1]-1,device=ids.device,dtype=torch.long)
        return self(ids,cache=cache,active_rows=rows,loops=loops)

    def forward(self,ids,cache=None,segment_ids=None,position_ids=None,active_rows=None,return_aux=False,
                loops=None, elastic_exits=False, key_valid=None):
        if loops is not None and (type(loops) is not int or not 1 <= loops <= 10):
            raise ValueError('loops must be in 1..10')
        schedule = self.schedule if loops is None else order(dict(self.cfg, loops=loops))
        if elastic_exits and (cache is not None or loops is None):
            raise ValueError('elastic exits require explicit loops and an uncached forward')
        b,t=ids.shape;off=0
        if cache is not None:
            if len(cache)!=len(schedule)+bool(self.pointer) or segment_ids is not None or position_ids is not None:
                raise ValueError('cache requires unpadded, unsegmented inputs')
            if cache[0] is not None: off=cache[0][0].shape[2]
        if not t or t+off>self.cfg['context']: raise ValueError('Sequence exceeds context or is empty')
        device=ids.device; ar=torch.arange(off,off+t,device=device);pos=ar[None];mask=None
        if segment_ids is not None:
            if self.cfg.get('kv_heads',self.cfg['heads'])==self.cfg['heads']: mask=((segment_ids[:,:,None]==segment_ids[:,None,:]) & (ar[:,None]>=ar[None,:]))[:,None]
            start=torch.cat([torch.ones((b,1),device=device,dtype=torch.bool),segment_ids[:,1:]!=segment_ids[:,:-1]],dim=1)
            pos=ar-torch.where(start,ar,0).cummax(1).values
        elif off and t>1 and self.cfg.get('kv_heads',self.cfg['heads'])==self.cfg['heads']: mask=torch.arange(off+t,device=device)[None,:]<=ar[:,None]
        if self.cfg.get('kv_heads',self.cfg['heads'])!=self.cfg['heads']:
            mask=AttentionLayout(off,segment_ids);mask.dense_max=getattr(self,'dense_attention_max_t',0)
        if (isinstance(mask,AttentionLayout) and key_valid is None and not off
                and (t>8192 or (device.type=="cpu" and t>128)) and (elastic_exits or loops is not None)):
            mask.spans = ([[0,t] for _ in range(b)] if segment_ids is None else
                          [row.nonzero().flatten().tolist()+[t] for row in start])
        if key_valid is not None:
            if not isinstance(mask,AttentionLayout) or segment_ids is not None or key_valid.shape != (b,off+t):
                raise ValueError('key_valid requires GQA and one validity flag per cached key')
            mask.valid = key_valid
            pos = (key_valid.long().cumsum(1)-1).clamp_min(0)[:,-t:]
        if position_ids is not None: pos=position_ids
        d=self.cfg['width']//self.cfg['heads'];theta=pos[:,None,:,None]*(self.cfg.get('rope_theta',10000.)**(-torch.arange(0,d,2,device=device,dtype=torch.float32)/d))
        cos,sin=theta.cos(),theta.sin()
        table=self.emb.table(); x=F.embedding(ids,table)
        packed=not hasattr(self.emb,'weight')
        tables=[(None,)*5 if packed else tuple(m.table() for m in b.matrices()) for b in self.blocks]
        def project(x):
            h=self.norm(x)
            if self.pointer:
                prior_allowed=None if segment_ids is None else ~start
                if key_valid is not None:
                    prior_allowed = F.pad(key_valid[:,:-1],(1,0),value=False)
                out,kv=pointer_output(self,h,table,ids,mask,prior_allowed,None if cache is None else cache[-1],active_rows,return_aux)
                if cache is not None: cache[-1]=kv
                return out
            if return_aux: raise ValueError('return_aux is only defined for v2ptr1')
            if active_rows is not None: h=h[torch.arange(b,device=device)[:,None],active_rows]
            return self.emb(h,table)
        if elastic_exits:
            from torch.utils.checkpoint import checkpoint
            pre = self.cfg['pre']
            end = pre + self.cfg['core']
            def blocks(x, indices):
                for j in indices:
                    x, _ = self.blocks[j](x,tables[j],mask,cos,sin,None)
                return x
            def exit_at(x):
                return project(blocks(x, range(end,len(self.blocks))))
            x = checkpoint(blocks,x,range(pre),use_reentrant=False)
            outputs = []
            for depth in range(1, loops+1):
                x = checkpoint(blocks,x,range(pre,end),use_reentrant=False)
                if depth == 2 or depth == loops:
                    outputs.append(checkpoint(exit_at,x,use_reentrant=False))
            return outputs
        for i,j in enumerate(schedule):
            x,kv=self.blocks[j](x,tables[j],mask,cos,sin,None if cache is None else cache[i])
            if cache is not None: cache[i]=kv
        return project(x)


    def pack(self):
        for m in list(self.modules()):
            if isinstance(m,Matrix): m.pack()
        return self


def load_packed(directory):
    from safetensors.torch import load_file
    directory=Path(directory);cfg=json.loads((directory/'config.json').read_text());model=Decoder(cfg,packed=True)
    model.load_state_dict(load_file(str(directory/'model.safetensors')),strict=True)
    model.suppress_ids=[int(i) for i in cfg.get('kenchi_suppress_token_ids') or []]  # banned at decode time
    return model.eval()


def from_mlx(model):
    """Copy training masters or packed integer bit patterns without requantization."""
    from mlx.utils import tree_flatten
    import numpy as np
    packed='q' in model.emb; out=Decoder(model.cfg,packed=packed)
    state={}
    for k,a in tree_flatten(model.parameters()):
        v=np.array(a); state[k]=torch.from_numpy(v.view(np.int32) if k.endswith('.q') else v)
    out.load_state_dict(state,strict=True); return out


def to_mlx(model):
    from .model_mlx import decoder_for_config
    import mlx.core as mx
    dest=decoder_for_config(model.cfg)(model.cfg,packed=hasattr(model.emb,'q'))
    dest.load_weights([(k,mx.array(v.detach().cpu().numpy()).view(mx.uint32) if k.endswith('.q')
                        else mx.array(v.detach().float().cpu().numpy())) for k,v in model.state_dict().items()],strict=True)
    return dest


@torch.no_grad()
def export_packed(model,directory):
    """Export directly on the training machine, without MLX or deleting master parameters."""
    from safetensors.torch import save_file
    from .packing import write_hf_config
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);state={}
    for k,v in model.state_dict().items():
        if k.endswith('.weight') and v.ndim==2:
            for suffix,t in zip(('q','scales','biases'),torch_quantize(v)):
                state[k[:-6]+suffix]=t.cpu().contiguous()
        else: state[k]=v.cpu().contiguous()
    save_file(state,str(directory/'model.safetensors'),metadata={'format':'pt'})
    write_hf_config(directory,model.cfg)
