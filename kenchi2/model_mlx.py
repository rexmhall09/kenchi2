"""MLX training and native packed inference. Cache is per *application*, not block."""
import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from .packing import shape, order, write_hf_config


MASTER_MLX_VERSION = '0.32.4'


def require_master_runtime():
    # The kernel's affine endpoint convention is version- AND backend-specific.
    # Reading int32 packed words requires no rounding and remains portable.
    if mx.__version__ != MASTER_MLX_VERSION or mx.default_device().type != mx.gpu or not mx.metal.is_available():
        raise RuntimeError(f'Kenchi FP32 master QAT/packing requires MLX {MASTER_MLX_VERSION} on Metal GPU; '
                           f'got MLX {mx.__version__} on {mx.default_device()}. Use load_packed for inference.')


def quant(w):
    require_master_runtime()
    if w.dtype != mx.float32: raise TypeError('Kenchi QAT requires FP32 master weights')
    return mx.quantize(mx.stop_gradient(w), group_size=32, bits=4)


class Matrix(nn.Module):
    def __init__(self, rows, cols, packed):
        super().__init__()
        if packed:
            self.q = mx.zeros((rows,cols//8),mx.uint32)
            self.scales = self.biases = mx.zeros((rows,cols//32))
        else:
            self.weight = mx.random.normal((rows,cols)) * (cols**-.5)

    def table(self):
        w = self.weight
        return mx.dequantize(*quant(w),group_size=32,bits=4) + (w-mx.stop_gradient(w))

    def pack(self):
        if 'weight' in self:
            self.q,self.scales,self.biases = quant(self.weight)
            mx.eval(self.q,self.scales,self.biases)
            del self.weight

    def __call__(self,x,table=None):
        if table is not None:
            return x @ table.T
        return mx.quantized_matmul(x,self.q,self.scales,self.biases,transpose=True,group_size=32,bits=4)

    def lookup(self,ids,table):
        if table is not None:
            return table[ids]
        return mx.dequantize(self.q[ids],self.scales[ids],self.biases[ids],group_size=32,bits=4)


class GQALayout:
    def __init__(self,off,segment=None):self.off,self.segment=off,segment
    def tile(self,rows,end):
        allowed=mx.arange(end)<=rows[:,:,None]+self.off
        if self.segment is not None:
            seg=self.segment;ids=seg[mx.arange(seg.shape[0])[:,None],rows]
            allowed=allowed & (ids[:,:,None]==seg[:,None,:end])
        return allowed


class Block(nn.Module):
    def __init__(self,w,h,heads,packed,kv_heads=None,theta=10000.):
        super().__init__()
        self.heads=heads; self.kv_heads=kv_heads or heads; self.theta=theta
        self.n1=nn.RMSNorm(w,eps=1e-5); self.n2=nn.RMSNorm(w,eps=1e-5)
        self.qkv=Matrix(w+2*self.kv_heads*(w//heads),w,packed); self.out=Matrix(w,w,packed)
        self.gate=Matrix(h,w,packed); self.up=Matrix(h,w,packed); self.down=Matrix(w,h,packed)

    def matrices(self):
        return (self.qkv,self.out,self.gate,self.up,self.down)

    def __call__(self,x,tables,mask,offset,pos,past):
        b,t,w=x.shape; d=w//self.heads
        def rope(a):
            if pos is None:
                return mx.fast.rope(a,d,traditional=False,base=self.theta,scale=1.,offset=offset)
            theta=pos[:,None,:,None]*(self.theta**(-mx.arange(0,d,2)/d))
            l,r=mx.split(a,2,axis=-1); c,s=mx.cos(theta),mx.sin(theta)
            return mx.concatenate([l*c-r*s,l*s+r*c],axis=-1).astype(a.dtype)
        kw=self.kv_heads*d
        q,k,v=(z.reshape(b,t,-1,d).transpose(0,2,1,3)
               for z in mx.split(self.qkv(self.n1(x),tables[0]),[w,w+kw],axis=-1))
        q,k=rope(q),rope(k)
        if self.kv_heads!=self.heads and not self.training:k,v=k.astype(mx.float16),v.astype(mx.float16)
        if past is not None:
            k=mx.concatenate([past[0],k],axis=2); v=mx.concatenate([past[1],v],axis=2)
        if self.kv_heads!=self.heads:
            chunks=[]
            for i in range(0,t,128):
                e=min(t,i+128);end=e+offset
                rows=mx.broadcast_to(mx.arange(i,e)[None],(b,e-i))
                def attend(qt,kt,vt,r):
                    m='causal' if mask.segment is None else mask.tile(r,kt.shape[2])[:,None]
                    return mx.fast.scaled_dot_product_attention(qt,kt.astype(qt.dtype),vt.astype(qt.dtype),scale=d**-.5,mask=m)
                kernel=mx.checkpoint(attend) if t>128 and self.training else attend
                chunk=kernel(q[:,:,i:e],k[:,:,:end],v[:,:,:end],rows)
                if not self.training and t>128: mx.eval(chunk)
                chunks.append(chunk)
            y=mx.concatenate(chunks,axis=2)
        else: y=mx.fast.scaled_dot_product_attention(q,k,v,scale=d**-.5,mask=mask)
        x=x+self.out(y.transpose(0,2,1,3).reshape(b,t,w),tables[1]); h=self.n2(x)
        return x+self.down(nn.silu(self.gate(h,tables[2]))*self.up(h,tables[3]),tables[4]),(k,v)


class Decoder(nn.Module):
    def __new__(cls,cfg,packed=False):
        if cls is Decoder and cfg.get('kenchi_copy_head')=='v2ptr1' and cfg.get('kv_heads',cfg['heads'])!=cfg['heads']:
            return super().__new__(GQAPointerDecoder)
        return super().__new__(cls)

    def __init__(self,cfg,packed=False):
        super().__init__(); self.cfg=c=shape(cfg); self.schedule=order(c)
        if not packed: require_master_runtime()
        self.emb=Matrix(c['vocab'],c['width'],packed)
        self.blocks=[Block(c['width'],c['hidden'],c['heads'],packed,c.get('kv_heads'),c.get('rope_theta',10000.)) for _ in range(c['pre']+c['core']+c['coda'])]
        self.norm=nn.RMSNorm(c['width'],eps=1e-5)

    def new_cache(self):
        return [None]*len(self.schedule)

    def __call__(self,ids,cache=None,segment_ids=None,position_ids=None):
        b,t=ids.shape; off=0
        if cache is not None:
            if len(cache)!=len(self.schedule) or segment_ids is not None or position_ids is not None:
                raise ValueError('cache requires unpadded, unsegmented inputs')
            if cache[0] is not None: off=cache[0][0].shape[2]
        if not t or t+off>self.cfg['context']: raise ValueError('Sequence exceeds context or is empty')
        mask='causal'; pos=position_ids
        if segment_ids is not None:
            ar=mx.arange(t)
            if self.cfg.get('kv_heads',self.cfg['heads'])==self.cfg['heads']: mask=((segment_ids[:,:,None]==segment_ids[:,None,:]) & (ar[:,None]>=ar[None,:]))[:,None]
            if pos is None:
                start=mx.concatenate([mx.ones((b,1),mx.bool_),segment_ids[:,1:]!=segment_ids[:,:-1]],axis=1)
                pos=ar-mx.cummax(mx.where(start,ar,0),axis=1)
        elif off and self.cfg.get('kv_heads',self.cfg['heads'])==self.cfg['heads']:
            mask=None if t==1 else mx.arange(t+off)[None,:] <= (off+mx.arange(t))[:,None]
        if self.cfg.get('kv_heads',self.cfg['heads'])!=self.cfg['heads']:mask=GQALayout(off,segment_ids)
        packed='q' in self.emb
        table=None if packed else self.emb.table()
        tables=[(None,)*5 if packed else tuple(m.table() for m in block.matrices()) for block in self.blocks]
        x=self.emb.lookup(ids,table)
        for i,j in enumerate(self.schedule):
            x,kv=self.blocks[j](x,tables[j],mask,off,pos,None if cache is None else cache[i])
            if cache is not None: cache[i]=kv
        return self.emb(self.norm(x),table)

    def pack(self):
        self.emb.pack()
        for b in self.blocks:
            for m in b.matrices(): m.pack()
        return self


def export_packed(model,directory):
    """Snapshot without modifying FP32 masters. Bundle HF adapter/tokenizer separately."""
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    weights={}
    for k,v in tree_flatten(model.parameters()):
        if k.endswith('.weight') and v.ndim==2:
            q,s,b=quant(v); prefix=k[:-6]
            weights.update({prefix+'q':q.view(mx.int32),prefix+'scales':s,prefix+'biases':b})
        else:
            weights[k]=v.view(mx.int32) if k.endswith('.q') else v
    mx.save_safetensors(str(directory/'model.safetensors'),weights,metadata={'format':'pt'})
    write_hf_config(directory,model.cfg)


class GQAPointerDecoder(Decoder):
    """Versioned long-context variant: physical 3-head KV, streamed copy head.

    .prefill(ids, cache) emits only the final query's log probabilities. Callable
    selection also accepts [B,R] query indices. No pointer/attention score tile
    exceeds 128 query rows; exact attention still requires quadratic FLOPs.
    """
    def __init__(self,cfg,packed=False):
        super().__init__(cfg,packed); w=self.cfg['width']; self.cfg['kenchi_copy_head']='v2ptr1'
        self.ptr_q=Matrix(64,w,packed);self.ptr_k=Matrix(64,w,packed);self.ptr_gate=Matrix(1,w,packed)
        self.ptr_induction=mx.ones((1,))

    def pack(self):
        super().pack()
        for m in (self.ptr_q,self.ptr_k,self.ptr_gate): m.pack()
        return self

    def new_cache(self): return [None]*(len(self.schedule)+1)

    def prefill(self,ids,cache):
        return self(ids,cache=cache,select=mx.full((ids.shape[0],1),ids.shape[1]-1,mx.int32))

    def __call__(self,ids,cache=None,segment_ids=None,position_ids=None,return_aux=False,select=None):
        b,t=ids.shape; off=0; bi=mx.arange(b)[:,None]
        if cache is not None:
            if len(cache)!=len(self.schedule)+1 or segment_ids is not None or position_ids is not None:raise ValueError('invalid GQA cache call')
            if cache[-1] is not None: off=cache[-1][1].shape[1]
        if not t or t+off>self.cfg['context']:raise ValueError('invalid length')
        pos=position_ids; start=None; ar=mx.arange(t)
        if segment_ids is not None:
            start=mx.concatenate([mx.ones((b,1),mx.bool_),segment_ids[:,1:]!=segment_ids[:,:-1]],axis=1)
            if pos is None:pos=ar-mx.cummax(mx.where(start,ar,0),axis=1)
        layout=GQALayout(off,segment_ids);packed='q' in self.emb
        tab=lambda m: None if packed else m.table()
        et=tab(self.emb); x=self.emb.lookup(ids,et)
        tables=[tuple(tab(m) for m in block.matrices()) for block in self.blocks]
        for i,j in enumerate(self.schedule):
            x,kv=self.blocks[j](x,tables[j],layout,off,pos,None if cache is None else cache[i]);
            if cache is not None:cache[i]=kv
        h=self.norm(x); k=self.ptr_k(h,tab(self.ptr_k)); src=ids.astype(mx.int32)
        if not self.training:k=k.astype(mx.float16)
        if off:k=mx.concatenate([cache[-1][0],k],axis=1);src=mx.concatenate([cache[-1][1],src],axis=1)
        if cache is not None:cache[-1]=(k,src)
        prior=mx.concatenate([mx.full((b,1),-1,mx.int32),src[:,:-1]],axis=1)
        rows=select if select is not None else mx.broadcast_to(ar[None],(b,t))
        if rows.ndim!=2 or rows.shape[0]!=b:raise ValueError('select must be [B,R]')
        qt,gt=tab(self.ptr_q),tab(self.ptr_gate)
        def mix(z,key,r,ind,et,qt,gt):
            gen=self.emb(z,et).astype(mx.float32);q=self.ptr_q(z,qt).astype(mx.float32);g=self.ptr_gate(z,gt).astype(mx.float32)
            match=ids[bi,r][:,:,None]==prior[:,None,:]
            if start is not None:match=match & ~start[:,None,:]
            allowed=layout.tile(r,src.shape[1]);score=q@key.astype(mx.float32).transpose(0,2,1)*.125+ind*match
            att=mx.softmax(mx.where(allowed,score,-1e9),axis=-1)
            mass=mx.zeros_like(gen).at[mx.arange(b)[:,None,None],mx.arange(r.shape[1])[None,:,None],src[:,None,:]].add(att)
            lp=mx.logaddexp(nn.log_softmax(gen,axis=-1)-nn.softplus(-g),mx.log(mx.maximum(mass,1e-30))-nn.softplus(g))
            return (lp,mx.sigmoid(g),mass) if return_aux else lp
        outputs=[]
        for i in range(0,rows.shape[1],128):
            r=rows[:,i:i+128]
            kernel=mx.checkpoint(mix) if not packed and self.training and rows.shape[1]>128 else mix
            out=kernel(h[bi,r],k,r,self.ptr_induction,et,qt,gt)
            if not self.training and rows.shape[1]>128: mx.eval(out)
            outputs.append(out)
        return tuple(mx.concatenate(ts,axis=1) for ts in zip(*outputs)) if return_aux else mx.concatenate(outputs,axis=1)


def decoder_for_config(cfg):
    head=cfg.get('kenchi_copy_head')
    if head is None: return Decoder
    if head=='v2ptr1' and cfg.get('kv_heads',cfg['heads'])!=cfg['heads']:return GQAPointerDecoder
    if head=='v2ptr1':
        from train.v2_model import PointerDecoder
        return PointerDecoder
    raise ValueError(f'Unsupported copy head: {head}')


def load_packed(directory):
    directory=Path(directory); cfg=json.loads((directory/'config.json').read_text())
    model=decoder_for_config(cfg)(cfg,packed=True)
    weights=mx.load(str(directory/'model.safetensors'))
    model.load_weights([(k,v.view(mx.uint32) if k.endswith('.q') else v) for k,v in weights.items()],strict=True)
    model.suppress_ids=[int(i) for i in cfg.get('kenchi_suppress_token_ids') or []]  # banned at decode time
    model.eval(); return model
