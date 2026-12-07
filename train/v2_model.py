"""v2ptr1 experimental: causal learned pointer/generator, no host decisions.
ptr_q/ptr_k [64,width], ptr_gate [1,width] stored with native W4G32 format.
ptr_induction [1] FP32; QK attention / sqrt(64) + generic induction score.
"""
import json,shutil
from pathlib import Path
import mlx.core as mx,mlx.nn as nn
from kenchi2.model_mlx import Decoder,Matrix,export_packed
class PointerDecoder(Decoder):
    def __init__(self,cfg,packed=False):
        super().__init__(cfg,packed);w=self.cfg['width'];self.ptr_q=Matrix(64,w,packed);self.ptr_k=Matrix(64,w,packed);self.ptr_gate=Matrix(1,w,packed);self.ptr_induction=mx.array([1.]);self.cfg['kenchi_copy_head']='v2ptr1'
    def pack(self):
        super().pack()
        for m in (self.ptr_q,self.ptr_k,self.ptr_gate):m.pack()
        return self
    def new_cache(self):return [None]*(len(self.schedule)+1)
    def cue_bias(self,h,hq,raw,source,pmask,cache,off,segment_ids,packed,permute=False):
        b,n=hq.shape[:2];L=source.shape[1];C=self.cfg['vocab'];bi=mx.arange(b)[:,None,None];ti=mx.arange(n)[None,:,None];q=self.cue_q(hq,None if packed else self.cue_q.table());k=self.cue_k(h,None if packed else self.cue_k.table());
        if off:k=mx.concatenate([cache[-1][2],k],axis=1)
        # Aggregation uses only visible positions in the SAME segment. No roles or parsed fields.
        a=mx.softmax(mx.where(pmask,q@k.transpose(0,2,1)*(32**-.5),-1e9),axis=-1);m=mx.zeros((b,n,C),a.dtype).at[bi,ti,source[:,None,:]].add(a);lookup=(source+977)%C if permute else source
        strength=m[bi,ti,lookup[:,None,:]];cs=mx.concatenate([mx.zeros((b,n,1),a.dtype),mx.cumsum(strength,axis=-1)],axis=-1);j=mx.arange(L)[None,:];segstart=mx.zeros((b,L),mx.int32)
        if segment_ids is not None:
            new=mx.concatenate([mx.ones((b,1),mx.bool_),segment_ids[:,1:]!=segment_ids[:,:-1]],axis=1);segstart=mx.cummax(mx.where(new,j,0),axis=1)
        bias=mx.zeros_like(strength)
        for f,width in enumerate((4,12,32,96)):
            lo=mx.maximum(j-width,segstart);bias=bias+self.cue_scales[f]*(cs[:,:,:L]-cs[bi,ti,lo[:,None,:]])
        return bias,k
    def __call__(self,ids,cache=None,segment_ids=None,position_ids=None,return_aux=False,select=None,return_training_alignment=False,permute_cue=False):
        b,t=ids.shape;off=0;ar=mx.arange(t);pos=position_ids
        if cache is not None:
            if len(cache)!=len(self.schedule)+1 or segment_ids is not None or pos is not None:raise ValueError('invalid cached call')
            if cache[-1] is not None:off=cache[-1][1].shape[1]
        if not t or off+t>self.cfg['context']:raise ValueError('invalid length')
        causal=(ar+off)[:,None]>=mx.arange(t+off)[None,:];pmask=causal[None,:,:];bm='causal' if not off else (None if t==1 else causal)
        if segment_ids is not None:
            pmask=pmask & (segment_ids[:,:,None]==segment_ids[:,None,:]);bm=pmask[:,None]
            if pos is None:
                start=mx.concatenate([mx.ones((b,1),mx.bool_),segment_ids[:,1:]!=segment_ids[:,:-1]],axis=1);pos=ar-mx.cummax(mx.where(start,ar,0),axis=1)
        packed='q' in self.emb;table=None if packed else self.emb.table();x=self.emb.lookup(ids,table);tables=[(None,)*5 if packed else tuple(m.table() for m in block.matrices()) for block in self.blocks]
        for i,j in enumerate(self.schedule):
            x,kv=self.blocks[j](x,tables[j],bm,off,pos,None if cache is None else cache[i]);
            if cache is not None:cache[i]=kv
        h=self.norm(x);hq=h;query_ids=ids;bi=mx.arange(b)[:,None]
        if select is not None:
            if cache is not None:raise ValueError('selected output incompatible with cache')
            hq=h[bi,select];query_ids=ids[bi,select];pmask=mx.broadcast_to(pmask,(b,t,t))[bi,select];ar=mx.arange(select.shape[1])
        gen_logits=self.emb(hq,table);q,k,gate=[m(u,None if packed else m.table()) for m,u in ((self.ptr_q,hq),(self.ptr_k,h),(self.ptr_gate,hq))];source=ids
        if off:k=mx.concatenate([cache[-1][0],k],axis=1);source=mx.concatenate([cache[-1][1],ids],axis=1)
        bias=0.
        if 'cue_q' in self:
            bias,ck=self.cue_bias(h,hq,ids,source,pmask,cache,off,segment_ids,packed,permute_cue)
            if cache is not None:cache[-1]=(k,source,ck)
        elif cache is not None:cache[-1]=(k,source)
        prior=mx.concatenate([mx.full((b,1),-1,ids.dtype),source[:,:-1]],axis=1);match=query_ids[:,:,None]==prior[:,None,:]
        if segment_ids is not None:match=match & mx.concatenate([mx.zeros((b,1),mx.bool_),segment_ids[:,1:]==segment_ids[:,:-1]],axis=1)[:,None,:]
        ptr_logits=(q@k.transpose(0,2,1))*(64**-.5)+self.ptr_induction*match+bias;att=mx.softmax(mx.where(pmask,ptr_logits,-1e9),axis=-1);att_mass=mx.zeros_like(gen_logits).at[mx.arange(b)[:,None,None],ar[None,:,None],source[:,None,:]].add(att)
        # Stable mixture, sigma(gate) is the probability of generating rather than copying.
        out=mx.logaddexp(nn.log_softmax(gen_logits,axis=-1)-nn.softplus(-gate),mx.log(mx.maximum(att_mass,1e-30))-nn.softplus(gate))
        if return_training_alignment:return out,mx.where(pmask,ptr_logits,-1e9)
        return (out,mx.sigmoid(gate),att_mass) if return_aux else out

class AssociativeDecoder(PointerDecoder):
    """v2ptr2: experimental learned query-cue equality lookup within rolling source windows."""
    def __init__(self,cfg,packed=False):
        super().__init__(cfg,packed);w=self.cfg['width'];self.cue_q=Matrix(32,w,packed);self.cue_k=Matrix(32,w,packed);self.cue_scales=mx.array([4.,1.,.25,.0625]);self.cfg['kenchi_copy_head']='v2ptr2'
        if not packed:
            self.cue_q.weight=self.cue_q.weight*.1;self.cue_k.weight=self.cue_k.weight*.1
    def pack(self):
        super().pack();self.cue_q.pack();self.cue_k.pack();return self

def load_pointer(folder):
    folder=Path(folder);cfg=json.loads((folder/'config.json').read_text());cls={'v2ptr1':PointerDecoder,'v2ptr2':AssociativeDecoder}[cfg['kenchi_copy_head']];m=cls(cfg,True);w=mx.load(str(folder/'model.safetensors'));m.load_weights([(k,v.view(mx.uint32) if k.endswith('.q') else v) for k,v in w.items()]);m.eval();return m

def export_pointer(net,root,folder):
    folder=Path(folder);export_packed(net,folder);cp=folder/'config.json';cfg=json.loads(cp.read_text());cfg['kenchi_copy_head']=net.cfg['kenchi_copy_head'];cp.write_text(json.dumps(cfg,indent=2)+'\n');shutil.copy2(Path(root)/'tokenizer.model',folder/'tokenizer.model');return load_pointer(folder)
