"""Kenchi W4 format v1: rows of 32 FP32 weights; int32 words, low nibble first.

The affine grid follows MLX 0.32.4 Metal: upper extremum starts at zero,
choose the larger absolute endpoint (upper on ties), snap its zero point,
then nearest integer, ties away from zero. The grid includes that endpoint.
Metadata stays FP32 from QAT to export; no extra deployment rounding.
"""
import math


def gqa32k_config():
    """The production shape, *not* interchangeable with the same-count MHA proposal."""
    return dict(vocab=16384,width=1152,heads=18,kv_heads=3,hidden=3712,rope_theta=500000.,
                pre=2,core=4,coda=2,loops=2,context=32768,kenchi_copy_head='v2ptr1')


def shape(cfg):
    keys = ('vocab', 'width', 'heads', 'pre', 'core', 'coda', 'loops', 'context')
    c = {k: int(cfg[k]) for k in keys}
    w, heads = c['width'], c['heads']
    c['hidden'] = int(cfg.get('hidden', 32 * math.ceil(8*w / 96)))
    if (min(c[k] for k in ('width','heads','context','loops','vocab','hidden','core')) <= 0
        or min(c['pre'], c['coda']) < 0 or w % 32 or c['hidden'] % 32
        or w % heads or (w//heads) % 2):
        raise ValueError(f'Invalid Kenchi architecture: {c}')
    if 'kv_heads' in cfg:
        c['kv_heads']=int(cfg['kv_heads'])
        if c['kv_heads']<1 or heads%c['kv_heads']: raise ValueError('kv_heads must divide heads')
    if 'rope_theta' in cfg:
        c['rope_theta']=float(cfg['rope_theta'])
        if not math.isfinite(c['rope_theta']) or c['rope_theta']<=0: raise ValueError('invalid rope_theta')
    return c


def order(c):
    a,b = c['pre'], c['pre']+c['core']
    return list(range(a)) + list(range(a,b))*c['loops'] + list(range(b,b+c['coda']))


def _torch_grid(weight):
    """Compute unsigned nibble values and FP32 per-group metadata, with no gradient."""
    import torch
    if weight.dtype != torch.float32:
        raise TypeError('Kenchi QAT requires FP32 master weights; use autocast for BF16 compute')
    x = weight.detach().reshape(weight.size(0),-1,32)
    lo,hi = x.amin(-1),x.amax(-1).clamp_min(0)
    scale = ((hi-lo)/15).clamp_min(1e-7)
    side = lo.abs() > hi.abs()
    scale,edge = torch.where(side,scale,-scale),torch.where(side,lo,hi)
    def nearest(x):
        a = x.abs(); f = a.floor()
        return (f + ((a-f) >= 0.5))*x.sign()
    q0 = nearest(edge/scale)
    bias = torch.where(q0 == 0, 0.,edge)
    scale = torch.where(q0 == 0,scale,edge/q0)
    return nearest((x-bias[...,None])/scale[...,None]).clamp(0,15), scale, bias


def torch_qat(weight):
    nib,s,b = _torch_grid(weight)
    return (nib*s[...,None]+b[...,None]).flatten(-2) + (weight-weight.detach())


def torch_quantize(weight):
    import torch
    nib,scale,bias = _torch_grid(weight)
    nib=nib.to(torch.int32)
    shift = 4*torch.arange(8,device=weight.device,dtype=torch.int32)
    q = (nib.reshape(weight.size(0),-1,8) << shift).sum(-1,dtype=torch.int32)
    return q,scale,bias


def torch_dequantize(q, scales, biases):
    import torch
    shift = 4*torch.arange(8,device=q.device,dtype=torch.int32)
    n = ((q.unsqueeze(-1) >> shift) & 15).reshape(*scales.shape,32)
    return (n*scales.unsqueeze(-1) + biases.unsqueeze(-1)).flatten(-2)


def write_hf_config(directory,c):
    """Share native/torch export metadata; preserve tokenizer-specific mappings."""
    import json
    path=directory/'config.json'; cfg=json.loads(path.read_text()) if path.exists() else {}
    for field in ('kenchi_copy_head','rope_theta','kv_heads'):
        if field not in c: cfg.pop(field,None)
    cfg.update(c);cfg.update(model_type='kenchi2', architectures=['KenchiForCausalLM'], vocab_size=c['vocab'],
        max_position_embeddings=c['context'], tie_word_embeddings=True, kenchi_weight_format='w4g32-fp32-v1', kenchi_reference_quantizer='mlx-metal-0.32.4-affine')
    cfg.setdefault('auto_map',{}).update(AutoConfig='configuration_kenchi.KenchiConfig', AutoModelForCausalLM='modeling_kenchi.KenchiForCausalLM')
    for name,index in [('bos_token_id',1),('eos_token_id',2),('pad_token_id',3)]: cfg.setdefault(name,index)
    path.write_text(json.dumps(cfg,indent=2)+'\n')
