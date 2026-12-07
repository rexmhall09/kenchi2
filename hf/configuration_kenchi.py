"""Local Kenchi 2 packed decoder configuration; this is not Kenchi 1."""
import math
from transformers import PretrainedConfig


class KenchiConfig(PretrainedConfig):
    model_type='kenchi2'

    def __init__(self,vocab_size=16384,vocab=None,width=384,heads=6,pre=2,core=4,coda=2,loops=2,context=1024,hidden=None,**kwargs):
        super().__init__(**kwargs)
        self.vocab_size=self.vocab=int(vocab if vocab is not None else vocab_size)
        self.width,self.heads,self.pre,self.core,self.coda,self.loops,self.context=map(int,(width,heads,pre,core,coda,loops,context))
        self.hidden=int(hidden or (32*math.ceil(8*self.width/96)))
        self.kv_heads=int(getattr(self,'kv_heads',self.heads)); self.rope_theta=float(getattr(self,'rope_theta',10000.))
        if self.kv_heads<1 or self.heads%self.kv_heads or not math.isfinite(self.rope_theta) or self.rope_theta<=0:
            raise ValueError('Invalid GQA group count or RoPE base')
        self.num_key_value_heads=self.kv_heads; self.num_attention_heads=self.heads; self.head_dim=self.width//self.heads
        self.max_position_embeddings=self.context
        self.tie_word_embeddings=True # the head and input use the very same packed buffer
        self.use_cache=True
