"""CPU self-check of explore_v9.py. (1) tiny random models of the three families, (2) real tensors of Qwen3-1.7B."""
import sys, math, importlib.util, torch, numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
HERE=Path(__file__).parent; sys.path.insert(0,str(HERE)); torch.set_num_threads(1); torch.set_grad_enabled(False)
spec=importlib.util.spec_from_file_location("v9",HERE/"explore_v9.py"); v9=importlib.util.module_from_spec(spec); spec.loader.exec_module(v9)
from transformers import AttentionInterface, Qwen3Config, Qwen3ForCausalLM, SmolLM3Config, SmolLM3ForCausalLM, Phi3Config, Phi3ForCausalLM
from transformers.masking_utils import AttentionMaskInterface, eager_mask
AttentionInterface.register("kvx",v9.attention); AttentionMaskInterface.register("kvx",eager_mask)
S=v9.S; kw=dict(vocab_size=96,hidden_size=128,intermediate_size=128,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,attn_implementation="kvx",pad_token_id=0)
def no64(x): return x.dtype==torch.float32
for name,cfg,cls in (("qwen3",Qwen3Config(**kw,head_dim=32),Qwen3ForCausalLM),("smollm3",SmolLM3Config(**kw,no_rope_layer_interval=2),SmolLM3ForCausalLM),("phi3 partial rotary",Phi3Config(**kw,partial_rotary_factor=0.75),Phi3ForCausalLM)):
    torch.manual_seed(0); model=cls(cfg).eval().float()
    for lay in model.model.layers:
        for n,m in lay.self_attn.named_children():
            if n.endswith("proj"):
                q=torch.randint(-8,8,(m.weight.shape[0],m.weight.shape[1]),dtype=torch.int8); s=torch.rand(m.weight.shape[0],m.weight.shape[1]//32)*0.02+0.005
                m.packed=v9.Packed(q,s,None); m.forward=m.packed.linear
    model.model.rotary_emb.register_forward_pre_hook(v9.shift_positions,with_kwargs=True); S.rotary=v9.rotary_table(model)
    ids=torch.randint(1,96,(1,64)); run=lambda: model(input_ids=ids,use_cache=False).logits
    S.bits=None; S.offset=0; seen={}
    hooks=[lay.self_attn.register_forward_pre_hook(lambda m,a,k: seen.update({m.layer_idx:k["hidden_states"] if "hidden_states" in k else a[0]}),with_kwargs=True) for lay in model.model.layers]
    S.stats={}; ref=run(); stats,S.stats=S.stats,None; [h.remove() for h in hooks]
    # un-rotated moments equal those of the projections themselves
    for l,lay in enumerate(model.model.layers):
        at=lay.self_attn; x=seen[l]; d=at.head_dim
        if hasattr(at,"qkv_proj"): k=at.qkv_proj(x)[0].split([4*d,2*d,2*d],-1)[1].reshape(64,2,d).transpose(0,1)
        else: k=at.k_proj(x)[0].reshape(64,2,d); k=(at.k_norm(k) if hasattr(at,"k_norm") else k).transpose(0,1)
        got=stats[l]["tk"][:,:d]; want=k.double().pow(2).mean(1); assert (got-want).abs().max()/want.max()<1e-5,(name,l)
    S.offset=1000; far=run(); assert (far-ref).abs().max()<2e-3*ref.abs().max(),(name,float((far-ref).abs().max()))
    S.context=1064; S.code,S.clip="mid",True
    for kind in ("tdiag","wdiag","wdiag16"):
        v9.fit(model,cfg,stats,[kind,kind],1e-2,"cpu")
        assert len(S.mk)==len(S.mv)==4
        S.bits=[(8,8)]*4; y=run(); S.bits=[(3,3)]*4; z=run(); assert (y-ref).abs().mean()<(z-ref).abs().mean()
        for store in (S.mk,S.mv):
            for p in store.values():
                assert all(no64(t) for t in p) and (p[0]@p[1]-torch.eye(p[0].shape[-1])).abs().max()<1e-4
                if kind=="wdiag16": assert all(no64(t) for t in (*vars(p).values(),) if torch.is_tensor(t)) and all(no64(t) for t in vars(p)["turn"])
        S.bits=None
    S.offset=0; print(name,"ok")
# (2) real tensors, layers 0, 5, 13: the maps of v9 against the offline study
import common as c, weights as W
from t1 import weight_var
cfg=Qwen3Config.from_pretrained(str(W.P.parents[1]/"Qwen3-1.7B")); from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
rot=Qwen3RotaryEmbedding(cfg); rot.register_forward_pre_hook(v9.shift_positions,with_kwargs=True)
LAY=(0,5,13); parts={}
for n,x in W.read_some(W.P,lambda n:n.startswith("blk.") and int(n.split(".")[1]) in LAY and n.split(".")[2] in v9.NAMES and n.split(".")[2][:4]=="attn"): parts[n[:-7]]=x
def layer(l):
    g=lambda n: parts[f"blk.{l}.{n}"]; P=lambda n: NS(packed=g(n)); N=lambda n: NS(weight=g(n))
    return NS(self_attn=NS(q_proj=P("attn_q"),k_proj=P("attn_k"),v_proj=P("attn_v"),o_proj=P("attn_output"),q_norm=N("attn_q_norm"),k_norm=N("attn_k_norm")),input_layernorm=N("attn_norm"))
model=NS(model=NS(layers=[layer(l) if l in LAY else None for l in range(28)],rotary_emb=rot)); S.rotary=v9.rotary_table(model); S.context=512; S.offset=0
stats={}
for a in ("calibration0","calibration1","tune1"):
    for l in LAY:
        S.stats=stats; q,k,v=(c.load(a,l,n)[None] for n in "qkv"); S.bits=None; v9.attention(NS(layer_idx=l),q,k,v,None,128**-.5)
S.stats=None; mask=torch.full((512,512),-math.inf).triu(1)[None,None]
print("KL of attention on tune0 (x100), all rows, Key only:   layer | kind | 2 3 4 bits | at positions 7680.. ")
for l in LAY:
    q,k,v=(c.load("tune0",l,n)[None] for n in "qkv")
    for kind in ("rot","diag","tdiag","wdiag","wdiag16"):
        line=[]
        for off in (0,7680):
            S.offset,S.context=off,off+512; t=torch.full((512,),off); Q,K=c.rotate(q,t),c.rotate(k,t); S.bits=None; p0=v9.attention(NS(layer_idx=l),Q,K,v,mask,128**-.5)[1]
            v9.fit(model,cfg,{l:stats[l]},[kind,kind],1e-2,"cpu")
            for b in (2,3,4):
                S.bits=[(b,16)]*28; p=v9.attention(NS(layer_idx=l),Q,K,v,mask,128**-.5)[1]
                line.append(100*float((p0*(p0.clamp(min=1e-30).log()-p.clamp(min=1e-30).log())).sum(-1).mean()))
        print(f"L{l:02d} {kind:8}"," ".join(f"{x:8.3f}" for x in line[:3])," | "," ".join(f"{x:8.3f}" for x in line[3:]))
print("self-check passed")
