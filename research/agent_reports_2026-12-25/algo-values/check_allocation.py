"""The patched harness inside research/explore_allocation.py (copy), one layer, CPU."""
import sys, numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False); sys.path.insert(0,"applied/integration/research")
import explore_allocation as ea; ex=ea.ex
ea.QUANTIZERS["evq"]=("evq","mid+clip")                                         # the only line to add there
R="../realdata/"; l=20; f=lambda n:torch.from_numpy(np.load(R+n).astype(np.float32)); m=np.load(R+"moments.npz"); W=f(f"L{l:02d}_wo.npy")
class P:                                                                         # stand-ins for the model
    def __init__(s,**k): s.__dict__.update(k)
class Rows: rows=staticmethod(lambda at: W)
model=P(model=P(layers={l:P(self_attn=P(o_proj=P(packed=Rows)))})); stats={l:{**{n:torch.from_numpy(m[f"L{l:02d}_{n}"]).double() for n in "qkv"},"n":1}}
maps={}
for kind in ("diag","evq"): ex.fit(model,None,stats,[kind,kind],1e-2,"cpu"); maps[kind]=ex.S.mk,ex.S.mv
assert len(maps["evq"][0][l])==2 and len(maps["evq"][1][l])==3 and torch.equal(maps["evq"][0][l][0],maps["diag"][0][l][0])
q,k,v=(f(f"tune1_L{l:02d}_{n}.npy")[None] for n in "qkv"); T=q.shape[2]; mask=torch.full((T,T),-1e9).triu(1); mod=P(layer_idx=l)
ex.S.bits=None; Y=ea.attention(mod,q,k,v,mask,128**-.5)[0]
for name,b in (("diag",(3,2)),("evq",(3,2)),("evq",(3,1.5)),("evq",(3,2.5)),("evq",([3]*8,[2]*8))):
    ea.use(maps,name); ea.A.skip=1; ex.S.bits={l:b}; print(name,b if not isinstance(b[0],list) else "per head 3,2",round(float((ea.attention(mod,q,k,v,mask,128**-.5)[0]-Y).pow(2).sum()/Y.pow(2).sum()),5))
print("allocation script ok")
