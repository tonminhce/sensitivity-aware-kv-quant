"""Domain shift at layer 0, where K, Q, V of any text follow exactly from the embedding table (no model run)."""
from common import *
from weights import P as GG
from t3 import wpairs
from t1 import weight_var
import json, glob, inspect
import tokenizers
REPO=GG.parents[2]; HERE=Path(__file__).parent
# rows of the embedding table straight from the mapped file
import struct
info={}
src=inspect.getsource(ex.read_gguf).replace("def read_gguf(path: Path)","def find(path)").split("    for name, shape, kind, offset in infos:")[0]+"    return buf, base, {n:(s,k,o) for n,s,k,o in infos}\n"
ns=dict(vars(ex)); exec(src,ns); buf,base,infos=ns["find"](GG); shape,kind,off=infos["token_embd.weight"]; print("embedding",shape,"type",kind)
def emb(ids):
    n=shape[1]; rb={2:n//32*18,14:n//256*210,8:n//32*34}[kind]; rows=[]
    for i in ids:
        raw=np.asarray(buf[base+off+i*rb:base+off+(i+1)*rb])
        if kind==2:
            b=raw.reshape(-1,18); q=np.concatenate([b[:,2:]&15,b[:,2:]>>4],1).astype(np.int8)-8; dd=b[:,:2].copy().view(np.float16).astype(np.float32); x=(q*dd).reshape(-1)
        elif kind==8: b=raw.reshape(-1,34); x=(b[:,2:].view(np.int8)*b[:,:2].copy().view(np.float16).astype(np.float32)).reshape(-1)
        else:
            b=raw.reshape(-1,210); lo,hi=b[:,:128].reshape(-1,2,2,32),b[:,128:192].reshape(-1,2,1,32)
            q=(np.concatenate([lo&15,lo>>4],2)|np.concatenate([(hi>>s)&3 for s in (0,2,4,6)],2)<<4).astype(np.int8)-32
            dd=b[:,192:208].view(np.int8).astype(np.float32)*b[:,208:].copy().view(np.float16).astype(np.float32); x=(q.reshape(-1,16,16)*dd[...,None]).reshape(-1)
        rows.append(x)
    return torch.from_numpy(np.stack(rows))
w={n:torch.from_numpy(np.load(HERE/f"w0_attn_{n}.npy")) for n in ("q","k","v","norm","q_norm","k_norm")}
rms=lambda x: x/(x.pow(2).mean(-1,keepdim=True)+1e-6).sqrt()
def layer0(ids):
    x=rms(emb(ids))*w["norm"]; f=lambda n:(x@w[n].T).reshape(len(ids),-1,d).transpose(0,1)
    return rms(f("q"))*w["q_norm"],rms(f("k"))*w["k_norm"],f("v")
dev=json.loads((REPO/"benchmarks/j7_revision/dev_splits_v1.json").read_text()); art=lambda s,i:dev[s][i]["by_model"]["qwen3-1.7b"]["token_ids"][:512]
pos=torch.arange(512); q,k,v=layer0(art("tune",0)); print("max abs difference from the dumped tensors", *(float((a-load("tune0",0,n)).abs().max()) for a,n in ((rotate(q,pos),"q"),(rotate(k,pos),"k"),(v,"v"))))
tok=tokenizers.Tokenizer.from_file(str(REPO/"models/Qwen3-1.7B/tokenizer.json")); T={}
T["wiki (tune0)"]=art("tune",0); T["wiki (tune1)"]=art("tune",1)
enc=lambda s:tok.encode(s).ids[200:712]
T["python code"]=enc(Path(inspect.getfile(inspect)).read_text())
tut=glob.glob("/usr/share/vim/vim*/tutor/*"); pick=lambda x: next((p for p in tut if p.endswith("/"+x)),None)
for nm,p in (("Vietnamese",pick("tutor1.vi")),("Chinese",pick("tutor1.zh_cn")),("Russian",pick("tutor1.ru"))):
    if p: T[nm]=enc(Path(p).read_text(errors="replace"))
rng=np.random.default_rng(0); T["digits table"]=enc("\n".join(",".join(f"{x:.3f}" for x in rng.normal(size=8)) for _ in range(60))); T["random tokens"]=rng.integers(0,151643,512).tolist()
print({a:len(b) for a,b in T.items()})
wd=wo_diag(wo(0)); D={a:layer0(b) for a,b in T.items()}; cq,ck,cv=calib(0); E=1e-3; vv=lambda x:var(x)
fits={"rot":(torch.ones(H,d),torch.ones(H,d)),"weights":(half(turned(wpairs(0,"k"),pos),turned(wpairs(0,"q"),pos),E),half(weight_var(0,"v"),wd,E)),"calib (moments.npz)":(half(ck,cq,E),half(cv,wd,E))}
def aware(t,N=512,N0=0):
    q,k,v=D[t]; m=lambda x,n:[(N*a+N0*b)/(N+N0) for a,b in zip(pairs(x[:,:N]),wpairs(0,n))]
    return half(turned(m(k,"k"),pos),turned(m(q,"q"),pos),E),half((N*var(v[:,:N])+N0*weight_var(0,"v"))/(N+N0),wd,E)
for t in T: fits["fit "+t]=aware(t)
print("\nexcess factor, mean over 8 heads. columns = test text\n"+" "*24+"  ".join(f"{t[:13]:>13}" for t in T))
rows=list(fits)+["own first 16 + weights","own first 64 + weights"]
for side in ("K","V"):
    for f in rows:
        line=[]
        for t in T:
            q,k,v=D[t]; h=fits[f] if f in fits else aware(t,int(f.split()[2]),16)
            line.append(float((excess(var(rotate(k,pos)),var(rotate(q,pos)),h[0]) if side=="K" else excess(var(v),wd,h[1])).mean()))
        print(f"{side} {f:22}"+"  ".join(f"{x:13.3f}" for x in line))
