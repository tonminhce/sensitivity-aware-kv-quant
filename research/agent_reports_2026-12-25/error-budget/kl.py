"""Stored KL files: share of blocks/articles, persistence between arms, NLL against KL."""
import json, numpy as np, math
from pathlib import Path
S=Path("/private/tmp/claude-501/s/395372284326/scratchpad"); X=Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory")
def rank(a): return np.argsort(np.argsort(a)).astype(float)
def sp(a,b): return np.corrcoef(rank(a),rank(b))[0,1]
def top(v,fr):
    v=np.sort(v.ravel())[::-1]; n=max(1,round(fr*len(v))); return v[:n].sum()/v.sum()
if __name__=="__main__":
  pass
print("== block level (64 positions): share of KL in top 1/5/10/25% of blocks; CV; implied max per-token CV if tokens independent")
src={"ex11 "+m:(X/f"ex11_tokens_{m}.json" if (X/f"ex11_tokens_{m}.json").exists() else S/f"ex11/tokens_{m}.json") for m in ("qwen3-1.7b","phi4-mini","smollm3-3b")}
src["ex16 qwen3-1.7b"]=S/"ex16/qwen3-1.7b/arms.json"; src["ex17 qwen3-1.7b"]=X/"ex17_long_qwen3-1.7b.json"
for n,f in src.items():
    d=json.loads(f.read_text()); rows=d["rows"]; arms=[k for k in rows[0] if k!="f16" and all(k in r for r in rows)]
    B={a:np.array([r[a][2] for r in rows]) for a in arms}
    B={a:b for a,b in B.items() if b.ndim==2 and b.size}
    pick=[a for a in B if a in ("2,2","3,3","4,4","3,3+u","2,2+u","4,4+u")] or [a for a in B if "stack" in a or "tcq" in a or "shape" in a or a.startswith("diag_3,3") or a.startswith("diag_4,4")or a.startswith("diag_2,2")]
    print(n,"rows",len(rows),"blocks",next(iter(B.values())).shape,"arms",len(B))
    for a in pick[:14]:
        b=B[a]; art=b.mean(1); pos=b.mean(0)
        print(f"  {a:26} KLx1000 {1e3*b.mean():8.2f}  top1/5/10/25% {top(b,.01):.2f} {top(b,.05):.2f} {top(b,.10):.2f} {top(b,.25):.2f}  CV {b.std()/b.mean():.2f}  first block/mean {pos[0]/b.mean():.2f} last {pos[-1]/b.mean():.2f}  articles max/min {art.max()/art.min():.1f}  ideal over blocks {0.5*math.log2(b.mean()/np.exp(np.log(np.maximum(b,1e-9)).mean())):.2f} bit")
    ks=pick[:14]
    c=[sp(np.log(B[a]).ravel(),np.log(B[b]).ravel()) for i,a in enumerate(ks) for b in ks[:i]]
    w=[sp((np.log(B[a])-np.log(B[a]).mean(1,keepdims=True)).ravel(),(np.log(B[b])-np.log(B[b]).mean(1,keepdims=True)).ravel()) for i,a in enumerate(ks) for b in ks[:i]]
    if c: print(f"  persistence of block rank between arms: Spearman median {np.median(c):.2f} [{min(c):.2f},{max(c):.2f}]; inside articles {np.median(w):.2f}")
print("\n== NLL against KL: sum of dNLL / sum of KL over articles, jackknife over articles")
files=[(p.stem,p) for p in sorted(X.glob("ex6_*.json"))+sorted(X.glob("ex9_all*.json"))+sorted(X.glob("ex11*.json"))+sorted(X.glob("ex13*.json"))+sorted(X.glob("ex17*.json"))]+[("ex16 qwen3-1.7b",S/"ex16/qwen3-1.7b/arms.json"),("ex9 smollm3",S/"ex9/smollm3-3b/arms.json")]
pool=[]
for n,p in files:
    d=json.loads(p.read_text()); rows=d.get("rows")
    if rows is None: print(n,list(d)); continue
    arms=[k for k in rows[0] if k!="f16" and all(k in r and "f16" in r for r in rows)]
    kl=np.array([[r[a][0] for a in arms] for r in rows]); dn=np.array([[r[a][1]-r["f16"][1] for a in arms] for r in rows])
    m=kl.mean(0)
    line=n+": "
    for lo,hi in ((0,.02),(.02,.05),(.05,.15),(.15,.5),(.5,3)):
        s=(m>=lo)&(m<hi)
        if s.sum():
            k,q=kl[:,s].mean(1),dn[:,s].mean(1); r=q.sum()/k.sum(); J=np.array([(q.sum()-q[i])/(k.sum()-k[i]) for i in range(len(k))]); se=math.sqrt((len(k)-1)/len(k)*((J-J.mean())**2).sum())
            line+=f"  KL<{hi}: {r:+.2f}±{se:.2f} ({s.sum()} arms)"
    print(line)
