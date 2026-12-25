import json, math, numpy as np
from pathlib import Path
S=Path("/private/tmp/claude-501/s/395372284326/scratchpad"); X=Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory")
Phi=lambda x: .5*(1+math.erf(x/2**.5))
print("== tail over single tokens: only an upper bound, blocks of 64 are stored. Between-block variance inside articles (position mean removed), if tokens in a block were independent and lognormal")
def inv(p):
    a,b=-8.,8.
    for _ in range(60):
        c=(a+b)/2; a,b=(c,b) if Phi(c)<p else (a,c)
    return a
for n,f,arms in [("ex11 qwen3-1.7b",X/"ex11_tokens_qwen3-1.7b.json",("2,2","3,3","4,4")),("ex11 phi4",X/"ex11_tokens_phi4-mini.json",("2,2","3,3","4,4")),("ex11 smollm3",S/"ex11/tokens_smollm3-3b.json",("2,2","3,3","4,4")),("ex16 qwen3",S/"ex16/qwen3-1.7b/arms.json",("shape_3,3","shape_first3","diag_3,3")),("ex17 4096",X/"ex17_long_qwen3-1.7b.json",("stack:u:2.125","stack:u:3.125","stack:u:4"))]:
    rows=json.loads(f.read_text())["rows"]
    for a in arms:
        b=np.array([r[a][2] for r in rows if a in r]); r=b/b.mean(1,keepdims=True); r=r/r.mean(0)
        cv=r.std()*math.sqrt(b.shape[1]/(b.shape[1]-1)); tc=8*cv; s=math.sqrt(math.log(1+tc*tc))
        print(f"  {n:16}{a:16} CV of blocks {cv:.2f} -> CV of tokens <= {tc:.1f}; lognormal shares top 1/5/10%: {Phi(s-inv(.99)):.2f} {Phi(s-inv(.95)):.2f} {Phi(s-inv(.90)):.2f}")
print("\n== 4096 tokens (ex17): KL x1000 by position, mean of 6 texts")
d=json.loads((X/"ex17_long_qwen3-1.7b.json").read_text())["rows"]; ed=[0,1,2,4,8,16,32,64]
print("  first block of the range",[64*e for e in ed[:-1]])
for a in d[0]:
    if a=="f16": continue
    b=1e3*np.array([r[a][2] for r in d]).mean(0); dn=np.array([r[a][1]-r["f16"][1] for r in d]); kl=np.array([r[a][0] for r in d])
    print(f"  {a:26}",np.array([b[x:y].mean() for x,y in zip(ed,ed[1:])]).round(1),f" dNLL/KL {dn.sum()/kl.sum():+.2f}")
print("\n== dNLL/KL per arm, KL x1000, arms of interest")
def ratio(rows,a):
    dn=np.array([r[a][1]-r["f16"][1] for r in rows]); kl=np.array([r[a][0] for r in rows]); J=np.array([(dn.sum()-x)/(kl.sum()-y) for x,y in zip(dn,kl)]); n=len(J)
    return dn.sum()/kl.sum(), math.sqrt((n-1)/n*((J-J.mean())**2).sum()), 1e3*kl.mean(), 1e3*dn.mean(), np.corrcoef(dn,kl)[0,1]
for n,f in [("ex16 qwen3-1.7b",S/"ex16/qwen3-1.7b/arms.json"),*[(p.stem,p) for p in sorted(X.glob("ex13_stack_p0*.json"))]]:
    rows=json.loads(f.read_text())["rows"]
    for a in rows[0]:
        if a in ("paper_4,4","kivi_3,3","kivi_4,4","rot_3,3","rot_4,4","diag_3,3","diag_4,4","shape_2,2","shape_3,3","shape_4,4","shape_first3","tdiag_shape_2,2_skip1","tdiag_shape_3,3_skip1","tdiag_shape_4,4_skip1") and all(a in r for r in rows):
            r=ratio(rows,a); print(f"  {n:28}{a:24} KL {r[2]:8.1f} dNLL {r[3]:8.1f}  ratio {r[0]:+.2f} ± {r[1]:.2f}  corr over articles {r[4]:+.2f}")
# same text, two methods: does the KL ranking agree with the NLL ranking?
print("\n== agreement of KL and dNLL between arms (all arms with KL in the range): Spearman of the means over arms; halves of the articles")
for n,f in [("ex16 qwen3-1.7b",S/"ex16/qwen3-1.7b/arms.json"),("ex9 qwen3-1.7b",X/"ex9_allocation_qwen3-1.7b.json"),("ex9 phi4",X/"ex9_allocation_phi4-mini.json"),("ex9 smollm3",S/"ex9/smollm3-3b/arms.json")]:
    rows=json.loads(f.read_text())["rows"]; arms=[a for a in rows[0] if a!="f16" and all(a in r for r in rows)]
    K=np.array([[r[a][0] for a in arms] for r in rows]); N=np.array([[r[a][1]-r["f16"][1] for a in arms] for r in rows])
    rk=lambda a: np.argsort(np.argsort(a)); c=lambda a,b: np.corrcoef(rk(a),rk(b))[0,1]
    for lo,hi in ((0,.05),(.05,.15),(.15,3)):
        s=(K.mean(0)>=lo)&(K.mean(0)<hi)
        if s.sum()>7: print(f"  {n:18} KL {lo}-{hi} ({s.sum()} arms): KL half A vs KL half B {c(K[::2,s].mean(0),K[1::2,s].mean(0)):+.2f}, NLL A vs NLL B {c(N[::2,s].mean(0),N[1::2,s].mean(0)):+.2f}, KL vs NLL {c(K[:,s].mean(0),N[:,s].mean(0)):+.2f}")
