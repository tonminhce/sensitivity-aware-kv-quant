import json,numpy as np
r=json.load(open("base.json")); ex6=json.load(open("../../ex6_qwen3-1.7b.json"))["measured"]; ex4=json.load(open("../../ex4_qwen3-1.7b.json"))["measured"]
T={"none":ex6["none,none:mid+clip"],"rot":ex6["rot,rot:mid+clip"],"diag":ex6["diag,diag:mid+clip"],"full":ex4["full,full:mid+clip"]}
E=lambda kd,b,i:np.array([np.mean([r[f"{l}|{d}|{kd}|{b}"][i] for d in ("tune0","tune1")]) for l in range(28)])
for i,n in enumerate(("K out err","K attn KL","V out err","KV out err")):
    for b in (2,3,4): print(f"{n:11} b{b} "+"  ".join(f"{kd} gm {np.exp(np.log(E(kd,b,i)/E('diag',b,i)).mean()):.3f} mean {E(kd,b,i).mean():.4f}" for kd in ("none","rot","diag","full")))
print("measured KL sums");
M=lambda kd,b,s:np.array([T[kd][l][s][str(b)] for l in range(28)])
for s in (0,1):
    for b in (2,3,4): print('KV'[s],b," ".join(f"{kd} {M(kd,b,s).sum():.4f}" for kd in T))
print("does the offline error predict the measured KL? log-log corr over layers/maps/bits, and residual sd (ln) with one constant per layer")
for s,i in ((0,0),(0,1),(1,2)):
    x=np.array([[np.log(E(kd,b,i)) for b in (2,3,4)] for kd in ("rot","diag","full")]); y=np.array([[np.log(np.maximum(M(kd,b,s),1e-6)) for b in (2,3,4)] for kd in ("rot","diag","full")])
    c=np.corrcoef(x.ravel(),y.ravel())[0,1]; d=(y-x); d0=d-d.mean((0,1)); 
    dx=(x[2]-x[1]).ravel(); dy=(y[2]-y[1]).ravel()
    print('KV'[s],"metric",i,"corr",round(c,3),"per-layer-constant residual sd",round(d0.std(),3),"| full vs diag: mean ln ratio offline",dx.mean().round(3),"measured",dy.mean().round(3),"corr",np.corrcoef(dx,dy)[0,1].round(3))
    print("   slope",np.polyfit(x.ravel(),y.ravel(),1))
