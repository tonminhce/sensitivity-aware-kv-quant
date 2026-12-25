import numpy as np, math
from analyse import *
import analyse as an
def cellsD(f,lo):
    a=np.arange(T)[:,None]-np.arange(T); m=(a>=lo)&(np.arange(T)>0); return np.stack([[(D[f][l][n].astype(float)*m).sum((1,2)) for n in ("DK","DV")] for l in range(28)])  # [layer,side,head] in units of the layer output
R={f:[np.load(HERE/f"R_{f}_L{i:02d}.npz") for i in range(28)] for f in ("main","swap")}
g=lambda f,k: np.array([float(z[k]) for z in R[f]])
def rat(f,a,b):
    x=np.log(g(f,a)/g(f,b)); return f"{math.exp(x.mean()):.3f} ({int((x<0).sum())}/28)"
print("\n######## real errors x1000, geometric mean of 28 layers, newest tokens exact")
for f in R:
    for b in (2,3,4): print(f,b,"bits: exact newest 0/1/8/64:",[round(1e3*geo(g(f,f"win{w}_{b}")),3) for w in (0,1,8,64)],"ratio to none",[rat(f,f"win{w}_{b}",f"win0_{b}") for w in (1,8,64)])
    print("  bits per K/V x head inside the layer, mean 3, from the other text; ratio to uniform 3 bits with the same exact window:")
    for w in (1,64): print("   window",w,{n:rat(f,f"alloc_{n}_{w}",f"win{w}_3") for n in ("all","old","hind")})
print("\n######## what is left: damage by age floor, KL units, allocation over (layer,K/V,head), other text; clipped 0..8 and whole bits 2..4")
def whole(pred,true,bits=(2,3,4)):
    o=pred.ravel(); b=np.full(o.size,bits[0]); 
    import heapq
    h=[(-o[i]*(4.**-bits[0]-4.**-(bits[0]+1)),i) for i in range(o.size)]; heapq.heapify(h)
    for _ in range(3*o.size-b.sum()):
        while True:
            _,i=heapq.heappop(h)
            if b[i]<bits[-1]: break
        b[i]+=1
        if b[i]<bits[-1]: heapq.heappush(h,(-o[i]*(4.**-b[i]-4.**-(b[i]+1)),i))
    t=true.ravel(); return -.5*math.log2((t*4.**-(b-3.)).sum()/t.sum())
for f,o in (("main","swap"),("swap","main")):
    a0,o0=cellsD(f,0),cellsD(o,0)
    for lo in (0,1,8,64,128):
        kl=lambda c,c0: c/c0*Fm   # every cell: Fisher KL times the share of its damage at that age
        t,p,every=kl(cellsD(f,lo),a0),kl(cellsD(o,lo),o0),Fm
        print(f"  scored {f}, reads of age >= {lo:3}: share of all damage {t.sum()/Fm.sum():.3f}; top 1/5/10% of cells {tops(t)}; hindsight {gain(t,t):.2f}; other text {gain(p,t):.2f}; by damage of ALL reads {gain(every,t):+.2f}; whole bits: other text {whole(p,t):.2f}, by all reads {whole(every,t):+.2f}")
print("\n######## old reads only (age>=64): concentration over stored vectors and what the first 64 reads tell")
for f,o in (("main","swap"),("swap","main")):
    L=[];O=[];E1=[]
    for ff,store in ((f,L),(o,O)):
        for l in range(28):
            for s in (0,1):
                x=D[ff][l]["DK" if s==0 else "DV"].astype(float); x=x*(Fm[l,s]/x[:,:,1:].sum((1,2)))[:,None,None]
                store.append(np.stack([[ [x[h,a+64:a+256,a].sum(), x[h,a+1:a+64,a].sum(), x[h,a+64:a+256:2,a].sum(), x[h,a+65:a+256:2,a].sum()] for a in range(1,257)] for h in range(8)]))
    L=np.array(L);O=np.array(O); t=L[...,0]; c=O[...,0].mean(-1,keepdims=True); e=O[...,1].mean(-1,keepdims=True)
    print(f"  {f}: top 1/5/10% of vectors {tops(t)}; hindsight {gain(t,t):.2f}; cell from other text {gain(c,t):.2f}; cell + reads of age 1..63", [round(gain(L[...,1]/e*c+a*c,t),2) for a in (.3,1,3)],"; odd later reads -> even later reads",[round(gain(L[...,3]+a*c/2,L[...,2]),2) for a in (.3,1,3)],f"(cell {gain(c,L[...,2]):.2f})")
print("\n######## metric bounds and bias, geometric mean over layers of the ratio")
for f in R:
    for tag in ("a1","a64"):
        ks=[k for k in R[f][0].files if k.startswith(f"B_{tag}:")]
        for w in ("even","later"):
            print(" ",f,tag,w,"; ".join(f"{k.split('|')[1]} {geo(g(f,k)/g(f,f'B_{tag}:{w}|base')):.2f}" for k in ks if f":{w}|" in k))
        for b in (2,3):
            q=lambda n: g(f,f"B_{tag}_{n}{b}")
            A,Bb,Ee=q("cA"),q("cB"),q("cE"); lam=A.sum()/Bb.sum()
            print(f"    {b} bits: score error is shrinkage: slope {np.mean(q('sd')/q('ss')):+.4f}, share of Key damage {np.mean(q('sd')**2/q('ss')/q('dd')):.3f}; Values slope {np.mean(q('ve')/q('vv')):+.4f}, share {np.mean(q('ve')**2/q('vv')/q('ee')):.3f}; K-V cross / (K+V) {np.mean(q('kv')/(q('dd')+q('ee'))):+.3f}; Value shift against Key error: hindsight {np.mean(q('cAll')/q('dd')):.2f}, halves, best shrink {np.mean((2*lam*A-lam**2*Bb)/Ee):+.3f}")
