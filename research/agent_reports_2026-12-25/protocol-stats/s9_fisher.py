"""Per-article spread of the bits saved, from the gradient projections of ex9 (development articles). Cross-fitted: the allocation
is fitted on the other articles. KL per article = sum over tensors of mean z^2 / 2 (additive), 8 label samples, so the SD is an upper bound."""
import numpy as np, sys, glob
LN4=2*np.log(2); rng=np.random.default_rng(0)
def allocate(cost,bits,mean):
    n=len(cost); B=round(mean*n); best=np.full(B+1,np.inf); best[0]=0; back=[]
    for row in cost:
        o=np.full((len(bits),B+1),np.inf)
        for a,b in enumerate(bits): o[a,b:]=best[:B+1-b]+row[a]
        back.append(o.argmin(0)); best=o.min(0)
    u,p=B,[]
    for c in reversed(back): p.append(c[u]); u-=bits[c[u]]
    return np.array(p[::-1])
for f in sorted(glob.glob("/private/tmp/claude-501/s/395372284326/scratchpad/ex9/*/fisher_*.npz")):
    d=np.load(f); z=d["z"]; bits=[int(b) for b in d["bits"]]; n=len(z); print("\n"+"/".join(f.split("/")[-2:]),z.shape)
    layer=(z.sum(4)**2).mean(1)/2; head=(z**2).mean(1)/2      # [article, layer, side, (head), q, bits]
    fold=np.arange(n)%5
    for a,q in enumerate(d["quantizers"]):
        L=layer[...,a,:].reshape(n,-1,len(bits)); H=head[...,a,:]; h=H.shape[3]; H=H.reshape(n,-1,len(bits)); ix={b:i for i,b in enumerate(bits)}
        G={k:[] for k in("layers","in-sample","shuffled","heads","heads, scored as heads")}; per=[]
        for m,us in ((2.5,((3,2),)),(3,((3,3),(4,2),(5,2)[:0] or (4,2))),(3.5,((4,3),(5,2))),(4,((4,4),(5,3)))):
            us=[u for u in us if len(u)==2]
            uni={u:(L[:,0::2,ix[u[0]]]+L[:,1::2,ix[u[1]]]).sum(1) for u in us}; ref=uni[min(us,key=lambda u:uni[u].mean())]
            uh=min(us,key=lambda u:uni[u].mean()); refh=(H.reshape(n,-1,2,h,len(bits))[:,:,0,:,ix[uh[0]]]+H.reshape(n,-1,2,h,len(bits))[:,:,1,:,ix[uh[1]]]).sum((1,2))
            out={k:np.zeros(n) for k in G}
            cols=np.arange(L.shape[1]); ch=np.arange(H.shape[1])
            pin=allocate(L.mean(0),bits,m); out["in-sample"]=np.log(ref/L[:,cols,pin].sum(1))/LN4
            for k in range(5):
                tr,te=fold!=k,fold==k; p=allocate(L[tr].mean(0),bits,m); out["layers"][te]=np.log(ref[te]/L[te][:,cols,p].sum(1))/LN4
                s=[]
                for _ in range(5):
                    c=L[tr].mean(0).reshape(-1,2,len(bits)); c=np.stack([c[rng.permutation(len(c)),j] for j in(0,1)],1).reshape(-1,len(bits)); s.append(np.log(ref[te]/L[te][:,cols,allocate(c,bits,m)].sum(1))/LN4)
                out["shuffled"][te]=np.mean(s,0)
                ph=allocate(H[tr].mean(0),bits,m); out["heads, scored as heads"][te]=np.log(refh[te]/H[te][:,ch,ph].sum(1))/LN4
            for k in G: G[k].append(out[k])
        print(f" {q:9}"+" | ".join(f"{k}: {np.mean(G[k]):+.2f} sd {np.mean(G[k],0).std(ddof=1):.2f} ({' '.join(f'{x.mean():+.2f}' for x in G[k])})" for k in G if k!="heads"))
