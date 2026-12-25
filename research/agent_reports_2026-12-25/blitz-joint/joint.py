"""Do head and token-age bit allocation add up? Offline proxy, Qwen3-1.7B, 3 bits, quantizer `diag`.
damage(l,side,h,age,b) = KL_fisher(l,side,h,b) * p(age | l,side,h); p from real attention, independent errors assumed.
Fit on Fisher articles 0-4 + tune0, scored on articles 5-9 + tune1, and the reverse."""
import numpy as np, sys
R='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/'
D='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'
EDGE=[0,1,2,4,8,16,32,64,128,256,512]; NA=len(EDGE)  # bins 0..9 by age, bin 10 = first token
def profile(text):
    P=np.zeros((28,2,8,NA)); T=512
    t,j=np.tril_indices(T); b=np.searchsorted(EDGE,t-j,side='right')-1; b[j==0]=NA-1
    for l in range(28):
        q,k,v=(np.load(f'{D}{text}_L{l:02d}_{x}.npy').astype(np.float32) for x in 'qkv')
        wo=np.load(f'{D}L{l:02d}_wo.npy').astype(np.float32)
        for h in range(16):
            s=q[h]@k[h//2].T/128**.5; s[np.triu_indices(T,1)]=-np.inf
            a=np.exp(s-s.max(1,keepdims=True)); a/=a.sum(1,keepdims=True)
            u=v[h//2]@wo[:,h*128:(h+1)*128].T; o=a@u
            n=(u**2).sum(1); dist=n[None]+(o**2).sum(1)[:,None]-2*o@u.T
            for side,w in ((0,a*a*np.maximum(dist,0)),(1,a*a*n[None])):
                P[l,side,h//2]+=np.bincount(b,w[t,j],NA)
    return P/P.sum(-1,keepdims=True), np.bincount(b,minlength=NA)/len(b)
def alloc(K,c,B=3.0):
    """K [cells,bits] damage, c [cells] cost share (sums to 1) -> weights over bits [cells,bits], mean bits = B."""
    X=np.zeros_like(K); steps=[]; bits=BITS
    for i in range(len(K)):
        at=0
        while at<len(bits)-1:  # lower convex hull
            g=[(K[i,at]-K[i,m])/(c[i]*(bits[m]-bits[at])) for m in range(at+1,len(bits))]
            m=at+1+int(np.argmax(g))
            if g[m-at-1]<=0: break
            steps.append((g[m-at-1],i,at,m)); at=m
    X[:,0]=1; left=B-bits[0]
    for g,i,f,m in sorted(steps,key=lambda s:-s[0]):
        need=c[i]*(bits[m]-bits[f]); r=min(1,left/need); X[i,f]-=r; X[i,m]+=r; left-=r*need
        if left<=1e-12: break
    assert abs((X*bits).sum(1)@c-B)<1e-6
    return X
sv=lambda r: np.log(r)/(2*np.log(2))
def fisher(m,q='diag'):
    d=np.load(R+f'ex9_fisher_tune_{m}.npz'); global BITS; BITS=d['bits'].astype(float)
    z=d['z'][:,:,:,:,:,list(d['quantizers']).index(q)].astype(float)
    return [(z[s]**2).mean((0,1))/2 for s in (slice(0,5),slice(5,10))]   # [layer,side,head,bits]
if __name__=='__main__':
    p0,c=profile('tune0'); p1,_=profile('tune1'); np.savez(sys.path[0]+'/profile.npz',p0=p0,p1=p1,c=c)
    p=(p0+p1)/2; print('cost share by bin',c.round(3)); print('bins: age from',EDGE[:-1],'+ first token')
    for s in (0,1):
        print('KV'[s],'pooled',p[:,s].mean((0,1)).round(3))
        for nm,x in (('last 8 tokens',p[:,s,:,:4].sum(-1)),('age>=64',p[:,s,:,7:10].sum(-1)),('first token',p[:,s,:,10])):
            print('  share of damage,',nm,'10/50/90 pct over heads',np.percentile(x,[10,50,90]).round(3))
    print('log-profile correlation tune0/tune1',np.corrcoef(np.log(p0+1e-9).ravel(),np.log(p1+1e-9).ravel())[0,1].round(3))
    for q in ('diag','paper'):
        F=fisher('qwen3-1.7b',q); out={}
        for f,(pa,pb) in ((0,(p0,p1)),(1,(p1,p0))):
            Kf=F[f].reshape(448,6); Ke=F[1-f].reshape(448,6); pf=pa.reshape(448,NA); pe=pb.reshape(448,NA)
            J=lambda K,P:(K[:,None]*P[:,:,None])
            fit,ev=J(Kf,pf),J(Ke,pe); cc=np.outer(np.ones(448)/448,c); ref=ev[:,:,1].sum()
            w=Kf[:,1]/Kf[:,1].sum(); pbar=w@pf
            def score(X): return sv(ref/(ev*X).sum())
            Xh=alloc(Kf,np.ones(448)/448); Xa=alloc(fit.sum(0),c)
            nb=fit.copy(); ft=fit.sum(0)[[10]]; rest=fit[:,:10].sum((0,1))[None]
            two=alloc(np.vstack([rest,ft]),np.array([1-c[10],c[10]])); Xf=np.vstack([np.repeat(two[:1],10,0),two[1:]])
            r={'head only':score(Xh[:,None]),'first token only':score(Xf[None]),'age only (with first token)':score(Xa[None])}
            r['sum']=r['head only']+r['age only (with first token)']
            r['rule: head offset + one age ladder']=score(alloc(J(Kf,np.repeat(pbar[None],448,0)).reshape(-1,6),cc.ravel()).reshape(448,NA,6))
            r['joint head x age']=score(alloc(fit.reshape(-1,6),cc.ravel()).reshape(448,NA,6))
            r['joint, in-sample ceiling']=score(alloc(ev.reshape(-1,6),cc.ravel()).reshape(448,NA,6))
            for k_,v_ in r.items(): out.setdefault(k_,[]).append(v_)
            if f==0: print(q,'age ladder (mean bits per bin)',(Xa*BITS).sum(1).round(2))
        for k_,v_ in out.items(): print(f'{q:6s} {k_:38s} {np.mean(v_):.3f}  folds {np.round(v_,3)}')
    F=fisher('phi4-mini'); n=F[0][...,0].size
    print('phi4-mini diag head only',np.mean([sv(F[1-f].reshape(n,6)[:,1].sum()/(F[1-f].reshape(n,6)*alloc(F[f].reshape(n,6),np.ones(n)/n)).sum()) for f in (0,1)]).round(3))
