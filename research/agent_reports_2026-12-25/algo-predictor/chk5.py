from chk2 import *
Z=np.random.default_rng(1).standard_normal((64,128))
def crest(k): # [H,d] -> mean over heads/tokens of absmax/rms
    x=draw(k,64,1); return float((np.abs(x).max(-1)/np.sqrt((x**2).mean(-1))).mean())
def solve(base,r,target):
    lo,hi=-.5,3.
    f=lambda u: crest(base*r**-u)
    if f(hi)<target: return hi,f(hi)
    if f(lo)>target: return lo,f(lo)
    for _ in range(18):
        mid=(lo+hi)/2
        if f(mid)<target: lo=mid
        else: hi=mid
    return (lo+hi)/2,f((lo+hi)/2)
n=lambda a:a/a.mean(-1,keepdims=True)
cs=lambda a,b:(np.sqrt(a*b).sum(-1))**2/(a.sum(-1)*b.sum(-1))
if __name__=='__main__':
  for m in TAG:
    f=np.load(f'feat_{m}.npz'); s=scalars(m); L=len(s['S_l']); r=n(f['rk'])
    kh=sh(n(f['khat'])); qh=sh(n(f['qhat'])); Bs={'pure r':np.ones_like(r),'LS':np.sqrt(kh*qh/r),'k̂':kh,'q̂/r':qh/r}
    if m=='qwen3-1.7b':
        qt,kt,vt,w=moments(m,'true'); tr=cs(kt,qt).mean(1); print('crest of drawn true moments vs measured',np.round([crest(kt[i])/s['k_within_outlier'][i] for i in range(L)],2))
    for nme,B in Bs.items():
        U=[solve(B[i],r[i],s['k_within_outlier'][i]) for i in range(L)]; u=np.array([x[0] for x in U]); fit=np.array([x[1] for x in U])/s['k_within_outlier']
        k=np.stack([B[i]*r[i]**-u[i] for i in range(L)]); c=cs(k,k*r).mean(1)
        print(m,nme,'u',np.round(np.percentile(u,[0,25,50,75,100]),2),'unfit',(abs(fit-1)>.05).sum(),'rho',np.round(np.percentile(c,[0,25,50,75,100]),2), '' if m!='qwen3-1.7b' else 'vs true: med ratio %.2f sd %.2f sp %.2f chan %.2f'%(np.median(c/tr),np.std(np.log(c/tr)),sp(c,tr),np.median([np.corrcoef(np.log(k[i,h]),np.log(kt[i,h]))[0,1] for i in range(28) for h in range(8)])))
