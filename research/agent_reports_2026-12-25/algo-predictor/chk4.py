from chk2 import *
m='qwen3-1.7b'; f=np.load(f'feat_{m}.npz'); s=scalars(m); g=2
qt,kt,vt,w=moments(m,'true'); r=f['rk']; n=lambda a:a/a.mean(-1,keepdims=True)
cs=lambda a,b:(np.sqrt(a*b).sum(-1))**2/(a.sum(-1)*b.sum(-1))
kh,qh=n(f['khat']),n(f['qhat'])
rot=lambda k,q:k.sum(-1)*q.sum(-1)
def rowdiag(a): return a
cands={}
for a in (0,.25,.5,.75,1):
    cands[f'w={a}']=np.exp(a*np.log(sh(kh))+(1-a)*(np.log(sh(qh))-np.log(n(r))))
# ratio only: k ~ r^-t
for t in (.5,.6,.7,.8): cands[f'r^-{t}']=r**-t
cands['g only']=np.exp(.5*np.log(sh(kh)*sh(qh)/r))
tr=cs(kt,qt).mean(1)
for nme,k in cands.items():
    q=k*r; c=cs(k,q).mean(1); sh_=(k.max(-1)/k.sum(-1)).mean(1); st=(kt.max(-1)/kt.sum(-1)).mean(1)
    lc=np.median([np.corrcoef(np.log(k[i,h]),np.log(kt[i,h]))[0,1] for i in range(28) for h in range(8)])
    print(nme.ljust(8),'rho med ratio %.2f sd log %.2f spearman %.2f | share err %.3f sp %.2f | chan corr %.2f'%(np.median(c/tr),np.std(np.log(c/tr)),sp(c,tr),np.mean(abs(sh_-st)),sp(sh_,st),lc))
cr=s['k_within_outlier']**2/128
print('crest^2/d',np.round(cr,2)); print('share    ',np.round((kt.max(-1)/kt.sum(-1)).mean(1),2)); print('rho',np.round(tr,3))
for mm in TAG:
    q,k,v,w=moments(mm,'est'); ss=scalars(mm); print(mm,'crest^2/d',np.round(ss['k_within_outlier']**2/128,2)); print('  est share',np.round((k.max(-1)/k.sum(-1)).mean(1),2))
