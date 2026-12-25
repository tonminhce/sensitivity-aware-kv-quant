"""Closed form (second moments + crest factor only) against measured KL; intrinsic floor; variance split; Fisher weight alone."""
import numpy as np, torch
from tables import load, delta
lg=np.log2
z=np.load('real.npz'); names=[str(x) for x in z['names']]; out,mse,kap,tr,ref=(z[k] for k in ('out','mse','kap','tr','ref'))
d,T,A=load('qwen3-1.7b'); qs=['paper','mid','rot','diag']; I=[names.index(q) for q in qs]
KL=np.stack([T[q] for q in qs],2); O=out[:,:,I,:]
def corr(a,b): return np.corrcoef(a,b)[0,1]
D='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'; mom=np.load(D+'moments.npz')
n=28; bc=np.zeros((n,2)); fid=np.zeros((n,2)); trk=np.zeros((n,2)); trdiag=np.zeros((n,2)); trfull=np.zeros((n,2)); trnone=np.zeros((n,2)); per=[]
for L in range(n):
    wo=np.load(D+f'L{L:02d}_wo.npy').astype(np.float64).reshape(2048,8,2,128); W=np.einsum('ohgc,ohge->hce',wo,wo)
    for s,(X,Gm) in enumerate(((mom[f'L{L:02d}_k'],mom[f'L{L:02d}_q']),(mom[f'L{L:02d}_v'],W))):
        X=X.astype(np.float64); Gm=Gm.astype(np.float64)
        a=np.einsum('hii->hi',X); g=np.einsum('hii->hi',Gm)
        w,u=np.linalg.eigh(X); r=np.einsum('hic,hc,hjc->hij',u,np.sqrt(np.clip(w,0,None)),u)
        ev=np.linalg.eigvalsh(r@Gm@r); nuc=np.sqrt(np.clip(ev,0,None)).sum(-1)**2
        trnone[L,s]=(a.sum(-1)*g.sum(-1)).sum(); trdiag[L,s]=(np.sqrt(a*g).sum(-1)**2).sum(); trfull[L,s]=nuc.sum(); trk[L,s]=a.sum()
        per+=list(zip([s]*8,np.sqrt(a*g).sum(-1)**2/(a.sum(-1)*g.sum(-1)),nuc/(a.sum(-1)*g.sum(-1))))
per=np.array(per)
for s in (0,1): p=per[per[:,0]==s]; print('KV'[s],'BC^2 per head: median %.3f min %.3g | Fidelity median %.3f min %.3g | Fid/BC^2 median %.2f min %.2f'%(np.median(p[:,1]),p[:,1].min(),np.median(p[:,2]),p[:,2].min(),np.median(p[:,2]/p[:,1]),(p[:,2]/p[:,1]).min()))
trx=dict(paper=trnone,mid=trnone,rot=trnone,diag=trdiag,full=trfull)
print('--- closed form S = kappa^2 tr(PSigma)tr(P^-1 G)/(3 4^b): log2 ratio to diag, predicted against measured KL')
for b in (3,2):
    for q in qs[:3]:
        for s in (0,1):
            p=lg(kap[:,s,names.index(q)]*trx[q][:,s]/(kap[:,s,names.index('diag')]*trdiag[:,s])); a=lg(KL[:,s,qs.index(q),b]/KL[:,s,3,b])
            print(f"bit{(2,3,4,8)[b]} {q:6}{'KV'[s]} measured {a.mean():.2f} closed {p.mean():.2f} corr {corr(a,p):.2f} rms {np.sqrt(((a-p)**2).mean()):.2f}   of which crest {lg(kap[:,s,names.index(q)]/kap[:,s,names.index('diag')]).mean():.2f} trace {lg(trx[q][:,s]/trdiag[:,s]).mean():.2f}")
print('--- layer-output error full/diag (geo mean, per bit) K,V', np.round([2**lg(out[:,s,names.index('full'),:]/out[:,s,names.index('diag'),:]).mean(0) for s in (0,1)],2).tolist())
print('--- spread predicted without looking at the loss of that quantizer: S_diag(measured) x rho(out ratio)')
for b in (3,2,1,0):
    sd=KL[:,:,3,b]
    for q in qs[:3]:
        i=qs.index(q); pr=sd*O[:,:,i,b]/O[:,:,3,b]; me=KL[:,:,i,b]
        print(f"bit{(2,3,4,8)[b]} {q:6} Delta measured {delta(me.ravel()):.2f} predicted {delta(pr.ravel()):.2f} | sum KL measured {me.sum():.4g} predicted {pr.sum():.4g} | layer-0 Key measured {me[0,0]:.3g} predicted {pr[0,0]:.3g}")
print('--- var log2 KL by quantizer = var diag + var rho + 2cov, all models')
for m in ('qwen3-1.7b','smollm3-3b','qwen3-4b','phi4-mini'):
    _,TT,_=load(m)
    for b in (3,2):
        base=lg(TT['diag'][:,:,b]).ravel()
        for q in qs[:3]:
            x=lg(TT[q][:,:,b]).ravel(); r=x-base
            print(f"{m:11} bit{(2,3,4,8)[b]} {q:6} var {x.var():6.2f} = intrinsic(diag) {base.var():5.2f} + rho {r.var():6.2f} + 2cov {2*np.cov(base,r,bias=True)[0,1]:6.2f}  mean log2 rho {r.mean():.2f} | half-lognormal Delta {np.log(2)/4*x.var():.2f} measured {delta(2**x):.2f}")
print('--- Fisher weight alone (tr F, up to a constant) = KL_rot(8)/E||e||^2 against the sensitivity')
i=names.index('rot'); w=KL[:,:,2,3]/(mse[:,:,i,3]*trk)
for s in (0,1): print('KV'[s],'Delta(w) %.2f  Delta(S_rot) %.2f Delta(S_diag) %.2f  AM/GM(w) %.2f AM/GM(S_diag) %.2f corr(log w, log E|x|^2) %.2f'%(delta(w[:,s]),delta(KL[:,s,2,3]),delta(KL[:,s,3,3]),4**delta(w[:,s]),4**delta(KL[:,s,3,3]),corr(lg(w[:,s]),lg(trk[:,s]))))
print('both',round(delta(w.ravel()),2),'AM/GM',round(4**delta(w.ravel()),1))
