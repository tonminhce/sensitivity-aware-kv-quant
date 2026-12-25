from common import *
# log2 of J ratios in bits (0.5 log2): what each class of maps can gain over diag in the high-resolution formula
def J(P, a, w): return (torch.einsum('hij,hji->h', P, a) * torch.einsum('hij,hji->h', torch.linalg.inv(P), w))
def gm(a, w): return ex.spd_power(a,-.5) @ ex.spd_power(ex.spd_power(a,.5) @ w @ ex.spd_power(a,.5), .5) @ ex.spd_power(a,-.5)
print("bits gained over diag per value (mean over heads): rot(neg) pair rank1 rank2 rank4 rank8 full | diag+waterfill(ideal) full+waterfill | energy share of top eigvec")
tot = {0: [], 1: []}
for l in range(NL):
    q,k,v,o = moments(l)
    for side,(a,w) in enumerate(((k,q),(v,o))):
        a,w = ex.shrink(a,1e-2), ex.shrink(w,1e-2)
        da,dw = a.diagonal(dim1=-2,dim2=-1), w.diagonal(dim1=-2,dim2=-1)
        s=(dw/da).pow(.25); a2=a*s[:,:,None]*s[:,None]; w2=w/s[:,:,None]/s[:,None]
        d=128; jd=J(torch.eye(d).double().expand(8,d,d),a2,w2); r=lambda j:0.5*torch.log2(jd/j).mean().item()
        rot=r(J(torch.eye(d).double().expand(8,d,d),a,w))
        idx=torch.arange(d).reshape(2,64).T  # pairs (i,i+64)
        P=torch.zeros(8,d,d).double()
        ba=torch.stack([a2[:,i][:,:,i] for i in idx],1); bw=torch.stack([w2[:,i][:,:,i] for i in idx],1)
        bp=gm(ba.flatten(0,1),bw.flatten(0,1)).unflatten(0,(8,64))
        for n,i in enumerate(idx): P[:,i[:,None],i[None]]=bp[:,n]
        pair=r(J(P,a2,w2)) if side==0 else 0
        G=gm(a2,w2); lam,U=torch.linalg.eigh(G)
        ks=[]
        for rk in (1,2,4,8):
            order=lam.log().abs().argsort(-1,descending=True); 
            keep=torch.zeros_like(lam).scatter(-1,order[:,:rk],1.)
            # base level = scalar best for the rest: geometric mean of remaining
            base=((lam.log()*(1-keep)).sum(-1)/(d-rk)).exp()[:,None]
            order=(lam/base).log().abs().argsort(-1,descending=True); keep=torch.zeros_like(lam).scatter(-1,order[:,:rk],1.)
            base=((lam.log()*(1-keep)).sum(-1)/(d-rk)).exp()[:,None]
            L=torch.where(keep>0,lam,base)
            ks.append(r(J((U*L[:,None])@U.transpose(1,2),a2,w2)))
        full=r(J(G,a2,w2))
        lamd=da*dw; wd=0.5*torch.log2(jd/d**2/lamd.log().mean(-1).exp()).mean().item()
        hf=ex.spd_power(w,.5); lf=torch.linalg.eigvalsh(hf@a@hf); wf=0.5*torch.log2(jd/d**2/lf.log().mean(-1).exp()).mean().item()
        ea=torch.linalg.eigvalsh(a); top=(ea[:,-1]/ea.sum(-1)).mean().item()
        row=[rot,pair,*ks,full,wd,wf,top]; tot[side].append(row)
        print(f"L{l:02d} {'KV'[side]} "+" ".join(f"{x:6.3f}" for x in row),flush=True)
for s in (0,1): print("mean",'KV'[s]," ".join(f"{x:6.3f}" for x in np.mean(tot[s],0)))
