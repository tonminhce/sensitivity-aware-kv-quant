"""Energy in the mean Key, and theoretical coarse score noise for several read schedules (moments only + real k)."""
from core import *
def rwf(lam, R, bmax=4., integer=False):
    """mean distortion of reverse water-filling at R bits per channel (Gaussian D(R)=lam 4^-b, b capped)."""
    lo, hi = torch.full(lam.shape[:-1]+(1,),-60.), torch.full(lam.shape[:-1]+(1,),40.)
    L=torch.log2(lam.clamp(min=1e-18))
    for _ in range(40):
        t=(lo+hi)/2; b=((L-t)/2).clamp(0,bmax); m=b.mean(-1,keepdim=True)>R; lo=torch.where(m,t,lo); hi=torch.where(m,hi,t)
    b=((L-hi)/2).clamp(0,bmax); return (lam*4.**-b).sum(-1)
print("layer mean-energy | relative score noise var (1 = all of k): hada2 .118(c=2 of 4: .142) | chan RWF raw basis static R=.25 .5 1 2 | per-query R=.25 .5 1 | full basis static R=.25 .5 1 2 | centred")
rows=[]
for l in range(28):
    q,k,v=load(l,"tune0"); wo,mk,mv=maps(l); q=(q.reshape(8,2,512,D)@mk[1][:,None])[:,:,67::4]; k=k@mk[0].transpose(-1,-2)
    # undo the Hadamard: raw diag basis
    H=ex.hadamard(D).float(); q=q@H; k=k@H
    k1=k[:,1:]; mu=k1.mean(1,keepdim=True); frac=(mu**2).sum(-1).squeeze(-1)/(k1**2).sum(-1).mean(1); kc=k1-mu
    vk=(kc**2).mean(1); eq=(q**2).mean((1,2)); base=(eq.sum(-1)*(k1**2).mean(1).sum(-1)/D)          # isotropised product
    lam=vk*eq; tot=base
    st=[(rwf(lam,R)/tot).mean() for R in (.25,.5,1,2)]
    pq=[(rwf(vk[:,None,None]*q**2,R).mean((1,2))/tot).mean() for R in (.25,.5,1)]
    # full basis: joint diagonalisation of centred Sk and Sq
    Sk=torch.einsum("hti,htj->hij",kc,kc)/kc.shape[1]; Sq=torch.einsum("hgti,hgtj->hij",q,q)/(q.shape[1]*q.shape[2])
    r=ex.spd_power(ex.shrink(Sq.double(),1e-4),.5); ev=torch.linalg.eigvalsh(r@Sk.double()@r).float().clamp(min=1e-12)
    fb=[(rwf(ev,R)/tot).mean() for R in (.25,.5,1,2)]
    cen=((vk.sum(-1)*eq.sum(-1)/D)/tot).mean()
    rows.append([float(frac.mean())]+[float(x) for x in st+pq+fb+[cen]]); print(l," ".join("%.3f"%x for x in rows[-1]))
print("mean"," ".join("%.3f"%x for x in np.mean(rows,0)))
