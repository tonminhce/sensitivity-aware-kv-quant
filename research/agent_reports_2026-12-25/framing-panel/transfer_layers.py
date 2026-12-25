"""Transfer of the layer axis alone: Key and Value budgets are fixed at the target quantizer's own best uniform split; only the choice of
layers comes from the source quantizer (tune articles). Scored on validation articles, additive second-order KL."""
import re,numpy as np
src=open('transfer.py').read().split('SP={')[0]; exec(src)
SP={2.5:[(3,2),(2,3)],3:[(3,3),(4,2),(2,4)],3.5:[(4,3),(3,4),(5,2)],4:[(4,4),(5,3),(3,5),(6,2)]}
for m in ("qwen3-1.7b","phi4-mini"):
    zt=np.load(D+f"ex9/{m}/fisher_tune.npz")["z"]; zv=np.load(D+f"ex9/{m}/fisher_validation.npz")["z"]; q=Q[:zt.shape[5]]
    T=(zt.sum(4).astype(float)**2).mean((0,1))/2; V=(zv.sum(4).astype(float)**2).mean(1)/2; n=T.shape[0]
    print("\n==",m,"layers only (row = where the layer ranking comes from)\n"+" "*9+"".join(f"{x:>22}" for x in q))
    for i,a in enumerate(q):
        s=""
        for j,t in enumerate(q):
            g=0
            for b in BUD:
                k=min(SP[b],key=lambda s:T[:,0,j,B.index(s[0])].sum()+T[:,1,j,B.index(s[1])].sum()); u=w=0
                for side in (0,1):
                    u=u+V[:,:,side,j,B.index(k[side])].sum(1); al=dp(T[:,side,i],n*k[side]); w=w+V[:,np.arange(n),side,j,al].sum(1)
                g=g+np.log(u/w)/(2*np.log(2))/len(BUD)
            h=2.069*g.std(ddof=1)/len(g)**.5; s+=f"{g.mean():+7.2f} [{g.mean()-h:+.2f},{g.mean()+h:+.2f}]"
        print(f"{a:9}"+s)
