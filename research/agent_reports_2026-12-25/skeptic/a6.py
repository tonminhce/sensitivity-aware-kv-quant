# what could an ideal allocator reach under the measured tables? ratio of summed KL to the best integer uniform split
from a1 import *
from a5 import part
def interp(t,grid,lo=2):  # log-linear in bits between measured points, extrapolated below 2 with the 2->3 slope
    l=np.log(np.maximum(t,1e-9)); b=np.array(B,float); out=np.empty(t.shape[:2]+(len(grid),))
    for i in range(t.shape[0]):
        for s in (0,1):
            y=np.interp(grid,b,l[i,s]); g=np.array(grid)<2
            out[i,s]=np.where(g,l[i,s,0]+(np.array(grid)-2)*(l[i,s,1]-l[i,s,0]),y)
    return np.exp(out)
def dp(t,grid,mean,step=1):
    c=t.reshape(-1,t.shape[-1]); g=[round(x/step) for x in grid]; budget=round(mean*len(c)/step)
    INF=1e18; best=np.full(budget+1,INF); best[0]=0; hist=[]
    for row in c:
        new=np.full(budget+1,INF); arg=np.zeros(budget+1,int)
        for k,(b,d) in enumerate(zip(g,row)):
            if b>budget: continue
            cand=np.full(budget+1,INF); cand[b:]=best[:budget+1-b]+d
            m=cand<new; new[m]=cand[m]; arg[m]=k
        best=new; hist.append(arg)
    j=int(np.argmin(best)); cost=best[j]; bits=[]
    for arg in hist[::-1]: k=arg[j]; bits.append(grid[k]); j-=g[k]
    bits=bits[::-1]; return cost,[tuple(bits[2*i:2*i+2]) for i in range(len(t))]
if __name__=='__main__':
  F_=[2+.25*i for i in range(25)]
  for q in Q[2:]:
    print('==',S[q],'ratios to best integer uniform split (summed KL). kv* = same bits in all layers, fractional K/V split allowed')
    for m in M:
      d=load(m); t=tab(d,q); L=len(t)
      for b in (2.5,3,3.5,4):
        us=[(pred(t,sched(u,L)),u) for u in U[b]]; pu,u=min(us)
        base=pred(t,d['allocations'][f'dp{b}:{q}'])
        c1,_=dp(t,B,b); assert abs(c1-base)<1e-9,(c1,base)
        c2,x2=dp(interp(t,range(2,9)),range(2,9),b); c3,x3=dp(interp(t,range(1,9)),range(1,9),b)
        T=interp(t,F_); c4,_=dp(T,F_,b,.25)
        kv=min(T[:,0,i].sum()+T[:,1,j].sum() for i in range(25) for j in range(25) if abs(F_[i]+F_[j]-2*b)<1e-9)
        n1=np.mean([x==1 for p in x3 for x in p]); n56=np.mean([x in (5,6,7) for p in x2 for x in p])
        print(f"{m:11} {b}: u=({u}) {100*pu:.2f} | dp2348 {base/pu:.3f} | dp2..8 {c2/pu:.3f} ({100*n56:.0f}% at 5-7) | dp1..8 {c3/pu:.3f} ({100*n1:.0f}% at 1) | continuous {c4/pu:.3f} | kv* {kv/pu:.3f} | layer part dp2..8/kv* {c2/kv:.3f} = {.5*np.log2(kv/c2):.2f} bit")
