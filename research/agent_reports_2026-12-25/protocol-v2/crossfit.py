"""What does the layer axis gain with diag when its allocator sees 10, 20 or 33 development articles? Second-order KL on articles that were not used."""
import sys, json, numpy as np
import analysis_v2 as an, explore_dp as dp
R,X=sys.argv[1:3]; B=(2,3,4,5,6,8); real=an.exploratory(R,X)
pick=lambda z,bits: np.take_along_axis(z.reshape(*z.shape[:2],-1,6),np.array([B.index(x) for x in bits])[None,None,:,None],3)[...,0].sum(2)
def ratio(num,den): return np.log(num/den)/an.LN4   # ratio of mean KL: the 8 label samples per article make ln of one article too noisy
for m in ('qwen3-1.7b','phi4-mini'):
    t,v=(np.load(f'{R}/benchmarks/exploratory/ex9_fisher_{s}_{m}.npz')['z'][...,5,:].sum(4).astype(float) for s in ('tune','validation'))
    for b in (3,4):
        rng=np.random.default_rng(0); u=(pick(v,[b]*(2*v.shape[2]))**2).mean(1)/2; line=[]
        for k in ('tune10',10,20,33):
            g=[]
            for rep in range(1 if k in ('tune10',33) else 5):
                d=np.empty(24)
                for i in range(24):
                    pool=t if k=='tune10' else np.concatenate([t,np.delete(v,i,0)]); use=pool if k in ('tune10',33) else pool[rng.choice(33,k,replace=False)]
                    d[i]=(pick(v[i:i+1],dp.allocate((use**2).mean((0,1)).reshape(-1,6)/2,B,b))**2).mean()/2
                g.append(d)
            d=np.mean(g,0); at=rng.integers(0,24,(4000,24)); ci=np.percentile(ratio(u[at].mean(1),d[at].mean(1)),[2.5,97.5]); line.append(f'{k}: {ratio(u.mean(),d.mean()):.3f} [{ci[0]:.3f},{ci[1]:.3f}]')
        own=dp.allocate((v**2).mean((0,1)).reshape(-1,6)/2,B,b); line.append(f'in-sample 24: {ratio(u.mean(),((pick(v,own)**2).mean(1)/2).mean()):.3f}')
        kl=real[m]; g=lambda x,y: np.log(kl[x]/kl[y])/an.LN4
        f=lambda x: f'{x.mean():+.3f} [{an.limits(x,.025)[1]:+.3f},{an.limits(x,.025)[2]:+.3f}]'
        print(m,b,'| second order:','  '.join(line),'| forward KL, 12 articles: dp',f(g(f'diag_{b},{b}',f'diag_L{b}_dp')),'in-sample',f(g(f'diag_{b},{b}',f'diag_L{b}_insample')),'| token minus in-sample layers',f(g(f'diag_L{b}_insample',f'diag+u_T{b}')))
