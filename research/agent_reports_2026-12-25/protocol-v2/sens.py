"""Sensitivity of the power to the margins, and of the layer gain to the choice of tuning articles."""
import json, sys
import numpy as np
import analysis_v2 as an, make_protocol as mp
import explore_dp as dp
P=json.load(open('protocol.json')); R,X=sys.argv[1:3]
real=an.exploratory(R,X); Q,F=real['qwen3-1.7b'],real['phi4-mini']; S=dict(real['smollm3-3b'])
for b in (3,4):
    for a in ('kl','dp'):
        e=np.log(F[f'diag_L{b}_{a}']/F[f'diag_{b},{b}'])
        for t in ('','+u'): S[f'diag{t}_L{b}_{a}']=S[f'diag{t}_{b},{b}']*np.exp(e-e.mean()-an.LN4*.10)
        S[f'diag+n+u_L{b}_{a}']=S[f'diag_L{b}_{a}']
print('B with other margins, 60 / 40 articles: pass per model Q1.7 / Smol (layer gain 0.10) / Phi / Q4B as Q1.7, then as Phi | 3 of 4')
for step in ('B4','B3'):
    for m in (0,.05,.10,.15):
        for t in P['tests'][step]: t['bound']=m
        for n in (60,40):
            out=[]
            for last in (Q,F):
                r=an.operating([an.values(k,P,step) for k in (Q,S,F,last)],P,step,n); out.append('/'.join(f'{x:.2f}' for x in r[0])+f' | {r[1]:.2f}')
            print(step,'margin',m,'n',n,'   '.join(out))
print('A3 with other caps (many > cap, few < cap), 60 articles, Q1.7 / Phi / Phi / Q1.7')
for cap in (.15,.20,.25,.30):
    for t in P['tests']['A3']:
        if t['bound']: t['bound']=cap
    r=an.operating([an.values(k,P,'A3') for k in (Q,F,F,Q)],P,'A3',60); r2=an.operating([an.values(k,P,'A3') for k in (Q,F,F,Q)],P,'A3',60,spread=1.5,keep=.5,heavy=True)
    print(cap,np.round(r[0],2),round(r[1],2),'pessimistic',np.round(r2[0],2),round(r2[1],2))
print('Layer gain with diag, second-order KL on 24 validation articles, tuning articles resampled 200 times (10 of 10 with replacement; 3 of 10 without)')
rng=np.random.default_rng(0); B=(2,3,4,5,6,8)
for m,q in (('qwen3-1.7b',5),('phi4-mini',5)):
    z=np.load(f'{R}/benchmarks/exploratory/ex9_fisher_tune_{m}.npz')['z'][...,q,:].sum(4).astype(float); v=np.load(f'{R}/benchmarks/exploratory/ex9_fisher_validation_{m}.npz')['z'][...,q,:].sum(4).astype(float)
    kl=lambda bits: ((np.take_along_axis(v.reshape(*v.shape[:2],-1,6),np.array([[[ [B.index(x)] for x in bits]]]),3)[...,0].sum(2))**2).mean(1)/2  # per article
    for b in (3,4):
        u=kl([b]*(2*v.shape[2])); full=(np.log(u/kl(dp.allocate((z**2).mean((0,1)).reshape(-1,6)/2,B,b)))/an.LN4).mean(); out=[f'all ten {full:.3f}']
        for k,replace in ((10,True),(3,False)):
            g=[(np.log(u/kl(dp.allocate((z[rng.choice(10,k,replace=replace)]**2).mean((0,1)).reshape(-1,6)/2,B,b)))/an.LN4).mean() for _ in range(200)]
            out.append(f'{k} articles: mean {np.mean(g):.3f} sd {np.std(g):.3f} range {min(g):.3f}..{max(g):.3f}')
        print(m,b,'bits:','; '.join(out))
