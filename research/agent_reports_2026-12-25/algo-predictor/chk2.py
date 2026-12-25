import json,pickle,numpy as np
from eta import *
np.set_printoptions(precision=2,linewidth=220,suppress=True)
res=pickle.load(open('eta.pkl','rb'))
rk=lambda x:np.argsort(np.argsort(x)); sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
E_=R+'benchmarks/exploratory/'
def meas(m,n): 
    t=json.load(open(E_+f'ex6_{m}.json'))['measured'][n]; return np.array([[[c[str(b)] for b in BITS] for c in r] for r in t])
if __name__=='__main__':
  for (m,mode),(t,(q,k,v,w)) in res.items():
    s=scalars(m); T=128; g=s['grad_k_norm_kvmix']**2 # total ||dL/dK||^2
    share=(k.max(-1)/k.sum(-1)).mean(1); g_heads=int(np.load(f'feat_{m}.npz')['g'])
    print('==',m,mode)
    for n in QZ:
        D=meas(m,n); K,V=t[n]
        qe=(q.sum(-1)/g_heads)  # per head query energy
        eK=K.mean(1); 
        fis=g[:,None]*(K/ (qe[...,None]/128)).mean(1)   # Fisher with channel weights
        sig=(w*v).sum(-1).mean(1); eV=V.mean(1)
        rows=[]
        for b in (1,2):
            d=D[:,0,b]; dv=D[:,1,b]
            rows.append('b%d K: eta %.2f fis %.2f S_l %.2f S*q %.2f crest %.2f share %.2f g %.2f taylor %.2f fisherdiag %.2f | V: eV %.2f eV/res %.2f eV/sig %.2f vscale %.2f -depth %.2f'%(BITS[b],sp(eK[:,b],d),sp(fis[:,b],d),sp(s['S_l'],d),sp(s['P3_S_Q_rms'],d),sp(s['k_within_outlier'],d),sp(share,d),sp(g,d),sp(s['taylor_k_ratequant'],d),sp(s['fisher_k_diag'],d),
              sp(eV[:,b],dv),sp(eV[:,b]/s['resid']**2,dv),sp(eV[:,b]/sig,dv),sp(s['v_scale_mean'],dv),sp(s['depth_first'],dv)))
        print(n.ljust(22),'\n    '.join(rows))
