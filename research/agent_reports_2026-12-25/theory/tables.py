"""Theory against the measured tables and arms of ex6 (numpy only)."""
import json, numpy as np
R='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/ex6_%s.json'
MODELS=('qwen3-1.7b','smollm3-3b','qwen3-4b','phi4-mini')
Q={'paper':'none,none','mid':'none,none:mid+clip','rot':'rot,rot:mid+clip','diag':'diag,diag:mid+clip'}
BITS=(2,3,4,8)
def load(m):
    d=json.load(open(R%m)); 
    T={q:np.array([[[c[str(b)] for b in BITS] for c in row] for row in d['measured'][k]]) for q,k in Q.items()}  # [layer, side, bit]
    A={k:np.array(v) for k,v in d['arms'].items()}
    return d,T,A
delta=lambda s:0.5*np.log2(s.mean()/np.exp(np.log(s).mean()))
if __name__=='__main__':
    for m in MODELS:
        d,T,A=load(m); fp=A['16,16:none,none']
        print('==',m,'layers',T['diag'].shape[0], 'min table', {q:float(T[q].min()) for q in Q})
        for q in Q:
            t=T[q]; s=t.reshape(-1,4)
            print(f"{q:6}", 'sum KL', np.array2string(s.sum(0),precision=4,suppress_small=True),
              'ratio 2/3,3/4,(4/8)^(1/4)', np.round([s[:,0].sum()/s[:,1].sum(), s[:,1].sum()/s[:,2].sum(), (s[:,2].sum()/s[:,3].sum())**.25],2),
              'median tensor', np.round([np.median(s[:,0]/s[:,1]),np.median(s[:,1]/s[:,2]),np.median(s[:,2]/s[:,3])**.25],2),
              'Delta', np.round([delta(s[:,i]) for i in range(4)],2), 'max share@4', round(s[:,2].max()/s[:,2].sum(),2), 'max/min@4', round(s[:,2].max()/s[:,2].min(),1),
              'K/V', np.round(t[:,0].sum(0)/t[:,1].sum(0),2))
            for u in ('2,2','3,2','2,3','3,3','4,2','4,3','3,4','4,4','8,2','dp2.5','dp3','dp3.5','dp4','dp5'):
                k=f'{u}:{Q[q]}'
                if k in A: print(f'   {u}:{(A[k]-fp).mean():+.4f}',end='')
            print()
