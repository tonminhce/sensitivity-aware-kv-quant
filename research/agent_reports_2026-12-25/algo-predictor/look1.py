import json,numpy as np
np.set_printoptions(linewidth=200,precision=3,suppress=True)
R='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/'
Q=['none,none','none,none:mid+clip','rot,rot:mid+clip','diag,diag:mid+clip']
for m in ['qwen3-1.7b','smollm3-3b','qwen3-4b','phi4-mini']:
    d=json.load(open(R+f'ex6_{m}.json')); a=d['arms']; fp=np.mean(a['16,16:none,none'])
    print('=====',m,fp, len(d['measured'][Q[0]]))
    for q in Q:
        t=d['measured'][q]; D=np.array([[[c[b] for b in '2348'] for c in r] for r in t]) # L,2,4
        def tot(bits): return sum(t[i][s][str(b)] for i,p in enumerate(bits) for s,b in enumerate(p) if b!=16)
        L=len(t); out=[]
        for x,un in [('2.5',['3,2','2,3']),('3',['3,3','4,2']),('3.5',['4,3','3,4']),('4',['4,4']),('5',['8,2'])]:
            r=a[f'dp{x}:{q}']; dn=np.mean(r)-fp
            us=[(np.mean(a[f'{u}:{q}'])-fp, tot([tuple(map(int,u.split(',')))]*L),u) for u in un]
            b=min(us)
            out.append(f'{x}: dp {dn:.3f} (sumKL {tot(d["allocations"][f"dp{x}:{q}"]):.3f}) uni {b[2]} {b[0]:.3f} ({b[1]:.3f})')
        print(q,'\n   '+'\n   '.join(out))
        print('   sumKL K',D[:,0].sum(0),'V',D[:,1].sum(0),' neg',(D<0).sum())
