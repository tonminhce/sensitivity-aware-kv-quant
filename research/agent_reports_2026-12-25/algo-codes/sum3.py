import json,numpy as np
for side,cols in (('K',((1,'KL of attention'),(2,'output error'))),('V',((2,'output error'),))):
    r=json.load(open(f'run3_{side}.json'))
    for b in '23':
        B=np.array(r[f'diag:mid:{b}'],float)
        for c,name in cols:
            print(f'{side} {b} bits {name}: ratio to diag:mid+clip, 95% interval over {len(B)} layers, layers better')
            for k in r:
                if k.endswith(b):
                    A=np.array(r[k],float)[:len(B)]; l=np.log(A[:,c]/B[:len(A),c]); m,s=l.mean(),l.std(ddof=1)/len(l)**.5
                    print(f'   {k[:-2]:11} {np.exp(m):.3f} [{np.exp(m-2.05*s):.3f},{np.exp(m+2.05*s):.3f}] {int((l<0).sum())}/{len(l)}  worst layer {np.exp(l.max()):.2f}')
