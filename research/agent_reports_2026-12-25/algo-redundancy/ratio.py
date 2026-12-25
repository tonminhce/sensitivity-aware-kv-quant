import json,glob,numpy as np
r=sum((json.load(open(f)) for f in glob.glob('run2_*.json')),[]); d={(q['L'],q['te'],q['codec'],q['b']):q for q in r}
print('same stored bytes as s1_diag: geometric mean ratio over 56 cells (28 layers x 2 articles), and cells below 1')
for n in ('diag','full','mean_post','mean_pre','mean_full','km16','prev','id_last'):
    s=f'{n:10}'
    for b in (2,3,4):
        for m in ('kl','err'):
            x=np.array([np.log(d[l,t,n,b][m]/d[l,t,'s1_diag',b][m]) for l in range(28) for t in ('tune0','tune1')]); s+=f' | b{b} {m} {np.exp(x.mean()):.2f} {(x<0).sum():2}'
    print(s)
