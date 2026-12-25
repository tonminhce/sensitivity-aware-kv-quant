import json,sys,numpy as np
r=json.load(open(sys.argv[1]))
for i,q in enumerate(r): q['L']=i//4; q['xlayer']=q.pop('layer') if i>3 else np.nan
ks=[k for k in r[-1] if k not in('side','test','L','diag768','rho','id_rep','id_hit','lam')]
for s in 'kv':
    print(s,' '.join(f'{k[:9]:>9}' for k in ks)); M=[]
    for l in range(28):
        x=[q for q in r if q['side']==s and q['L']==l]
        if not x: continue
        v=[np.mean([q.get(k,np.nan) for q in x]) for k in ks]; M.append(v); print(f'{l:2}',' '.join(f'{a:9.2f}' for a in v))
    M=np.array(M); M[~np.isfinite(M)|(M>5)]=np.nan
    print('mean',' '.join(f'{a:8.2f} ' for a in np.nanmean(M,0)))
