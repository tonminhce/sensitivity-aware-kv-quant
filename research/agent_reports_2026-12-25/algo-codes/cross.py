import json,numpy as np
for side,c in (('K',1),('V',2)):
    r=json.load(open(f'run3_{side}.json')); 
    for code in ('tcq','tcqw'):
        l=np.log(np.array(r[f'diag:{code}:2'],float)[:,c]/np.array(r['diag:mid:3'],float)[:,c]); m,s=l.mean(),l.std(ddof=1)/28**.5
        print(f"{side}: {code} at 36 bytes / mid+clip at 52 bytes {np.exp(m):.2f} [{np.exp(m-2.05*s):.2f}, {np.exp(m+2.05*s):.2f}], lower in {int((l<0).sum())}/28")
