"""Control tables for explore_v8.py --tables (no new measurement). One file per model; the last arm token picks the case:
  fine  bits 1..8: 1 extrapolated with the 2->3 slope, 5-7 log-linear between 4 and 8
  rate  as fine without 1 bit, Value column times sV/sK fitted on the uniform arms of ex6 (floor 0.1)
  sh0 sh1 sh2  measured table, layers permuted within Keys and within Values
  anti  measured table, most and least sensitive layers swapped within Keys and within Values
"""
import json, sys
from pathlib import Path
from a1 import *
from a5 import part
from a6 import interp, dp
sys.path.insert(0,'/private/tmp/claude-501/s/395372284326/scratchpad'); import explore_v8 as ex
HERE=Path(__file__).parent; q=Q[3]
def js(t,g): return [[{str(b):float(t[i,s,k]) for k,b in enumerate(g)} for s in (0,1)] for i in range(len(t))]
def rates(d,t):
    A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; L=len(t)
    P=np.array([part(t,sched(u,L)) for u in UA]); Y=np.array([100*(A[f'{u}:{q}']-F).mean() for u in UA]); w=1/P.sum(1)**.75
    s=np.linalg.lstsq(P*w[:,None],Y*w,rcond=None)[0]; return np.maximum(s,.1*s.max())
for m in M:
    d=load(m); t=tab(d,q); L=len(t); s=rates(d,t); r=s[1]/s[0]; mid=slice(1,None); C={}
    g1,g2=list(range(1,9)),list(range(2,9)); one=interp(t,g1); W=interp(t,g2); W[:,1]*=r
    C['fine']=js(one,g1); C['rate']=js(W,g2)
    T={}
    for k in range(3):
        rng=np.random.default_rng(k); T[f'sh{k}']=np.stack([t[rng.permutation(L),z] for z in (0,1)],1)
    a=t.copy()
    for z in (0,1): o=np.argsort(t[:,z,1]); a[o,z]=t[o[::-1],z]
    T['anti']=a
    for k,v in T.items(): C[k]=js(v,B)
    f=HERE/f'tables_{m}.json'; f.write_text(json.dumps({'measured':{f'{q}:{k}':v for k,v in C.items()}}))
    back={k:ex.number_keys(v) for k,v in json.loads(f.read_text())['measured'].items()}
    sc=lambda bits: 100*sum(s[z]*one[i,z,bits[i][z]-1] for i in range(L) for z in (0,1)); kl=lambda bits: 100*sum(one[i,z,bits[i][z]-1] for i in range(L) for z in (0,1))
    print(f'== {m}  Value/Key rate {r:.2f}. Entries: summed KL x100 (expected 100 x dNLL with the fitted rates)')
    for b,us in ((2,('2,2','3,1')),(2.5,('3,2','4,1')),(3,('3,3','4,2')),(3.5,('4,3','5,2')),(4,('4,4','5,3','6,2'))):
        out=[f'{u}: {kl(sched(u,L)):.2f} ({sc(sched(u,L)):.2f})' for u in us]
        if b>2: x=d['allocations'][f'dp{b}:{q}']; out.append(f'dp: {kl(x):.2f} ({sc(x):.2f})')
        for k in C:
            if b==2 and k!='fine': continue
            x=ex.allocate(back[f'{q}:{k}'],b); assert abs(np.mean(x)-b)<.02,(k,b,np.mean(x))
            out.append(f'{k}: {kl(x):.2f} ({sc(x):.2f})')
        print(f'  {b}: '+' | '.join(out))
# the tokens parse as intended by main() of explore_v8
arm=f'dp3:{q}:sh0'; spec,kinds,*code=arm.split(':'); assert spec[:2]=='dp' and 'mid' in ''.join(code) and 'clip' in ''.join(code) and 'kivi' not in ''.join(code)
assert ':'.join([kinds,*(c for c in code if not c.startswith('x'))])==f'{q}:sh0'
