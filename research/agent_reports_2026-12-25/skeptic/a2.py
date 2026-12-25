from a1 import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
q=Q[3]
for m in M:
    d=load(m); t=tab(d,q); L=len(t)
    print(m,'KL x100 per tensor; columns K2 K3 K4 K8 | V2 V3 V4 V8 | bits dp2.5 dp3 dp3.5 dp4')
    for i in range(L): print(i,100*t[i,0],100*t[i,1],*[tuple(d['allocations'][f'dp{b}:{q}'][i]) for b in (2.5,3,3.5,4,5)])
    print('col sums',100*t.sum(0))
