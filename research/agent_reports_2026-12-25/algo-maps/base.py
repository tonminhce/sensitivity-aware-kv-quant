"""Baselines on all layers, two test articles; saves errors to base.json"""
from common import *
import time
t0=time.time(); res={}
kinds=("none","rot","diag","full")
for l in range(NL):
    q,k,v,o=moments(l); maps={}
    I=torch.eye(128).expand(8,128,128)
    for kd in kinds:
        maps[kd]=((I,I),(I,I)) if kd=="none" else (f32(ex.transform(kd,k,q,1e-2)),f32(ex.transform(kd,v,o,1e-2)))
    for doc in ("tune0","tune1"):
        L=Layer(doc,l)
        for kd in kinds:
            for b in (2,3,4):
                kk=apply(L.k,b,*maps[kd][0]); vv=apply(L.v,b,*maps[kd][1])
                res[f"{l}|{doc}|{kd}|{b}"]=[*L.err(k=kk),L.err(v=vv)[0],L.err(k=kk,v=vv)[0]]
    json.dump(res,open("base.json","w"))
    if l%7==0: print(l,time.time()-t0,flush=True)
