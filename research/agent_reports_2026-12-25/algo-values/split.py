import pickle,numpy as np
R=pickle.load(open("t5b.pkl","rb")); old=pickle.load(open("t5.pkl","rb")); c=np.load("cl.npy"); S=lambda k,r=R:float((c*r[k].mean(1)).sum())
B=R["diag",2.0625].mean(1); assert np.allclose(R["diag",2.0625],old["diag",2.0625])
v=lambda n,b:S((n,b+1/16)); K={k:S((f"K{k} V exact",16)) for k in (3,4)}
print("Key-only",K)
rows=[]
for k in (3,4):
    for n,bs in (("diag",(1,2,3)),("evq",(1,1.25,1.5,1.75,2,2.5,3))):
        for b in bs: rows.append(((k+b)/2+1/16,f"K{k} V{b} {n}",K[k]+v(n,b)))
for r in sorted(rows): print("mean stored %.4f  %-14s sum %.2f"%r)
e=[(b,np.log2(v("evq",b))) for b in (1,1.25,1.5,1.75,2,2.5,3)]
for t in (1,2,3):
    y=np.log2(v("diag",t)); print("evq rate with the error of diag",t,":",round(float(np.interp(-y,[-q for _,q in e],[b for b,_ in e])),2))
rng=np.random.default_rng(0); r=np.log(R["evq",2.0625]/R["diag",2.0625]); m=r.mean(1); bs=np.exp([m[rng.integers(0,28,28)].mean() for _ in range(4000)]); print("evq2/diag2 geo",np.exp(m.mean()),"95% layer bootstrap",np.quantile(bs,[.025,.975]),"per article",np.exp(r.mean(0)))
