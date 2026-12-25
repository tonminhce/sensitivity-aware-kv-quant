from lib import *
# proxy check + participation ratio + coherence of Value errors
rows=[]
print("layer PRmed PRmean sink%  relerr2 indep/actual gain<Q,v>/<v,v>  KL2(x100)")
acc={}
for l in range(NL):
    W,o=wo(l); (mk,mki),(mv,mvi)=maps(l,o); rt=maps(l,o,"rot")[1]
    r={}
    for a in ("tune0","tune1"):
        q,k,v=doc(a,l); A=attn(q,k); Y=out(A,v,W); n=Y[16:].pow(2).sum()
        p=1/A[:,16:].pow(2).sum(-1); r.setdefault("pr",[]).append((p.median(),p.mean(),(p<2).float().mean(),A[:,16:,0].mean()))
        for name,(m,mi) in (("diag",(mv,mvi)),("rot",rt)):
            for b in (2,3,4):
                e=app(quant(app(v,m),b),mi)-v
                D=out(A,e,W)[16:].pow(2).sum()
                # independent prediction: sum a^2 |W e|^2 per head
                G=gram(o).float() if (name,b)==("diag",2) else None
                r.setdefault((name,b),[]).append(D/n)
                if G is not None:
                    we=torch.einsum("ohgc,htc->hgt o".replace(" ",""),o,e).pow(2).sum(-1) # h g t
                    ind=(A[:,16:].pow(2)@we.reshape(16,-1,1)).sum(); r.setdefault("ind",[]).append(ind/D)
                    y=app(v,m); r.setdefault("g",[]).append((quant(y,2)*y).sum()/y.pow(2).sum())
                    dk=out(attn(q,app(quant(app(k,mk),3),mki)),v,W)-Y; r.setdefault("k3",[]).append(dk[16:].pow(2).sum()/n)
    pr=np.mean([[float(z) for z in x] for x in r["pr"]],0); g=lambda k: float(np.mean([float(z) for z in r[k]]))
    kl=[100*KL["diag,diag:mid+clip"][l][1][b] for b in (2,3,4)]+[100*KL["rot,rot:mid+clip"][l][1][b] for b in (2,3,4)]
    e=[g(("diag",b)) for b in (2,3,4)]+[g(("rot",b)) for b in (2,3,4)]
    rows.append(e+kl+[g("k3"),100*KL["diag,diag:mid+clip"][l][0][3]])
    print(f"{l:2d} {pr[0]:6.1f} {pr[1]:6.1f} <2:{pr[2]:.2f} a0:{pr[3]:.2f}  err {e[0]:.4f} {e[1]:.4f} rot {e[3]:.4f}  ind/act {g('ind'):.2f}  gain {g('g'):.3f}  K3err {g('k3'):.4f} KL2 {kl[0]:.3f} rot {kl[3]:.3f} KLK3 {rows[-1][-1]:.3f}",flush=True)
x=np.array(rows); np.save("t1.npy",x)
for i in range(6): print("log corr err~KL", np.corrcoef(np.log(x[:,i]),np.log(np.maximum(x[:,6+i],1e-5)))[0,1])
print("K3", np.corrcoef(np.log(x[:,-2]),np.log(x[:,-1]))[0,1])
c=x[:,6]/x[:,0]; print("KL per err",np.round(c,1))
for i,n in enumerate(["d2","d3","d4","r2","r3","r4"]): print(n,"pred",(c*x[:,i]).sum(),"meas",x[:,6+i].sum())
