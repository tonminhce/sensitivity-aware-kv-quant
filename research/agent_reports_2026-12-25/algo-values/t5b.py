from lib import *
import pickle, time
NEW=len(sys.argv)>1  # 1: only the rows that use byte codes, after the gain fix
sp=importlib.util.spec_from_file_location("pv","explore_v8_values.py"); pv=importlib.util.module_from_spec(sp); sp.loader.exec_module(pv)
c_l=np.load("t1.npy"); c_l=c_l[:,6]/c_l[:,0]; RES={}; SH=[]; LAY={}
def fixed(y,n):                                                                # no allocation: every byte covers n channels of the rotated diag map
    c=pv.book(n)[0]; g=y.pow(2).mean(-1,keepdim=True).sqrt(); best=None
    for m in pv.GAINS:
        gg=torch.exp2(torch.round(torch.log2(g*m)*8)/8); x=(y/gg).reshape(*y.shape[:-1],-1,n); o=(c[(c.pow(2).sum(-1)-2*x@c.T).argmin(-1)]).reshape(y.shape)*gg
        e=(o-y).pow(2).sum(-1,keepdim=True); best=(e,o) if best is None else (torch.minimum(e,best[0]),torch.where(e<best[0],o,best[1]))
    return best[1]
t0=time.time()
for l in range(NL):
    W,o=wo(l); G=gram(o); C=torch.from_numpy(MOM[f"L{l:02d}_v"]).double(); (mk,mki),(mv,mvi)=maps(l,o)
    tr=tuple(x.float() for x in pv.transform("evq",C,G,1e-2)); ti=tuple(x.float() for x in pv.transform("evq",C,torch.eye(d).double().expand(H,d,d)*G.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None],1e-2))
    if l==0: assert (tr[0]@tr[1]-torch.eye(d)).abs().max()<1e-3
    for a in ("tune0","tune1"):
        q,k,v=doc(a,l); A=attn(q,k); Y=out(A,v,W); n=Y[16:].pow(2).sum(); j=int(a[-1])
        def rec(name,bits,vh,AA=A,kk=None):
            vh=vh.clone(); vh[:,0]=v[:,0] if "sink coded" not in name else vh[:,0]
            RES.setdefault((name,round(bits,4)),np.zeros((NL,2)))[l,j]=float((out(AA,vh,W)-Y)[16:].pow(2).sum()/n)
        y=app(v,mv); V={}
        for b in (1,2,3): V["diag",b]=app(quant(y,b),mvi); rec("diag",b+1/16,V["diag",b])
        for b in (1,1.25,1.5,1.75,2,2.5,3):
            V["evq",b]=pv.byte_codes(v[None],b,tr)[0]; rec("evq",b+1/16,V["evq",b])
        rec("evq (sink coded)",2+1/16,V["evq",2]); rec("evq no W_O",2+1/16,pv.byte_codes(v[None],2,ti)[0])
        rec("diag map + 4-channel codes",2+1/16,app(fixed(y,4),mvi)); rec("diag map + 8-channel codes",1+1/16,app(fixed(y,8),mvi))
        for beta in (() if NEW else (.25,.5)):                                                 # error feedback between consecutive tokens
            Q=torch.zeros_like(y); e=torch.zeros(H,1,d)
            for t in range(1,y.shape[1]):
                x=y[:,t:t+1]-beta*e; Q[:,t:t+1]=quant(x,2); e=Q[:,t:t+1]-x
            rec(f"diag error feedback {beta}",2+1/16,app(Q,mvi))
        for kb in (3,4):
            kh=app(quant(app(k,mk),kb),mki); kh[:,0]=k[:,0]; AA=attn(q,kh)
            rec(f"K{kb} V exact",16,v,AA)
            for key in (("diag",2),("diag",3),("evq",1.5),("evq",2),("evq",2.5)): rec(f"K{kb} "+key[0],key[1]+1/16,V[key],AA)
        if j==0:
            s=A[:,16:].pow(2).sum(1).reshape(8,2,-1).sum(1); we=torch.einsum("ohgc,htc->ohgt",o,V["diag",2]-v).pow(2).sum((0,2))
            p=(s*we); tot=p.sum(); SH.append([float(p[:,0].sum()/tot),float(p[:,:4].sum()/tot),float(p.sort(-1,descending=True)[0][:,:26].sum()/tot)])
            LAY[l]=pv.layout(tuple(tr[2].double().mean(0).tolist()),32)
    if l==0: print("one layer",time.time()-t0,"s",flush=True)
print("share of Value error on token 0 / first 4 / top 5% tokens (oracle):",np.round(np.median(SH,0),3)); 
for l in (0,13,27): print("layout 2 bits layer",l,LAY[l],"channels stored",sum(LAY[l]))
pickle.dump(RES,open("t5b.pkl" if NEW else "t5.pkl","wb")); np.save("cl.npy",c_l)
B0=RES["diag",2.0625].mean(1)
for (n,b),x in sorted(RES.items(),key=lambda t:(t[0][0][:2] in("K3","K4"),t[0][0][:2],t[0][1],t[0][0])):
    m=x.mean(1); r=m/B0; print(f"{n:28} {b:7.4f} predKL {(c_l*m).sum():7.3f}  geo {np.exp(np.log(r).mean()):6.3f} [{r.min():.2f},{r.max():.2f}] better {(r<1).sum():2d}/28")
for j in (0,1): print("article",j,"evq2/diag2",np.exp(np.log(RES['evq',2.0625][:,j]/RES['diag',2.0625][:,j]).mean()))
