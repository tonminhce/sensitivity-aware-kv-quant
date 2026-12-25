from codes import *
c_l=np.load("t1.npy"); c_l=c_l[:,6]/c_l[:,0]
def werr(e,w): return (e@w).pow(2).sum(-1)
print("share of the error (independent sum a^2|We|^2) that sits on token 0:  diag2  wfsq2 | with token 0 exact: err diag2, wfsq2 moments, C-samples no-sink, normalized, attention-weighted, vq2 same")
RES={}
for l in range(NL):
    W,o=wo(l); G=gram(o); C=torch.from_numpy(MOM[f"L{l:02d}_v"]).double(); _,(mv,mvi)=maps(l,o)
    w=basis(C,G)[0]; docs={a:doc(a,l) for a in ("tune0","tune1","calibration0","calibration1")}; line=[]
    en={}
    for a,(q,k,v) in docs.items():
        A=attn(q,k); s=A.pow(2).sum(1).reshape(8,2,-1).sum(1); T_=s.shape[1]; en[a]=s/ (T_-torch.arange(T_)).clamp(min=8)*T_/4   # attention energy per future query
    for a in ("tune0","tune1"):
        q,k,v=docs[a]; A=attn(q,k); Y=out(A,v,W); n=Y[16:].pow(2).sum(); s=A[:,16:].pow(2).sum(1).reshape(8,2,-1).sum(1)
        tr=[x for x in docs if x!=a]; X=torch.cat([docs[x][2][:,1:] for x in tr],1).double(); S=torch.cat([en[x][:,1:] for x in tr],1).double()
        cov=lambda u:(X*u[...,None]).transpose(1,2)@X/X.shape[1]
        nz=1/werr(X.float(),w).double().clamp(min=1e-9); nz=nz/nz.mean(1,keepdim=True)
        Cs={"mom":C,"samp":cov(torch.ones_like(S)),"norm":cov(nz),"att":cov(S/S.mean(1,keepdim=True))}
        def rec(name,bits,vh,sink=True):
            e=vh-v
            if name=="diag" and not sink or name=="wfsq mom" and not sink:
                p=s*werr(e,w); line.append(float(p[:,0].sum()/p.sum()))
            if sink: e=e.clone(); e[:,0]=0
            RES.setdefault((name+("" if sink else " (sink coded)"),round(bits,3)),np.zeros((NL,2)))[l,int(a[-1])]=float(out(A,e,W)[16:].pow(2).sum()/n)
        y=app(v,mv)
        for b in (1,2,3): rec("diag",b+.25,app(quant(y,b),mvi)); 
        rec("diag",2.25,app(quant(y,2),mvi),False)
        _,(ma,mai)=[None,tuple(x.float() for x in ex.transform("diag",Cs["att"],G,1e-2))]; rec("diag att",2.25,app(quant(app(v,ma),2),mai))
        for c,CC in Cs.items():
            E,Ei,lam=basis(CC,G); z=v@E
            r=wfsq(z,lam,256)@Ei; rec("wfsq "+c,2+1/16,r)
            if c=="mom": rec("wfsq "+c,2+1/16,r,False)
            for B in ((1,2) if c!="norm" else (2,)): rec("vq "+c,B+1/16,vq(z,lam,16*B)@Ei)
    print(f"{l:2d} token0 share diag {(line[0]+line[2])/2:.2f} wfsq {(line[1]+line[3])/2:.2f}",flush=True)
import pickle; pickle.dump(RES,open("t4.pkl","wb"))
base=("diag",2.25); B0=RES[base].mean(1)
for (n,b),x in sorted(RES.items(),key=lambda t:(t[0][1],t[0][0])):
    m=x.mean(1); r=m/B0; g=np.exp(np.log(r).mean()); print(f"{n:28} {b:6.3f} {(c_l*m).sum():8.3f} {g:7.3f} better {(r<1).sum():3d}/28   equal bytes: geo {g*4**(b-base[1]):.3f} pred {(c_l*m).sum()/(c_l*B0).sum()*4**(b-base[1]):.3f}")
