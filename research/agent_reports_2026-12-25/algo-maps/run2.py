"""One-pass softmax-weighted statistics; centring; groups; position shifts; Values; fixed-transform choice"""
from maps import *
import time
t0=time.time(); res={}; out=sys.argv[1]; layers=range(int(sys.argv[2]),NL,int(sys.argv[3])); BITS=(2,3,4)
FR=1e6**(-torch.arange(64).double()/64)
def shift(x,o):
    if o==0: return x
    c,s=torch.cos(o*FR).float().repeat(2),torch.sin(o*FR).float().repeat(2)
    return x*c+torch.cat([-x[...,64:],x[...,:64]],-1)*s
rg=lambda x,e=1e-2:x+e*x.mean(-1,True)
def one(L,a,offs=(0,),wts=None):
    """per-article sums of the weighted Key and Query moments, with P = plain diag of the article itself"""
    acc=0
    for t,o in enumerate(offs):
        k,q=shift(L.k,o),shift(L.q,o)
        if t==0:
            mu=k.mean(1,True); c=k-mu; q2=q.pow(2).reshape(8,-1,128).mean(1); r=[]
            for y in (k,c):
                p=(rg(q2)/rg(y.pow(2).mean(1))).sqrt()
                u=(y.pow(2)@p[:,:,None]).repeat_interleave(2,0); z=(q.pow(2)@(1/p).repeat_interleave(2,0)[:,:,None])[...,0]
                r.append(((a@u)[...,0],torch.einsum("gij,gi->gj",a,z).reshape(8,2,-1).sum(1)))
        w=1.0 if len(offs)==1 else (0.5 if t==0 else 0.5/(len(offs)-1))
        s=[]
        for wi,wj in r: s+=[(k.pow(2)*wj[...,None]).sum(1),(k*wj[...,None]).sum(1),wj.sum(1,True),(q.pow(2)*wi[...,None]).sum(1).reshape(8,2,128).sum(1)]
        s+=[k.mean(1),torch.ones(1)]
        acc=[w*x for x in s] if t==0 else [x+w*y for x,y in zip(acc,s)]
    return acc
def cen(S,plain):
    K,m,n,Q=S[4:8]; mu=(S[8]/S[9]) if plain else m/n
    return K/n-2*mu*m/n+mu*mu, Q, mu[:,None]
def tied(x): y=(x[:,:64]+x[:,64:])/2; return torch.cat([y,y],1)
def dct(d):
    n=torch.arange(d).double(); m=torch.cos(math.pi/d*(n+.5)[None]*n[:,None])*math.sqrt(2/d); m[0]/=math.sqrt(2); return m
for l in layers:
    q,k,v,o=moments(l); dg=lambda x:x.diagonal(dim1=-2,dim2=-1).float()
    docs={d:Layer(d,l) for d in ("calibration0","calibration1","tune0","tune1")}; A={d:aw(L) for d,L in docs.items()}
    OFF=(0,)+tuple(4096*j for j in range(1,8))
    S0={d:one(L,A[d]) for d,L in docs.items()}; S1={d:one(L,A[d],OFF) for d,L in docs.items()}
    Sk={d:one(L,aw(L,"kl")) for d,L in docs.items()}
    WG=torch.einsum("ogc,ogc->gc",docs["tune0"].w.reshape(2048,16,128),docs["tune0"].w.reshape(2048,16,128))
    for test in ("tune0","tune1"):
        L=docs[test]; fd=[d for d in docs if d!=test]; add=lambda S:[sum(x) for x in zip(*(S[d] for d in fd))]
        s0,s1,sk=add(S0),add(S1),add(Sk); put=lambda n,b,kk: res.__setitem__(f"{l}|{test}|{n}|{b}",L.err(k=kk))
        p0=(rg(dg(q))/rg(dg(k))).sqrt(); D={"diag":(*Mdiag(p0),None),"full":(*f32(ex.transform("full",k,q,1e-2)),None)}
        D["w1"]=(*Mdiag((rg(s0[3])/rg(s0[0])).sqrt()),None)
        D["w1tied"]=(*Mdiag((rg(tied(s0[3]))/rg(tied(s0[0]))).sqrt()),None)
        cs={"cw1":cen(s0,False),"cw1p":cen(s0,True),"cw1kl":cen(sk,False),"cw1s":cen(s1,False)}
        for n,(C,Q,mu) in cs.items(): D[n]=(*Mdiag((rg(Q)/rg(C)).sqrt()),mu)
        D["dct"]=(*Mdiag(p0,dct(128).float()),None)
        idx=torch.arange(128).reshape(2,64).T; ka,qa=ex.shrink(k,1e-2),ex.shrink(q,1e-2); P=torch.zeros(8,128,128).double()
        bp=gm(torch.stack([ka[:,i][:,:,i] for i in idx],1).flatten(0,1),torch.stack([qa[:,i][:,:,i] for i in idx],1).flatten(0,1)).unflatten(0,(8,64))
        for n,i in enumerate(idx): P[:,i[:,None],i[None]]=bp[:,n]
        D["pair"]=(*Mfull(P),None)
        # sign pattern chosen per head on another article
        F=docs[fd[-1]]; fq=F.q.reshape(8,-1,128); Q2=fq.transpose(1,2)@fq; wj=torch.einsum("gij->gj",A[fd[-1]]).reshape(8,2,-1).sum(1); best=None
        for sd in range(8):
            m,i=Mdiag(p0,ex.hadamard(128,sd).float()); e=apply(F.k,3,m,i)-F.k; c=(((e@Q2)*e).sum(-1)*wj).sum(1)
            best=(m,i,c) if best is None else tuple(torch.where((c<best[2]).reshape(8,*[1]*(x.ndim-1)),y,x) for x,y in zip(best,(m,i,c)))
        D["hsel"]=(*best[:2],None)
        for b in BITS:
            for n,(m,i,mu) in D.items():
                for off in ((0,8192,32768) if n in ("diag","full","w1","w1tied","cw1","cw1s") else (0,)):
                    put(n+(f"@{off}" if off else ""),b,shift(apply(shift(L.k,off),b,m,i,mu),-off))
            for n,key,G,lo in (("cwg2","cw1",2,1),("cwg4","cw1",4,1),("cwg4z","cw1",4,0),("cwg4s","cw1s",4,1),("cwg8","cw1",8,1)):
                C,Q,mu=cs[key]; g=groups(C,Q,b,G,lo=lo)
                for off in ((0,8192,32768) if n in("cwg4","cwg4s") else (0,)): put(n+(f"@{off}" if off else ""),b,shift(agroup(shift(L.k,off),g,mu),-off))
        # Values
        pv0=(rg(dg(o))/rg(dg(v))).sqrt(); Vw=Vm=Vn=Ww=Vc=Wc=0; mv=torch.cat([docs[d].v for d in fd],1).mean(1,True); V2=torch.cat([docs[d].v for d in fd],1)
        for d in fd:
            Y=docs[d]; c=Y.p[:,SKIP:].pow(2).sum(1)/Y.nrm.sum(); 
            tg=(WG/pv0.repeat_interleave(2,0)).sum(-1,True); w=(tg*c).reshape(8,2,-1).sum(1)[...,None]; y=Y.v-mv
            Vw=Vw+(Y.v.pow(2)*w).sum(1); Vm=Vm+(Y.v*w).sum(1); Vn=Vn+w.sum(1)
            f=lambda y:((c[...,None]*(y.pow(2)@pv0[:,:,None]).repeat_interleave(2,0)).sum(1)*WG).reshape(8,2,128).sum(1)
            Ww=Ww+f(Y.v); Wc=Wc+f(y)
        mw=(Vm/Vn); E={"v_diag":(pv0,None),"v_w":((rg(Ww)/rg(Vw)).sqrt(),None),"v_c":((rg(dg(o))/rg((V2-mv).pow(2).mean(1))).sqrt(),mv),
           "v_cw":((rg(Wc)/rg(Vw/Vn-mw*mw)).sqrt(),mw[:,None]),"v_cwp":((rg(Wc)/rg(Vw/Vn-2*mv[:,0]*mw+mv[:,0]**2)).sqrt(),mv)}
        for n,(p,mu) in E.items():
            for b in BITS: res[f"{l}|{test}|{n}|{b}"]=[L.err(v=apply(L.v,b,*Mdiag(p),mu))[0],0.]
        vb=lambda n,b:apply(L.v,b,*Mdiag(E[n][0]),E[n][1])
        for b in BITS:  # both sides together
            kb=lambda n:apply(L.k,b,*D[n])
            res[f"{l}|{test}|kv_diag|{b}"]=L.err(kb("diag"),vb("v_diag",b)); res[f"{l}|{test}|kv_full|{b}"]=L.err(kb("full"),apply(L.v,b,*f32(ex.transform("full",v,o,1e-2))))
            res[f"{l}|{test}|kv_w1|{b}"]=L.err(kb("w1"),vb("v_w",b)); res[f"{l}|{test}|kv_cw1|{b}"]=L.err(kb("cw1"),vb("v_cw",b))
            res[f"{l}|{test}|kv_cwg4|{b}"]=L.err(agroup(L.k,groups(*cs["cw1"][:2],b,4),cs["cw1"][2]),vb("v_cw",b))
    json.dump(res,open(out,"w")); print(l,round(time.time()-t0),flush=True)
