from codes import *
c_l=np.load("t1.npy"); c_l=c_l[:,6]/c_l[:,0]
print("VQ256 distortion per dim", {n:round(dist(n),4) for n in (1,2,3,4,5,6,8,10,12,16,24,32)},flush=True)
RES={}
for l in range(NL):
    W,o=wo(l); G=gram(o); C=torch.from_numpy(MOM[f"L{l:02d}_v"]).double(); (mk,mki),(mv,mvi)=maps(l,o); _,(mf,mfi)=maps(l,o,"full"); _,(mr,mri)=maps(l,o,"rot")
    E,Ei,lam=basis(C,G)
    for a in ("tune0","tune1"):
        q,k,v=doc(a,l); A=attn(q,k); Y=out(A,v,W); n=Y[16:].pow(2).sum()
        def rec(name,bits,vh): RES.setdefault((name,round(bits,3)),np.zeros((NL,2)))[l,int(a[-1])]=float(out(A,vh-v,W)[16:].pow(2).sum()/n)
        for nm,m,mi in (("diag",mv,mvi),("full",mf,mfi)):
            y=app(v,m); 
            for b in (1,2,3):
                Q=quant(y,b); rec(nm,b+.25,app(Q,mi))
                S=torch.einsum("hcd,hde,hce->h",m.double(),C,m.double())/d              # mean channel variance
                p=float((Q*y).sum()/y.pow(2).sum()); var=S*p*(1-p)
                if b<3:
                    rec(nm+"+wien",b+.25,Q@wiener(C,m,p,var)); 
                    Aeff=float(1); rec(nm+"+wien.5",b+.25,Q@wiener(C,m,p,var*.5)); rec(nm+"+gain",b+.25,app(Q/p,mi)); rec(nm+"+gain.5",b+.25,app(Q/p**.5,mi))
        z=v@E
        for B in (1,1.5,2,2.5):
            rec("wfsq",B+1/16,wfsq(z,lam,int(B*d))@Ei); rec("vq",B+1/16,vq(z,lam,int(B*16))@Ei)
        y=app(v,mv)                                                                 # ternary, 1.6 bit + scale; subtractive and plain dither at 2 bits
        g=y.pow(2).mean(-1,keepdim=True).sqrt(); t=torch.where(y.abs()>.612*g,y.sign()*1.2240*g,0*y); rec("diag ternary",1.6+.25,app(t,mvi))
        s=y.abs().amax(-1,keepdim=True); 
        for b in (1,2,3):
            be=None
            u=torch.rand(y.shape,generator=torch.Generator().manual_seed(l))-.5
            for c in (1.,.9,.8,.7,.6,.5,.4):
                st=2*s*c/2**b; nn=2**(b-1); f=((torch.floor(y/st+u).clamp(-nn,nn-1)+.5)-u)*st; e=(f-y).pow(2).sum(-1,keepdim=True)
                be,by=(e,f) if be is None else (torch.minimum(e,be),torch.where(e<be,f,by))
            rec("diag subtr. dither",b+.25,app(by,mvi))
            st=2*s/(2**b-1) if b>1 else 2*s; lo=-(2**(b-1)-.5) if b>1 else -.5
            f=(torch.floor((y/st-lo)+torch.rand(y.shape,generator=torch.Generator().manual_seed(l+99))).clamp(0,2**b-1)+lo)*st; rec("diag stochastic(unbiased)",b+.25,app(f,mvi))
    print(l,end=" ",flush=True)
import pickle; pickle.dump(RES,open("t3.pkl","wb"))
def show(RES,base):
    B0=RES[base].mean(1)
    print("\nmethod, bits per value incl. header, predicted 100xKL sum, geomean err ratio to",base,", layers better, equal-byte ratio at 6.02dB/bit")
    for (n,b),x in sorted(RES.items(),key=lambda t:(t[0][1],t[0][0])):
        m=x.mean(1); r=m/B0; g=np.exp(np.log(r).mean()); print(f"{n:28} {b:6.3f} {(c_l*m).sum():8.3f} {g:7.3f} {(r<1).sum():3d}/28   {g*4**(b-base[1]):.3f}  pred-ratio@equal bytes {(c_l*m).sum()/(c_l*B0).sum()*4**(b-base[1]):.3f}")
show(RES,("diag",2.25))
