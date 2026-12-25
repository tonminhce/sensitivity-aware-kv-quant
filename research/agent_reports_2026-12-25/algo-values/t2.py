from lib import *
# bounds, one line per layer: how much could each idea gain (ratio of weighted distortion, <1 is better)
print("ly | full/diag rot/diag  WF2/diag2(Shannon-type, 6dB/bit law) | meanshare | rho_a (lag1, no sink) beta-gain | sharp: oracle token AMGM, by-norm AMGM, head-split oracle/by-norm | prev-token R2")
S=[]
for l in range(NL):
    W,o=wo(l); G=gram(o); C=torch.from_numpy(MOM[f"L{l:02d}_v"]).double()
    cs,gs=ex.shrink(C,1e-2),ex.shrink(G,1e-2)
    r=ex.spd_power(gs,.5); lam=torch.linalg.eigvalsh(r@cs@r).clamp(min=0)            # H,d
    dg=(cs.diagonal(dim1=-2,dim2=-1)*gs.diagonal(dim1=-2,dim2=-1)).sqrt().sum(-1)**2/d
    fu=lam.sqrt().sum(-1)**2/d; ro=cs.diagonal(dim1=-2,dim2=-1).sum(-1)*gs.diagonal(dim1=-2,dim2=-1).sum(-1)/d
    # integer bits per eigen-channel: greedy on lam*D(b); D of the Gaussian optimal uniform quantizer
    Db=torch.tensor([1,.3634,.1188,.03744,.01154,.003495,.00104]).double()
    def greedy(lam,B):
        b=torch.zeros_like(lam).long()
        for _ in range(int(B*d)):
            g=lam*(Db[b]-Db[(b+1).clamp(max=6)]); i=g.argmax(-1,keepdim=True); b.scatter_add_(-1,i,torch.ones_like(i))
        return (lam*Db[b]).sum(-1)
    wf=[greedy(lam,B).sum()/(dg.sum()*Db[int(B)]) for B in (1,2,3)]
    # static mean, sink, attention statistics
    res=[]
    for a in ("tune0","tune1"):
        q,k,v=doc(a,l); A=attn(q,k)[:,16:]; w=torch.linalg.cholesky(G+1e-9*torch.eye(d)*G.diagonal(dim1=1,dim2=2).mean()).float()
        z=v@w; n2=z.pow(2).sum(-1)                       # weighted token energy [H,T]
        mu=torch.cat([doc(x,l)[2][:, :] for x in ("calibration0","calibration1","tune1" if a=="tune0" else "tune0")],1)
        muz=mu.mean(1,keepdim=True)@w; ms=1-(z-muz)[:,1:].pow(2).sum()/z[:,1:].pow(2).sum()
        B=A.clone(); B[:,:,0]=0
        num=(B[:,:,1:]*B[:,:,:-1]).sum((1,2)); den=B.pow(2).sum((1,2)); rho=num/den
        s=A.pow(2).sum(1).reshape(8,2,-1).sum(1)          # future attention energy per token [H,T]
        # correct for the number of future queries is part of the oracle; keep positions <384
        s=s[:,:384]; e=(s*n2[:,:384]).clamp(min=1e-12)
        gm=lambda x,dim:(x.log().mean(dim).exp()/x.mean(dim))
        cap=lambda x:x
        tok=(gm(e,1)*e.mean(1)).sum()/e.mean(1).sum()
        # by norm only: b_i = log2 norm_i /1 ; resulting distortion with s_i true
        nn=n2[:,:384]; f=(nn.log().mean(1,keepdim=True).exp()/nn); bn=(e*f).sum()/e.sum()
        hs=(gm(e,0)*8).sum()/e.sum()                      # split among heads at each token, oracle
        ho=s.mean(1,keepdim=True)*nn; f2=ho.log().mean(0,keepdim=True).exp()/ho; hn=(e*f2).sum()/e.sum()
        st=s.mean(1,keepdim=True)*nn.mean(1,keepdim=True); f3=st.log().mean(0,keepdim=True).exp()/st; hst=(e*f3).sum()/e.sum()  # static per-head split
        vz=z-muz; pr=1-(vz[:,2:]-((vz[:,2:]*vz[:,1:-1]).sum((1,2))/vz[:,1:-1].pow(2).sum((1,2)))[:,None,None]*vz[:,1:-1]).pow(2).sum()/vz[:,2:].pow(2).sum()
        res.append([ms,rho.mean(),1-(rho**2).mean(),tok,bn,hs,hn,hst,pr,e[:,0].sum()/e.sum()])
    x=np.mean([[float(t) for t in y] for y in res],0)
    row=[float(fu.sum()/dg.sum()),float(ro.sum()/dg.sum()),*map(float,wf),*x]; S.append(row)
    print(f"{l:2d} | {row[0]:.2f} {row[1]:.2f} WF1/2/3 {row[2]:.2f} {row[3]:.2f} {row[4]:.2f} | mean {x[0]:.2f} | rho {x[1]:.2f} {x[2]:.2f} | tok-oracle {x[3]:.3f} by-norm {x[4]:.2f} | headsplit oracle {x[5]:.3f} norm {x[6]:.2f} static {x[7]:.2f} | prev R2 {x[8]:.2f} | sink share {x[9]:.2f}",flush=True)
print("median",np.round(np.median(S,0),3)); np.save("t2.npy",S)
