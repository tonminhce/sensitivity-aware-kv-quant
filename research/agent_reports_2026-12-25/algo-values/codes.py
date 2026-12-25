from lib import *
import math
# ---- optimal scalar codebooks and Gaussian vector codebooks (seeded, data-free)
def lloyd(n, x, it=60):
    gen=torch.Generator().manual_seed(1); c=x[torch.randperm(len(x),generator=gen)[:n]].clone()
    for _ in range(it):
        i=near(x,c); s=torch.zeros_like(c).index_add_(0,i,x); k=torch.bincount(i,minlength=n).float()[:,None]
        c=torch.where(k>0,s/k.clamp(min=1),x[torch.randint(len(x),(n,),generator=gen)])
    return c
def near(x,c):
    n2=c.pow(2).sum(-1); return torch.cat([(n2-2*p@c.T).argmin(-1) for p in x.split(65536)])
_c={}
def book(n,dim):                                                              # n codewords in R^dim for N(0,I)
    if (n,dim) not in _c:
        import os; f=f"cb_{n}_{dim}.pt"
        if not os.path.exists(f): torch.save(lloyd(n,torch.randn(65536 if dim>1 else 200000,dim,generator=torch.Generator().manual_seed(0)),40),f)
        _c[n,dim]=torch.load(f)
    return _c[n,dim]
def basis(C,G,eps=1e-2):
    """Z = v @ E has identity error weight and diagonal second moment lam (descending); v = Z @ Ei."""
    C,G=ex.shrink(C,eps),ex.shrink(G,eps); r,ri=ex.spd_power(G,.5),ex.spd_power(G,-.5)
    lam,U=torch.linalg.eigh(r@C@r); lam,U=lam.flip(-1).clamp(min=1e-12),U.flip(-1)
    return (r@U).float(),(U.transpose(-1,-2)@ri).float(),lam.float()
def slots_for(lam,nbytes,dims=(1,2,3,4,5,6,8,10,12,16,24,32)):
    """Contiguous runs of channels, one byte each; dynamic program over the total Gaussian distortion."""
    L=lam.double().tolist(); D={n:dist(n) for n in dims}; cum=np.concatenate([[0],np.cumsum(L)]); lg=np.concatenate([[0],np.cumsum(np.log(L))])
    best={0:(0.0,())}                                                       # channels used -> cost
    for _ in range(nbytes):
        new={}
        for u,(c,p) in best.items():
            for n in dims:
                e=u+n
                if e<=d:
                    x=c+(cum[e]-cum[u])*D[n]
                    if e not in new or x<new[e][0]: new[e]=(x,(*p,n))
        best=new
    return min(((c+cum[d]-cum[u],p) for u,(c,p) in best.items()))[1]
_d={}
def dist(n):
    if n not in _d:
        x=torch.randn(20000,n,generator=torch.Generator().manual_seed(5)); b=book(256,n); _d[n]=float((b[near(x,b)]-x).pow(2).mean())
    return _d[n]
GAINS=(0.75,0.87,1.0,1.15,1.32)
def lg8(g): return torch.exp2(torch.round(torch.log2(g)*8)/8)                 # u8: 32 octaves in steps of 1/8
def vq(z,lam,nbytes,rot=False):
    """z [H,T,d]; returns reconstruction. One u8 gain + nbytes per vector."""
    o=torch.zeros_like(z)
    for h in range(z.shape[0]):
        s=lam[h].sqrt(); sl=slots_for(lam[h],nbytes); used=sum(sl); u=z[h]/s; w=lam[h]
        g0=(u[:,:used].pow(2).mean(-1,keepdim=True)).sqrt().clamp(min=1e-9); be=None
        for m in GAINS:
            g=lg8(g0*m); y=torch.zeros_like(u); a=0
            for n in sl:
                b=book(256,n); 
                sw=s[a:a+n]/s[a]                                            # weighted search
                x=u[:,a:a+n]/g; bb=b*sw; i=near(x*sw,bb); y[:,a:a+n]=b[i]*g; a+=n
            e=((y-u).pow(2)*w).sum(-1,keepdim=True)
            be,by=(e,y) if be is None else (torch.minimum(e,be),torch.where(e<be,y,by))
        o[h]=by*s
    return o
def wfsq(z,lam,bits_total,had=False,maxb=6):
    """Static integer bits per channel (greedy), optimal scalar codebooks, u8 gain."""
    Db=torch.tensor([1.]+[float((book(2**b,1)[near(x:=torch.randn(20000,1,generator=torch.Generator().manual_seed(5)),book(2**b,1))]-x).pow(2).mean()) for b in range(1,maxb+1)])
    o=torch.zeros_like(z)
    for h in range(z.shape[0]):
        L=lam[h]; b=torch.zeros(d).long()
        for _ in range(bits_total): 
            g=L*(Db[b]-Db[(b+1).clamp(max=maxb)]); b[g.argmax()]+=1
        s=L.sqrt(); u=z[h]/s; on=b>0; g0=u[:,on].pow(2).mean(-1,keepdim=True).sqrt().clamp(min=1e-9); be=None
        for m in GAINS:
            g=lg8(g0*m); y=torch.zeros_like(u)
            for k in b.unique().tolist():
                if k: c=book(2**k,1)[:,0].sort()[0]; at=b==k; x=u[:,at]/g; y[:,at]=c[torch.bucketize(x.contiguous(),(c[1:]+c[:-1])/2)]*g
            e=((y-u).pow(2)*L).sum(-1,keepdim=True); be,by=(e,y) if be is None else (torch.minimum(e,be),torch.where(e<be,y,by))
        o[h]=by*s
    return o
def wiener(C,m,rho,var):
    """Decoder R with v ~ Q(Wv) @ R^T: Q = rho y + n, var(n) = var I, y = W v."""
    M=m.double(); S=M@C@M.transpose(-1,-2); A=rho*rho*S+var[:,None,None]*torch.eye(d).double()
    return torch.linalg.solve(A,rho*M@C).float()                              # returns R^T: v = Q @ R^T
