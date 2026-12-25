"""Synthetic comparison at exactly 36 or 52 bytes per 128 values (2.25 or 3.25 bits per value, scale included)."""
import json, sys, time
from real import *
g=torch.Generator().manual_seed(11)
NB={2:36,3:52}
# ---- product codes
def kmeans(d,k,n=40000,it=12):
    x=torch.randn(n if k<4096 else 60000,d,generator=g); c=x[:k].clone()
    for _ in range(it):
        i=torch.cat([torch.cdist(p,c).argmin(1) for p in x.split(4000)])
        n_=torch.zeros(k).index_add_(0,i,torch.ones(len(x))); c=torch.where(n_[:,None]>0,torch.zeros(k,d).index_add_(0,i,x)/n_.clamp(min=1)[:,None],c)
    return c
def vq(x,c): return c[torch.cat([torch.cdist(p,c).argmin(1) for p in x.split(4000)])]
def product(x,b,CB):
    s=log8(rms(x)); z=x/s; a,e=z[:,:104],z[:,104:]
    lev=torch.cat([vq(a.reshape(-1,4),CB[4,4*b]).view_as(a), vq(e.reshape(-1,2),CB[2,2*b+2]).view_as(e)],1)
    return rescale(x,lev,s)
# ---- lattices with a ball as codebook (point count from the theta series)
def e8(x):
    def d8(z):
        r=z.round(); e=z-r; odd=(r.sum(-1).long()%2)!=0; i=e.abs().argmax(-1,keepdim=True)
        return torch.where(odd[:,None],r.scatter_add(1,i,torch.where(e.gather(1,i)>=0,1.,-1.)),r)
    a=d8(x); h=d8(x-.5)+.5
    return torch.where((x-a).square().sum(-1,keepdim=True)<=(x-h).square().sum(-1,keepdim=True),a,h)
def golay():
    p=0b110001110101; rows=[]  # x^11+x^10+x^6+x^5+x^4+x^2+1
    W=[]
    for m in range(4096):
        w=0
        for i in range(12):
            if m>>i&1: w^=p<<i
        W.append(w|(bin(w).count('1')&1)<<23)
    return torch.tensor([[w>>i&1 for i in range(24)] for w in W],dtype=torch.float32)
GOL=golay(); assert set(GOL.sum(1).tolist())=={0.,8.,12.,16.,24.}
def leech(x):  # nearest point; coordinates in units of 1/sqrt(8)
    x=x*math.sqrt(8); best=err=None
    for odd in (0,1):
        cost=[];dat=[]
        for bit in (0.,1.):
            o=odd+2*bit; r=torch.round((x-o)/4); e=x-o-4*r; alt=r+torch.where(e>=0,1.,-1.)
            dat.append((o,r,alt)); cost.append((e.square(),(4-e.abs()).square()-e.square(),r%2))
        G=GOL.T
        tot=cost[0][0]@(1-G)+cost[1][0]@G; par=((cost[0][2]@(1-G)+cost[1][2]@G)+GOL.sum(1)/2+odd*(3 if True else 0))%2  # sum/4 parity
        # sum(x)=24*odd+2*|c|+4*sum r ; even type: = 0 mod 8, odd type: = 4 mod 8
        s=(24*odd+2*GOL.sum(1)+4*(cost[0][2]@(1-G)+cost[1][2]@G))%8; need=s!=(4*odd)
        fl=torch.stack([torch.where(GOL[:,i]>0,cost[1][1][:,i:i+1],cost[0][1][:,i:i+1]) for i in range(24)],-1); f,at=fl.min(-1)
        c=tot+need*f; v,i=c.min(1); gol=GOL[i]; n=torch.arange(len(x))
        y=torch.where(gol>0,dat[1][0]+4*dat[1][1],dat[0][0]+4*dat[0][1]); z=torch.where(gol>0,dat[1][0]+4*dat[1][2],dat[0][0]+4*dat[0][2])
        a=at[n,i][:,None]; y=torch.where(need[n,i][:,None],y.scatter(1,a,z.gather(1,a)),y)
        best,err=(y,v) if best is None else (torch.where((v<err)[:,None],y,best),torch.minimum(v,err))
    return best/math.sqrt(8)
def sigma(n,k): return sum(i**k for i in range(1,n+1) if n%i==0)
def radius2(kind,bits):
    lim,cum=2**bits,1; N=4000 if kind=='e8' else 260
    if kind=='leech':
        P=[1]+[0]*N
        for i in range(1,N+1):
            for _ in range(24):
                for j in range(N,i-1,-1): P[j]-=P[j-i]
        tau=[0]+P
    for n in range(1,N):
        cum+=240*sigma(n,3) if kind=='e8' else 65520*(sigma(n,11)-tau[n])//691
        if cum>lim: return 2*(n-1)
    raise ValueError
def ball(x,near,r2,a):
    z=x/a; f=(math.sqrt(r2)/z.norm(dim=-1,keepdim=True)).clamp(max=1); y=near(z*f)
    for _ in range(6):
        bad=y.square().sum(-1)>r2+1e-3
        if not bad.any(): break
        f[bad]*=.95; y[bad]=near(z[bad]*f[bad])
    assert (y.square().sum(-1)<=r2+1e-3).all(); return y*a
def tune(near,d,r2):
    x=torch.randn(600,d,generator=g); best=(9e9,0)
    for a in (1.0+.06*i for i in range(-6,8)):
        a*=math.sqrt(d/r2)*1.05; e=float((ball(x,near,r2,a)-x).square().mean()); best=min(best,(e,a))
    return best
LAT={}
def lattice(x,b,kind):
    s=log8(rms(x)); z=x/s; parts=[(e8,'e8',8,b)]*13+[(e8,'e8',8,b+1)]*3 if kind=='e8' else [(leech,'leech',24,b)]*4+[(e8,'e8',8,b),(leech,'leech',24,b+1)]
    out=[];at=0
    for near,name,d,bb in parts:
        if (name,bb) not in LAT:
            r2=radius2(name,d*bb); LAT[name,bb]=(r2,)+tune(near,d,r2); print('   lattice',name,bb,'bits, squared radius',r2,'mse %.4f'%LAT[name,bb][1],flush=True)
        r2,_,a=LAT[name,bb]; out.append(ball(z[:,at:at+d],near,r2,a)); at+=d
    return rescale(x,torch.cat(out,1),s)
# ---- entropy-coded uniform levels, ideal arithmetic coder, fixed budget per vector
def ecsq(x,b):
    s=log8(rms(x)); z=x/s; budget=8*NB[b]-8-3; done=torch.zeros(len(x),1,dtype=torch.bool); out=torch.zeros_like(x)
    cdf=torch.special.ndtr; base={2:.85,3:.42}[b]
    for i in range(8):  # 3 bits select the step
        st=base*2**(i/8); q=torch.round(z/st); p=(cdf((q+.5)*st)-cdf((q-.5)*st)).clamp(min=1e-9)
        ok=((-p.log2()).sum(-1,keepdim=True)<=budget)&~done; ph=lambda t:torch.exp(-t*t/2)/math.sqrt(2*math.pi)
        out=torch.where(ok,(ph((q-.5)*st)-ph((q+.5)*st))/p,out); done|=ok
    fail=float((~done).float().mean()); return rescale(x,torch.where(done,out,z*0+1e-3*z),s),fail
def dither(x,b):
    u=torch.rand(128,generator=torch.Generator().manual_seed(5))-.5; w=torch.ones(128);w[-X:]=.5; lim=torch.full((128,),2.**(b-1));lim[-X:]=2.**b; best=err=None; r=rms(x)
    for c in {2:(.8,.9,1.,1.1,1.25,1.4),3:(.45,.52,.59,.67,.76)}[b]:
        s=log8(r*c); y=(torch.clamp(torch.floor(x/(s*w)+u),-lim,lim-1)+.5-u)*s*w; e=(y-x).square().sum(-1,keepdim=True)
        best,err=(y,e) if best is None else (torch.where(e<err,y,best),torch.minimum(e,err))
    return best
def dpcm(x3,code,rho):
    prev=torch.zeros_like(x3[:,0]); out=[]
    for t in range(x3.shape[1]): prev=rho*prev+code(x3[:,t]-rho*prev); out.append(prev)
    return torch.stack(out,1)
def structured(B=96,T=24,rho=.5):
    s=torch.exp(torch.randn(128,generator=g)*1.0); s=s/s.mean(); z=torch.randn(B,T,128,generator=g)
    for t in range(1,T): z[:,t]=rho*z[:,t-1]+math.sqrt(1-rho*rho)*z[:,t]
    z*=s.sqrt()*torch.exp(.25*torch.randn(B,T,1,generator=g)); hit=torch.rand(B,T,generator=g)<.005; z[...,3][hit]*=20; z[...,70][hit]*=-20
    H_=H.hadamard(128,3).float(); return z@H_.T, H_.double()@torch.diag(s.double())@H_.double().T
t0=time.time()
CB={(4,8):kmeans(4,256),(4,12):kmeans(4,4096),(2,6):kmeans(2,64),(2,8):kmeans(2,256)}
x=torch.randn(1500,128,generator=g); xs,W=structured(); xf=xs.reshape(-1,128); res={}
def show(n,b,y,src,x):
    e=y-x; gap=10*math.log10(float((e.square().sum(-1)/x.square().sum(-1)).mean()))+6.0206*8*NB[b]/128
    we=10*math.log10(float(((e@W.float())*e).sum())/float(((x@W.float())*x).sum()))+6.0206*8*NB[b]/128 if src=='S' else None
    res[f'{src}:{n}:{b}']=(gap,we); print(f"{src} {8*NB[b]/128} bits  {n:12} gap {gap:5.2f} dB"+(f"   weighted {we:5.2f} dB" if we is not None else ''),f'({time.time()-t0:.0f}s)',flush=True)
    json.dump(res,open('synth_3bit.json','w'))
for b in (3,):
    for src,z in (('G',x),('S',xf)):
        show('max',b,maxcode(z,b),src,z); show('max+clip',b,maxcode(z,b,CLIPS),src,z); show('mid+clip',b,mid(z,b),src,z); show('mid8',b,mid8(z,b),src,z); show('dither',b,dither(z,b),src,z)
        show('lloyd-max',b,tcq(z,b,T1[0],0),src,z); show('product',b,product(z,b,CB),src,z); show('E8',b,lattice(z,b,'e8'),src,z); show('Leech',b,lattice(z,b,'leech'),src,z)
        for m in (3,4,6): show(f'trellis{1<<m}',b,tcq(z,b,T1[m],m),src,z)
        y,f=ecsq(z,b); show(f'entropy({f:.3f} fail)',b,y,src,z)
    for lam in (.1,.3,1.): show(f'feedback{lam}',b,feedback(xf,b,T1[0],W,lam),'S',xf)
    show('lloyd+pred',b,dpcm(xs,lambda r:tcq(r,b,T1[0],0),.45).reshape(-1,128),'S',xf); show('trellis16+pred',b,dpcm(xs,lambda r:tcq(r,b,T1[4],4),.45).reshape(-1,128),'S',xf)
