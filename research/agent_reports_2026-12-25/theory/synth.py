"""Numerical checks of every statement in theory.tex on synthetic data. Run: python synth.py  (about 1 min, 2 threads)"""
import sys, itertools, math, numpy as np, torch
torch.set_num_threads(2); torch.set_default_dtype(torch.float64)
sys.path.insert(0,'/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata'); import explore_v8 as ex
rng=np.random.default_rng(0); g=torch.Generator().manual_seed(0)
def spd(d,cond): u=np.linalg.qr(rng.normal(size=(d,d)))[0]; return (u*np.exp(rng.uniform(0,np.log(cond),d)))@u.T
def psqrt(a,p=.5): w,u=np.linalg.eigh(a); return (u*np.clip(w,0,None)**p)@u.T

# --- P1: KL = 1/2 sum_j tr(F_j M^-1 C_j M^-T), F_j independent of map and bits
def p1():
    d,T,O,V=32,24,8,20; res={}
    sk=torch.ones(d); sk[0]=20.; sk[1]=8.; sq=torch.exp(torch.randn(d,generator=g)*.5); sq[0]=.05; sq[1]=.1   # outlier Key channels with small Queries
    for trial in range(12):
        K=torch.randn(T,d,generator=g)*sk; Qm=torch.randn(O,d,generator=g)*sq; Vv=torch.randn(T,16,generator=g); W=torch.randn(16,V,generator=g)*.7
        f=lambda k: torch.log_softmax(torch.softmax(Qm@k.T/math.sqrt(d),-1)@Vv@W,-1)
        lp=f(K); J=torch.autograd.functional.jacobian(f,K)                      # [O,V,T,d]
        F=torch.einsum('ov,ovjc,ovje->jce',lp.exp(),J,J)
        Sk,Sq=torch.diag(sk**2)[None],torch.diag(sq**2)[None]
        for kind in ('none','rot','diag','full'):
            M,Mi=(torch.eye(d),)*2 if kind=='none' else (x[0] for x in ex.transform(kind,Sk,Sq,1e-9))
            Y=K@M.T; ex.S.code,ex.S.clip='mid',False; Pi=Mi@Mi.T
            for b in (3,4,6,8):
                e=(ex.quant(Y,b)-Y)@Mi.T; lh=f(K+e); kl=float((lp.exp()*(lp-lh)).sum())
                C=Y.abs().amax(-1)**2/(3*4.**b); pr=.5*float(torch.einsum('j,jce,ec->',C,F,Pi))
                res.setdefault((kind,b),[]).append((kl,pr))
    print('P1  actual KL / predicted KL (12 random attention layers with two outlier Key channels)')
    for kind in ('none','rot','diag','full'): print('   ',kind,{b:(round(np.mean([x[0] for x in res[kind,b]])/np.mean([x[1] for x in res[kind,b]]),2),f"{np.mean([x[0] for x in res[kind,b]]):.2g}") for b in (3,4,6,8)})
    for kind in ('rot','diag','full'):
        for b in (6,8): r=res[kind,b]; q=np.sum(r,0); assert .7<q[0]/q[1]<1.4,(kind,b,q)

# --- P2: optimum over diagonal and over all maps, fidelities, gauge invariance, lower bound
def p2():
    for _ in range(200):
        d=16; S,F=spd(d,1e3),spd(d,1e3); a,f=np.diag(S),np.diag(F)
        obj=lambda M: np.trace(M.T@M@S)*np.trace(np.linalg.inv(M.T@M)@F)
        nuc=np.linalg.svd(psqrt(S)@psqrt(F),compute_uv=False).sum()**2; dg=np.sqrt(a*f).sum()**2; tot=a.sum()*f.sum()
        assert np.isclose(obj(np.diag((f/a)**.25)),dg)
        P=psqrt(S,-.5)@psqrt(psqrt(S)@F@psqrt(S))@psqrt(S,-.5); assert np.isclose(obj(psqrt(P)),nuc)
        assert nuc<=dg*(1+1e-9)<=tot*(1+1e-9)
        for _ in range(5):
            M=rng.normal(size=(d,d)); assert obj(M)>=nuc*(1-1e-9); D=np.diag(np.exp(rng.normal(size=d))); assert obj(D)>=dg*(1-1e-9)
            A=rng.normal(size=(d,d)); Ai=np.linalg.inv(A); S2,F2=A@S@A.T,Ai.T@F@Ai
            assert np.isclose(np.linalg.svd(psqrt((S2+S2.T)/2)@psqrt((F2+F2.T)/2),compute_uv=False).sum()**2,nuc,rtol=1e-4)
    print('P2  ok: diagonal optimum, full optimum = nuclear norm^2, Fid<=BC^2<=1, invariance under x->Ax, lower bound (200 random pairs)')

# --- P3/P4: allocation gain, level bound, spread identity
def p34():
    for _ in range(200):
        N=rng.integers(2,60); S=np.exp(rng.normal(0,2,N)); rho=1+np.exp(rng.normal(0,1.5,N)); b=4.
        dl=lambda s:.5*np.log2(s.mean()/np.exp(np.log(s).mean()))
        X=S*rho; opt=b+.5*np.log2(X/np.exp(np.log(X).mean())); J=(X*4.**-opt).sum(); Un=(X*4.**-b).sum()
        assert np.isclose(opt.mean(),b) and np.isclose(Un-J,Un*(1-4**-dl(X))) and np.isclose((X*4.**-(b+dl(X))).sum(),J)
        for _ in range(20): z=rng.normal(size=N); assert (X*4.**-(opt+z-z.mean())).sum()>=J*(1-1e-12)
        pi=S/S.sum(); assert np.isclose(dl(X),dl(S)+.5*np.log2((pi*rho).sum()/np.exp(np.log(rho).mean())))
    print('P3/P4 ok: optimum, gain = U(1-2^-2D), bits saved = D, exact split of the spread')

# --- P5: dead zone of integer bits, exhaustive
def p5():
    nu=0; n12=0
    for _ in range(3000):
        N=5; S=np.exp(rng.uniform(0,rng.uniform(.3,4),N)); U=S.sum()*4.**-3
        best=min((S*4.**-np.array(a)).sum() for a in itertools.product((2,3,4),repeat=N) if sum(a)==3*N)
        assert (best>=U*(1-1e-12))==(S.max()<=4*S.min()*(1+1e-12)),(S,best,U); nu+=best>=U*(1-1e-12)
        U4=S.sum()*4.**-4; best=min((S*4.**-np.array(a)).sum() for a in itertools.product((2,3,4,8),repeat=N) if sum(a)==4*N)
        if S.max()<=12*S.min(): assert best>=U4*(1-1e-12); n12+=1
    print(f'P5  ok: uniform optimal iff max/min<=4 ({nu} of 3000 cases); on the grid 2,3,4,8 at 4 bits it is optimal whenever max/min<=12 ({n12} cases)')

# --- P6: rates of the two code books, regression split, dead channels under an outlier
def p6():
    x=torch.randn(20000,128,generator=g); ex.S.code,ex.S.clip='mid',True; row=[]
    for b in (2,3,4,5,6,8):
        y=ex.quant(x,b); c=float((x-y).pow(2).sum()/x.pow(2).sum()); r=float((x*y).sum()/x.pow(2).sum()); w=float((y-r*x).pow(2).sum()/x.pow(2).sum()); row.append((b,c,r,w))
    print('P6  Gaussian d=128, half-integer codes, best scale: b, c_b, 1-regression coefficient, residual/(c(1-c)), c_{b-1}/c_b')
    for i,(b,c,r,w) in enumerate(row): print(f'    {b} {c:.5f} {1-r:.5f} {w/(c*(1-c)):.3f}',f'{row[i-1][1]/c:.2f}' if i and row[i-1][0]==b-1 else '')
    for b,c,r,w in row[:3]: assert abs((1-r)/c-1)<.15 and abs(w/(c*(1-c))-1)<.05
    x=torch.randn(4000,128,generator=g); x[:,0]=60.*torch.sign(x[:,0])
    print('    one channel at 60 sigma: error energy per unit energy of the other 127 channels')
    for b in (2,3,4,6,8):
        o=[]
        for code,clip in (('max',False),('mid',False)): ex.S.code,ex.S.clip=code,clip; o.append(float((ex.quant(x,b)-x)[:,1:].pow(2).sum()/x[:,1:].pow(2).sum()))
        print(f'    b={b} symmetric with zero level {o[0]:.3g} (min(1,s^2/12)={min(1,(60/(2**(b-1)-1))**2/12):.3g}) half-integer {o[1]:.3g} (s^2/12={(60/2**(b-1))**2/12:.3g}, s^2/4+..={(60/2**(b-1))**2/4:.3g})')
for f in (p1,p2,p34,p5,p6): f()
