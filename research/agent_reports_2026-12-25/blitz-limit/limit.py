"""Gap in bits/value between real scalar quantizers and the Gaussian R(D) with a fixed quadratic weight.
Loss: K -> E[(q.e)^2] = tr(Q D), Q = query second moment per KV head; V -> ||e W_o||^2.
NOTE: Gaussian R(D) is the WORST case for a given covariance (memoryless): a reference, not a lower bound."""
import numpy as np, sys
R=sys.argv[1]; n=128; mom=np.load(f"{R}/moments.npz"); rng=np.random.default_rng(0)
H=np.array([[1.]])
while len(H)<n: H=np.block([[H,H],[H,-H]])
H=H/np.sqrt(n)*rng.choice([-1,1],n)          # sign-randomized, orthogonal
def quant(x,b):                              # symmetric 2^b levels, clip searched per vector
    m=np.abs(x).max(-1,keepdims=True)+1e-12; best=None
    for c in np.linspace(.35,1,14):
        s=2*m*c/2**b; y=(np.clip(np.floor(x/s),-2**(b-1),2**(b-1)-1)+.5)*s
        e=((x-y)**2).sum(-1,keepdims=True)
        if best is None: best,be=y,e
        else: best=np.where(e<be,y,best); be=np.minimum(e,be)
    return best
def eig(W,C):
    w,U=np.linalg.eigh(W); A=(U*np.sqrt(w.clip(0)))@U.T
    return np.linalg.eigvalsh(A@C@A).clip(1e-12*np.trace(A@C@A)/n)
def rd(l,D):                                 # reverse water-filling: bits/value at total distortion D
    lo,hi=0.,l.max()
    for _ in range(60):
        t=(lo+hi)/2
        if np.minimum(l,t).sum()<D: lo=t
        else: hi=t
    return (.5*np.log2(np.maximum(l/t,1))).sum()/n
assert abs(rd(np.ones(n),n/16)-2)<1e-6       # self-check: white source, D=1/16 -> 2 bits
out={}
for kind in "kv":
    for L in range(28):
        x=np.concatenate([np.load(f"{R}/tune{i}_L{L:02d}_{kind}.npy")[:,1:].astype(float) for i in (0,1)],1)
        wo=np.load(f"{R}/L{L:02d}_wo.npy").astype(float) if kind=="v" else None
        rows=[]
        for h in range(8):
            W=mom[f"L{L:02d}_q"][h].astype(float) if kind=="k" else sum(wo[:,j*n:(j+1)*n].T@wo[:,j*n:(j+1)*n] for j in (2*h,2*h+1))
            mu=x[h].mean(0); z=x[h]-mu; C=z.T@z/len(z); l=eig(W,C)
            s=(np.diag(W)/np.diag(C))**.25
            hr=lambda r:.5*np.log2(r)
            G=np.exp(np.log(l).mean())
            row=[hr(np.trace(W)*np.trace(C)/n**2/((np.sqrt(np.diag(W)*np.diag(C)).mean())**2)), # diag gain
                 hr(np.sqrt(np.diag(W)*np.diag(C)).mean()**2/np.sqrt(l).mean()**2),           # full matrix, one step
                 hr(np.sqrt(l).mean()**2/G)]                                                    # unequal bits (high rate)
            for b in (2,3,4):
                for sc in (np.ones(n),s):
                    zz=z[::8]; y=(zz*sc)@H.T; e=(quant(y,b)-y)@H/sc
                    row.append(b-rd(l,np.einsum('ti,ij,tj->',e,W,e)/len(e)))
            rows.append(row)
        out[kind,L]=np.mean(rows,0)
    a=np.array([out[kind,L] for L in range(28)])
    print(kind,"cols: diag_gain full_gain alloc_gain | gap b=2 had,diag | b=3 had,diag | b=4 had,diag")
    for L in (0,1,7,14,21,27): print(L,a[L].round(2))
    print("mean",a.mean(0).round(2)); print("min ",a.min(0).round(2)); print("max ",a.max(0).round(2),flush=True)
np.save(sys.argv[0].replace("limit.py","gaps.npy"),np.array([[out[k,L] for L in range(28)] for k in "kv"]))
