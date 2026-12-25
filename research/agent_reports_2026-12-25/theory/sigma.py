"""Where the quadratic regime ends: attention-weighted rms score error against the drift of the Fisher weight (Keys, Qwen3-1.7B)."""
import sys, math, numpy as np, torch
torch.set_num_threads(2)
D='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'
sys.path.insert(0,D); import explore_v8 as ex
from tables import load
n,H,G,d=28,8,2,128; BITS=(2,3,4,8); ld=lambda f: torch.from_numpy(np.load(D+f+'.npy').astype(np.float32)); mom=np.load(D+'moments.npz')
qs={'paper':('none','max',False),'mid':('none','mid',True),'rot':('rot','mid',True),'diag':('diag','mid',True)}
sig=np.zeros((n,4,4))
for L in range(n):
    Q,K=(ld(f'tune0_L{L:02d}_{x}') for x in 'qk'); t=K.shape[1]; Qg=Q.reshape(H,G,t,d); mask=torch.full((t,t),-1e9).triu(1)
    p=torch.softmax(torch.einsum('hgid,hjd->hgij',Qg,K)/math.sqrt(d)+mask,-1)[:,:,16:]
    for a,(kind,code,clip) in enumerate(qs.values()):
        pr=None if kind=='none' else [x.float() for x in ex.transform(kind,torch.from_numpy(mom[f'L{L:02d}_k']).double(),torch.from_numpy(mom[f'L{L:02d}_q']).double(),1e-2)]
        ex.S.code,ex.S.clip=code,clip
        for bi,b in enumerate(BITS):
            e=(ex.quant(K,b) if pr is None else ex.quant(K@pr[0].transpose(-1,-2),b)@pr[1].transpose(-1,-2))-K
            ds=torch.einsum('hgid,hjd->hgij',Qg[:,:,16:],e)/math.sqrt(d); mu=(p*ds).sum(-1,keepdim=True)
            sig[L,a,bi]=float((p*(ds-mu)**2).sum(-1).mean().sqrt())      # softmax ignores a common shift
z=np.load('real.npz'); names=[str(x) for x in z['names']]; T=load('qwen3-1.7b')[1]
KL=np.stack([T[q][:,0] for q in qs],1); O=np.stack([z['out'][:,0,names.index(q)] for q in qs],1)
dr=np.log2(KL/O)-np.log2(KL[:,3:4,3:4]/O[:,3:4,3:4]); np.savez('sigma.npz',sig=sig,drift=dr)
print('rms score error (attention weighted, common shift removed), median over layers / layer 0');
for a,q in enumerate(qs): print(q,np.round(np.median(sig[:,a],0),3),'/',np.round(sig[0,a],3),' KL layer 0',np.round(KL[0,a],4),' drift layer 0',np.round(dr[0,a],2),' rel. layer error',np.round(O[0,a]/z['ref'][0],3))
L=np.arange(n)[:,None,None]*np.ones((1,4,4))
for nm,sel in (('layer 0',L==0),('layers 1-27',L>0)):
    for lo,hi in ((0,.1),(.1,.3),(.3,1),(1,2),(2,50)):
        k=sel&(sig>=lo)&(sig<hi)
        if k.any(): x=dr[k]; print(f"{nm:12} sigma_s in [{lo},{hi}) n={k.sum():3d} drift median {np.median(x):+.2f} max {x.max():+.2f} rms {np.sqrt((x**2).mean()):.2f}")
print('cells with KL>1:',[(int(l),list(qs)[a],BITS[b]) for l,a,b in np.argwhere(KL>1)])
