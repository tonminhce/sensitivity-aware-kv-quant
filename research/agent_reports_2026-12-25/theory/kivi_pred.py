"""Prediction for the KIVI-style quantizer (ex7), written before its table is read: KL = phi x layer-output error,
phi = KL_diag/out_diag from the 8-bit column (Qwen3-1.7B). Also the per-head error shares used for the per-head spread."""
import sys, math, os, numpy as np, torch
torch.set_num_threads(2)
D='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'
sys.path.insert(0,D); import explore_v8 as ex
from tables import load, delta
n,H,G,d=28,8,2,128; BITS=(2,3,4,8)
load_=lambda f: torch.from_numpy(np.load(D+f+'.npy').astype(np.float32))
z=np.load('real.npz'); names=[str(x) for x in z['names']]; T=load('qwen3-1.7b')[1]
phi=T['diag'][:,:,3]/z['out'][:,:,names.index('diag'),3]
out=np.zeros((n,2,4)); head=np.zeros((n,2,H))
mom=np.load(D+'moments.npz')
for L in range(n):
    wo=load_(f'L{L:02d}_wo').reshape(2048,H,G,d); WW=torch.einsum('ohgc,ohge->hgce',wo,wo)
    wt=[torch.from_numpy(mom[f'L{L:02d}_q']).double(),WW.sum(1).double()]
    mp=[ex.transform('diag',torch.from_numpy(mom[f'L{L:02d}_{x}']).double(),wt[s],1e-2) for s,x in enumerate('kv')]
    for a in ('tune0','tune1'):
        Q,K,V=(load_(f'{a}_L{L:02d}_{x}') for x in 'qkv'); t=K.shape[1]; Qg=Q.reshape(H,G,t,d); mask=torch.full((t,t),-1e9).triu(1)
        def att(K_,V_): return torch.einsum('hgij,hjd->hgid',torch.softmax(torch.einsum('hgid,hjd->hgij',Qg,K_)/math.sqrt(d)+mask,-1),V_)
        o=att(K,V)
        for s,X in ((0,K),(1,V)):
            for bi,b in enumerate(BITS):
                Xh=ex.kivi(X[None],b,s)[0]; e=(att(Xh,V) if s==0 else att(K,Xh))-o
                out[L,s,bi]+=float(torch.einsum('ohgc,hgic->io',wo,e)[16:].pow(2).sum(-1).mean())/2
            ex.S.code,ex.S.clip='mid',True; m,inv=(x.float() for x in mp[s]); Xh=ex.quant(X@m.transpose(-1,-2),4)@inv.transpose(-1,-2)
            e=((att(Xh,V) if s==0 else att(K,Xh))-o)[:,:,16:]
            head[L,s]+=torch.einsum('hgic,hgce,hgie->h',e,WW,e).numpy()/(t-16)/2
pred=phi[:,:,None]*out
np.savez('kivi_pred.npz',pred=pred,out=out,head=head,phi=phi)
print('predicted KIVI: sum KL',pred.reshape(-1,4).sum(0),'Delta',[round(delta(pred[:,:,i].ravel()),2) for i in range(4)],'K/V',(pred[:,0].sum(0)/pred[:,1].sum(0)).round(2))
sh=(phi[:,:,None]*head).ravel()
print('diag, 4 bits: Delta per layer tensor (from layer error)',round(delta((phi[:,:,None]*head).sum(-1).ravel()),2),'per KV head',round(delta(sh),2),'-> law factor',round(1-4**-delta(sh),2))
