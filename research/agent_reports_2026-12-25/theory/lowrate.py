"""Prop. 6 on Qwen3-1.7B: layer error = c(1-c) A + c^2 B, c = relative MSE, A = noise gain, B = coherent (shrinkage) gain."""
import sys, math, numpy as np, torch
torch.set_num_threads(2)
D='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'
z=np.load('real.npz'); names=[str(x) for x in z['names']]; out,lin,mse,kap,ref=(z[k] for k in ('out','lin','mse','kap','ref'))
n,H,G,d=28,8,2,128; ld=lambda f: torch.from_numpy(np.load(D+f+'.npy').astype(np.float32))
B=np.zeros((n,2)); B[:,1]=ref
for L in range(n):
    wo=ld(f'L{L:02d}_wo').reshape(2048,H,G,d)
    for a in ('tune0','tune1'):
        Q,K,V=(ld(f'{a}_L{L:02d}_{x}') for x in 'qkv'); t=K.shape[1]; Qg=Q.reshape(H,G,t,d); mask=torch.full((t,t),-1e9).triu(1); s=torch.einsum('hgid,hjd->hgij',Qg,K)/math.sqrt(d)
        o=lambda f: torch.einsum('hgij,hjd->hgid',torch.softmax(s*f+mask,-1),V)
        B[L,0]+=float(torch.einsum('ohgc,hgic->io',wo,o(.98)-o(1.0))[16:].pow(2).sum(-1).mean())/.02**2/2
i=names.index('diag'); bits=np.array([2,3,4,8]); c=mse[:,:,i,:]; A=lin[:,:,i,:]*3*4.**bits/kap[:,:,i,None]
p1=lin[:,:,i,:]; p2=c*A; p3=c*(1-c)*A+c*c*B[:,:,None]; o=out[:,:,i,:]
for s in (0,1):
    print('KV'[s],'median c',np.round(np.median(c[:,s],0),4),'median B/A',round(float(np.median(B[:,s]/A[:,s,0])),2))
    for nm,p in (('kappa^2/(3 4^b)',p1),('c A',p2),('c(1-c)A+c^2 B',p3)):
        x=np.log2(p[:,s]/o[:,s]); print(f"   {nm:18} log2 predicted/actual mean",np.round(x.mean(0),2),'sd',np.round(x.std(0),2))
    print('   slope 2/3, 3/4 of actual',np.round([np.median(o[:,s,0]/o[:,s,1]),np.median(o[:,s,1]/o[:,s,2])],2),'c',np.round([np.median(c[:,s,0]/c[:,s,1]),np.median(c[:,s,1]/c[:,s,2])],2),'predicted',np.round([np.median(p3[:,s,0]/p3[:,s,1]),np.median(p3[:,s,1]/p3[:,s,2])],2))
