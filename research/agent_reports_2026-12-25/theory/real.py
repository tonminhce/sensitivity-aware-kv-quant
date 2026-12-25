"""Qwen3-1.7B, development articles tune0/tune1: layer output error caused by quantizing one tensor, exact and predicted
from second moments, for every map, bit width, layer and side. Writes real.npz. CPU, 2 threads."""
import sys, math, numpy as np, torch
torch.set_num_threads(2)
D='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'
sys.path.insert(0,D)
import explore_v8 as ex
S=ex.S
KIND={'paper':('none','max',False),'mid':('none','mid',True),'rot':('rot','mid',True),'diag':('diag','mid',True),'full':('full','mid',True),'paperrot':('rot','max',False)}
BITS=(2,3,4,8); n=28; H,G,d=8,2,128
mom=np.load(D+'moments.npz')
load=lambda f: torch.from_numpy(np.load(D+f+'.npy').astype(np.float32))
names=list(KIND)
out=np.zeros((n,2,len(names),4))     # E ||W_O (o_hat - o)||^2 per position (positions >= 16)
lin=np.zeros_like(out)               # same from the linearised softmax with independent errors (Prop. 1 with the layer-output metric)
mse=np.zeros_like(out)               # E ||e||^2/||y||^2 in the stored coordinates
kap=np.zeros((n,2,len(names)))       # E max(y)^2 / (E||y||^2/d)
tr=np.zeros((n,2,len(names)))        # sum_h tr(P S) tr(P^-1 G) with the proxy weights of the harness (Sigma_q, W_O^T W_O)
tra=np.zeros((n,2,len(names)))       # the same with the attention-weighted weight G_att (Keys) and p^2-weighted (Values)
ref=np.zeros(n)
for L in range(n):
    wo=load(f'L{L:02d}_wo').reshape(2048,H,G,d)          # [out, KV head, group, d]
    WW=torch.einsum('ohgc,ohge->hgce',wo,wo)             # per query head
    cov=[torch.from_numpy(mom[f'L{L:02d}_{x}']).double() for x in 'kv']
    wt=[torch.from_numpy(mom[f'L{L:02d}_q']).double(), WW.sum(1).double()]
    maps={}
    for q,(kind,code,clip) in KIND.items():
        maps[q]=[None if kind=='none' else ex.transform(kind,cov[s],wt[s],1e-2) for s in (0,1)]
    for a in ('tune0','tune1'):
        Q,K,V=(load(f'{a}_L{L:02d}_{x}') for x in 'qkv')
        T=K.shape[1]; Qg=Q.reshape(H,G,T,d)
        mask=torch.full((T,T),-1e9).triu(1)
        def att(K_,V_):
            p=torch.softmax(torch.einsum('hgid,hjd->hgij',Qg,K_)/math.sqrt(d)+mask,-1)
            return p,torch.einsum('hgij,hjd->hgid',p,V_)
        def full(o): return torch.einsum('ohgc,hgic->io',wo,o)[16:]
        p,o=att(K,V); base=full(o); ref[L]+=float(base.pow(2).sum(-1).mean())/2
        # weights for the linearised error: delta s_ij independent over j -> E||W_O do_i||^2 = sum_j p_ij^2 ||v_j-o_i||^2_WW (q_i^T C_j q_i)/d
        vWv=torch.einsum('hjc,hgce,hje->hgj',V,WW,V); oWo=torch.einsum('hgic,hgce,hgie->hgi',o,WW,o)
        cross=torch.einsum('hgic,hgce,hje->hgij',o,WW,V)
        w=p.pow(2)*(vWv[:,:,None,:]+oWo[...,None]-2*cross).clamp(min=0)/d; w[:,:,:16]=0       # [h,g,i,j]
        p2=p.pow(2).clone(); p2[:,:,:16]=0
        N=T-16
        for qi,(q,(kind,code,clip)) in enumerate(KIND.items()):
            S.code,S.clip=code,clip
            for s,X in ((0,K),(1,V)):
                pair=maps[q][s]
                pair=None if pair is None else tuple(x.float() for x in pair)
                Y=X if pair is None else X@pair[0].transpose(-1,-2)
                kap[L,s,qi]+=float((Y.abs().amax(-1)**2).mean()/(Y.pow(2).sum(-1).mean()/d))/2
                inv=torch.eye(d).expand(H,d,d) if pair is None else pair[1]
                # per-token isotropic error model: C_j = (max_j^2/(3 4^b)) I  in stored coordinates
                m2=Y.abs().amax(-1)**2                                     # [h,j]
                IIt=inv@inv.transpose(-1,-2)                               # P^-1
                if s==0:
                    qPq=torch.einsum('hgic,hce,hgie->hgi',Qg,IIt,Qg)
                    lw=float(torch.einsum('hgij,hgi,hj->',w,qPq,m2))/N
                else:
                    t=torch.einsum('hgce,hce->hg',WW,IIt)
                    lw=float(torch.einsum('hgij,hg,hj->',p2,t,m2))/N
                C=cov[s]; P=torch.eye(d).double().expand(H,d,d) if maps[q][s] is None else maps[q][s][0].transpose(-1,-2)@maps[q][s][0]
                tr[L,s,qi]=float((torch.einsum('hce,hec->h',P,C)*torch.einsum('hce,hec->h',torch.linalg.inv(P),wt[s])).sum())
                for bi,b in enumerate(BITS):
                    Yh=ex.quant(Y,b); Xh=Yh if pair is None else Yh@pair[1].transpose(-1,-2)
                    mse[L,s,qi,bi]+=float((Yh-Y).pow(2).sum()/Y.pow(2).sum())/2
                    _,oh=att(Xh,V) if s==0 else att(K,Xh)
                    out[L,s,qi,bi]+=float((full(oh)-base).pow(2).sum(-1).mean())/2
                    lin[L,s,qi,bi]+=lw/(3*4.0**b)/2
    print(L,np.round(out[L,:,:,2]/ref[L],6).tolist(),flush=True)
np.savez('real.npz',out=out,lin=lin,mse=mse,kap=kap,tr=tr,ref=ref,names=names)
