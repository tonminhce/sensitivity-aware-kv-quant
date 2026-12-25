"""Real tensors: quantize K or V of one layer, report KL of the attention and relative output error."""
import sys, math, numpy as np, torch
sys.path.insert(0,'/private/tmp/claude-501/s/395372284326/scratchpad')
import explore_v8 as H
from codes import *
torch.set_grad_enabled(False)
R='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/'
MOM=np.load(R+'moments.npz')
T1=torch.load('tables1.pt')
def arr(n): return torch.from_numpy(np.array(np.load(R+n,mmap_mode='r'),dtype=np.float32))
class Layer:
    def __init__(s,L,art='tune0'):
        s.L=L; s.q,s.k,s.v=(arr(f'{art}_L{L:02d}_{c}.npy') for c in 'qkv')
        s.wo=arr(f'L{L:02d}_wo.npy'); s.T=s.k.shape[1]
        s.mom={c:torch.from_numpy(np.array(MOM[f'L{L:02d}_{c}'])).double() for c in 'qkv'}
        s.mask=torch.triu(torch.ones(s.T,s.T,dtype=torch.bool),1)
        s.lp=s.att(s.k); s.p=s.lp.exp(); s.o=s.out(s.p,s.v); s.on=float(s.o[16:].square().sum())
        d=128; o=s.wo.double().reshape(2048,8,-1,d); s.w=torch.einsum('ohgc,ohge->hce',o,o)
    def att(s,k):
        sc=s.q@k.repeat_interleave(2,0).transpose(1,2)/math.sqrt(128)
        return torch.log_softmax(sc.masked_fill(s.mask,-1e30),-1)
    def out(s,p,v): return (p@v.repeat_interleave(2,0)).transpose(0,1).reshape(s.T,-1)@s.wo.T
    def maps(s,kind,side):
        c,w=(s.mom['k'],s.mom['q']) if side==0 else (s.mom['v'],s.w)
        return tuple(x.float() for x in H.transform(kind,c,w,1e-2))
    def keys(s,kh):  # KL, relative output error
        lp=s.att(kh); kl=(s.p*(s.lp-lp).masked_fill(s.mask,0)).sum(-1)[:,16:].mean()
        return float(kl), float((s.out(lp.exp(),s.v)-s.o)[16:].square().sum())/s.on
    def vals(s,vh): return float((s.out(s.p,vh)-s.o)[16:].square().sum())/s.on
def apply(code,x,mp):
    m,inv=mp; y=x@m.transpose(-1,-2); return code(y.reshape(-1,128)).view_as(y)@inv.transpose(-1,-2)
CODES={
 'mid':lambda x,b,W:mid(x,b), 'mid8':lambda x,b,W:mid8(x,b), 'lm':lambda x,b,W:tcq(x,b,T1[0],0), 'lm-unb':lambda x,b,W:tcq(x,b,T1[0],0,fix='unb'),
 'tcq8':lambda x,b,W:tcq(x,b,T1[3],3), 'tcq16':lambda x,b,W:tcq(x,b,T1[4],4), 'tcq16-unb':lambda x,b,W:tcq(x,b,T1[4],4,fix='unb'), 'tcq64':lambda x,b,W:tcq(x,b,T1[6],6),
 'fb.3':lambda x,b,W:feedback(x,b,T1[0],W,.3), 'fb1':lambda x,b,W:feedback(x,b,T1[0],W,1.),
}
def apply(code,x,mp,b,W=None):
    """W: weight of the stored error per head, in the mapped domain."""
    m,inv=mp; y=x@m.transpose(-1,-2); out=[]
    for h in range(8): out.append(code(y[h],b,None if W is None else inv[h].double().T@W[h]@inv[h].double()))
    return torch.stack(out)@inv.transpose(-1,-2)
def diag(l,side,seed):
    c,w=(l.mom['k'],l.mom['q']) if side==0 else (l.mom['v'],l.w)
    c,w=H.shrink(c,1e-2),H.shrink(w,1e-2); half=torch.diag_embed((w.diagonal(dim1=-2,dim2=-1)/c.diagonal(dim1=-2,dim2=-1)).pow(.25))
    m=H.hadamard(128,seed)@half; return m.float(),torch.linalg.inv(m).float()
