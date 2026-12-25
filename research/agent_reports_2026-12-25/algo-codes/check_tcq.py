"""CPU self-check of tcq.patch: python check_tcq.py explore_v8_tcq.py"""
import importlib.util, itertools, sys, torch
from torch.utils._python_dispatch import TorchDispatchMode
torch.set_num_threads(1); torch.set_grad_enabled(False)
spec=importlib.util.spec_from_file_location('patched',sys.argv[1]); X=importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
class NoDouble(TorchDispatchMode):
    def __torch_dispatch__(self,f,types,args=(),kw=None):
        r=f(*args,**(kw or {}))
        for t in (r if isinstance(r,(tuple,list)) else (r,)): assert not(torch.is_tensor(t) and t.dtype==torch.float64),f
        return r
g=torch.Generator().manual_seed(2); x=torch.randn(1,8,250,128,generator=g)*torch.exp(torch.randn(1,8,250,1,generator=g)); x[0,0,0]=0; x[0,1,3,5]=1e3
rel=lambda y:float(((y-x).square().sum(-1)/x.square().sum(-1).clamp(min=1e-30))[0,2:].mean())
want={('mid',2):.140,('lloyd',2):.110,('tcq',2):.076,('mid',3):.045,('lloyd',3):.033,('tcq',3):.0197}
for (code,b),top in want.items():
    X.S.code,X.S.clip=code,code=='mid'
    with NoDouble(): y=X.coded(x,b,None,0)
    assert y.shape==x.shape and y.isfinite().all() and (code=='mid' or (y[0,0,0]==0).all()); print(code,b,'relative error %.4f'%rel(y)); assert rel(y)<top,(code,b)
# the bits that are stored suffice: start state + symbols give back every table index
z=torch.randn(300,128,generator=g); w=[2]*108+[3]*20; at=X.best_path(z,w,4); state=at[:,0]>>w[0]; assert 128*2+32==108*2+20*3+4+8
for j,b in enumerate(w):
    sym=at[:,j]&((1<<b)-1); assert torch.equal((state<<b)|sym,at[:,j]); state=(state<<1|sym&1)&15
# the search is exact: brute force over all start states and symbols of short vectors
z=torch.randn(20,4,generator=g); w=[2,2,2,3]; at=X.best_path(z,w,4)
cost=sum((X.levels(4,b,z.device)[at[:,j]]-z[:,j]).square() for j,b in enumerate(w)); low=torch.full((20,),9e9)
for s0 in range(16):
    for syms in itertools.product(range(4),range(4),range(4),range(8)):
        s,c=s0,0
        for j,(b,y) in enumerate(zip(w,syms)): c=c+(X.levels(4,b,z.device)[(s<<b)|y]-z[:,j]).square(); s=(s<<1|y&1)&15
        low=torch.minimum(low,c)
assert torch.allclose(low,cost,atol=1e-5)
# weighted search: identity weight changes nothing; a real weight lowers its own error; per-head lists give the same result
eye=torch.eye(128).expand(8,128,128); X.S.code='tcq'; a=X.coded(x,2,(eye,eye),0); X.S.code='tcqw'; b_=X.coded(x,2,(eye,eye,eye),0); assert abs(rel(a)/rel(b_)-1)<1e-3,(rel(a),rel(b_))
A_=torch.randn(8,128,128,generator=g).double(); W=A_@torch.diag(torch.exp(torch.randn(128,generator=g).double()*1.5))@A_.mT; R=X.error_root(eye.double(),W); assert torch.allclose(R.mT@R,X.shrink(W,X.LAMBDA)) and torch.equal(R,R.tril()); R=R.float()
x[0,1,3,5]=1.
wide=lambda y:float((((y-x)@R.mT).square().sum(-1)/(x@R.mT).square().sum(-1).clamp(min=1e-30))[0,:,1:].mean())
with NoDouble(): c_=X.coded(x,2,(eye,eye,R),0)
X.S.code='tcq'; a=X.coded(x,2,(eye,eye,R),0); print('weighted error: tcq %.4f, tcqw %.4f'%(wide(a),wide(c_))); assert wide(c_)<.8*wide(a)
X.S.code='tcqw'; c2=X.coded(x,[2]*8,(eye,eye,R),0); assert torch.allclose(c2,c_,atol=1e-4)
# lists of bits per head, 16 bits, 8 bits, maps, Lloyd-Max tables equal the nearest level
X.S.code='tcq'; m=X.hadamard(128).float().expand(8,128,128); pair=(m,m.transpose(1,2)); y=X.coded(x,[2,3,4,8,16,2,3,4],pair,0); assert torch.equal(y[:,4],x[:,4])
assert torch.allclose(y[:,5:6],X.coded(x[:,5:6],2,tuple(t[5:6] for t in pair),0),atol=1e-5)
print('8 bits %.6f  4 bits %.5f'%(rel(X.coded(x,8,None,0)),rel(X.coded(x,4,None,0)))); print('all checks pass')
