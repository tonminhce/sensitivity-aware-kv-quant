from common import *
W=np.load(Path(__file__).parent/"weight_cov.npz")
def rot_avg(a,b,c,pos):  # diag second moments after rotary, averaged over positions; a,b,c pair moments [H,64]
    ang=pos[:,None].double()*THETA; C2=(ang.cos()**2).mean(0); S2=(ang.sin()**2).mean(0); CS=(ang.sin()*ang.cos()).mean(0)
    return torch.cat([a*C2+b*S2-2*c*CS, a*S2+b*C2+2*c*CS],-1)
def weight_var(l,n,pos=torch.arange(512),eye=False):
    C=torch.from_numpy(W[f"L{l:02d}_{n}"]).double()
    if n!="v":
        s=torch.from_numpy(W[f"L{l:02d}_{n}norm"]).double(); 
        if eye: C=torch.eye(d).double().expand(H,d,d)
        C=C/C.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None]*s[:,None]*s[None]
    dg=C.diagonal(dim1=1,dim2=2)
    if n=="v": return dg
    c=C[:,torch.arange(64),torch.arange(64)+64]
    return rot_avg(dg[:,:64],dg[:,64:],c,pos)
if __name__=="__main__":
    print("excess factor (mean over heads, max over heads): rot | weights | gains only | calib ;; corr of log half")
    for l in range(L):
        k,q,v=(var(load("tune0",l,n)) for n in "kqv"); cq,ck,cv=calib(l); wd=wo_diag(wo(l))
        row=[]
        one=torch.ones(H,d)
        for hh in (one,half(weight_var(l,"k"),weight_var(l,"q")),half(weight_var(l,"k",eye=True),weight_var(l,"q",eye=True)),half(ck,cq),half(k,q,0)):
            e=excess(k,q,hh); row.append(f"{e.mean():7.3f} {e.max():7.3f}")
        rv=[]
        for hh in (one,half(weight_var(l,"v"),wd),half(cv,wd)):
            e=excess(v,wd,hh); rv.append(f"{e.mean():6.3f} {e.max():6.3f}")
        print(f"L{l:02d} K "," | ".join(row),"  V "," | ".join(rv),flush=True)
