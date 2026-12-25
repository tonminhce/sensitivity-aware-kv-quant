from lib import *
sp=importlib.util.spec_from_file_location("pv","explore_v8_values.py"); pv=importlib.util.module_from_spec(sp); sp.loader.exec_module(pv)
G0=pv.GAINS
def had_groups(sizes,lam):
    """orthogonal mixing of channels inside runs of equal n (power-of-two blocks)"""
    P=torch.zeros(d,d); a=0; i=0
    while i<len(sizes):
        j=i
        while j<len(sizes) and sizes[j]==sizes[i]: j+=1
        w=sum(sizes[i:j]); r=w
        while r:
            b=1<<(r.bit_length()-1); P[a:a+b,a:a+b]=ex.hadamard(b).float(); a+=b; r-=b
        i=j
    for c in range(a,d): P[c,c]=1
    return P
for l in (0,7,13,14,20,27):
    W,o=wo(l); G=gram(o); C=torch.from_numpy(MOM[f"L{l:02d}_v"]).double(); q,k,v=doc("tune0",l); A=attn(q,k); s=A[:,16:].pow(2).sum(1).reshape(8,2,-1).sum(1)
    tr=tuple(x.float() for x in pv.transform("evq",C,G,1e-2)); _,(mv,mvi)=maps(l,o); w=torch.linalg.cholesky(G+1e-9*torch.eye(d)*G.diagonal(dim1=1,dim2=2).mean()).float()
    def score(vh):
        e=((vh-v)@w).pow(2).sum(-1); n=(v@w).pow(2).sum(-1); return f"{float(e[:,1:].sum()/n[:,1:].sum()):.4f}/{float((s*e)[:,1:].sum()/(s*n)[:,1:].sum()):.4f}"
    y=app(v,tr[0]); g=y.pow(2).mean(-1,keepdim=True).sqrt(); u=(y/g)[:,1:]
    pv.GAINS=G0; e8=((pv.byte_codes(v[None],8,tr)[0]-v)@w).pow(2).sum(-1)[:,1:]; tot=e8.sum(); top=e8.flatten().topk(10); 
    print(f"L{l}: max |u| {float(u.abs().max()):.1f}, share of |u|>3.5 {float((u.abs()>3.5).float().mean()):.4f} (normal 0.0005), top 10 of {e8.numel()} (head,token) hold {float(top[0].sum()/tot):.2f} of the 8-bit error; tokens {sorted(set((top[1]%e8.shape[1]+1).tolist()))}")
    line=[]
    for b in (1,1.5,2,3,8):
        pv.GAINS=G0; a=score(pv.byte_codes(v[None],b,tr)[0])
        pv.GAINS=G0+(1.6,2.0,2.8,4.0); c=score(pv.byte_codes(v[None],b,tr)[0])
        P=had_groups(pv.layout(tuple(tr[2].double().mean(0).tolist()),round(16*b)),tr[2]); t2=(P@tr[0],tr[1]@P.T,torch.einsum("cd,hd->hc",P**2,tr[2]))
        pv.GAINS=G0; h=score(pv.byte_codes(v[None],b,t2)[0]); line.append(f"{b}: base {a} wide gains {c} mixed {h}")
    print("   diag2",score(app(quant(app(v,mv),2),mvi)),"diag3",score(app(quant(app(v,mv),3),mvi)),"\n   "+"\n   ".join(line),flush=True)
