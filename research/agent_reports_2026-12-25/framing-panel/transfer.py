"""1) Do sensitivities transfer between quantizers?  Exact allocation from quantizer A (tune articles), scored under quantizer B
(validation articles) with the stored Fisher projections: additive second-order KL, layers x K/V, against B's own best uniform split.
2) Token ladder against per-head allocation on the same 12 articles, measured KL (ex11 against ex9)."""
import json,itertools,numpy as np
D='/private/tmp/claude-501/s/395372284326/scratchpad/'
Q=["paper","kivi","rot","diag0.25","diag0.5","diag","mid"]; B=[2,3,4,5,6,8]; BUD=[2.5,3,3.5,4]
def dp(cost,total):                      # cost [tensors, bits]; exact sum of bits = total
    n=len(cost); best=np.full(total+1,np.inf); best[0]=0; back=[]
    for c in cost:
        new=np.full(total+1,np.inf); ch=np.zeros(total+1,int)
        for j,b in enumerate(B):
            v=np.full(total+1,np.inf); v[b:]=best[:total+1-b]+c[j]; m=v<new; new[m]=v[m]; ch[m]=j
        best=new; back.append(ch)
    s=total; out=[]
    for ch in back[::-1]: j=ch[s]; out.append(j); s-=B[j]
    assert s==0; return np.array(out[::-1])
# self-check of the program against brute force
r=np.random.default_rng(0); c=np.sort(r.random((4,6)),1)[:,::-1]
bf=min((sum(c[i,j] for i,j in enumerate(p)) for p in itertools.product(range(6),repeat=4) if sum(B[j] for j in p)==14)); a=dp(c,14); assert abs(sum(c[i,j] for i,j in enumerate(a))-bf)<1e-12
SP={2.5:[(3,2),(2,3)],3:[(3,3),(4,2),(2,4)],3.5:[(4,3),(3,4),(5,2)],4:[(4,4),(5,3),(3,5),(6,2)]}
for m in ("qwen3-1.7b","phi4-mini"):
    zt=np.load(D+f"ex9/{m}/fisher_tune.npz")["z"]; zv=np.load(D+f"ex9/{m}/fisher_validation.npz")["z"]; q=Q[:zt.shape[5]]
    T=(zt.sum(4).astype(float)**2).mean((0,1))/2; V=(zv.sum(4).astype(float)**2).mean(1)/2          # [layer,kv,q,bits], [article,layer,kv,q,bits]
    n=T.shape[0]; print("\n==",m,"articles",zt.shape[0],zv.shape[0],"| bits saved under column quantizer with the allocation made for the row quantizer; mean of 2.5/3/3.5/4 bits [95% t over articles]")
    print(" "*9+"".join(f"{x:>22}" for x in q)); half=lambda g:(g.mean(),2.069*g.std(ddof=1)/len(g)**.5)
    alloc={(a,b):dp(T[:,:,i].reshape(2*n,-1),int(2*n*b)) for i,a in enumerate(q) for b in BUD}
    for a in q:
        s=""
        for j,t in enumerate(q):
            g=0
            for b in BUD:
                k,v=min(SP[b],key=lambda s:T[:,0,j,B.index(s[0])].sum()+T[:,1,j,B.index(s[1])].sum())
                u=V[:,:,0,j,B.index(k)].sum(1)+V[:,:,1,j,B.index(v)].sum(1); W=V[:,:,:,j].reshape(len(V),2*n,-1)
                g=g+np.log(u/W[:,np.arange(2*n),alloc[a,b]].sum(1))/(2*np.log(2))/len(BUD)
            mu,h=half(g); s+=f"{mu:+7.2f} [{mu-h:+.2f},{mu+h:+.2f}]"
        print(f"{a:9}"+s)
    S={x:np.log(T[:,:,i,2].ravel()) for i,x in enumerate(q)}; rk=lambda x:np.argsort(np.argsort(x)); print("  rank correlation of tensor sensitivity at 4 bits with diag, all | Keys | Values:",{x:tuple(round(float(np.corrcoef(rk(np.log(T[:,s,i,2]).ravel()),rk(np.log(T[:,s,q.index('diag'),2]).ravel()))[0,1]),2) for s in (slice(None),slice(0,1),slice(1,2))) for i,x in enumerate(q)})
t=2.201
def ci(g): return f"{g.mean():+.2f} [{g.mean()-t*g.std(ddof=1)/12**.5:+.2f},{g.mean()+t*g.std(ddof=1)/12**.5:+.2f}]"
b2=lambda u,a:np.log(u/a)/(2*np.log(2))
for m in ("qwen3-1.7b","phi4-mini"):
    d9=json.load(open(D+f"ex9/{m}/arms.json")); r9=d9["rows"]; r=json.load(open(D+f"ex11/tokens_{m}.json"))["rows"]
    print("\n==",m,"ex9 arms",len(r9[0]),"rows",len(r9),"| measured KL; bits; same articles:",all(abs(x["diag_4,4"][0]-y["4,4"][0])<1e-3 for x,y in zip(r9,r)))
    k9=lambda a:np.array([x[a][0] for x in r9]); k=lambda a:np.array([x[a][0] for x in r]); L=lambda a:np.array([x[a][1] for x in r])
    f=np.array([x["f16"][1] for x in r9]) if "f16" in r9[0] else None
    for b,u in ((2.5,"3,2"),(3,"3,3"),(4,"4,4")):
        h=[a for a in r9[0] if a.startswith("diag_head") and "best" not in a and a.endswith(str(b))]; 
        h=h[0] if h else [a for a in r9[0] if a.startswith("diag_head")][0]
        lad=k(f"tk{b}-pos+u"); s=f" {b} bits: heads {ci(b2(k9('diag_'+u),k9(h)))} | ladder (with length correction, against plain uniform) {ci(b2(k(u),lad))} | ladder minus heads {ci(b2(k9(h),lad))}"
        if b!=2.5: s+=f" | ladder beyond first token at 8 bits {ci(b2(k(f'tk{b}-first+u'),lad))}"
        if f is not None: s+=f" | NLLx100 above F16: uniform {100*(L(u)-f).mean():+.2f}, ladder {100*(L(f'tk{b}-pos+u')-f).mean():+.2f}"
        print(s)
