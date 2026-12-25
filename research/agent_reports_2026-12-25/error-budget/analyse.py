"""Splits of the first-order damage of tcqw (3 bits unless said). Allocation gains in bits at equal mean bits."""
import json, math, numpy as np, sys
from pathlib import Path
HERE=Path(__file__).parent; X=Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant")
sys.path.insert(0,str(HERE))
T=512; B0=3.0
D={f:[np.load(HERE/f"D_{f}_L{i:02d}.npz") for i in range(28)] for f in ("main","swap")}  # main scores tune1, swap scores tune0
def arr(f,n): return np.stack([z[n] for z in D[f]])
def top(x,fr):
    x=np.sort(np.asarray(x,float).ravel())[::-1]; return x[:max(1,round(fr*x.size))].sum()/x.sum()
def tops(x): return "/".join(f"{100*top(x,f):3.0f}" for f in (.01,.05,.10))
def offsets(pred,lo=-B0,hi=5.):
    "bits by reverse water-filling on the predicted damage, clipped, mean zero"
    g=.5*np.log2(np.maximum(pred,1e-30)); a,b=-60.,60.
    for _ in range(60):
        c=(a+b)/2
        if np.clip(g+c,lo,hi).mean()>0: b=c
        else: a=c
    return np.clip(g+c,lo,hi)
def gain(pred,true,**k):
    o=offsets(np.broadcast_to(pred,true.shape),**k); return -.5*math.log2((true*4.**-o).sum()/true.sum())
def amgm(x): x=np.asarray(x,float).ravel(); x=x[x>0]; return .5*math.log2(x.mean()/np.exp(np.log(x).mean()))
geo=lambda x: float(np.exp(np.log(np.asarray(x,float)).mean()))
print("== control: output error x1000 (rows 256..511), geometric mean over 28 layers; K only, V only; sum of first-order damages over true error")
for f in D:
    print(f, {n:round(1e3*geo(arr(f,"rel_"+n)),2) for n in ("kv2","k2","v2","kv3","k3","v3")}, "additivity (sumK+sumV)/all_kv", [round(geo((arr(f,f"sum_K{b}")+arr(f,f"sum_V{b}"))/arr(f,f"all_kv{b}")),2) for b in (2,3)], "K alone", [round(geo(arr(f,f"sum_K{b}")/arr(f,f"all_k{b}")),2) for b in (2,3)], "V alone", [round(geo(arr(f,f"sum_V{b}")/arr(f,f"all_v{b}")),2) for b in (2,3)])
# KL weight of every (layer, side, head): Fisher estimate at 3 bits for `shape` codes
z=np.load("/private/tmp/claude-501/s/395372284326/scratchpad/ex16/qwen3-1.7b/fisher_tune.npz"); qn=list(z["quantizers"]); bits=list(z["bits"]); Z=z["z"]; print("fisher quantizers",qn,"bits",bits,Z.shape)
qi=next(i for i,q in enumerate(qn) if "shape" in str(q)); F=.5*(Z[...,qi,bits.index(3)]**2).mean(1)  # [article,layer,side,head]
Fa,Fb=F[::2].mean(0),F[1::2].mean(0); Fm=F.mean(0)
print("\n== KL (Fisher, shape codes, 3 bits) over layer x K/V x head: sum",Fm.sum().round(4),"measured with all tensors 0.0639","K share",(Fm[:,0].sum()/Fm.sum()).round(2))
for n,ax in (("448 cells layer x side x head",None),("56 tensors",3),("28 layers",(2,3))):
    red=(lambda x:x) if ax is None else (lambda x: x.sum(2) if ax==3 else x.sum((1,2)))
    print(f"  {n:32} top 1/5/10% {tops(red(Fm))}  hindsight {gain(red(Fm),red(Fm)):.2f}  halves {gain(red(Fa),red(Fb)):.2f} {gain(red(Fb),red(Fa)):.2f} bit")
print("  layers by KL share", {i:round(float(x),3) for i,x in sorted(enumerate(Fm.sum((1,2))/Fm.sum()),key=lambda t:-t[1])[:8]})
if __name__=="__main__":
    # damage arrays in KL units: every (layer, side, head) sums to its Fisher KL; plus the layer-equal version
    def dam(f,l,side,scale=True):
        x=D[f][l]["DK" if side==0 else "DV"].astype(np.float64)  # [head,t,j]
        if scale: x=x*(Fm[l,side]/x[:,1:].sum((1,2)))[:,None,None]
        return x
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(X/"models/Qwen3-1.7B/tokenizer.json")); dev=json.loads((X/"benchmarks/j7_revision/dev_splits_v1.json").read_text())
    ids={"main":dev["tune"][1],"swap":dev["tune"][0]}; ids={k:v["by_model"]["qwen3-1.7b"]["token_ids"][:T] for k,v in ids.items()}
    def types(ii):
        out=np.zeros((7,T),bool); seen=set()
        for j,a in enumerate(ii):
            s=tok.decode([a]); st=s.strip()
            out[0,j]="\n" in s; out[1,j]=bool(st) and not any(c.isalnum() for c in st); out[2,j]=any(c.isdigit() for c in st); out[3,j]=st[:1].isupper(); out[4,j]=bool(st) and s[:1]!=" " and st[:1].islower(); out[5,j]=a not in seen; out[6,j]=st.lower() in {"the","of","and","a","in","to","was","is","for","on","as","by","with","at","from","that","it"}; seen.add(a)
        return out
    NT=["newline","punctuation","digit","capital","word piece","first use","function word"]; ty={f:types(ids[f]) for f in D}
    AGE=[0,1,2,4,8,16,32,64,128,256,512]; PB=[0,.01,.03,.1,.3,.5,.8,1.01]
    t,j=np.tril_indices(T); age=np.digitize(t-j,AGE)-1
    LIFE={}; S={}
    for f in D:
        ageD=np.zeros((2,len(AGE)-1)); pD=np.zeros((2,len(PB)-1)); pn=np.zeros(len(PB)-1); q=np.zeros((2,28,T)); cellshare={}
        life=np.zeros((28,2,8,256)); odd=life.copy(); even=life.copy(); early=life.copy(); late=life.copy(); own=life.copy()
        ageCell=np.zeros((28,2,8,len(AGE)-1))
        for l in range(28):
            pm=D[f][l]["pmax"].astype(np.float32)
            for s in (0,1):
                x=dam(f,l,s); x[:,:,0]=0
                q[s,l]=x.sum((0,2))
                for h in range(8):
                    y=x[h][t,j]; a=np.bincount(age,y,len(AGE)-1); ageD[s]+=a; ageCell[l,s,h]=a
                    k=np.digitize(pm[h][t,j],PB)-1; pD[s]+=np.bincount(k,y,len(PB)-1); 
                    if s==0: pn+=np.bincount(k[j>0],minlength=len(PB)-1)
                for a in range(1,257):
                    v=x[:,a:a+256,a]; life[l,s,:,a-1]=v.sum(1); odd[l,s,:,a-1]=v[:,1::2].sum(1); even[l,s,:,a-1]=v[:,::2].sum(1); early[l,s,:,a-1]=v[:,:64].sum(1); late[l,s,:,a-1]=v[:,64:].sum(1); own[l,s,:,a-1]=v[:,0]
        LIFE[f]=dict(life=life,odd=odd,even=even,early=early,late=late,own=own); S[f]=(ageD,ageCell,q)
        tot=ageD.sum()
        print(f"\n== {f}: damage in KL units, first token exact. K share {ageD[0].sum()/tot:.2f}")
        print("  age bins",AGE[:-1],"\n   K",(ageD[0]/tot).round(3),"\n   V",(ageD[1]/tot).round(3))
        w=np.bincount(age[j>0],minlength=len(AGE)-1)/ (j>0).sum()
        print("  attention of the read token bins",PB,"share of reads",(pn/pn.sum()).round(4),"\n   K",(pD[0]/tot).round(3),"\n   V",(pD[1]/tot).round(3))
        qq=q.sum((0,1))[1:]
        print(f"  Query positions: top 1/5/10% of 511 positions {tops(qq)}; of 28x511 layer-positions {tops(q.sum(0)[:,1:])}; hindsight over positions {gain(qq,qq):.2f}")
        for g,n in ((life,"stored vectors (layer,side,head,token), life of 256 reads"),(life.sum((0,1,2)),"tokens (256)"),(life.sum((1,2)),"token x layer"),(life[:,0],"Keys only"),(life[:,1],"Values only")): print(f"  {n:58} top 1/5/10% {tops(g)}  unclipped 0.5log2(AM/GM) {amgm(g):.2f}  hindsight 0..8 bits {gain(g,g):.2f}")
        tj=life.sum((0,1,2)); print("  token types: share of tokens / share of damage / ratio  ", "; ".join(f"{n} {ty[f][m,1:257].mean():.2f}/{tj[ty[f][m,1:257]].sum()/tj.sum():.2f}/{tj[ty[f][m,1:257]].mean()/tj.mean():.2f}" for m,n in enumerate(NT)))
        o=np.argsort(-tj)[:12]; print("  worst tokens",[(int(a)+1,tok.decode([ids[f][a+1]]),round(float(tj[a]/tj.sum()),3)) for a in o])
    print("\n== allocation over stored vectors at equal bits (bits gained): hindsight, and predictors")
    def feats(f):  # known when the vector is written
        n=28*2*8*256; F=[]
        kn=arr(f,"knorm")[:,:,1:257]; vn=np.sqrt(arr(f,"vnorm")[:,:,1:257]); se=arr(f,"self")[:,:,1:257]
        lz=lambda x: np.log(np.maximum(x,1e-9))-np.log(np.maximum(x,1e-9)).mean(-1,keepdims=True)
        cols=[np.broadcast_to(lz(x)[:,None],(28,2,8,256)) for x in (kn,vn,se)]
        cols+=[np.broadcast_to(ty[f][m,1:257].astype(float),(28,2,8,256)) for m in range(7)]
        x=np.stack(cols,-1); s=np.zeros((28,2,8,256,2*x.shape[-1])); s[:,0,...,:x.shape[-1]]=x[:,0]; s[:,1,...,x.shape[-1]:]=x[:,1]; return s
    FT={f:feats(f) for f in D}
    for f,g in (("main","swap"),("swap","main")):
        L,O=LIFE[f],LIFE[g]; life=L["life"]; cell=O["life"].mean(-1,keepdims=True); base=gain(cell,life)
        eps=1e-3
        print(f" scored on {f}: static (layer,side,head) from the other text {base:.2f}; hindsight static {gain(life.mean(-1,keepdims=True),life):.2f}; hindsight vectors {gain(life,life):.2f}")
        ev=L["even"]; ob=L["odd"]
        for a in (0,.1,.3,1): 
            pr=ob+a*cell; print(f"   odd reads -> even reads, prior {a}: {gain(np.maximum(pr,1e-12),ev):.2f}  (static on the same target {gain(cell,ev):.2f}, hindsight {gain(ev,ev):.2f})",end="")
        print()
        lt=L["late"]; cl=O["late"].mean(-1,keepdims=True); ce=O["early"].mean(-1,keepdims=True)
        for a in (.1,.3,1,3): print(f"   first 64 reads -> later reads, prior {a}: {gain(L['early']/ce*cl+a*cl,lt):.2f} (static {gain(cl,lt):.2f}, hindsight {gain(lt,lt):.2f})",end="")
        print()
        # log-linear and direct fits on the other text
        y=np.log(np.maximum(O["life"]/cell,1e-4)); A=FT[g].reshape(-1,FT[g].shape[-1]); A1=np.c_[A,np.ones(len(A))]
        co=np.linalg.lstsq(A1.T@A1+1e-3*np.eye(A1.shape[1]),A1.T@y.ravel(),rcond=None)[0]
        lp=(np.c_[FT[f].reshape(-1,FT[f].shape[-1]),np.ones(life.size)]@co).reshape(life.shape)
        for a in (.25,.5,1,1.5): print(f"   write-time features, strength {a}: {gain(cell*np.exp(a*lp),life):.2f}",end="")
        print("   coefficients K",co[:10].round(2),"V",co[10:20].round(2))
        for m,n in enumerate(NT):
            r=np.where(ty[g][m,1:257],O["life"][...,ty[g][m,1:257]].mean(),O["life"][...,~ty[g][m,1:257]].mean())[None]; a,b=O["life"][...,ty[g][m,1:257]].mean(),O["life"][...,~ty[g][m,1:257]].mean()
            print(f"   {n} {gain(cell*np.where(ty[f][m,1:257],a,b),life)-base:+.3f}",end="")
        print()
        ac,bc=S[f][1],S[g][1]; wa=np.bincount(age[j>0],minlength=len(AGE)-1); wa=wa/wa.sum()
        def gage(pred,true):  # cells weighted by the number of stored vector-steps
            reps=np.maximum(1,np.round(wa*400).astype(int)); dens=lambda x: np.concatenate([np.repeat(x[...,a:a+1]/reps[a],reps[a],-1) for a in range(len(wa))],-1); return gain(dens(pred),dens(true))
        print(f"   age only {gage(np.broadcast_to(bc.sum((0,1,2)),ac.shape),ac):.2f}; age x cell {gage(bc,ac):.2f}; newest token (age 0) free: {-.5*math.log2(1-ac[...,0].sum()/ac.sum()):.2f} bit, share {ac[...,0].sum()/ac.sum():.2f}")
    print("\n== encoder metric for Keys, high-resolution bound e'We with the true damage-weighted reads; ratio to the present W, geometric mean over layers, layers better")
    for f in D:
        keys=[k for k in D[f][0].files if k.startswith("B_")]
        for ref in ("full:base","even:base","late:base","tok:base","later:base"):
            r={k[2:]:arr(f,k)/arr(f,"B_"+ref) for k in keys if k.startswith("B_"+ref.split(":")[0]+":")}
            print(" ",f,"  ".join(f"{k} {geo(v):.2f} ({int((v<1).sum())})" for k,v in r.items()))
        for b in (2,3): 
            A,Bb,E_=arr(f,f"cA{b}"),arr(f,f"cB{b}"),arr(f,f"cE{b}"); lam=A.sum()/Bb.sum()
            print(f"  {f} {b} bits: Value shift that cancels the Key error, hindsight removes {np.mean(arr(f,f'cAll{b}')/ (2*E_)):.2f} of Key damage; fitted on odd reads, scored on even reads {np.mean((2*A-Bb)/E_):+.2f}, with the best shrink {lam:.2f}: {np.mean((2*lam*A-lam**2*Bb)/E_):+.3f};  K-V cross term / total {np.mean(arr(f,f'cross_kv{b}')/arr(f,f'all_kv{b}')):+.3f}")
