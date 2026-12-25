"""Power at n=60 and size of the tests, by resampling development differences. numpy only."""
import json, math, numpy as np
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/"
M=("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"); half={"qwen3-1.7b":14,"smollm3-3b":18,"phi4-mini":16,"qwen3-4b":18}
q={"paper":"none,none","mid":"none,none:mid+clip","rot":"rot,rot:mid+clip","diag":"diag,diag:mid+clip"}
rng=np.random.default_rng(1); N=60; S=20000
# t59 one-sided critical values (from t_cdf bisection in the script under review)
def t_cdf(x,df):
    u=np.linspace(0,min(abs(x),60),200001); c=math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(df*math.pi)
    return .5+math.copysign(float(np.trapezoid(c*(1+u*u/df)**(-(df+1)/2),u)),x)
def crit(a,df=59):
    lo,hi=0,20
    while hi-lo>1e-7:
        m=(lo+hi)/2; lo,hi=(m,hi) if t_cdf(m,df)<1-a else (lo,m)
    return hi
T={a:crit(a) for a in (.05,.025,.0125,.01,.005)}; print("t59",T)
def load(m):
    d=json.load(open(f"{R}exploratory/ex6_{m}.json")); A={k:np.array(v)*100 for k,v in d["arms"].items()}
    g=lambda a,n:A[f"{a}:{q[n]}"]; best=lambda n,c:min(c,key=lambda s:g(s,n).mean())
    b3={n:best(n,("3,3","4,2")) for n in q}; b35={n:best(n,("4,3","3,4")) for n in q}
    r=g(b3["diag"],"diag")-g("dp3","diag"); sc=f"8,4*scale*{half[m]}+4,4"
    ex5=json.load(open(f"{R}exploratory/ex5_{m}.json"))["arms"]; mean4=lambda a:100*np.mean([ex5[f"{a}:diag,diag:mid+clip:x{c}"] for c in ("1.0","1.1","0.9","1.3")],0)
    o=json.load(open(f"{R}baselines/j7_confirm_ppl_windows_x86_64.json"))["cells"][f"{m}__half"]["per_article"]
    old=lambda a:100*np.array([x["mean_nll"] for x in o[a]])
    return {"C1 paper 3":g("dp3","paper")-g(b3["paper"],"paper"),"C1_4bit":g("dp4","paper")-g("4,4","paper"),
     "mid 3.5":g("dp3.5","mid")-g(b35["mid"],"mid"),"mid 4":g("dp4","mid")-g("4,4","mid"),"mid 3":g("dp3","mid")-g(b3["mid"],"mid"),
     "C2_4":g("dp4","diag")-g("4,4","diag"),"C2_3.5":g("dp3.5","diag")-g(b35["diag"],"diag"),"diag 3":-r,
     "C2_removed":r-.1*(g(b3["paper"],"paper")-g("dp3","paper")),"C2_removed mid":r-.1*(g(b3["mid"],"mid")-g("dp3","mid")),
     "C3_before (old engine)":old("P1_key")-old("P1_joint"),"C3_after (ex5)":mean4(sc)-mean4(f"8,8*scale*{half[m]//2}+4,4"),
     "C4":mean4("4,4")-g(sc,"paper"),"C5":mean4("4,4")-A["8,4:none,none"]}
L={m:load(m) for m in M}
signs=rng.choice((-1.,1.),size=(N,10000))
def signp(X):  # one-sided sign-flip p, rows of X
    out=np.empty(len(X))
    for i in range(0,len(X),1000):
        x=X[i:i+1000]; out[i:i+1000]=(1+(x@signs/N<=x.mean(1,keepdims=True)+1e-12).sum(1))/10001
    return out
def draw(d,mean,S=S): return rng.choice(d-d.mean(),size=(S,N))+mean
def holm_pass(P,a=.05):  # P: sims x 4 -> bool sims x 4
    o=np.argsort(P,1); s=np.take_along_axis(P,o,1)*np.arange(4,0,-1); ok=np.maximum.accumulate(s,1)<=a; r=np.zeros_like(ok); np.put_along_axis(r,o,ok,1); return r
print("\nSUPERIORITY power, truth = development mean, sign-flip + Holm over 4 models, n=60 (4000 sims)")
for k in ("C1 paper 3","C1_4bit","mid 3.5","mid 4","mid 3","C2_removed","C2_removed mid","C3_before (old engine)","C4","C5"):
    P=np.stack([signp(draw(L[m][k],L[m][k].mean(),4000)) for m in M],1); ok=holm_pass(P)
    P2=np.stack([signp(draw(L[m][k],L[m][k].mean()/2,4000)) for m in M],1); ok2=holm_pass(P2)
    print(f"{k:24}"," ".join(f"{m}:{L[m][k].mean():+8.2f} pw {p:.2f}" for m,p in zip(M,ok.mean(0))),f"| >=3: {(ok.sum(1)>=3).mean():.2f} all4: {ok.all(1).mean():.2f} || half effect:"," ".join(f"{p:.2f}" for p in ok2.mean(0)))
print("\nEQUIVALENCE |mean|<1 centinat: power at n=60 by true mean, two-sided TOST and one-sided (gain < margin); level 5% and 2.5%, 1%")
def tstat(X): return X.mean(1),X.std(1,ddof=1)/N**.5
for k in ("C2_4","C2_3.5","diag 3","C3_after (ex5)","C5"):
    for m in M:
        d=L[m][k]; row=[]
        for mu in (0.,.3,.5,-.3,-.5,d.mean()):
            me,se=tstat(draw(d,mu)); 
            row.append(f"{mu:+.2f}: "+"/".join(f"{((me+T[a]*se<1)&(me-T[a]*se>-1)).mean():.2f}" for a in (.05,.025))+f" one-s {(me-T[.05]*se>-1).mean():.2f}/{(me-T[.025]*se>-1).mean():.2f}" )
        print(f"{k:15}{m:11} sd {d.std(ddof=1):5.2f} ci-halfwidth(60) {T[.05]*d.std(ddof=1)/N**.5:.2f} | "+" | ".join(row))
print("\nC2_after: joint power per model of 4 TOSTs (dp4,dp3.5,hp4,hp3.5; heads assumed SD and mean of the layer arms, independent)")
for lab,mus in (("truth 0",lambda d:0.),("truth = dev mean",lambda d:d.mean()),("truth = half dev mean",lambda d:d.mean()/2)):
  for a in (.05,.025):
    ok=[]
    for m in M:
        o=np.ones(S,bool)
        for k in ("C2_4","C2_3.5")*2:
            me,se=tstat(draw(L[m][k],mus(L[m][k]))); o&=(me+T[a]*se<1)&(me-T[a]*se>-1)
        ok.append(o)
    ok=np.stack(ok,1); print(f"{lab:22} level {a}: per model",ok.mean(0).round(2),f">=3 models {(ok.sum(1)>=3).mean():.2f} all 4 {ok.all(1).mean():.2f}")
print("\nSIZE under H0 mean = 0 with the development shape (recentred): sign-flip and t, lower tail, nominal .05/.0125")
for k in ("C1 paper 3","C4","C5","C2_removed","C3_before (old engine)"):
    for m in M:
        X=draw(L[m][k],0.,20000); p=signp(X); me,se=tstat(X); t=me/se
        print(f"{k:24}{m:11} skew {((L[m][k]-L[m][k].mean())**3).mean()/L[m][k].std()**3:+.2f}  sign-flip {(p<=.05).mean():.4f}/{(p<=.0125).mean():.4f}   t {(t<-T[.05]).mean():.4f}/{(t<-T[.0125]).mean():.4f}")
print("\nSIZE of the margin tests at mean = -1 (reject gain >= margin) and +1, nominal .05/.025")
for k in ("C2_4","C2_3.5","C5","C3_after (ex5)"):
    for m in M:
        X=draw(L[m][k],0.,40000); me,se=tstat(X); t=me/se
        print(f"{k:15}{m:11} lower side {(t>T[.05]).mean():.4f}/{(t>T[.025]).mean():.4f} upper side {(t<-T[.05]).mean():.4f}/{(t<-T[.025]).mean():.4f}")
