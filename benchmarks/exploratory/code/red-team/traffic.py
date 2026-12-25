"KL against bits stored and against bits that a decode step must read (every layer reads all R numbers of every cached token); paired ratios with t intervals."
import json,numpy as np,math
S="/private/tmp/claude-501/s/395372284326/scratchpad/"; T={2:12.71,3:4.30,4:3.18,5:2.78,6:2.57}
r=json.load(open(S+"ex27/qwen3-1.7b.json"))["rows"]["2048"]; r=[x for x in r if len(x)>=29]; print(len(r),"complete texts")
kl=lambda k:np.array([1e3*np.mean(x[k+"@s1n1_2"]["kl"]) for x in r]); rows=[]
for k in r[0]:
    if not k.startswith("s"): continue
    n=k.split("@")[0]; R,a,b=int(n[1:n.index("k")]),int(n[-3]),int(n[-1]); own=sum(x+.25 for x in (a,b) if x)/2; rows.append((own+R*4/2048,own+R*4/57344,n,kl(n).mean()))
for read,store,n,y in sorted(rows): print(f"{n:9} read {read:5.2f} stored {store:5.2f} bits/value  KL {y:6.1f}")
def ratio(a,b):
    x=np.log(kl(a)/kl(b)); h=T[len(x)]*x.std(ddof=1)/math.sqrt(len(x)); print(f"{a}/{b}: {np.exp(x.mean()):.2f} [{np.exp(x.mean()-h):.2f}, {np.exp(x.mean()+h):.2f}] sd {x.std(ddof=1):.3f}")
for p in (("s256k2v2","s0k2v2"),("s1024k2v2","s0k2v2"),("s1024k2v2","s256k2v2"),("s4096k2v2","s1024k2v2"),("s256k2v2","s0k3v2"),("s1024k2v2","s0k3v3"),("s1024k3v3","s0k3v3")): ratio(*p)
old=json.load(open(S+"ex26/qwen3-1.7b.json"))["rows"]["2048"]
for a,b in (("s0k2v2","wmean"),("s256k2v2","wlat256")):
    print("same design, other text for mean and basis:",a,b,[ (round(1e3*np.mean(r[m][a+"@s1n1_2"]["kl"]),1),round(1e3*np.mean(old[m][b+"@s1n1_2"]["kl"]),1)) for m in range(len(r))])
for alpha,z in ((".05",1.96),(".05/8",2.73)):
    for sd in (.1,.2): print("alpha",alpha,"sd",sd,"texts for 5/10/20%:",[math.ceil(((z+.84)*sd/math.log(1+d))**2+z*z/2) for d in (.05,.1,.2)],"| 30 texts see",f"{100*(math.exp((z+.84)*sd/30**.5)-1):.1f}%","120 texts",f"{100*(math.exp((z+.84)*sd/120**.5)-1):.1f}%")
