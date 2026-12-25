import json,math,numpy as np
for f in ("main","swap"):
    d=json.load(open(f"T_{f}.json")); g=lambda k: np.array([r[k] for r in d.values()]); n=len(d)
    def rat(a,b): x=np.log(g(a)/g(b)); return f"{math.exp(x.mean()):.3f} ({int((x<0).sum())}/{n})"
    for b in (2,3): print(f,b,"bits: control",round(1e3*math.exp(np.log(g(f'base_{b}')).mean()),2),{a:rat(f"{a}_{b}",f"base_{b}") for a in ("scaleK","scaleV","scaleKV")},"Keys only",rat(f"KonlyScaled_{b}",f"Konly_{b}"))
    print(f,"window 64 exact, x1000: uniform 2/3/4",[round(1e3*math.exp(np.log(g(f'u{m}')).mean()),3) for m in (2,3,4)],"old-read head bits at mean 2.5/2.75 against uniform 3:",rat("old2.5","u3"),rat("old2.75","u3"),"at 2.5 against the geometric mean of 2 and 3:",round(math.exp((np.log(g("old2.5"))-.5*np.log(g("u2")*g("u3"))).mean()),3))
