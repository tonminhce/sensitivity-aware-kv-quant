import json,sys,numpy as np
for f in sys.argv[1:]:
    d=json.load(open(f"run4_{f}.json")); print(f, len(d), "layers. Control error x1000 and ratio to it, 2 / 3 bits; W = newest tokens that the reader keeps exact")
    names=sorted({k.split("@")[0] for k in d["0"]}, key=lambda s:(s!="KV", s))
    for n in names:
        o=[]
        for W in (0,1,16,64):
            for b in (2,3):
                x=np.log([r[f"{n}@{b}_W{W}"] for r in d.values()]); y=np.log([r[f"KV@{b}_W{W}"] for r in d.values()]); o.append("%6.2f"%(1e3*np.exp(x.mean())) if n=="KV" else "%.3f(%2d)"%(np.exp((x-y).mean()),(x<y).sum()))
        print(f"  {n:15}", "  ".join("W%d "%W+" ".join(o[2*j:2*j+2]) for j,W in enumerate((0,1,16,64))))
