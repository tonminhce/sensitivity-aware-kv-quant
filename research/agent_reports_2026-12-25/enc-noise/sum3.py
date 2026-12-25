import json,sys,numpy as np
for f in sys.argv[1:]:
    d=json.load(open(f"run3_{f}.json")); print(f, len(d), "layers: error x1000 at 2 / 3 bits, ratio to tcqw (layers better), worst layer")
    for rd in("all","own"):
        for n in ("KV","K","V","Vm","Vj","Vs","Vjs","Ks","KVj","KVs","KVz","KVjz","KVall","KVjzx","KVallx"):
            if f"{n}@2_{rd}" not in d["0"]: continue
            c="KV" if n[:2]=="KV" else n[0]; o=[]
            for b in(2,3):
                x=np.log([r[f"{n}@{b}_{rd}"] for r in d.values()]); y=np.log([r[f"{c}@{b}_{rd}"] for r in d.values()]); o.append("%6.2f x%.3f (%d) worst %.2f"%(1e3*np.exp(x.mean()),np.exp((x-y).mean()),(x<y).sum(),np.exp((x-y).max())))
            print(f"  {rd:4}{n:7}","   ".join(o))
