import json, sys, numpy as np
r = [json.loads(l) for l in open(sys.argv[1])]; n = {"1":"plain diag","2":"weighted diag","6":"mean + diag + weighted","5":"mean + white, no weight","3":"mean + white + weighted","4":"same, weight per Key"}
gm = lambda x: float(np.exp(np.mean(np.log(x))))
print("layers", [x["layer"] for x in r])
for a in "126534":
    if a not in r[0]["res"]: continue
    c = [gm([x["res"][a][j] for x in r]) * 1e3 for j in range(3)]; b = gm([x["res"]["2"][0] for x in r]) * 1e3
    print(f"{n[a]:26s} KV {c[0]:6.1f}  K {c[1]:6.1f}  V {c[2]:6.1f}  /weighted diag {c[0]/b:.3f}  per layer x1000", [round(x["res"][a][0]*1e3, 1) for x in r])
