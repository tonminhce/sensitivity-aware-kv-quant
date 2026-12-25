import numpy as np
z = np.load("profile.npz"); pairs = z["pairs"]; L = [0,1,2,4,8,16,32,64,96,128,192,256,384,512]
print("damage per query relative to |out|^2 at 3 bits; mean over 56 layer-articles; rows = query positions 64-128 / 128-256 / 256-512")
for s in ("mid", "shape", "value"):
    print("first token", s, z["first_" + s].mean(0).round(5))
    a = z["age_" + s].mean(0)
    print(s, "total by lag bin"); 
    for r in a: print("   " + " ".join(f"{x*1e3:6.2f}" for x in r), " sum %.2f" % (r.sum()*1e3))
    print("   per token, relative to lag 0:")
    for r, n in zip(a, pairs): print("   " + " ".join(f"{(x/m)/(r[0]/n[0]):6.4f}" if m else "   -  " for x, m in zip(r, n)))
print("lag bins", L)
