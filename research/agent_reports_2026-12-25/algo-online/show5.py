import json, numpy as np, sys
D="/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-online/"
for a in ("tune0","tune1"):
    r=json.load(open(D+f"t5_{a}.json"))
    print(f"\n== {a}: 100 x mean over layers [KL of attention | output NSR K only | V only | both], then worst layer of KL and of NSR both; last: NSR-both geomean ratio to calib(eps 1e-3), worst ratio")
    for b in "234":
        ref=np.array(r["calib"][b])
        for n in r:
            x=np.array(r[n][b]); q=x[:,3]/ref[:,3]
            print(f"{b} bit {n:32}"," ".join(f"{100*v:8.3f}" for v in x.mean(0)),f"  {100*x[:,0].max():8.2f} L{x[:,0].argmax():02d} {100*x[:,3].max():8.2f} L{x[:,3].argmax():02d}   {np.exp(np.log(q).mean()):6.3f} {q.max():6.3f} L{q.argmax():02d}")
