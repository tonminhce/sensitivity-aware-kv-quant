"""Existing Rust outputs on development articles against the harness (ex2/ex6), arm by arm. Reads no sealed data."""
import json, numpy as np
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/"; S="/private/tmp/claude-501/s/395372284326/scratchpad/"
dev=json.load(open(R+"benchmarks/j7_revision/dev_splits_v1.json")); val=[a["article_id"] for a in dev["validation"]]
load=lambda f:{x["job_id"]:x["mean_nll"] for x in map(json.loads,open(S+f+".out"))}
for m in ("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"):
    A={k:v for f in ("ex2","ex6") for k,v in json.load(open(R+f"benchmarks/exploratory/{f}_{m}.json"))["arms"].items()}
    def show(src,a,b,ids):
        d=[r-A[b][i] for r,i in ids]; print(f"{m:11} {src:14} {b:22} n={len(d)} rust-harness x100: mean {100*np.mean(d):+.2f} max |d| {100*np.abs(d).max():.2f}   harness NLL {np.mean([A[b][i] for _,i in ids]):.3f}")
    rc=load(f"rc_{m}")
    for a in ("16,16:none,none","4,4:diag,diag:mid+clip","3,3:diag,diag:mid+clip"): show("rc",a,a,[(rc[f"{a}|{i}"],i) for i in range(4)])
    if m=="qwen3-1.7b":
        rp=load("rp")
        for a in ("8,4:none,none","4,4:none,none"): show("rp",a,a,[(rp[f"{a}|{i}"],i) for i in range(4)])
    try: dn=load(f"d_{m}_neon")
    except FileNotFoundError: continue
    ids=[k.split("__")[1] for k in dn if k.startswith("uniform_f16")]; inside=[t for t in ids if t in val]
    if not inside: print(m,"d_neon articles are not in validation:",{s:sum(t in [a["article_id"] for a in dev[s]] for t in ids) for s in ("calibration","tune","validation")}); continue
    for u,b in (("uniform_f16","16,16:none,none"),("uniform_k8v4","8,4:none,none"),("uniform_k4v4","4,4:none,none")): show("d_neon",u,b,[(dn[f"{u}__{t}"],val.index(t)) for t in inside])
