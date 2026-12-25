"paired report of published_arms runs: python reportp.py LENGTH REFERENCE file.json [file.json ...]; KL x 1000, ratio to the reference with a t interval over texts"
import json, sys
import numpy as np
T = [0, 0, 12.71, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201] + [2.1] * 20
n, ref, base = sys.argv[1], sys.argv[2], None
for f in sys.argv[3:]:
    rows = json.load(open(f))["rows"][n]; names = [k for k in rows[0] if k != "f16"]; done = [r for r in rows if all(k in r for k in names)]; m = len(done)
    kl = {k: np.array([1000 * np.mean(r[k]["kl"]) for r in done]) for k in names}; nl = {k: np.array([np.mean(r[k]["nll"]) - np.mean(r["f16"]["nll"]) for r in done]) for k in names}
    print(f.split("/")[-2], m, "texts")
    for k in names:
        u = ref + "@" + k.split("@")[1]; d = np.log(kl[k] / kl[u]); h = T[m] * d.std(ddof=1) / m**.5 if m > 1 else np.nan
        print(f"  {k:18} KL {kl[k].mean():7.1f}  dNLL {1000 * nl[k].mean():6.1f}  bits {np.mean([r[k]['bits'][0] for r in done]):.3f}  ratio {np.exp(d.mean()):.2f} [{np.exp(d.mean() - h):.2f}, {np.exp(d.mean() + h):.2f}]  {np.mean([r[k]['s'] for r in done]):.0f}s")
