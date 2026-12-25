"predicted against measured ratios to tcqw's map (base), geometric mean over layers"
import json, numpy as np
from pathlib import Path
ME = Path(__file__).resolve().parent; name = dict(base="base", wush="wush_pos", diag_white="diag_white", white="white")
for fold in (1, 0):
    p, m = json.loads((ME / f"cmp{fold}.json").read_text()), json.loads((ME.parent / f"enc-search/conf{fold}.json").read_text())
    print("fold", fold, "| ratio to base: measured weighted error, measured output error (Keys only) | predicted hi, f2, fb | plain rounding: measured, predicted | sd over layers of log(measured/fb), rank corr of layers")
    for b in "23":
        for n in ("wush", "diag_white", "white"):
            L = [str(i) for i in range(28)]; lr = lambda g: np.array([np.log(g(n, i) / g("base", i)) for i in L])
            me, mo = (lr(lambda a, i: m[f"{name[a]}|{b}"][i][j]) for j in (2, 1)); pr = {k: lr(lambda a, i: p[i][f"{a}|{b}"][k]) for k in ("hi", "f2", "fb", "rnd")}
            R = [i for i in L if "m_rnd" in p[i][f"base|{b}"]]; mr = np.array([np.log(p[i][f"{n}|{b}"]["m_rnd"] / p[i][f"base|{b}"]["m_rnd"]) for i in R]) if R else np.array([np.nan]); prr = np.array([np.log(p[i][f"{n}|{b}"]["rnd"] / p[i][f"base|{b}"]["rnd"]) for i in R]) if R else np.array([np.nan])
            rk = lambda x: np.argsort(np.argsort(x)); g = lambda x: float(np.exp(x.mean()))
            print(f"  {b} bits {n:11} {g(me):.3f} {g(mo):.3f} | {g(pr['hi']):.3f} {g(pr['f2']):.3f} {g(pr['fb']):.3f} | {g(mr):.3f} {g(prr):.3f} | " + " ".join(f"{k} sd {np.std(me - pr[k]):.3f} r {np.corrcoef(rk(me), rk(pr[k]))[0, 1]:.2f}" for k in ("hi", "f2", "fb")))
    if fold == 1:
        for b in "23": print("  search gain over plain rounding, same map (weighted error ratio) measured / fb-rnd / f2-rnd:", {n: tuple(round(float(np.exp(np.mean([np.log(x(i)) for i in R]))), 3) for x in (lambda i: m[f"{name[n]}|{b}"][i][2] / p[i][f"{n}|{b}"]["m_rnd"], lambda i: p[i][f"{n}|{b}"]["fb"] / p[i][f"{n}|{b}"]["rnd"], lambda i: p[i][f"{n}|{b}"]["f2"] / p[i][f"{n}|{b}"]["rnd"])) for n in name})
