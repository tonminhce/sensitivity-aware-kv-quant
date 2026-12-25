"KL of the end-to-end encoder runs: python report19.py arms.json; ratios with t intervals over articles"
import json, sys
import numpy as np
T = [0, 0, 12.71, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201] + [2.07] * 13  # t quantiles by number of articles; 2.07 for 24
r = json.load(open(sys.argv[1]))["rows"]; n = len(r); k = lambda a: np.array([1000 * x[a][0] for x in r])
print(n, "articles")
for b in (2, 3):
    print(f"{b} bits", {a: round(k(f"{a}_{b},{b}").mean(), 1) for a in ("tcq", "tcqw", "fk", "fkv", "wfv")})
    for a, u in (("tcqw", "tcq"), ("fk", "tcqw"), ("fkv", "tcqw"), ("wfv", "tcqw")):
        d = np.log(k(f"{a}_{b},{b}") / k(f"{u}_{b},{b}")); h = T[n] * d.std(ddof=1) / n**.5 if n > 1 else np.nan
        print(f"   {a}/{u}: {np.exp(d.mean()):.2f} [{np.exp(d.mean() - h):.2f}, {np.exp(d.mean() + h):.2f}]")
