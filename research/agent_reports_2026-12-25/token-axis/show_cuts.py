import json, numpy as np
r = json.load(open("cuts.json")); g = lambda k: float(np.exp(np.mean(np.log(r[k])))) if k in r else float("nan")
print("relative error, geometric mean over layer-articles; x = ratio to writing the final width directly")
print(f"{'':22}{'Keys e_We':>12}{'x':>7}{'Keys plain':>12}{'x':>7}{'Values':>12}{'x':>7}")
names = [k[2:] for k in r if k.startswith("K ")]
for n in sorted(names, key=lambda n: (n.split()[-1].split(">")[-1] if ">" in n or "nested" in n or "direct" in n or "mid" in n else "z" + n, n)):
    if "base" in n: a, b = n.split()[-1].split("+"); f = str(int(a) + int(b))
    else: f = n.split()[-1].split(">")[-1]
    ref = [g(f"{s} direct {f}") if f"{s} direct {f}" in r else np.nan for s in ("K", "Kplain", "V")]
    v = [g(f"{s} {n}") for s in ("K", "Kplain", "V")]
    print(f"{n:22}" + "".join(f"{x:12.3e}{x/y:7.2f}" for x, y in zip(v, ref)))
print("trellis, layers 0 9 18 27, tune0, tokens 1..128, e'We")
for k in r:
    if k.startswith("trellis"): print(f"  {k[8:]:28}{g(k):.3e}")
