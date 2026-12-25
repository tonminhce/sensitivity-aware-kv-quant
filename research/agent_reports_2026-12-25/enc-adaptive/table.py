import json, math, numpy as np
from pathlib import Path
H = Path(__file__).parent; F = [sorted(json.load(open(H / f"t4_{f}_final.json")), key=lambda r: r["layer"]) for f in (0, 1)]
base = [json.load(open(H.parent / "baseline-port" / n)) for n in ("offline_real.json", "offline_swap.json")]
for f in (0, 1):
    assert [r["layer"] for r in F[f]] == list(range(len(F[f]))); print("fold", f, len(F[f]), "layers; largest difference of tcqw K+V from the harness:", max(abs(r[f"tcqw_{b}_KV"] / base[f][str(r["layer"])][f"tcqw@s1w0_{b}"] - 1) for r in F[f] for b in (2, 3)))
names = [k[:-4] for k in F[0][0] if k.endswith("_2_K")]
for title, sides in (("newest token read from the codes (yardstick)", ("K", "KV")), ("newest token read exact (all arms)", ("xK", "xKV"))):
    print("\n**" + title + "**\n\n| arm | " + " | ".join(f"{s.strip('x')} {b}b" for s in sides for b in (2, 3)) + " |\n|" + "---|" * 5)
    for n in names:
        c = []
        for s in sides:
            for b in (2, 3):
                x = [np.log([r[f"{n}_{b}_{s}"] for r in f]) for f in F]; y = [np.log([r[f"tcqw_{b}_{s}"] for r in f]) for f in F]
                c.append(" / ".join(f"{1e3 * math.exp(a.mean()):.2f}" for a in x) + " (x" + " / ".join(f"{math.exp((a - z).mean()):.3f}" for a, z in zip(x, y)) + "; " + " / ".join(str(int((a < z).sum())) for a, z in zip(x, y)) + ")")
        print(f"| {n} | " + " | ".join(c) + " |")
for b in (2, 3): print(f"\nV only, {b} bits:", " / ".join(f"{1e3 * math.exp(np.mean([math.log(r[f'V_{b}']) for r in f])):.2f}" for f in F), "; newest exact", " / ".join(f"{1e3 * math.exp(np.mean([math.log(r[f'V_{b}_x']) for r in f])):.2f}" for f in F))
