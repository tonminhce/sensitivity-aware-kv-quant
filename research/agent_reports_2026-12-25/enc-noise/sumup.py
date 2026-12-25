import json, sys, numpy as np
from pathlib import Path
def show(f, ctl, arms, bits=(2, 3)):
    d = json.loads(Path(f).read_text()); print(f, len(d), "layers")
    x = lambda n: np.log([r[n] for r in d.values()])
    for rd in ("all", "own"):
        for a in arms:
            c = ctl[a[:2] if a.startswith("KV") else a[0]] if a in ctl else ctl.get("KV" if a.startswith("KV") else a[0])
            print(f"  {rd} {a:8}", "   ".join("%.2f  x%.3f (%d)" % (1e3 * np.exp(x(f"{a}@{b}_{rd}").mean()), np.exp((x(f"{a}@{b}_{rd}") - x(f"{c}@{b}_{rd}")).mean()), (x(f"{a}@{b}_{rd}") < x(f"{c}@{b}_{rd}")).sum()) for b in bits))
if __name__ == "__main__":
    show(sys.argv[1], {"KV": "KV", "K": "K", "V": "V"}, sys.argv[2].split(","))
