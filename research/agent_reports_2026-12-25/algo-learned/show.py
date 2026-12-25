import json, sys, numpy as np
from collections import defaultdict
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
T = defaultdict(dict)
for r in rows: T[r["bits"], r["arm"]][r["layer"], r["test"]] = r
for bits in sorted({b for b, _ in T}):
    base = T[bits, "diag"]
    print(f"--- {bits} bits, {len({l for l, _ in base})} layers   geometric mean over layers and folds; ratio to diag; layers better than diag (mean of folds)")
    for (b, arm), cell in T.items():
        if b != bits: continue
        g = lambda key, c=cell: np.exp(np.mean([np.log(max(c[k][key], 1e-12)) for k in base]))
        lay = defaultdict(list)
        for k in base: lay[k[0]].append(np.log(cell[k]["test_err"] / base[k]["test_err"]))
        m = np.array([np.mean(v) for v in lay.values()])
        print(f"{arm:8} fit {g('fit'):.5f} ({g('fit')/g('fit', base):.3f})  test {g('test_err'):.5f} ({g('test_err')/g('test_err', base):.3f}, layers {np.exp(m.min()):.2f}..{np.exp(m.max()):.2f}, better {int((m<0).sum())}/{len(m)})  attn KL {g('test_kl'):.5f} ({g('test_kl')/g('test_kl', base):.3f})  {np.mean([c['sec'] for c in cell.values()]):.1f}s")
