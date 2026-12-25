"""heads_arm.py on the offline tensors: `tcqw` must repeat the table, the new arms must agree with main2.json (which takes the Value moments from moments.npz)."""
import sys
import heads_arm as ha
import offline_real_lib as R
from lib2 import *
assert R.pa is ha.pa
M = np.load(DATA / "moments.npz"); D = json.loads((HERE / "main2.json").read_text()); B = json.loads((HERE / "budget.json").read_text())
OUT = HERE / "test_heads.json"; T = json.loads(OUT.read_text()) if OUT.exists() else {}
for fold, i in [(f, l) for f in (0, 1) for l in ORDER[:int(sys.argv[1])]]:
    if f"{fold}_{i}" in T: continue
    R.NAMES = FOLDS[fold]; fake = R.Layer(i); model = NS(model=fake); t0 = time.time()
    stats = pa.statistics(model, [[0], [1], [2]], "cpu"); pa.fit_maps(model, None, stats, 512, "cpu"); text = torch.tensor([[3]]); ref = fake(text)[256:]; r = {}
    for moments in ("own", "npz"):
        if moments == "npz": ha.state["v"][i] = torch.from_numpy(M[f"L{i:02d}_v"]).double(); ha.plan.clear()
        for bits in (2, 3):
            for name in ("tcqw", "vheads") if moments == "own" else ("veig", "vheads"):
                pa.P.arm = (name, "s1w0", bits); r[f"{name} {moments} {bits}"] = float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum()); pa.P.arm = None
    for bits in (2, 3):
        assert abs(r[f"tcqw own {bits}"] / B[f"{fold}_{i}"][f"KV{bits}"] - 1) < 1e-3
        r[f"main2 {bits}"] = [D[f"{fold}_{i}"][k + str(bits)] if f"{fold}_{i}" in D else None for k in ("eig KV", "eig heads KV", "eig heads + K heads KV")]
    r["value bits per head"] = [round(sum(row[2]) / 128, 2) for row in ha.plan[i, 2, 2]]
    T[f"{fold}_{i}"] = r; save(OUT, T)
    print(fold, i, f"{time.time()-t0:.0f}s", {k: round(1e3 * x, 1) if isinstance(x, float) else [y and round(1e3 * y, 1) for y in x] for k, x in r.items()}, flush=True)
