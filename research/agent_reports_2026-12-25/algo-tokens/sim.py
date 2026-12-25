"""Attention-output error of every layer, equal bytes, causal information only. Usage: sim.py <out.json> arm ...
Arms: uB (uniform mid+clip, harness code), u:K,V, tkB-rule, tcB-rule."""
from tok import *
import time
spec = importlib.util.spec_from_file_location("v9", Path(__file__).parent / "explore_v9.py"); v9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v9)
v9.S.code, v9.S.clip = "mid", True
out_path, arms = sys.argv[1], sys.argv[2:]
class M: pass
ORC = torch.load(Path(__file__).parent / 'stats1.pt')['save']
T = 512; mask = torch.full((T, T), -torch.inf).triu(1)[None, None]
res = {a: [] for a in arms}; t0 = time.time(); bitsused = {}
for i in range(NL):
    (mk, mki), (mv, mvi) = maps(i); v9.S.mk, v9.S.mv = {i: (mk, mki)}, {i: (mv, mvi)}; o = wo(i)
    for doc in ("tune0", "tune1"):
        q, k, v = (x[None] for x in layer(i, doc)); m = M(); m.layer_idx = i
        def run(): return v9.attention(m, q, k, v, mask, D ** -0.5)[0].reshape(T, 2048) @ o.T
        v9.S.bits = v9.S.tok = None; ref = run(); N = ref.pow(2).sum(-1)
        dam = ORC[doc, i]["blocks"].sum((0, 1)).double()            # [8 blocks, T]: damage weights of the unquantized run
        left = dam.flip(0).cumsum(0).flip(0) / torch.arange(8, 0, -1)[:, None]
        for full_name in arms:
            a, *tag = full_name.split("+"); v9.S.unb = "u" in tag
            v9.S.bits = v9.S.tok = None
            v9.S.given = (lambda l, n: left[n]) if "given" in a else None
            if a.startswith("u"):
                p = a[1:].strip(":").split(","); v9.S.bits = [(int(p[0]), int(p[-1]))] * NL
            else:
                b, rule, *bl = a[2:].split("-"); v9.S.tok = (float(b), rule, a[1] == "c", int(bl[0]) if bl else 64)
            e = (run() - ref).pow(2).sum(-1)
            r = e / N
            res[full_name].append([i, doc, float(r.mean()), float(e.sum() / N.sum()), [float(x) for x in r.reshape(8, 64).mean(-1)]])
            if v9.S.tok and i == 5 and doc == "tune0": bitsused[full_name] = [[round(float(u.double().mean()), 3), torch.bincount(u, minlength=9)[1:].tolist()] for u in v9.S.used]
    json.dump(dict(res=res, bits=bitsused), open(out_path, "w"))
print(f"{time.time() - t0:.0f}s")
base = {}
print(f"{'arm':18} {'mean rel err':>12} {'geomean':>9} {'last block':>10}  err by block 0..7")
for a in arms:
    x = np.array([r[2] for r in res[a]]); bl = np.array([r[4] for r in res[a]])
    print(f"{a:18} {x.mean():12.5f} {np.exp(np.log(x).mean()):9.5f} {bl[:, -1].mean():10.5f}  " + " ".join(f"{y:.4f}" for y in bl.mean(0)))
for a, u in (): print(a, "bits at block 0,1,7:", u[0], u[1], u[7])
