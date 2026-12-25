"controls: diagonal weights and block feedback, same bytes and decoder. python controls.py | check | table"
import lib, sweep
from lib import *
CB = ctypes.CDLL(str(HERE / "encb.dylib"))
def ridged(W, r=0.1): return W.astype(np.float64) + r * np.trace(W, axis1=1, axis2=2)[:, None, None] / D * np.eye(D)
def block_run(z, R, wd, B, inner):
    out = np.empty(z.shape, np.int16)
    ptr = (F * 8)(*[fp(TAB4[b]) if b in TAB4 else None for b in range(8)])
    for h in range(len(z)):
        G, U, dg = [], [], []
        for a in range(0, D, B):
            r = R[h][a : a + B, a : a + B]
            G.append(np.linalg.solve(r, R[h][a : a + B, :a]).ravel())
            g = np.diagonal(r)
            U.append((r / g[:, None]).T.ravel() if inner else np.zeros(B * B)); dg.append(g**2 if inner else np.ones(B))
        G, U, dg = (np.concatenate(x).astype(np.float32) for x in (G, U, dg))
        zh = np.ascontiguousarray(z[h], np.float32)
        CB.blocks(fp(zh), len(zh), 4, (ctypes.c_int * D)(*wd), ptr, B, fp(G), fp(U), fp(dg), out[h].ctypes.data_as(S16))
    return out
def enc(f, bits, kind="full", B=0, refit_full=True):
    v, W = f.u, f.W.astype(np.float64)
    full = ridged(W)
    if kind == "none": S = np.eye(D)[None].repeat(8, 0)
    elif kind == "diagmap": S = ridged(np.einsum("hii->hi", W)[:, :, None] * np.eye(D))
    elif kind == "diagchan":  # diagonal in the channels before the map, seen through the inverse map
        c = np.einsum("hia,hij,hja->ha", f.m.astype(np.float64), W, f.m.astype(np.float64))
        S = ridged(np.einsum("hai,ha,haj->hij", f.inv.astype(np.float64), c, f.inv.astype(np.float64)))
    else: S = full
    wd = widths_of(bits)
    fac, ref = factor(S, 0.0), factor(np.eye(D)[None].repeat(8, 0) if refit_full is None else full if refit_full else S, 0.0)[2]
    s = log8(np.sqrt((v * v).mean(-1, keepdims=True)))
    idx = run(v / s, fac, wd, TAB4)[0] if not B else block_run(v / s, factor(full, 0.0)[2].astype(np.float64), wd, B, kind == "blockw")
    y = look(idx, wd, TAB4)
    return y * refit(y, v, ref)[0]
V = {"tcq": dict(kind="none", refit_full=False), "tcqw": {}, "diag_map": dict(kind="diagmap", refit_full=False), "diag_map_refitW": dict(kind="diagmap"),
     "diag_chan": dict(kind="diagchan", refit_full=False), "diag_chan_refitW": dict(kind="diagchan"), "tcq_refitW": dict(kind="none"),
     **{f"block{b}": dict(kind="block", B=b) for b in (8, 16, 32, 64)}, **{f"block{b}_W": dict(kind="blockw", B=b) for b in (8, 16, 32, 64)},
     **{f"block{b}_refitE": dict(kind="block", B=b, refit_full=None) for b in (8, 16, 32, 64)}}
def table():
    for o in ("ctl1.json", "ctl0.json"):
        if not (HERE / o).exists(): continue
        d = json.loads((HERE / o).read_text()); print(o, "score", "tune1" if "1" in o else "tune0")
        print(f"{'':18}" + "".join(f" | {b} bits: both  /tcqw (n<)  gain%   Konly  /tcqw (n<)  gain%" for b in (2, 3)))
        for n in V:
            row = f"{n:18}"
            for b in (2, 3):
                x, w, q = (np.log([d[f"{a}|{b}"][k][:2] for k in d[f"tcqw|{b}"] if k in d.get(f"{n}|{b}", {})]) for a in (n, "tcqw", "tcq"))
                g = (q - x).mean(0) / (q - w).mean(0) * 100
                e, r, c = np.exp(x.mean(0)) * 1e3, np.exp((x - w).mean(0)), (x < w - 1e-9).sum(0)
                row += " | " + "  ".join(f"{e[j]:7.2f} {r[j]:.3f} ({c[j]:2}) {g[j]:5.0f}%" for j in (0, 1))
            print(row, len(x))
        if "values" in d: print("Values only, tcq:", {b: round(1e3 * math.exp(np.mean(np.log(list(d["values"][b].values())))), 2) for b in d["values"]})
if __name__ == "__main__":
    if "table" in sys.argv: table()
    elif "check" in sys.argv:
        f = Fold(1, 0); f.u = f.u[:, :60]
        a, b = enc(f, 2), encode(f.u, f.W, 2); assert np.allclose(a, b)
        A = ridged(f.W); r = lambda y, S=A: float(np.einsum("hni,hij,hnj->", y - f.u, S, y - f.u))
        lib_all = {n: (r(enc(f, 2, **k)) / r(a), r(enc(f, 2, **k), np.eye(D)[None].repeat(8, 0)) / r(a, np.eye(D)[None].repeat(8, 0))) for n, k in V.items()}
        for n, x in lib_all.items(): print(f"{n:18} W error {x[0]:.3f}  plain error {x[1]:.3f}  (tcqw = 1)")
        assert np.allclose(enc(f, 2, kind="blockw", B=128), a)  # one block = the full search
        t = trellis.compact(torch.from_numpy(f.u.astype(np.float32))[None], 2, 4, None)[0].numpy(); assert np.allclose(enc(f, 2, kind="none", refit_full=False), t)
        print("self-check passed")
    else:
        for fold in (1, 0):
            o = f"ctl{fold}.json"
            sweep.main(o, fold, 1, V, enc)
            d = json.loads((HERE / o).read_text()); d["values"] = {}
            for b in (2, 3): d["values"][str(b)] = {str(i): (lambda f: f.err(v=getattr(f, f"v{b}")))(Fold(fold, i)) for i in range(28)}
            (HERE / o).write_text(json.dumps(d))
