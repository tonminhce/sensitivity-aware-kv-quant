"""Final recipes, 28 layers, both folds: splits of bits, leave-one-out, extras. Bits b mean b + 0.25 stored per value in every arm."""
from lib import *
KB = {"mean": "pre", "pred": "f32", "map": "gtd", "lam": .01, "src": "npz"}; VB = {"w": 1, "pred": "f32", "map": "gtd", "lam": .03, "src": "npz"}
KL = {**KB, "mean": "pre8", "pred": "s16", "a": 1.0}; VL = {**VB, "pred": "s32"}
no = lambda o, *ks: {k: v for k, v in o.items() if k not in ks}
R = {"tcqw": ({}, {"w": 0}), "best": (KB, VB), "lean": (KL, VL)}
def main_jobs():
    J = {}
    for n, (k, v) in R.items():
        for a in (2, 3, 4):
            J[n, a, 0], J[n, 0, a] = (k, a, None, 0), (None, 0, v, a)
            for b in (2, 3, 4): J[n, a, b] = (k, a, v, b)
    return J
def loo_jobs(b):
    J = {}
    for n in ("best", "lean"):
        k, v = R[n]; g = ("map", "src", "lam"); w = lambda o: no(o, *g)
        for t, kk, vv in (("full", k, v), ("K -prev", no(k, "pred"), v), ("K -gtd", w(k), v), ("K -mean", no(k, "mean"), v), ("K scale flipped", no(k, "a") if "a" in k else {**k, "a": 1.0}, v),
                          ("V -prev", k, no(v, "pred")), ("V -gtd", k, w(v)), ("V plain search", k, {**v, "w": 0}), ("tok0 8 bits K", {**k, "tok0": 1}, v), ("tok0 8 bits V", k, {**v, "tok0": 1}), ("tok0 8 bits", {**k, "tok0": 1}, {**v, "tok0": 1})):
            J[f"{n} {t}"] = (kk, b, vv, b)
    v = no(VB, "pred"); J["tcqw tok0 8 bits"] = ({"tok0": 1}, b, {"w": 0, "tok0": 1}, b)
    J["no chain: gtd, mean pre"] = (no(KB, "pred"), b, v, b); J["no chain: gtd, mean pre8"] = (no(KL, "pred", "a"), b, v, b); J["no chain: gtd, mean post"] = ({**no(KB, "pred"), "mean": "post"}, b, v, b)
    if b > 2: J["no chain: gtd, block mean"] = ({**no(KB, "pred", "mean"), "blk": 16}, b - .28125, v, b)
    return J
def long_jobs(b):
    return {"tcqw 32K": ({"src": "long"}, b, None, 0), "tcqw 512": ({}, b, None, 0), "lean 32K": ({**KL, "src": "long"}, b, None, 0), "lean 512": (KL, b, None, 0),
            "prev s16 32K": ({"pred": "s16", "src": "long"}, b, None, 0), "prev s16 512": ({"pred": "s16"}, b, None, 0)}
if __name__ == "__main__":
    t0 = time.time()
    for T in ("tune1", "tune0"):
        need(T, list(main_jobs().values())); print("main", T, round(time.time() - t0), flush=True)
    for b in (3, 2):
        for T in ("tune1", "tune0"):
            need(T, list(loo_jobs(b).values())); print("loo", b, T, round(time.time() - t0), flush=True)
    for T in ("tune1", "tune0"): need(T, list(long_jobs(3).values())); print("long", T, round(time.time() - t0), flush=True)
