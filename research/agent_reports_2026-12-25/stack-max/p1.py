"""SealKV block, both folds, 28 layers. Total bits per value: b + 0.40625 for seal and the arms marked eq."""
from lib import *
S0 = {"map": "rot", "blk": 16, "w": 0, "fmt": "seal"}; SW = {**S0, "w": 1}; T0 = {"w": 0}
E1, E2 = .15625, .28125
def jobs(b):
    e, f = b + E1, b + E2
    J = [("tcqw", {}, b, T0, b), ("seal", S0, b, S0, b), ("sealW K", SW, b, S0, b), ("sealW KV", SW, b, SW, b), ("sealW K stretch", {**SW, "a": 1.0}, b, S0, b),
         ("tcqw eq", {}, e, T0, e), ("tcqw eq, V W", {}, e, {}, e), ("rot tcq eq", {"map": "rot", "w": 0}, e, {"map": "rot", "w": 0}, e),
         ("tdiag blk KV", {"blk": 16}, b, {"blk": 16, "w": 0}, b), ("tdiag blk K", {"blk": 16}, b, T0, b), ("tcqw +.28", {}, f, T0, f)]
    out = {n: (k, kb, v, vb) for n, k, kb, v, vb in J}
    for n in list(out):
        k, kb, v, vb = out[n]; out[n + " |K"] = (k, kb, None, 0); out[n + " |V"] = (None, 0, v, vb)
    return out
if __name__ == "__main__":
    t0 = time.time()
    for l in range(28):
        for T in ("tune1", "tune0"):
            for b in (2, 3):
                j = jobs(b); need(T, list(j.values()), (l,)); need(T, [j[n] for n in ("seal", "sealW K", "tcqw eq", "tcqw")], (l,), win=True)
        print(l, round(time.time() - t0), flush=True)
