"""Q3, final table: a window of the last W tokens at b bits, every older token at B bits, first token exact, against a uniform width of the same
mean bits (geometric interpolation between whole widths). Shares of the 3-bit output error measured by tail.py: new 0.02445, old 0.00334 at 320
old tokens; the old part grows like (old tokens)^g. Within the window: by lag from profile.npz. EXTRAPOLATION beyond about 1000 tokens."""
import numpy as np
z = np.load("profile.npz"); t = (z["age_shape"].mean(0) + z["age_value"].mean(0))[2]; L = [0,1,2,4,8,16,32,64]
near = np.concatenate([np.full(b - a, x / (b - a)) for a, b, x in zip(L, L[1:], t)]); near *= .02445 / near.sum()
print(f"share of the error that comes from the last 1/4/16/64 tokens (512-token texts): " + " ".join(f"{near[:k].sum()/(.02445+.00334):.2f}" for k in (1, 4, 16, 64)))
print(f"{'tokens':>7} {'g':>5} | {'old share':>9} | best window and its bits, extra bits d, error ratio at equal bytes, bits saved:  B = 2, 3, 4 | W=64 at 8 bits, B = 3")
for n in (512, 1024, 4096, 32768):
    for g in (0.09, 0.23, 0.5, 1.0):
        old = .00334 * ((n - 64) / 320) ** g; tot = near.sum() + old; row = []
        def r(W, b, B):
            d = W * (b - B) / n; e = near[:W].sum() * 4. ** (B - b) + near[W:].sum() + old
            if W > 64: e -= old * (W - 64) / (n - 64) * (1 - 4. ** (B - b))
            return e / tot * 4 ** d, d
        for B in (2, 3, 4):
            (x, d), W, b = min(((r(W, b, B)), W, b) for W in (4, 8, 16, 32, 64, 128, 256) for b in range(B, 9))
            row.append(f"W{W}@{b} +{d:.2f} {x:.2f} {-np.log(x)/2/np.log(2):.2f}")
        x, d = r(64, 8, 3); print(f"{n:7} {g:5.2f} | {old/tot:9.2f} | " + " ; ".join(row) + f" | +{d:.3f} {x:.2f}")
print("guard: share s of the old tokens at B + 2 bits catches a share c of the later old damage; net change of the OLD error at equal bytes = (1 - 15/16 c) 4^(2 s)")
for name, s, c in (("past attention", .047, .16), ("past attention", .094, .24), ("past attention", .203, .36), ("rare new id", .047, .07), ("rare new id", .203, .30), ("random", .047, .04), ("oracle", .047, .42), ("oracle", .094, .59)):
    print(f"  {name:16} s {s:.0%} c {c:.2f} -> {(1 - 15 / 16 * c) * 4 ** (2 * s):.2f}, extra bits if added on top {2 * s:.2f}")
