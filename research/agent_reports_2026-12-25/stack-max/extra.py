from final import *
def extra_jobs(b):
    J = {"lean one map": ({**KL, "one": 1}, b, {**VL, "one": 1}, b), "best one map": ({**KB, "one": 1}, b, {**VB, "one": 1}, b)}
    for p in ("16", "32"): J["lean one map N=" + p] = ({**KL, "one": 1, "pred": "s" + p}, b, {**VL, "one": 1, "pred": "s" + p}, b)
    J["best N=16"] = ({**KB, "pred": "f16"}, b, {**VB, "pred": "f16"}, b)
    J["prev scalar only"] = ({"pred": "s32", "one": 1}, b, {"w": 0, "pred": "s32", "one": 1}, b)
    if b == 3:
        for m in (2.5, 3, 3.5):
            for n in ("best", "lean"): J[f"{n} V-K=.75 mean {m}"] = (R[n][0], m - .375, R[n][1], m + .375)
        J["tcqw V-K=.25 mean 3"] = ({}, 2.875, {"w": 0}, 3.125)
    return J
if __name__ == "__main__":
    for b in (3, 2):
        for T in ("tune1", "tune0"): need(T, list(extra_jobs(b).values())); print(b, T, flush=True)
