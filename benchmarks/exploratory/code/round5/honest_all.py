"""KL of the same arms under two consistent ways to fill the cache, next to the mixed one of split_arm.py.

mixed    Keys and Values of the pass with codes, shared code z of the exact pass (what ex20, ex26 and ex27 measured)
prefill  everything in the cache (Keys, Values, z) comes from the exact pass, only the reading token carries errors: exact prefill, then one new token
own      everything, z included, comes from the pass with codes (rounds until z agrees with the pass that reads it): a text that is all decoded
    python honest.py out.json texts arm [arm ...]"""
import json, os, sys, time
from pathlib import Path
import torch
import split_arm as s
pa, L, ex = s.pa, s.L, s.pa.ex
cheap = __import__("cheap_arm") if os.environ.get("BAND") else None  # shared Value code with cheap reads
k = __import__("key_arm") if os.environ.get("KEYS") else None  # adds the shared code for the Keys
C = {"exact": {}, "use": False, "z": None}; ROUNDS = 4
inner, coded = pa.attention, pa.quantized
def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    i = module.layer_idx
    if pa.P.arm:
        if L.B: z = ((value[0] - L.mv[i]) * L.w[i]).transpose(0, 1).flatten(1) @ L.B[i]; C["v"] = z if i == 0 else C["v"] + z  # noqa: E701,E702
        if L.B and k:
            if i == 0: C["k"] = torch.zeros(len(z), k.N, k.R, device=z.device)  # noqa: E701
            C["k"][:, k.block(i)] += k.frame(key, i) @ k.K.V[i]
        if L.B and i == len(L.B) - 1: C["z"] = torch.cat([C["v"], C["k"].flatten(1)], 1) if k else C["v"]  # noqa: E701
    elif pa.P.phase is None and L.mode is None and C["keep"]: C["exact"][i] = key.half(), value.half()  # noqa: E701
    return inner(module, query, key, value, mask, scaling)
def quantized(name, x, bits, side, i, pos, query):
    return coded(name, C["exact"][i][side][:, :, -x.shape[2]:].float() if C["use"] else x, bits, side, i, pos, query)
pa.attention, pa.quantized, pa.ex.attention, C["keep"] = attention, quantized, attention, False
def main():
    out, count, names = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]; key = "qwen3-1.7b"; n = 2048; L.text = s.text(key)
    dev = json.loads(ex.DEV.read_text()); ids = {k: [a["by_model"][key]["token_ids"] for a in dev[k]] for k in ("calibration", "tune", "validation")}
    model, cfg = ex.load(key, "mps"); pa.watch(model); joined = sum(ids["calibration"] + ids["tune"], []); rows = json.loads(out.read_text()) if out.exists() else {}
    s.GRID = {r: "" for r in sorted({s.ARMS[a][0] for a in names if a in s.ARMS})}
    with torch.no_grad():
        stats = pa.statistics(model, [w for w in (joined[a : a + pa.FIT] for a in range(0, len(joined), pa.FIT)) if len(w) > pa.BLOCK], "mps"); pa.fit_maps(model, cfg, stats, n, "mps"); print("fitted", flush=True)
        for m, text in enumerate(pa.texts(ids["validation"], n, count)):
            row = rows.setdefault(str(m), {}); t0 = time.time(); C["keep"] = True; ref = pa.states(model, text, "mps"); C["keep"] = False; exact = L.z
            kl = lambda arm: round(1e3 * float(pa.losses(model, text, ref, pa.states(model, text, "mps", arm))[0].mean()), 2)  # noqa: E731
            for a in names:
                if a in row: continue  # noqa: E701
                arm = (a, "s1n1", 2); L.z = exact; r = {"mixed": kl(arm)}; first = C["z"]; C["use"] = True; r["prefill"] = kl(arm); C["use"] = False; r["own"] = []
                if a in s.ARMS and s.ARMS[a][0]:
                    L.z = first
                    for _ in range(ROUNDS): r["own"].append(kl(arm)); gap = float((C["z"] - L.z).norm() / (C["z"] - exact).norm()); L.z = C["z"]  # noqa: E702
                    r["gap"] = round(gap, 3)
                L.z = exact; row[a] = r; out.write_text(json.dumps(rows)); print(m, a, r, flush=True)  # noqa: E702
            if cheap and cheap.READ: print(f"shared numbers read at {1 - cheap.Z.seen[0] / max(cheap.Z.seen[1], 1):.3f} of the cached tokens")
            print(f"text {m} {time.time() - t0:.0f}s", flush=True)
main()
