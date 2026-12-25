from vcodes_heads import *
def part(b, h, A, Ah, v):                                                      # output error of one head from its attention error
    d = ((Ah - A)[2 * h:2 * h + 2] @ v[h]); return torch.einsum("ogc,gtc->to", b.o[:, h], d).pow(2)
def keys_heads(b, bits, floor=.25):
    "tcqw Keys with a budget per head: the error that each head causes in the fitting texts at equal bits decides"
    y = b.k.clone(); D = torch.zeros(8)
    for (q, k, v), kh in zip(b.fit, fitkeys(b, bits)):
        A, Ah = attn(q, k), attn(q, kh); t0 = min(64, k.shape[1] // 2); n = b_out(b, A, v)[t0:].pow(2).sum()
        D += torch.stack([part(b, h, A, Ah, v)[t0:].sum() for h in range(8)]) / n * (k.shape[1] - t0)
    lam = (D / D.mean()).clamp(min=floor); al = allot(torch.repeat_interleave(lam, 128).tolist(), 8 * (128 * bits + 20))
    m, inv = pa.P.maps["tdiag"][0][b.i]; root = pa.root("tdiag", b.i)
    for h in range(8):
        n = sum(al[128 * h:128 * h + 128]); w = [n // 128] * (128 - n % 128) + [n // 128 + 1] * (n % 128)
        u = b.k[h, 1:] @ m[h].T if m.dim() == 3 else b.k[h, 1:] @ m.T; s = tr.log8(rms(u)); at = tr.best_path_weighted((u / s)[None], w, 4, root[h:h + 1])
        c = torch.cat([tr.levels(4, x, CPU)[at[:, j:j + 1]] for j, x in enumerate(w)], 1); a, z = c @ root[h].T, u @ root[h].T
        y[h, 1:] = (c * tr.log8(((a * z).sum(1) / a.pow(2).sum(1)).clamp(min=1e-20))[:, None]) @ (inv[h] if inv.dim() == 3 else inv).T
    return y, [round(sum(al[128 * h:128 * h + 128]) / 128, 2) for h in range(8)]
def b_out(b, A, v): return (A @ v.repeat_interleave(2, 0)).transpose(0, 1).reshape(v.shape[1], -1) @ b.wo.T
H = (64, "own", 2e-2, 1.0, "imp", .25)
ARMS = {"eig": ("", "eig"), "flat heads": ("", "flat", *H), "eig heads": ("", "eig", *H), "key flat": ("key", "flat"), "key eig": ("key", "eig"), "key eig heads": ("key", "eig", *H)}
if __name__ == "__main__":
    OUT = HERE / "main2.json"; D = json.loads(OUT.read_text()) if OUT.exists() else {}
    B = json.loads((HERE / "budget.json").read_text())
    for fold in (0, 1):
        for i in ORDER:
            key = f"{fold}_{i}"
            if key in D: continue
            t0 = time.time(); b = Bench(i, fold); r = {}
            for w in (2, 3):
                kh, r[f"key bits {w}"] = keys_heads(b, w); r[f"K heads K{w}"] = float((b.out(attn(b.q, kh), b.v) - b.ref).pow(2).sum() / b.n)
                for name, a in ARMS.items():
                    v = values(b, w, *a); r[f"{name} V{w}"] = b.err(v)
                    r[f"{name} KV{w}"] = b.err(v, w)
                    if name in ("flat heads", "eig heads"): v[:, 0] = b.v[:, 0]; r[f"{name} + K heads KV{w}"] = float((b.out(attn(b.q, kh), v) - b.ref).pow(2).sum() / b.n)
            D[key] = r; save(OUT, D); print(key, f"{time.time()-t0:.0f}s", {k: round(x / B[key][k.split()[-1]], 3) for k, x in r.items() if "bits" not in k and k[-1] == "2"}, r["key bits 2"], flush=True)
