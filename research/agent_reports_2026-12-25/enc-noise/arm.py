"""The full encoder (`KVall`) as two functions for the end-to-end runner. CPU, C encoder (vit.so); geometry of Qwen3 (8 KV heads, 2 Query heads each, 128).

    state = fit(maps, wo, texts, bits, own)      # maps: namespace mk, ik, mv, iv, root (tdiag, root = published_arms.root); texts: fitting (q, k, v), as in realdata
    k_hat, v_hat = apply(state, q, k, v)         # vectors as the decoder reads them; first token exact; bytes and decoder of `tcqw`
own = True: each Query reads the codes of its own token (yardstick s1w0); False: the newest token is exact for its own Query.
`apply` uses the exact Keys and Values of all earlier tokens (free in prefill and in teacher forcing). For token-by-token decoding limit the memory, see run4.py.
Self-check: python arm.py  (needs run3_tune1.json)"""
from run3 import *
class Raw(Text):
    def __init__(s, lay, q, k, v):
        s.q, s.k, s.v, s.p, s.lay, s.n = q, k, v, rows(q, k), lay, k.shape[1]
        s.uk, s.uv = k @ lay.m.mk.transpose(-1, -2), v @ lay.m.mv.transpose(-1, -2); s.vt = v[:, None] @ lay.root; s.ot = s.p @ s.vt; s.ref = out(s.p, v, lay.o)
class Net(Lay):
    def __init__(s, m, o):
        s.m, s.o = m, o; W = o.view(2048, 8, 2, 128).permute(1, 2, 0, 3); G = W.transpose(-1, -2) @ W; iv = m.iv[:, None]; s.Wv = W @ iv
        s.g = (iv.transpose(-1, -2) @ G @ iv).diagonal(dim1=-2, dim2=-1).mean(-1); s.root = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(128))
def fit(m, o, texts, bits, own):
    lay = Net(m, o); T = [Raw(lay, *t) for t in texts]; prof = fitV(lay, T, None); _, f0 = headmetric(lay, T, False); G, _ = headmetric(lay, T, own); a, b, _ = roots(G); b = dense(b)
    bk, _ = regress(lay, T, prof, "K"); fk = f0K(T); kq = [feed(t.uk, bits, R=m.root) for t in T]; bz = fitz(lay, T, kq, prof, bits); last = max(range(len(T)), key=lambda j: (T[j].n, j)); t = T[last]
    sg = lambda y, u: ((y - u)[:, 1:].square().sum((1, 2)) / u[:, 1:].square().sum((1, 2))).sqrt(); sv, sk = sg(feed(t.uv, bits), t.uv), sg(kq[last], t.uk); rd = "all" if own else "own"
    best = lambda fn: min((0.5, 1.0, 2.0, 4.0), key=lambda c: fn(c)[rd])
    q, c = planV(t, rows(t.q, kq[last] @ m.ik.transpose(-1, -2)), bz, prof, own, f0); cv = best(lambda z: t.score(kq[last], feed(t.uv, bits, q, c, z * sv, a, b)))
    q, c = planK(t, bk, prof, own, fk); ck = best(lambda z: t.score(feed(t.uk, bits, q, c, z * sk, m.root), None))
    return NS(lay=lay, bits=bits, own=own, prof=prof, f0=f0, fk=fk, bk=bk, bz=bz, capk=ck * sk, capv=cv * sv, R=a, B=b)
def apply(s, q, k, v):
    t = Raw(s.lay, q, k, v); m = s.lay.m; uk = feed(t.uk, s.bits, *planK(t, s.bk, s.prof, s.own, s.fk), s.capk, m.root); kh = uk @ m.ik.transpose(-1, -2)
    uv = feed(t.uv, s.bits, *planV(t, rows(q, kh), s.bz, s.prof, s.own, s.f0), s.capv, s.R, s.B); vh = uv @ m.iv.transpose(-1, -2); kh[:, 0], vh[:, 0] = k[:, 0], v[:, 0]
    return kh, vh
if __name__ == "__main__":
    want = json.loads((HERE / "run3_tune1.json").read_text())
    for i in (5, 22):
        for own, rd in ((True, "all"), (False, "own")):
            t0 = time.time(); st = fit(maps("tune1", i), wo(i), [tensors(n, i) for n in FOLDS["tune1"][:3]], 2, own); t1 = time.time(); q, k, v = tensors("tune1", i); kh, vh = apply(st, q, k, v); t2 = time.time()
            got = Raw(st.lay, q, k, v).score(kh @ st.lay.m.mk.transpose(-1, -2), vh @ st.lay.m.mv.transpose(-1, -2))[rd]; print(i, rd, got, want[str(i)][f"KVall@2_{rd}"], "fit %.1fs apply %.2fs" % (t1 - t0, t2 - t1)); assert abs(got / want[str(i)][f"KVall@2_{rd}"] - 1) < 1e-2
