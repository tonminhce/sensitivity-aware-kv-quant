import ctypes, json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; DATA = HERE.parent / "realdata"
C = ctypes.CDLL(str(HERE / "tw.so")); f32 = np.ctypeslib.ndpointer(np.float32, flags="C"); i32 = np.ctypeslib.ndpointer(np.int32, flags="C")
C.encode.argtypes = [ctypes.c_int, f32, f32, i32, ctypes.c_float, ctypes.c_int, ctypes.c_int, f32, f32, f32]
import trellis
TAB = {b: trellis.levels(4, b, "cpu").numpy().astype(np.float32).ravel() for b in (2, 3, 4, 5)}
FREQ = 1e6 ** (-np.arange(64) / 64)
SW = np.r_[64:128, 0:64]
def rot(pos):
    "a, b with R x = a*x + b*x[SW]"
    c, s = np.cos(np.outer(pos, FREQ)), np.sin(np.outer(pos, FREQ))
    return np.concatenate([c, c], -1).astype(np.float32), np.concatenate([-s, s], -1).astype(np.float32)
def spin(x, pos, back=False):
    a, b = rot(pos); return a * x + (-b if back else b) * x[..., SW]
def conj(W, p):
    "R_p W R_p' for [.., d, d]"
    a, b = (z[0] for z in rot(np.array([p])))
    W = a[:, None] * W + b[:, None] * W[..., SW, :]
    return a * W + b * W[..., :, SW]
def encode(x, W, idx, bits, lam=0.1):
    x = np.ascontiguousarray(x, np.float32); y = np.empty_like(x)
    C.encode(len(x), x, np.ascontiguousarray(W, np.float32), np.ascontiguousarray(idx, np.int32), lam, bits, 20, TAB[bits], TAB[bits + 1], y); return y
def load(name, i): return [np.load(DATA / f"{name}_L{i:02d}_{c}.npy").astype(np.float32) for c in "qkv"]
def softmax(q, k, rows=slice(None)):
    T = k.shape[1]; s = q[:, rows] @ k.repeat(2, 0).transpose(0, 2, 1) / math.sqrt(128)
    t = np.arange(T); s[:, t[rows, None] < t] = -np.inf; s -= s.max(-1, keepdims=True); s = np.exp(s); return s / s.sum(-1, keepdims=True)
class L:
    def __init__(self, fold, i):
        self.i, self.fold = i, fold; names = ["calibration0", "calibration1"] + (["tune1", "tune0"] if fold else ["tune0", "tune1"])
        self.fit, (self.q, self.k, self.v) = [load(n, i) for n in names[:3]], load(names[3], i)
        self.p = dict(np.load(HERE / f"prep{fold}_{i:02d}.npz")); self.wo = np.load(DATA / f"L{i:02d}_wo.npy").astype(np.float32)
        self.G = np.stack([self.wo[:, h * 128:(h + 1) * 128].T @ self.wo[:, h * 128:(h + 1) * 128] for h in range(16)])
        self.ref = self.out(self.k, self.v); self.norm = float((self.ref ** 2).sum())
    def out(self, k, v):
        o = softmax(self.q, k, slice(256, None)) @ v.repeat(2, 0); return o.transpose(1, 0, 2).reshape(-1, 2048) @ self.wo.T
    def err(self, k, v=None): return float(((self.out(k, self.v if v is None else v) - self.ref) ** 2).sum()) / self.norm
    def errx(self, k, v=None):
        "the newest token is read exact: it is still in the registers when its Query runs, no stored byte"
        v = self.v if v is None else v; T = k.shape[1]; t = np.arange(256, T); s = self.q[:, 256:] @ k.repeat(2, 0).transpose(0, 2, 1)
        s[:, t - 256, t] = (self.q[:, 256:] * self.k.repeat(2, 0)[:, 256:]).sum(-1); s /= math.sqrt(128); s[:, t[:, None] < np.arange(T)] = -np.inf
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True); o = s @ v.repeat(2, 0) + s[:, t - 256, t][..., None] * (self.v - v).repeat(2, 0)[:, 256:]
        return float(((o.transpose(1, 0, 2).reshape(-1, 2048) @ self.wo.T - self.ref) ** 2).sum()) / self.norm
    def vq(self, b): return np.concatenate([self.v[:, :1], self.p[f"v{b}"]], 1)
    def weights(self, q, k, v, kind):
        "[16, T, T] weight of query t (row) for Key s; s = 0 is exact and gets 0."
        a = softmax(q, k)
        if kind == "u": w = np.tril(np.ones(a.shape[1:], np.float32))[None].repeat(16, 0)
        elif kind == "a": w = a
        elif kind == "f": w = a * (1 - a)
        else:
            vv = v.repeat(2, 0); o = a @ vv; vG = vv @ self.G
            d2 = (vG * vv).sum(-1)[:, None] - 2 * o @ vG.transpose(0, 2, 1) + ((o @ self.G) * o).sum(-1)[..., None]
            w = a * a * np.maximum(d2, 0)
        w[..., 0] = 0; return w
    def rel(self, q, w, tmax=None):
        "sum over t, s of w_ts (R_s' q_t)(R_s' q_t)' per KV head."
        T = q.shape[1]; a, b = rot(np.arange(T)); H = np.zeros((8, 128, 128), np.float32)
        for h in range(16):
            for t in range(1, T):
                r = np.sqrt(w[h, t, 1:t + 1, None]) * (a[1:t + 1] * q[h, t] - b[1:t + 1] * q[h, t, SW]); H[h // 2] += r.T @ r
        return H
    def keys(self, Wof, bits, lam=0.1, group=1):
        "Wof(h, s) -> weight in the space of the Keys; encodes positions 1..T-1."
        T = self.k.shape[1]; out = {b: self.k.copy() for b in bits}; s = np.arange(1, T)
        for h in range(8):
            u, inv = self.k[h, 1:] @ self.p["mk"][h].T, self.p["ik"][h]
            for c in range(0, len(s), 64):
                part = s[c:c + 64]; W = np.stack([inv.T @ Wof(h, p) @ inv for p in part[::group]])
                for b in bits: out[b][h, part] = encode(u[c:c + 64], W, np.arange(len(part)) // group, b, lam) @ inv.T
        return out
    def static(self, W, bits, lam=0.1):
        out = {b: self.k.copy() for b in bits}
        for h in range(8):
            for b in bits: out[b][h, 1:] = encode(self.k[h, 1:] @ self.p["mk"][h].T, W[h:h + 1], np.zeros(self.k.shape[1] - 1), b, lam) @ self.p["ik"][h].T
        return out
SIDES = ("K", "KV")
def fmt(rows, names, base, bits=(2, 3)):
    for n in names:
        s = f"  {n:22}"
        for b in bits:
            for side in SIDES:
                x, y = (np.log([r[f"{m}_{b}_{side}"] for r in rows if f"{n}_{b}_{side}" in r and f"{base}_{b}_{side}" in r]) for m in (n, base))
                s += f" | {b}{side:2} {1e3 * math.exp(x.mean()):7.2f} {math.exp((x - y).mean()):.3f} ({int((x < y).sum()):2}/{len(x)})"
        print(s)
def vweighted(l, bits):
    out = {}
    m, inv = l.p["mv"], l.p["iv"]
    for b in bits:
        y = l.v.copy()
        for h in range(8):
            W = inv[h].T @ (l.G[2 * h] + l.G[2 * h + 1]) @ inv[h]; y[h, 1:] = encode(l.v[h, 1:] @ m[h].T, W[None], np.zeros(l.v.shape[1] - 1), b) @ inv[h].T
        out[b] = y
    return out
