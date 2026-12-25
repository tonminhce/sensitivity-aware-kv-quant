#!/usr/bin/env python3
"""EXPLORATORY, control for ex24: does the best Key map depend on the encoder? Runs like published_arms.py (same options).

Values are the same in every arm (tdiag map, plain trellis, as in tcqw), so only the Keys differ:
  map      tdiag: one scale per channel;  wush: C^-1 # H, the best map for rounding;  white: the white map of white_k
  code     r_ rounding (mid, best of the clips);  p_ trellis without weight (tcq);  q_ trellis in the Query metric (tcqw)
  r_bits   rounding with UNEQUAL bits: eigenbasis of C^1/2 H C^1/2 after whitening, whole bits per element by greedy
           allocation on calibration moments, one scale per vector chosen by the weighted error. Same bytes.
  q_bits   the same allocation with our 16-state trellis (1 to 7 bits) in the Query metric, which is diagonal in this basis:
           the strongest classical rival of white map + weighted search
Existing arms close the grid: tcq = p_tdiag, tcqw = q_tdiag, white_k = q_white.
    python control_arm.py --selftest"""
import functools
import sys
from pathlib import Path

import numpy as np
import torch

import published_arms as pa

P, A, ex, es, trellis = pa.P, pa.A, pa.ex, pa.es, pa.trellis
NEW = {"r_tdiag": ("tdiag", "mid", "tcq"), "r_wush": ("wush1", "mid", "tcq"), "r_white": ("white1", "mid", "tcq"), "r_bits": ("bits", "bits", "tcq"), "q_bits": ("bits", "bits", "tcq"),
       "p_wush": ("wush1", "tcq", "tcq"), "p_white": ("white1", "tcq", "tcq"), "q_wush": ("wush1", "tcqw", "tcq")}  # fmt: skip
pa.OURS.update(NEW)
pa.ARMS.update(dict.fromkeys(NEW, ("ours", 128)))
TOP, PLAN, GAINS = 9, {}, torch.linspace(0.6, 1.8, 9)


def gaussian():
    "Best step and error of uniform codes with 2^b levels on N(0, 1), b = 0..TOP."
    z = torch.erfinv(torch.linspace(-1, 1, 20003, dtype=torch.float64)[1:-1]) * 2**0.5
    out = [(1.0, 1.0)]
    for b in range(1, TOP + 1):
        n, s = 2 ** (b - 1), torch.linspace(0.2, 1, 161, dtype=torch.float64)[:, None] * 10 / 2**b
        e = (((torch.clamp(torch.floor(z / s), -n, n - 1) + 0.5) * s - z) ** 2).mean(1)
        out.append((float(s[e.argmin()]), float(e.min())))
    return torch.tensor(out, dtype=torch.float64).T


STEP, ERROR = gaussian()


ONE, _levels = torch.from_numpy(np.load(Path(__file__).with_name("one_bit.npy"))), trellis.levels
MORE = {(4, 1): ONE}
if (f := Path(__file__).with_name("more_levels.npz")).exists():  # written by more_levels.py
    MORE.update({(4, int(k[1:])): torch.from_numpy(v) for k, v in np.load(f).items()})
trellis.levels = lambda m, b, device: MORE[m, b].to(device) if (m, b) in MORE else _levels(m, b, device)


@functools.cache
def coded_error():
    "Error of the trellis on N(0, 1) for 0, 1, 2, .. bits per element."
    z, out = torch.randn(2000, 128, generator=torch.Generator().manual_seed(0)), [1.0]
    for b in range(1, 6 if (4, 6) not in MORE else 8):
        at = trellis.best_path(z, [b] * 128, 4)
        out.append(float((trellis.levels(4, b, "cpu")[at] - z).square().mean()))
    return torch.tensor(out, dtype=torch.float64)


def allocate(importance, total, error):
    "Whole bits per element, [heads, d], that make sum(importance * error[b]) smallest."
    b, row = torch.zeros(importance.shape, dtype=torch.long), torch.arange(len(importance))
    drop = torch.cat([error[:-1] - error[1:], torch.zeros(1, dtype=torch.float64)])
    for _ in range(total):
        b[row, (importance * drop[b]).argmax(-1)] += 1
    return b


def bitcode(x, bits, i):
    t, inv, lam, var = P.maps["bits"][0][i]
    if (i, bits) not in PLAN:
        b = allocate((lam * var).cpu().double(), bits * x.shape[-1] + 24, ERROR)  # one-byte scale, so 24 more bits, as in compact
        PLAN[i, bits] = tuple(z.float().to(x.device)[:, None] for z in (b, STEP[b] * var.cpu().double().sqrt(), 2.0 ** (b - 1)))
    b, step, n = PLAN[i, bits]
    u = x @ t.transpose(-1, -2)
    rms = (u.pow(2) / var[:, None]).mean(-1, keepdim=True).sqrt().clamp_min(1e-9)
    best = err = None
    for g in GAINS.tolist():
        s = step * trellis.log8(rms * g)
        y = torch.where(b > 0, (torch.minimum(torch.maximum(torch.floor(u / s), -n), n - 1) + 0.5) * s, torch.zeros_like(u))
        e = (lam[:, None] * (y - u).pow(2)).sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best @ inv.transpose(-1, -2)


def bitpath(x, bits, i):
    t, inv, lam, var = P.maps["bits"][0][i]
    u, d = x @ t.transpose(-1, -2), x.shape[-1]
    if ("q", i, bits) not in PLAN:
        PLAN["q", i, bits] = allocate((lam * var).cpu().double(), bits * d + 20, coded_error())  # 8 bits scale, 4 bits start state
    out = torch.zeros_like(u)
    for h, b in enumerate(PLAN["q", i, bits]):
        on = b.nonzero()[:, 0].to(x.device)
        unit, w, v, widths = var[h, on].sqrt(), (lam * var)[h, on], u[0, h][:, on], b[b > 0].tolist()
        z = v / unit
        s = trellis.log8((z.square().mean(-1, keepdim=True)).sqrt().clamp_min(1e-9))
        at = trellis.best_path_weighted((z / s)[None], widths, 4, torch.diag(w.sqrt())[None])
        y = torch.empty_like(z)
        for k in set(widths):
            pick = torch.tensor([j for j, c in enumerate(widths) if c == k], device=x.device)
            y[:, pick] = trellis.levels(4, k, x.device)[at[:, pick]]
        num, den = (y * z * w).sum(-1, keepdim=True), (y * y * w).sum(-1, keepdim=True)
        out[0, h][:, on] = y * trellis.log8((num / den).clamp_min(1e-9)) * unit
    return out @ inv.transpose(-1, -2)


def basis(m, h, gamma=3e-3):
    "U' C^-1/2, its inverse, the weight and the variance of every element; U L U' = C^1/2 H C^1/2."
    c, h = ex.shrink(m, gamma), ex.shrink(h, gamma)
    e, v = torch.linalg.eigh(c)
    power = lambda p: (v * e.pow(p)[:, None]) @ v.transpose(-1, -2)  # noqa: E731
    lam, u = torch.linalg.eigh(power(0.5) @ h @ power(0.5))
    t = u.transpose(-1, -2) @ power(-0.5)
    return t, torch.linalg.inv(t), lam, torch.einsum("hij,hjk,hik->hi", t, m, t)


_fit, _ours = pa.fit_maps, pa.ours


def fit_maps(model, cfg, stats, n, device):
    _fit(model, cfg, stats, n, device)
    PLAN.clear()
    P.maps.update(wush1=(P.maps["wush_pos"][0], P.maps["tdiag"][1]), white1=(P.maps["white_k"][0], P.maps["tdiag"][1]), bits=({}, P.maps["tdiag"][1]))
    A.weight["wush1"] = A.weight["wush_pos"]
    for i in stats:
        cos, sin = (x.double() for x in ex.S.rotary(i, torch.arange(n), "cpu"))
        q, k = (es.average(P.raw[i][c], cos, sin) for c in "qk")
        P.maps["bits"][0][i] = tuple(x.float().to(device) for x in basis(k, q))


def ours(name, x, bits, side, i):
    code = {"r_bits": bitcode, "q_bits": bitpath}.get(name) if side == 0 else None
    return code(x, bits, i) if code else _ours(name, x, bits, side, i)


pa.fit_maps, pa.ours = fit_maps, ours


def selftest():
    "Known C and H: the bit allocation must beat every map with equal bits under rounding, and the order of the maps must be that of the theory."
    torch.manual_seed(0)
    d, N = 128, 4000
    q = lambda: torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0]  # noqa: E731
    a, b = q(), q()
    C, H = (a * torch.logspace(0, -2, d, dtype=torch.float64)) @ a.T, (b * torch.logspace(0, -2, d, dtype=torch.float64)) @ b.T
    x = (torch.randn(N, d, dtype=torch.float64) @ torch.linalg.cholesky(C).T).float()[None, None]
    err = lambda y: float(torch.einsum("...i,ij,...j", (y - x).double()[0, 0], H, (y - x).double()[0, 0]).mean())  # noqa: E731
    balanced = pa.wush(C[None], H[None])
    P.maps.update(tdiag=({0: (torch.eye(d)[None],) * 2},) * 2, wush1=({0: tuple(z.float() for z in balanced)}, {}), bits=({0: tuple(z.float() for z in basis(C[None], H[None]))}, {}))
    P.maps["white1"] = ({0: tuple(z.float() for z in pa.white(C[None], H[None], 0.05)[:2])}, {})
    for bits in (2, 3):
        e = {n: err(ours(n, x, bits, 0, 0)) for n in ("r_tdiag", "r_wush", "r_white", "r_bits")}
        print(bits, {n: round(v / e["r_tdiag"], 3) for n, v in e.items()})
        assert e["r_bits"] < e["r_wush"] < min(e["r_tdiag"], e["r_white"])
        assert int(PLAN[0, bits][0].sum()) == bits * d + 24
    q2 = err(ours("q_bits", x, 2, 0, 0))
    print("trellis error per bits", [round(float(v), 4) for v in coded_error()], "q_bits / r_bits at 2 bits", round(q2 / err(ours("r_bits", x, 2, 0, 0)), 3))
    assert int(PLAN["q", 0, 2].sum()) == 2 * d + 20 and err(ours("r_bits", x, 7, 0, 0)) < 1e-3 * err(torch.zeros_like(x))
    print("bits per element at 2 bits:", torch.bincount(PLAN[0, 2][0].long().flatten()).tolist())


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else pa.main()
