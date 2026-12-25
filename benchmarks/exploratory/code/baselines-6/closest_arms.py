#!/usr/bin/env python3
"""EXPLORATORY: KVBits without its training, SealKV and BellowsKV, rebuilt from the text of the papers, scored as in strong_arms.py.
None of this is the authors' code, and nobody here has read that code.

    python closest_arms.py OUT.json TEXTS REGIME[,REGIME] ARM:BITS [ARM:BITS ...]     # GPU; ARM may also be any arm of strong_arms.py or wmean
    python closest_check.py window|kvbits|kvbits_exact|cptc|seal|seal_exact|bellows|main                          # CPU, tiny random model

kvbits_untrained       KVBits 2612.40502 up to "Fast initialization" (sections 2.1, 2.2), WITHOUT the KL training of section 2.4, which the paper calls
                       necessary for free generation. One int4 code per token for all layers; BITS = KiB per token (2 in the paper: 4,096 numbers).
                       Every layer reads and writes 256 shared and 1,280 ring coordinates
kvbits_untrained_dense the same, every layer reads all 4,096 numbers: "Frozen W (dense 4k, MSE)" of table 4
sealc                  SealKV 2612.02036: signs, Hadamard, 4-bit mean of 16 tokens, tail-biting CPTC with L = 10, BF16 scales. BITS 2 or 4 (3 works too)
seal, sealw            our earlier imitation (stack-max/recipe_arm.py) with a 16-state trellis; sealw searches the Keys with a Query weight (not in the paper)
bellows2, bellows4     BellowsKV-Quant 2610.35023: one latent per 2 or 4 layers and side; BITS 2.5 = K3V2. Coded tokens include decode-time ones,
                       which the paper keeps exact
Regimes: s128r256 is SealKV's, s4r128 KVBits', s4r64 BellowsKV's (first a tokens and newest b tokens exact); s1n1 as before
"""

import functools, json, math, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch

import published_arms as pa
import latent_arm as la  # patches pa: mean Key and Value removed (arm wmean)

for _name in [n for n in la.ARMS if "lat" in n]:
    la.ARMS.pop(_name)
la.rel_arms.R.want = staticmethod(lambda: False)  # no weight per Key here, so its sums are not needed
import strong_arms as sa  # noqa: E402  after latent_arm: it keeps the functions it finds in pa

P, F, pq, flat, wide = pa.P, sa.F, pa.pq, sa.flat, sa.wide
KVB = {"kvbits_untrained": False, "kvbits_untrained_dense": True}  # every layer reads the whole code
for _name in KVB:
    pa.ARMS[_name], sa.JOINT[_name] = ("ours", 128), (True, True)  # JOINT: codes need all layers, so score() fills the cache in rounds
SEAL = ("seal", "sealw", "sealc")
for _name in SEAL:
    pa.ARMS[_name] = ("ours", 128)
BEL = {"bellows2": 2, "bellows4": 4}  # layers per latent
for _name in BEL:
    pa.ARMS[_name], sa.JOINT[_name] = ("ours", 128), (True, True)
WHISPER, SHRINK = 32, 0.95  # rank of the Key correction; share of the range kept when 4 layers share a latent
WINDOW, BLOCK = 10, 16  # SealKV: bits of the trellis window, tokens that share a mean
SPREAD, GLOBAL, BUCKET, TAU = 2 / 0.3352, 256, 128, 1e-3  # odd levels per unit normal: 16 even steps of 0.3352 (Max 1960); ridge


class C:
    raw = None  # Raw, the fitting tokens
    frame: dict = {}  # layer -> KVBits section 2.1
    code: dict = {}  # (name, KiB) -> E, D, columns
    levels = 16  # None: no rounding, for the check
    root: dict = {}  # layer -> see seal_root
    bel: dict = {}  # layers per latent -> [(layers, (down, up) of Keys, of Values)]
    rank = 1  # latent size / size of one layer's Keys; None: full, for the check


# --------------------------------------------------------------------------- fitting tokens
class Raw:
    "Exact Keys (RoPE undone) and Values of the fitting windows on disk, token 0 of every window left out: [tokens, heads * d], FP16."

    def __init__(self, folder):
        self.folder, self.pos, self.count = Path(folder), [], 0  # pos: positions of every window

    def add(self, cache):
        n = cache[0][0].shape[2]
        pos = torch.arange(n, device=cache[0][0].device)
        for i, pair in cache.items():
            for side, x in enumerate(pair):
                x = x.float() if side else pa.turn(x.float(), i, pos, back=True)
                with open(self.folder / f"{side}_{i}", "ab") as f:
                    f.write(flat(x)[1:].half().cpu().numpy().tobytes())
        self.pos.append(torch.arange(1, n))
        self.count += n - 1

    def parts(self, i, device):
        "Window by window: Keys, Values, positions."
        with open(self.folder / f"0_{i}", "rb") as k, open(self.folder / f"1_{i}", "rb") as v:
            size = k.seek(0, 2) // (2 * self.count)
            k.seek(0)
            for pos in self.pos:
                yield *(torch.from_numpy(np.fromfile(f, np.float16, len(pos) * size)).view(len(pos), size).to(device).float() for f in (k, v)), pos.to(device)


@torch.no_grad()
def collect(model, windows, folder, device):
    raw = Raw(folder)
    for ids in windows:
        F.keep = {}
        pa.states(model, ids, device)
        raw.add(F.keep)
    F.keep = None
    return raw


# --------------------------------------------------------------------------- KVBits
def root_of(a):
    "Symmetric square root and its inverse, eigenvalues at least 1e-4 of their mean (section 2.1)."
    e, u = torch.linalg.eigh(a.cpu().double())
    e = e.clamp(min=1e-4 * e.mean(-1, keepdim=True)).sqrt()
    return tuple(((u * s[:, None]) @ u.mT).float().to(a.device) for s in (e, 1 / e))


def fit_frame(i, raw, q2, wo, path):
    "q2: second moment of the Queries after RoPE; wo: W_O' W_O per Key head. Writes y of all fitting tokens to path."
    h, device = q2.shape[0], q2.device
    mean = sum(k.sum(0) for k, _, _ in raw.parts(i, device)) / raw.count
    f = C.frame[i] = {"mu": mean.view(h, 1, -1), "l": (root_of(q2), root_of(wo)), "w": [1.0, 1.0], "c": 0.0}
    ys = lambda: (normal(i, pa.turn(wide(k, h), i, pos), wide(v, h), pos) for k, v, pos in raw.parts(i, device))  # noqa: E731
    c = sum(y.sum(0) for y in ys()) / raw.count
    var = sum((y - c).pow(2).sum(0) for y in ys()) / raw.count
    f["w"] = [float(1 / x.mean().sqrt()) for x in var.chunk(2)]
    f["c"] = torch.cat([x * w for x, w in zip(c.chunk(2), f["w"])])
    with open(path, "wb") as file:
        for y in ys():
            file.write(y.half().cpu().numpy().tobytes())


def normal(i, k, v, pos):
    "Eq. 1, centred: Keys and Values of a layer as the cache holds them, [1, heads, tokens, d] -> [tokens, 2 * heads * d]."
    f = C.frame[i]
    k = (k - pa.turn(f["mu"].expand(-1, len(pos), -1)[None], i, pos)) @ f["l"][0][0]
    return torch.cat([flat(k) * f["w"][0], flat(v @ f["l"][1][0]) * f["w"][1]], 1) - f["c"]


def denormal(i, y, pos):
    f = C.frame[i]
    h = f["mu"].shape[0]
    k, v = (wide(x / w, h) @ l[1] for x, w, l in zip((y + f["c"]).chunk(2, 1), f["w"], f["l"]))
    return k + pa.turn(f["mu"].expand(-1, len(pos), -1)[None], i, pos), v


def sector(i, layers, r, dense):
    "Eq. 2: the coordinates that a layer reads and writes."
    if dense:
        return torch.arange(r)
    ring, b = r - GLOBAL, 3 * r // 8 - GLOBAL
    start = 64 * round(i * ring / (64 * layers)) % ring
    return torch.cat([torch.arange(GLOBAL), GLOBAL + (start + torch.arange(b)) % ring])


def grid(h):
    "Nearest odd integer from -15 to 15."
    m = C.levels
    return h if m is None else (2 * torch.round((h + m - 1) / 2) - (m - 1)).clamp(1 - m, m - 1)


def inverse(a, ridge):
    a = a.cpu().double()
    a.diagonal().add_(ridge * a.diagonal().mean())
    return torch.cholesky_inverse(torch.linalg.cholesky(a))


def small(x):
    "FP16 with one FP32 peak per matrix. Section 2.3 stores D and E so; E stays in FP32 here, which can only help the method."
    peak = float(x.abs().max())
    return (x / peak).half(), peak


def fit_kvbits(name, kib, ys, n, device):
    """'Fast initialization' of section 2.2. ys: layer -> file with y [n tokens, 2 * heads * d] in FP16.
    1. PCA of the shared slice, then of every ring bucket over its layers, on what the coded blocks before leave (least squares);
    2. ridge regression for D on these codes; 3. E = pseudo-inverse; 4. columns of E scaled to the spread of the grid, D fitted once more."""
    layers, r, dense = len(ys), int(2048 * kib), KVB[name]
    cols = [sector(i, layers, r, dense) for i in range(layers)]
    load = lambda i: torch.from_numpy(np.fromfile(ys[i], np.float16)).view(n, -1).to(device).float()  # noqa: E731
    z = torch.zeros(n, r, device=device, dtype=torch.float32 if C.levels is None else torch.int8)
    done = [[]] * layers if dense else [[] for _ in range(layers)]  # layer -> coded blocks that it reads: columns, (z'z)^-1

    def clear(i, q, back=False):
        "Applies the least-squares projections of the blocks coded so far (or the transpose of their product) to q [tokens, k]."
        for at, inv in done[i][::-1] if back else done[i]:
            x = z[:, at].float()
            q = q - x @ (inv @ (x.T @ q))
        return q

    def cleared(on, q, back=False):
        seen = {}
        return [seen[id(done[i])] if id(done[i]) in seen else seen.setdefault(id(done[i]), clear(i, q, back)) for i in on]

    gen = torch.Generator().manual_seed(0)
    for a in (0, *range(GLOBAL, r, BUCKET)):
        b = GLOBAL if a == 0 else a + BUCKET
        on = [i for i in range(layers) if torch.isin(torch.arange(a, b), cols[i]).all()]
        if not on:  # read by no layer: only in models with few layers
            continue
        q = torch.linalg.qr(torch.randn(n, b - a + 8, generator=gen))[0].to(device)
        for _ in range(3):
            sums = {}
            for i, p in zip(on, cleared(on, q, True)):
                y = load(i)
                key = id(done[i])
                sums[key] = (i, sums.get(key, (i, 0))[1] + y @ (y.T @ p))
            q = torch.linalg.qr(sum(clear(i, s) for i, s in sums.values()).cpu())[0].to(device)
        w = 0
        for i, p in zip(on, cleared(on, q, True)):
            t = load(i).T @ p
            w = w + t.T @ t
        u = torch.linalg.eigh(w.cpu().double())[1].flip(1)[:, : b - a].float().to(device)
        z[:, a:b] = grid(q @ u * math.sqrt(n) * SPREAD).to(z.dtype)
        for i in {id(done[i]): i for i in range(layers)}.values():
            at = cols[i][(cols[i] >= a) & (cols[i] < b)]
            if len(at):
                x = z[:, at].float()
                done[i].append((at.to(device), inverse(x.T @ x, 1e-6).float().to(device)))

    def regress(codes):
        "D of every layer in turn, FP64 on the CPU."
        inv = None
        for i in range(layers):
            x = codes[:, cols[i]].float()
            if inv is None or not dense:
                inv = inverse(x.T @ x, TAU)
            yield inv @ (x.T @ load(i)).cpu().double()

    gram, h, e = torch.zeros(r, r, dtype=torch.float64), torch.zeros(n, r, device=device), []
    for i, d in enumerate(regress(z)):
        gram[cols[i][:, None], cols[i]] += d @ d.T
    joint = inverse(gram, INV)
    del gram
    for i, d in enumerate(regress(z)):  # solved twice: all D in FP32 would take 1 GB more
        e.append((d.T @ (joint[cols[i][:, None], cols[i]] if ENCODER == "joint" else inverse(d @ d.T, INV))).float().to(device))
        h[:, cols[i]] += load(i) @ e[i]
    scale = SPREAD / h.pow(2).mean(0).sqrt().clamp(min=1e-12)
    z = grid(h.mul_(scale))
    C.code[name, kib] = [(e[i] * scale[cols[i]], *small(d.float().to(device)), cols[i].to(device)) for i, d in enumerate(regress(z))]


ENCODER, INV = "joint", 1e-4  # reading of "pseudo-inverse"; ridge in it. At 1e-9 a full-width code amplifies the FP16 rounding of the fitting tokens


def encode(name, kib, ys):
    "Eq. 3. ys yields the layers in order."
    h = 0
    for (e, _, _, at), y in zip(C.code[name, kib], ys):
        h = torch.zeros(len(y), int(2048 * kib), device=y.device) if isinstance(h, int) else h
        h[:, at] += y @ e
    return grid(h)


def decode(name, kib, z, i):
    _, d, s, at = C.code[name, kib][i]
    return z[:, at].float() @ (d.float() * s)


def pack(z):
    "[tokens, 1,024 * KiB] bytes: even coordinates in the low half (section 2.3)."
    u = ((z + 15) / 2).round().to(torch.uint8).cpu().numpy()
    return u[:, ::2] | u[:, 1::2] << 4


def unpack(raw):
    return torch.from_numpy(np.stack([raw & 15, raw >> 4], 2).reshape(len(raw), -1).astype(np.float32)) * 2 - 15


# --------------------------------------------------------------------------- SealKV
bf16 = lambda x: x.cpu().to(torch.bfloat16).float().to(x.device)  # noqa: E731  on the CPU: the same on every machine


@functools.lru_cache(maxsize=None)
def rotation(name, d, device):
    "[d, d], rows of x times this. sealc: H diag(s) as in Eq. 4, s balanced (appendix H; its generator is not given). The others: diag(s) H as in recipe_arm.py"
    if name != "sealc":
        return pa.ex.hadamard(d).mT.float().to(device)
    s = torch.ones(d)
    s[torch.randperm(d, generator=torch.Generator().manual_seed(0))[: d // 2]] = -1
    return (pq.walsh(d, "cpu") * s).to(device)


@functools.lru_cache(maxsize=None)
def codebook(device):
    "CPTC, appendix F: value of every window of L = 10 bits, for a source with standard deviation 2."
    w = torch.arange(1 << WINDOW)
    h = ((0x39C0 * w) % 65536 >> 10) + ((0x4E00 * w) % 65536 >> 10)
    edge = torch.cat([torch.zeros(1), torch.bincount(h, minlength=127).cumsum(0)]).double() / len(w)
    edge = (edge + 1 - edge.flip(0)) / 2  # symmetric about 1/2
    x = torch.special.ndtri(edge)
    density = torch.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    value = 2 * (density[:-1] - density[1:]) / (edge[1:] - edge[:-1])
    a = value.abs()  # nearest E2M5 number: steps of 1/32 below 2, 1/16 below 4, 1/8 above
    step = torch.where(a < 2, 1 / 32, torch.where(a < 4, 1 / 16, 1 / 8))
    return (torch.round(value / step) * step).float()[h].to(device)


def viterbi(x, bits, end=None):
    "Best path of the rows of x; end: state at both ends, None: free. Returns the state before every value (and after the last) and the symbols."
    size, s = 1 << bits, 1 << (WINDOW - bits)  # branches, states
    table, rows = codebook(x.device).view(size, s), torch.arange(len(x), device=x.device)
    cost, back = x.new_zeros(len(x), s), []
    if end is not None:
        cost = torch.full_like(cost, 1e30)
        cost[rows, end] = 0
    for j in range(x.shape[1]):
        e = (cost[:, None] + (x[:, j, None, None] - table).square()).view(len(x), s, size)  # window w = state + branch * s; next state w >> b
        cost, old = e.min(-1)
        back.append(old.to(torch.uint8 if bits <= 8 else torch.int16))
    states, sym = [cost.argmin(1) if end is None else end], []
    for old in back[::-1]:  # the b oldest bits of the window are the symbol that is stored
        low = old[rows, states[-1]].long()
        states.append((states[-1] * size + low) % s)
        sym.append(low)
    return states[::-1], torch.stack(sym[::-1], 1)


def cptc(z, bits, codes=False):
    """Tail-biting trellis code of the rows of z [N, d], Eq. 1: value d is read from bits b*d .. b*d + 9 of a ring of b * d bits.
    The paper only says "for a fixed boundary". Here as QTIP (2406.11235) does it: a free search over the ring opened at its middle gives the
    state at the seam, a second search keeps it at both ends."""
    out, half = [], z.shape[1] // 2
    for x in z.split(4096):
        seam = viterbi(x.roll(half, 1), bits)[0][half]
        out.append(viterbi(x, bits, seam)[1])
    out = torch.cat(out)
    return out if codes else cptc_read(out, bits)


def cptc_read(sym, bits):
    need, w = -(-WINDOW // bits), 0
    for j in range(need):  # equation 13
        w = w + (sym.roll(-j, 1) << (bits * j))
    return codebook(sym.device)[w % (1 << WINDOW)]


def seal_root(i, r):
    "Weight of the Keys of sealw: Query moment averaged over the positions, in the rotated coordinates; ridges of recipe_arm.py."
    if i not in C.root:
        cos, sin = (x.double() for x in pa.ex.S.rotary(i, torch.arange(pa.ex.S.context), "cpu"))
        r = r.cpu().double()
        w = r.mT @ pa.ex.shrink(pa.es.average(P.raw[i]["q"], cos, sin), 0) @ r
        w = pa.ex.shrink(pa.ex.shrink(w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None], 1e-2), 0.1)
        C.root[i] = torch.linalg.cholesky(w.flip(-1, -2)).flip(-1, -2).mT.float()
    return C.root[i]


def seal_codes(name, e, bits, i, side, r):
    "Residuals [heads, tokens, d] -> what the reader gets back."
    flat_, d = e.reshape(-1, e.shape[-1]), e.shape[-1]
    if name == "sealc":
        rho = flat_.std(-1, correction=0, keepdim=True).clamp(min=1e-12)
        return (bf16(rho / 2) * cptc((2 * flat_ / rho).half().float(), bits)).view_as(e)
    s = bf16(flat_.square().mean(-1, keepdim=True).sqrt()).clamp(min=1e-12)
    root = seal_root(i, r).to(e.device) if name == "sealw" and side == 0 else None
    if root is None:
        at = pa.trellis.best_path(flat_ / s, [bits] * d, 4)
    else:
        at = pa.trellis.best_path_weighted((flat_ / s).view_as(e), [bits] * d, 4, root)
    y = pa.trellis.levels(4, bits, e.device)[at].view_as(e)
    a, b = (y, e) if root is None else (y @ root.mT, e @ root.mT)
    g = (a * b).sum(-1, keepdim=True) / a.square().sum(-1, keepdim=True)
    return y * bf16(torch.where(g > 0, g, torch.zeros_like(g)))


def mean_record(mean):
    "Eq. 10: BF16 scale and codes 0..15 of a block mean."
    m = bf16(mean.abs().amax(-1, keepdim=True) / 7)
    u = torch.clamp(torch.round(mean / m.clamp(min=1e-30)) + 8, 0, 15)
    return m, torch.where(m == 0, torch.full_like(u, 8), u)


def seal(name, x, bits, side, i, pos):
    "x [1, heads, tokens, d], Keys after RoPE. Blocks of 16 tokens by absolute position; a block that starts among the exact tokens is averaged without them."
    r = rotation(name, x.shape[-1], x.device)
    e, b = x[0] @ r, pos // BLOCK - pos[0] // BLOCK
    total = torch.zeros(e.shape[0], int(b[-1]) + 1, e.shape[2], device=e.device).index_add_(1, b, e)
    m, u = mean_record(total / torch.bincount(b)[:, None])
    mean = (m * (u - 8))[:, b]
    return ((seal_codes(name, e - mean, bits, i, side, r) + mean) @ r.mT)[None]


def seal_size(name, regime, bits, n, d):
    "Bits of the caches of 1..n tokens for one head and one side, all exact tokens at 16 bits: [n]."
    first, window = pa.REGIMES[regime]
    assert window == 1 or regime in pa.SLIDE, "blocks of 16 tokens that leave a window of KIVI are not counted here"
    t = np.arange(n)
    left = np.maximum(t + 1 - first - window, 0)
    records = np.where(left > 0, (first + left - 1) // BLOCK - first // BLOCK + 1, 0)
    return (t + 1 - left) * 16 * d + left * (bits * d + 16 + (0 if name == "sealc" else 4)) + records * 4.5 * d


# --------------------------------------------------------------------------- BellowsKV
def fit_bellows(n, raw, layers, device):
    "Eq. 2, 3 with the balanced split: c = y V S^-1/2, y = c S^1/2 V' from the uncentred second moment of the stacked exact Keys (before RoPE) or Values."
    C.bel[n] = []
    for a in range(0, layers, n):
        on, maps = list(range(a, min(a + n, layers))), []
        for side in (0, 1):
            total = 0
            for part in zip(*(raw.parts(i, device) for i in on)):
                y = torch.cat([x[side] for x in part], 1)
                total = total + y.T @ y
            e, u = torch.linalg.eigh((total / raw.count).cpu().double())
            keep = None if C.rank is None else len(e) // len(on)
            e, u = e.flip(0)[:keep], u.flip(1)[:, :keep]
            s = e.clamp(min=1e-10 * float(e[0])).pow(0.25)  # root of the singular value
            maps.append(((u / s).float().to(device), (u * s).float().to(device)))
        C.bel[n].append((on, *maps))


def minmax(c, bits, clip):
    "Per token and 128 numbers: codes, FP16 step, FP16 lowest value. The text does not say how the range shrinks: around its middle here."
    x = c.unflatten(-1, (-1, 128))
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    step = (clip * (hi - lo) / (2**bits - 1)).half().clamp(min=6e-8)
    zero = ((lo + hi) / 2 - clip * (hi - lo) / 2).half()
    return torch.clamp(torch.round((x - zero.float()) / step.float()), 0, 2**bits - 1), step, zero


def widths_of(bits):
    return (3, 2) if bits == 2.5 else (int(bits), int(bits))


def bellows_encode(name, bits, block, k, v):
    "k, v: [tokens, layers * heads * d], Keys before RoPE. Returns all that is stored."
    _, km, vm = block
    clip = SHRINK if BEL[name] == 4 else 1.0
    a, b = (minmax(y @ m[0], w, clip) for y, m, w in zip((k, v), (km, vm), widths_of(bits)))
    rest = k - bellows_read(a, km)
    g = torch.randn(k.shape[1], WHISPER + 8, generator=torch.Generator().manual_seed(0)).to(k.device)
    q = torch.linalg.qr((rest @ g).cpu())[0].to(k.device)
    basis = torch.linalg.svd((q.T @ rest).cpu(), full_matrices=False)[2][:WHISPER].T.to(k.device)
    return a, b, (rest @ basis).half(), basis.half()


def bellows_read(part, maps):
    code, step, zero = part
    return (code * step.float() + zero.float()).flatten(-2) @ maps[1].T


def bellows_decode(block, stored_):
    a, b, coef, basis = stored_
    return bellows_read(a, block[1]) + coef.float() @ basis.float().T, bellows_read(b, block[2])


def bellows_fill(name, bits, cache, n):
    pos, out = torch.arange(1, n, device=cache[0][0].device), {}
    for block in C.bel[BEL[name]]:
        on, h = block[0], cache[0][0].shape[1]
        k = torch.cat([flat(pa.turn(cache[i][0][:, :, 1:].float(), i, pos, back=True)) for i in on], 1)
        v = torch.cat([flat(cache[i][1][:, :, 1:].float()) for i in on], 1)
        k, v = bellows_decode(block, bellows_encode(name, bits, block, k, v))
        for i, a, b in zip(on, k.chunk(len(on), 1), v.chunk(len(on), 1)):
            new = pa.turn(wide(a, h), i, pos), wide(b, h)
            out[i] = tuple(torch.cat([old[:, :, :1].float(), x], 2).half() for old, x in zip(cache[i], new))
    F.coded = out


# --------------------------------------------------------------------------- the harness
fill_, rate_, stored_, quantized_ = sa.fill, sa.rate, sa.stored, pa.quantized


def quantized(name, x, bits, side, i, pos, query):
    return seal(name, x, bits, side, i, pos) if name in SEAL else quantized_(name, x, bits, side, i, pos, query)


def stored(name, regime, bits, n, heads=1, d=128, kept=None, layers=None):
    if name in BEL:  # the basis of the whisper, once per text: layers * heads * d * 32 numbers in FP16
        t = np.arange(n)
        coded, first = t + 1 > sum(pa.REGIMES[regime]) if regime in pa.SLIDE else t >= pa.REGIMES[regime][0], [max(n - pa.BLOCK, 0), 0]
        base = stored_(name, regime, bits, n, heads, d, kept, layers)
        return [x + float(coded[a:].sum() * WHISPER * 8 / (t[a:] + 1).sum()) for x, a in zip(base, first)]
    if name not in SEAL:
        return stored_(name, regime, bits, n, heads, d, kept, layers)
    size, count = seal_size(name, regime, bits, n, d), np.arange(1, n + 1) * d
    return [float(size[a:].sum() / count[a:].sum()) for a in (max(n - pa.BLOCK, 0), 0)]


def fill(name, bits, cache, n, pack=False):
    if name in BEL:
        return bellows_fill(name, bits, cache, n)
    if name not in KVB:
        return fill_(name, bits, cache, n, pack)
    pos = torch.arange(1, n, device=cache[0][0].device)
    z = encode(name, bits, (normal(i, *(x[:, :, 1:].float() for x in cache[i]), pos) for i in range(len(cache))))
    F.coded = {i: tuple(torch.cat([old[:, :, :1].float(), x], 2).half() for old, x in zip(cache[i], denormal(i, decode(name, bits, z, i), pos))) for i in range(len(cache))}
    return z


def rate(name, bits, layers, heads, d):
    if name in BEL:  # appendix B.3, without the basis
        r = heads * d
        return -(-layers // BEL[name]) * (sum(widths_of(bits)) * r + r / 2 + 16 * WHISPER) / (2 * layers * r)
    return 8192 * bits / (2 * layers * heads * d) if name in KVB else rate_(name, bits, layers, heads, d)


sa.fill, sa.rate, sa.stored, pa.quantized = fill, rate, stored, quantized


def output_weight(layer, h, d):
    o = layer.self_attn.o_proj.packed.rows(slice(None)).cpu().double()
    o = o.reshape(o.shape[0], h, -1, d)
    return torch.einsum("ohgc,ohge->hce", o, o)


@torch.no_grad()
def calibrate(model, windows, arms, device):
    "arms: (name, bits). Needs pa.statistics (moments of the Queries) from before."
    layers = model.model.layers
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
        raw = collect(model, windows, folder, device)
        if any(a[0] in KVB for a in arms):
            ys = [Path(folder) / f"y_{i}" for i in range(len(layers))]
            for i, layer in enumerate(layers):
                h, d = P.cq[i].shape[:2]
                fit_frame(i, raw, P.cq[i], output_weight(layer, h, d).float().to(device), ys[i])
            for a in arms:
                if a[0] in KVB:
                    t0 = time.time()
                    fit_kvbits(*a, ys, raw.count, device)
                    print(f"{a[0]}:{a[1]} fitted in {time.time() - t0:.0f}s", flush=True)
        for name in sorted({a[0] for a in arms} & set(BEL)):
            t0 = time.time()
            fit_bellows(BEL[name], raw, len(layers), device)
            print(f"{name} fitted in {time.time() - t0:.0f}s", flush=True)


KEY, N, DEVICE = "qwen3-1.7b", 2048, "mps"


def wiki_tokens(key):
    from transformers import AutoTokenizer

    text = (sa.ex.ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.valid.raw").read_text(encoding="utf-8")[: sa.TOKENS * 7]
    return AutoTokenizer.from_pretrained(str(sa.ex.ROOT / sa.ex.MODELS[key][0]), local_files_only=True)(text, add_special_tokens=False)["input_ids"][: sa.TOKENS]


def main():
    out, count, regimes, arms = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), []
    for a in sys.argv[4:]:
        name, bits = a.split(":")
        arms.append((name, float(bits) if "." in bits else int(bits)))
    unknown = [a for a in arms if a[0] not in pa.ARMS] + [r for r in regimes if r not in pa.REGIMES]
    assert not unknown, unknown
    key, n, device, ex = KEY, N, DEVICE, sa.ex
    wiki = wiki_tokens(key)
    dev = json.loads(ex.DEV.read_text())
    ids = {k: [a["by_model"][key]["token_ids"] for a in dev[k]] for k in ("calibration", "tune", "validation")}
    model, cfg = ex.load(key, device)
    pa.watch(model)
    cut = lambda t: [w for w in (t[a : a + n] for a in range(0, len(t), n)) if len(w) > pa.BLOCK]  # noqa: E731
    held, fit = cut(sum(ids["calibration"] + ids["tune"], [])), cut(wiki)
    with torch.no_grad():
        pa.fit_maps(model, cfg, pa.statistics(model, held, device), n, device)
        other = [a for a in arms if a[0] in sa.AQUA or a[0] in sa.JOINT and a[0] not in {**KVB, **BEL}]
        if other or any(a[0] == "oscar" for a in arms):  # its turns are fitted there too
            sa.calibrate(model, fit + held, len(fit), n, device, other)
        if any(a[0] in {**KVB, **BEL} for a in arms):
            calibrate(model, fit, arms, device)
        rows = json.loads(out.read_text()) if out.exists() else {}
        out.parent.mkdir(parents=True, exist_ok=True)
        for m, one in enumerate(pa.texts(ids["validation"], n, count)):
            sa.score(model, one, regimes, arms, device, rows.setdefault(str(m), {}), lambda: pa.write(out, rows))


if __name__ == "__main__":
    main()
