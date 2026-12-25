"""Score error of complete Key codes on real Queries: shared part (quantized) + rest (white map, trellis tcqw). Results: score.json {arm: {layer: {bits: [raw, kl]}}}.
python score.py "layers" "windows" arm...   arm: none | cB_R_mode (chunk frame) | fR_mode (per frequency); mode: 4 = four bits each, wMU = bits per component, stop when a bit
removes less than MU x 1e-5 of the energy."""
import sys, time, json, os; from common import *
sys.path.insert(0, "../round5"); import published_arms as pa, trellis, fastpath
from concurrent.futures import ThreadPoolExecutor
fastpath.POOL, fastpath.THREADS = ThreadPoolExecutor(1), 1
one, lev = torch.from_numpy(np.load("../round5/one_bit.npy")), trellis.levels; trellis.levels = lambda m, b, d: one if (m, b) == (4, 1) else lev(m, b, d)
pa.OURS["x"] = ("white", "tcqw", "tcqw"); M = torch.load("moments.pt"); FW = [28, 29, 30, 31]
EPS = [1, .3634, .1188, .03744, .01154, .00349, .00104, .0003]; STEP = [0, 1.596, .9957, .586, .3352, .1881, .1041, .0569]
def bits_for(lam, mode):  # lam: share of the energy of each number
    if mode[0] != "w": return torch.full((len(lam),), int(mode))
    mu, b = float(mode[1:]) * 1e-5, torch.zeros(len(lam)).long()
    for k in range(7): b += (b == k) & (lam * (EPS[k] - EPS[k + 1]) > mu)
    return b
def quant(z, rms, b):
    s = rms * torch.tensor(STEP)[b]; h = 2.0 ** (b - 1); q = (torch.clamp(torch.floor(z / s.clamp(min=1e-9)), -h, h - 1) + .5) * s
    return torch.where(b > 0, q, torch.zeros(()))
def windows(t, l, ws): return torch.from_numpy(np.load(f"{D}{t}_k_L{l:02d}.npy", mmap_mode="r")[ws].astype(np.float32))
class Shared:
    def __init__(self, arm, ws):
        self.kind = arm[0]; name, mode = arm[1:].rsplit("_", 1)
        if self.kind == "b":  # blocks of layers, bB_n_R_mode
            B, n, R = map(int, name.split("_")); b = torch.load(f"blocks_{B}_{n}_{R}.pt"); self.V, rms, self.off = b["V"].float(), b["rms"], offset(B)[:, None] * TH; self.at = [l * n // L for l in range(L)]
        elif self.kind == "c":
            B, R = map(int, name.split("_")); f = [p for p in os.listdir(".") if p.startswith(f"basis_{B}_")]; b = torch.load(max(f, key=lambda p: int(p[:-3].split("_")[2])))
            self.V, rms = b["V"][..., :R].float(), b["rms"][:R]; self.off = offset(B)[:, None] * TH
        else:
            R = int(name); b = torch.load("perfreq.pt"); self.U, self.w = b["U"], b["w"]; g = b["gain"]; cut = g.flatten().sort(descending=True)[0][R // 2 - 1]
            self.sel = g >= cut; rms = (g / 2).sqrt()[..., None].expand(-1, -1, 2)
        lam = rms.pow(2) / L if self.kind in "bc" else rms.pow(2) / b["gain"].sum(); self.b = bits_for(lam.flatten(), mode).view(rms.shape)
        if self.kind == "f": self.b = self.b * self.sel[..., None]
        self.R, self.bits = int((self.b > 0).sum()), int(self.b.sum()); self.z = {t: quant(self.code(t, w), rms, self.b) for t, w in ws.items()}
    def x(self, t, l, w): return rot(windows(t, l, w), -P[:, None] * TH) - M["mean"][l][:, None]
    def code(self, t, w):
        z = 0
        for l in range(L):
            x = self.x(t, l, w)
            if self.kind == "b":
                if l == 0: z = torch.zeros(len(w), 512, max(self.at) + 1, self.V.shape[2])
                z[:, :, self.at[l]] += (torch.einsum("whtc,hcd->wthd", rot(x, self.off), M["S"][l]) * M["scale"][l]).flatten(2) @ self.V[l]
            elif self.kind == "c": z = z + (torch.einsum("whtc,hcd->wthd", rot(x, self.off), M["S"][l]) * M["scale"][l]).flatten(2) @ self.V[l]
            else:
                k = torch.view_as_complex((rot(x, P[:, None] * TH).view(*x.shape[:3], 2, 64) * self.w[l][None, :, None, None]).permute(4, 0, 2, 1, 3).contiguous())  # [64, w, t, 8]
                z = z + torch.einsum("cwth,chr->cwtr", k, self.U[:, 8 * l : 8 * l + 8].conj())
        return z if self.kind in "bc" else torch.view_as_real(z).permute(1, 2, 0, 3, 4)  # [w, t, 64, r, 2]
    def predict(self, t, l):  # after RoPE, without the mean
        z = self.z[t]
        if self.kind == "b": z = z[:, :, self.at[l]]
        if self.kind in "bc": x = (z @ self.V[l].T).unflatten(-1, (8, 128)); return rot(torch.einsum("wthd,hdc->whtc", x, M["Si"][l]) / M["scale"][l], P[:, None] * TH - self.off)
        k = torch.view_as_real(torch.einsum("wtcr,chr->whtc", torch.view_as_complex(z.contiguous()), self.U[:, 8 * l : 8 * l + 8])); return torch.cat([k[..., 0], k[..., 1]], -1) / self.w[l].repeat(1, 2)[None, :, None]
def fit_map(rest, l):  # rest [w, 8, t, 128] after RoPE
    u = rot(rest, -P[:, None] * TH)[:, :, 1:].transpose(0, 1).flatten(1, 2).double(); t, inv, w = pa.white(average(u.mT @ u / u.shape[1]), metric(l) * 128, .05)
    pa.P.maps, pa.P.root = {"white": ({l: (t.float(), inv.float())}, {})}, {}; pa.A.weight["white"] = {l: w.float()}
def metrics(e, k, l, ws):  # e, k [w, 8, 512, 128]
    q = torch.from_numpy(np.load(f"{D}test_q_L{l:02d}.npy", mmap_mode="r")[ws].astype(np.float32)); e = e.repeat_interleave(2, 1); mask = torch.ones(512, 512).tril().bool()
    e[:, :, 0] = 0; s, d = (q @ k.repeat_interleave(2, 1).mT / 128 ** .5), (q @ e.mT / 128 ** .5); d.diagonal(dim1=-2, dim2=-1).zero_()
    d = d * mask; c = (s * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True); raw = d.pow(2).sum() / ((s - c) * mask).pow(2).sum()
    p, r = (x.masked_fill(~mask, -torch.inf).log_softmax(-1) for x in (s, s + d)); return [float(raw), float(((p - r) * mask).nan_to_num().mul(p.exp()).sum(-1)[:, :, 64:].mean())]
if __name__ == "__main__":
    layers, ws = ([int(x) for x in a.split()] for a in sys.argv[1:3]); out = json.load(open("score.json")) if os.path.exists("score.json") else {}
    for arm in sys.argv[3:]:
        t0 = time.time(); S = None if arm == "none" else Shared(arm, {"fit": FW, "test": ws}); row = out.setdefault(arm, {"R": S.R if S else 0, "bits": S.bits if S else 0, "layers": {}})
        for l in layers:
            if f"{l}/{ws}" in row["layers"]: continue
            mean = rot(M["mean"][l][:, None].expand(-1, 512, -1), P[:, None] * TH); f, k = windows("fit", l, FW) - mean, windows("test", l, ws); x = k - mean
            if S: f = f - S.predict("fit", l); x = x - S.predict("test", l)
            fit_map(f, l); res = {"0": metrics(-x, k, l, ws)}; y = torch.einsum("whtc,hcd->whtd", x, M["S"][l])[:, :, 1:]; res["lag"] = float((y[:, :, 1:] * y[:, :, :-1]).sum() / y.pow(2).sum())
            for b in (1, 2, 3): y = pa.ours("x", x.transpose(0, 1).flatten(1, 2)[None], b, 0, l)[0].unflatten(1, (len(ws), 512)).transpose(0, 1); res[str(b)] = metrics(y - x, k, l, ws)
            row["layers"][f"{l}/{ws}"] = res
        json.dump(out, open("score.json", "w")); g = lambda b, i: float(np.exp(np.mean([np.log(row["layers"][f"{l}/{ws}"][b][i]) for l in layers])))
        a_lag = lambda: np.mean([row["layers"][f"{l}/{ws}"].get("lag", np.nan) for l in layers])
        a = lambda b, i: float(np.mean([row["layers"][f"{l}/{ws}"][b][i] for l in layers]))
        print(f"{arm:16} R {row['R']:5} bits/elem {row['bits'] / 28672:.3f} | raw x1000", " ".join(f"{b}:{1e3 * g(b, 0):.2f}" for b in "0123"), "| attention KL x1000 (mean)", " ".join(f"{b}:{1e3 * a(b, 1):.2f}" for b in "0123"), f"rest(t), rest(t-1): {a_lag():.2f} {time.time() - t0:.0f}s", flush=True)
