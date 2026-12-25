"""Window trellis with 32 states and small tables (16 entries at 2 bits, 32 at 3): encode with the W search, decode from bytes.

    install(trellis)                      then trellis.compact(x, bits, 5, root) is `tcqw` with this code (bits 2, 3; 4 without a kernel)
    data = encode(trellis, x, bits, root) x [heads, N, 128], root [heads, 128, 128] or None -> uint8 [heads, N, 36 or 52]
    y = decode(data, bits)                [heads, N, 128], needs neither root nor trellis

`trellis` is the harness module that holds LEVELS, best_path and best_path_weighted. Byte layout: see kern.h.
    python fast_trellis.py                self-check, compares with trellis.compact and with the scalar C and NEON kernels
"""
import base64
import numpy as np
import torch

M, D, EXTRA = 5, 128, 19
# window (last 5 coded bits, symbol) -> int8 level and unit, trained on Gaussian vectors of rms 1. Widths 2 to 4 share one unit.
LEVELS5 = {
    2: ("xeoHKKvoByjoqygH6sUoB9f4GFTW9xQ599Y5FPjXVBjF6gcoq+gHKOirKAfqxSgH1/gYVNb3FDn31jkU+NdUGOrFKAfoqygHq+gHKMXqByj411QY99Y5FNb3FDnX+BhU6sUoB+irKAer6AcoxeoHKPjXVBj31jkU1vcUOdf4GFQ=", 0.02522495),
    3: ("r8/k9AMTJjyW0OT0AxIkQNCW9OQSA0Akz6/05BMDPCa/2+38CxwwacXb7fwMHDBQ28X87RwMUDDbv/ztHAtpMK/P5PQDEyY8ltDk9AMSJEDQlvTkEgNAJM+v9OQTAzwmv9vt/AscMGnF2+38DBwwUNvF/O0cDFAw27/87RwLaTDPr/TkEwM8JtCW9OQSA0AkltDk9AMSJECvz+T0AxMmPNu//O0cC2kw28X87RwMUDDF2+38DBwwUL/b7fwLHDBpz6/05BMDPCbQlvTkEgNAJJbQ5PQDEiRAr8/k9AMTJjzbv/ztHAtpMNvF/O0cDFAwxdvt/AwcMFC/2+38CxwwaQ==", 0.02522495),
    4: ("lrrJ1eDp8voCChIbJTA/U4K0ydXf6fL6AgoSGyUwPly0gtXJ6d/68goCGxIwJVw+upbVyeng+vIKAhsSMCVTP63C0Nvl7vb+Bg4WICs3Rn+jwM/b5e32/gYOFyAqN0tqwKPbz+3l/vYOBiAXNypqS8Kt29Du5f72DgYgFjcrf0aWusnV4Ony+gIKEhslMD9TgrTJ1d/p8voCChIbJTA+XLSC1cnp3/ryCgIbEjAlXD66ltXJ6eD68goCGxIwJVM/rcLQ2+Xu9v4GDhYgKzdGf6PAz9vl7fb+Bg4XICo3S2rAo9vP7eX+9g4GIBc3KmpLwq3b0O7l/vYOBiAWNyt/RrqW1cnp4PryCgIbEjAlUz+0gtXJ6d/68goCGxIwJVw+grTJ1d/p8voCChIbJTA+XJa6ydXg6fL6AgoSGyUwP1PCrdvQ7uX+9g4GIBY3K39GwKPbz+3l/vYOBiAXNypqS6PAz9vl7fb+Bg4XICo3S2qtwtDb5e72/gYOFiArN0Z/upbVyeng+vIKAhsSMCVTP7SC1cnp3/ryCgIbEjAlXD6CtMnV3+ny+gIKEhslMD5clrrJ1eDp8voCChIbJTA/U8Kt29Du5f72DgYgFjcrf0bAo9vP7eX+9g4GIBc3KmpLo8DP2+Xt9v4GDhcgKjdLaq3C0Nvl7vb+Bg4WICs3Rn8=", 0.02522495),
    5: ("hKy+xs3T2d7i5+vv8vb6/QEECAwQFBccICUqMDc/SFqVsbzFzdPY3uLn6u/y9vr9AQQIDBATGBwgJSowNz5LYrGVxbzTzd7Y5+Lv6vby/foEAQwIExAcGCUgMCo+N2JLrITGvtPN3tnn4u/r9vL9+gQBDAgUEBwXJSAwKj83WkimucHJ0Nbb4OTp7fD0+Pv/AwYKDhIWGh4iJy0zOkJPf5+1wsrQ1tvg5Ojt8PX4/P8CBgoOERUZHiInLTM7RVRttZ/KwtbQ4Nvo5PDt+PX//AYCDgoVER4ZJyIzLUU7bVS5psnB1tDg2+nk8O349P/7BgMOChYSHhonIjMtQjp/T4SsvsbN09ne4ufr7/L2+v0BBAgMEBQXHCAlKjA3P0halbG8xc3T2N7i5+rv8vb6/QEECAwQExgcICUqMDc+S2KxlcW8083e2Ofi7+r28v36BAEMCBMQHBglIDAqPjdiS6yExr7Tzd7Z5+Lv6/by/foEAQwIFBAcFyUgMCo/N1pIprnBydDW2+Dk6e3w9Pj7/wMGCg4SFhoeIictMzpCT3+ftcLK0Nbb4OTo7fD1+Pz/AgYKDhEVGR4iJy0zO0VUbbWfysLW0ODb6OTw7fj1//wGAg4KFREeGSciMy1FO21UuabJwdbQ4Nvp5PDt+PT/+wYDDgoWEh4aJyIzLUI6f0+shMa+083e2efi7+v28v36BAEMCBQQHBclIDAqPzdaSLGVxbzTzd7Y5+Lv6vby/foEAQwIExAcGCUgMCo+N2JLlbG8xc3T2N7i5+rv8vb6/QEECAwQExgcICUqMDc+S2KErL7GzdPZ3uLn6+/y9vr9AQQIDBAUFxwgJSowNz9IWrmmycHW0ODb6eTw7fj0//sGAw4KFhIeGiciMy1COn9PtZ/KwtbQ4Nvo5PDt+PX//AYCDgoVER4ZJyIzLUU7bVSftcLK0Nbb4OTo7fD1+Pz/AgYKDhEVGR4iJy0zO0VUbaa5wcnQ1tvg5Ont8PT4+/8DBgoOEhYaHiInLTM6Qk9/rITGvtPN3tnn4u/r9vL9+gQBDAgUEBwXJSAwKj83WkixlcW8083e2Ofi7+r28v36BAEMCBMQHBglIDAqPjdiS5WxvMXN09je4ufq7/L2+v0BBAgMEBMYHCAlKjA3PktihKy+xs3T2d7i5+vv8vb6/QEECAwQFBccICUqMDc/SFq5psnB1tDg2+nk8O349P/7BgMOChYSHhonIjMtQjp/T7WfysLW0ODb6OTw7fj1//wGAg4KFREeGSciMy1FO21Un7XCytDW2+Dk6O3w9fj8/wIGCg4RFRkeIictMztFVG2mucHJ0Nbb4OTp7fD0+Pv/AwYKDhIWGh4iJy0zOkJPfw==", 0.02831825),
}  # fmt: skip


def install(trellis):
    trellis.LEVELS[M] = LEVELS5


def _kernel_tables():
    """Tables in the index order of the kernel: p0 + 2 u0 + 4 p1 + 8 x + 16 u1 + 32 u2 with the parities of the coded bits
    p0 = c[t]^c[t-2]^c[t-5], p1 = c[t-3], x = c[t-1]^c[t-2]."""
    out = {}
    for b in (2, 3, 4):
        w = np.arange(1 << (M + b))
        level = np.frombuffer(base64.b64decode(LEVELS5[b][0]), np.int8)
        c, u = (w >> b << 1) + (w & 1), (w & ((1 << b) - 1)) >> 1
        at = lambda k: c >> k & 1  # noqa: E731
        i = (at(0) ^ at(2) ^ at(5)) + 2 * (u & 1) + 4 * at(3) + 8 * (at(1) ^ at(2)) + 16 * (u >> 1)
        table = np.zeros(8 << (b - 1), np.int8)
        table[i] = level
        assert (table[i] == level).all()  # the level depends on nothing else
        out[b] = table
    return out


TABLES = _kernel_tables()
UNIT = LEVELS5[2][1]


def encode(trellis, x, bits, root=None, centre=0):
    """Same search and same scale rule as trellis.compact. `centre`: octave of a typical scale of the head, a constant."""
    assert bits in (2, 3) and x.shape[-1] == D
    install(trellis)
    h, n, _ = x.shape
    s = x.square().mean(-1, keepdim=True).sqrt()
    s = trellis.log8(torch.where(s == 0, torch.ones_like(s), s))
    widths = [bits] * (D - EXTRA) + [bits + 1] * EXTRA
    parts = []
    for z in (x / s).split(512, 1):
        at = trellis.best_path(z.reshape(-1, D), widths, M) if root is None else trellis.best_path_weighted(z, widths, M, root)
        parts.append(at.view(h, -1, D))
    at = torch.cat(parts, 1)
    w = torch.tensor(widths, device=x.device)
    y = torch.where(w == bits, trellis.levels(M, bits, x.device)[at.clamp(max=(1 << (M + bits)) - 1)], trellis.levels(M, bits + 1, x.device)[at])
    wide = (lambda t: t) if root is None else (lambda t: t @ root.transpose(-1, -2))
    num, den = (wide(y) * wide(x)).sum(-1), wide(y).square().sum(-1)
    scale = torch.where(num > 0, torch.round(torch.log2((num / den).clamp(min=1e-30)) * 16) + 128 - 16 * centre, torch.zeros_like(num))
    scale = torch.where(num > 0, scale.clamp(1, 255), scale)  # 0 = zero vector
    at, w = at.cpu().numpy(), np.array(widths)
    c, u, state = at & 1, (at & ((1 << w) - 1)) >> 1, at[..., 0] >> bits
    start = np.stack([state >> (4 - t) & 1 for t in range(5)], -1)  # c[-5] .. c[-1]
    pairs = ((c + 2 * (u & 1)).reshape(h, n, 4, 32) << 2 * np.arange(4)[:, None]).sum(2)
    rest = [np.packbits(np.concatenate([start, u[..., -EXTRA:] >> (bits - 1) & 1], -1).astype(np.uint8), axis=-1, bitorder="little")]
    if bits == 3:  # bit 2 f + (lane >> 4) of byte lane & 15
        mid = (u >> 1 & 1).reshape(h, n, 8, 16)
        rest.insert(0, (mid << np.arange(8)[:, None]).sum(2))
    return torch.from_numpy(np.concatenate([pairs, *rest, scale.cpu().numpy()[..., None]], -1).astype(np.uint8))


def decode(data, bits, centre=0):
    p = data.cpu().numpy()
    f, a = np.arange(D) >> 5, np.arange(D) & 31
    top = np.unpackbits(p[..., -4:-1], axis=-1, bitorder="little")
    c = np.concatenate([top[..., :5], p[..., a] >> 2 * f & 1], -1)
    lag = lambda k: c[..., 5 - k : 5 - k + D].astype(int)  # noqa: E731
    i = (lag(0) ^ lag(2) ^ lag(5)) + 2 * (p[..., a] >> (2 * f + 1) & 1) + 4 * lag(3) + 8 * (lag(1) ^ lag(2))
    if bits == 3:
        i += 16 * (p[..., 32 + (a & 15)] >> (2 * f + (a >> 4)) & 1).astype(int)
    level = TABLES[bits][i % len(TABLES[bits])].astype(np.float32)
    i[..., -EXTRA:] += (8 << (bits - 1)) * top[..., 5:].astype(int)
    level[..., -EXTRA:] = TABLES[bits + 1][i[..., -EXTRA:]]
    s = p[..., -1:].astype(np.float32)
    return torch.from_numpy(np.where(s > 0, level * UNIT * np.exp2((s - 128) / 16 + centre), 0).astype(np.float32))


def check():
    import ctypes
    from pathlib import Path
    import trellis

    torch.set_num_threads(1)
    install(trellis)
    kern = ctypes.CDLL(str(Path(__file__).with_name("libkern.dylib")))
    g = torch.Generator().manual_seed(3)
    x = torch.randn(3, 60, D, generator=g) * torch.exp(torch.randn(3, 60, 1, generator=g))
    x[1, 7] = 0
    r = torch.linalg.cholesky(torch.eye(D) + 0.02 * (lambda a: a @ a.transpose(-1, -2))(torch.randn(3, D, D, generator=g)))
    for bits, size in ((2, 36), (3, 52)):
        err = {}
        for name, root in (("plain", None), ("weighted", r)):
            data = encode(trellis, x, bits, root)
            y, z = decode(data, bits), trellis.compact(x[None], bits, M, root)[0]
            assert data.shape == (3, 60, size) and data.dtype == torch.uint8
            assert torch.allclose(y, z, rtol=1e-5, atol=1e-7), "bytes do not reproduce trellis.compact"
            assert (y[1, 7] == 0).all()
            err[name] = float(((y - x) @ r.transpose(-1, -2)).square().sum())
            old = trellis.compact(x[None], bits, 4, root)[0]
            print(f"{bits} bits, {name}: weighted error {err[name]:.2f}, today's 16 states {float(((old - x) @ r.transpose(-1, -2)).square().sum()):.2f}")
            p, base, more = data.numpy(), np.zeros(32, np.int8), np.zeros(64, np.int8)
            base[: len(TABLES[bits])], more[: len(TABLES[bits + 1])] = TABLES[bits], TABLES[bits + 1]
            unscaled = data.clone()
            unscaled[..., -1] = 128  # scale 1
            want = torch.round(decode(unscaled, bits) / UNIT).numpy().astype(np.int8)
            for neon in (0, 1):
                out = np.empty((3, 60, D), np.int8)
                for i in np.ndindex(3, 60):
                    v = p[i].copy()
                    kern.ft_decode(v.ctypes.data_as(ctypes.c_void_p), bits, base.ctypes.data_as(ctypes.c_void_p), more.ctypes.data_as(ctypes.c_void_p), out[i].ctypes.data_as(ctypes.c_void_p), neon)
                assert (out == want).all(), ("kernel", neon)
        assert err["weighted"] < err["plain"]
    print("ok: bytes reproduce trellis.compact(x, bits, 5, root); scalar C and NEON read the same int8 levels from them")


if __name__ == "__main__":
    check()
