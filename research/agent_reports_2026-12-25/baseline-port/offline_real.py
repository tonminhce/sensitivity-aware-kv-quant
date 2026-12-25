"""Relative error of the attention output of single layers on real tensors of Qwen3-1.7B (swarm/realdata), all arms.
Fitted on calibration0, calibration1, tune0; scored on rows 256..511 of tune1. A proxy without error propagation, no model is run."""
import json, math, sys, time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

import published_arms as pa

torch.set_num_threads(1)
DATA, OUT = Path(__file__).parents[1] / "realdata", Path(__file__).with_name("offline_swap.json" if "swap" in sys.argv else "offline_real.json")
NAMES = ["calibration0", "calibration1", *(("tune1", "tune0") if "swap" in sys.argv else ("tune0", "tune1"))]  # the last one is scored
GRID = ["tdiag", "shape", "tcq", "tcqw", "wush_pos", "wush_pos_mid", "wush_pos_shape", "wush_pos_tcqw", "wush", "wush_mid", "wush_shape", "wush_tcqw"]
FREQ = 1e6 ** (-np.arange(64) / 64)
pa.ex.S.rotary = lambda i, pos, device: tuple(torch.tensor(f(np.outer(pos.numpy(), FREQ))).float() for f in (np.cos, np.sin))
pa.BLOCK = 128  # SQuat: the first 384 tokens are the prompt
load = lambda name: torch.from_numpy(np.load(DATA / name).astype(np.float32))  # noqa: E731


class Layer:
    def __init__(self, i):
        self.i, self.text = i, [tuple(load(f"{n}_L{i:02d}_{c}.npy")[None] for c in "qkv") for n in NAMES]
        self.wo = load(f"L{i:02d}_wo.npy")
        self.layers = {i: NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda at: self.wo[at]))))}

    def __call__(self, input_ids, use_cache=False):
        return pa.attention(NS(layer_idx=self.i), *self.text[int(input_ids[0, 0])], None, 128**-0.5)[0][0].flatten(1) @ self.wo.T


def main():
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    arms = [a for a in pa.select(GRID, ["s1w0"], (2, 3, 4))]
    again = [(n, "s1w0", 2) for n in ("tdiag", "shape", "tcqw", "wush_pos", "wush")]  # must repeat the values of the first run
    for i in [(9 * j) % 28 for j in range(28)]:
        old = data.get(str(i), {})
        todo = [a for a in arms if "{}@{}_{}".format(*a) not in old]
        if not todo:
            continue
        t0, fake = time.time(), Layer(i)
        model = NS(model=fake)
        stats = pa.statistics(model, [[0], [1], [2]], "cpu")
        pa.fit_maps(model, None, stats, 512, "cpu")
        text, row = torch.tensor([[3]]), {}
        with torch.no_grad():
            ref = fake(text)[256:]
            for arm in todo + [a for a in again if a not in todo]:
                pa.P.arm, key = arm, "{}@{}_{}".format(*arm)
                row[key] = float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum())
                assert key not in old or abs(row[key] / old[key] - 1) < 1e-4, (key, row[key], old[key])
            pa.P.arm = None
        data[str(i)] = {**row, **old}
        pa.write(OUT, data)
        print(f"layer {i}: {time.time() - t0:.0f}s", flush=True)


def table():
    for path in ("offline_real.json", "offline_swap.json"):
        data = json.loads(Path(__file__).with_name(path).read_text())
        x = lambda n, b: np.log([r[f"{n}@s1w0_{b}"] for r in data.values()])  # noqa: E731
        print(f"{path}, {len(data)} layers. Output error x 1000, geometric mean, 2 / 3 / 4 bits")
        for n in GRID:
            print(f"  {n:15}" + "".join(f"{1e3 * math.exp(x(n, b).mean()):10.2f}" for b in (2, 3, 4)))
        print("  ratio of two arms: geometric mean, layers where the first is better")
        for a, b in (("shape", "tdiag"), ("wush_pos_shape", "wush_pos_mid"), ("wush_shape", "wush_mid"), ("tcq", "tdiag"), ("tcqw", "tcq"), ("tcqw", "tdiag"), ("wush_pos_tcqw", "wush_pos_mid"), ("wush_tcqw", "wush_mid"),
                     ("wush_pos_mid", "wush_pos"), ("wush_pos_mid", "tdiag"), ("wush_pos_shape", "shape"), ("wush_pos_tcqw", "tcqw"), ("wush_tcqw", "tcqw")):
            d = [x(a, w) - x(b, w) for w in (2, 3, 4)]
            print(f"  {a + ' / ' + b:30}" + "".join(f"{math.exp(v.mean()):8.3f} ({int((v < 0).sum()):2})" for v in d))


table() if "table" in sys.argv else main()
