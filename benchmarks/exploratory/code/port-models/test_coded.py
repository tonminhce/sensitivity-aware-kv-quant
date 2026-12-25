"""Held-out energy left with the real codes (4,096 bits per token): scales and bit counts of cheap_arm.calibrate from five test articles, scored on the other five; the basis fitted here
against the one of S/swarm/cheap-read. Then the token ids and the fitting text of every model (tokenizers and configs only)."""
import os; os.environ.update(BAND="2048_256_14_768:4096", READ="0", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
import sys; sys.argv = ["x"]; from test_band import *; from concurrent.futures import ThreadPoolExecutor; import json
import cheap_arm as c; c.s.trellis.fastpath.POOL = ThreadPoolExecutor(1); old = S + "cheap-read/tmp/band_2048_256_14_768_fit_rot_"; new = np.load("fit_2048.npz"); f32 = lambda x: torch.from_numpy(np.asarray(x, np.float32))
for name, B, E, lam in (("agent", lambda l: f32(np.load(f"{old}B{l:02d}.npy", mmap_mode="r")), f32(np.load(old + "E.npy")), f32(np.load(old + "lam.npy"))), ("here", lambda l: f32(new[f"B{l}"]), f32(new["E"]), f32(new["lam"]))):
    z = torch.zeros(5110, 2048)
    for l in range(28): z.addmm_(X("test")(l), B(l) @ E)
    first, second = z[:2555], z[2555:]; c.Z.lam, c.Z.cal, c.L.windows = lam, None, [torch.cat([w[:1], w]) for w in first.split(511)]; y = c.coded(second); e = tot = exact = 0.
    for l in range(28): x = X("test")(l)[2555:]; b = B(l).T; tot += float(x.square().sum()); e += float((x - y @ b).square().sum()); exact += float((x - second @ b).square().sum())
    print(name, "left on articles 5..9: exact numbers", round(exact / tot, 4), "coded", round(e / tot, 4), f"{time.time() - t0:.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f}MB", flush=True)
import run_all; ex = run_all.ex; dev = json.loads(ex.DEV.read_text())
for key, (hf, gguf) in ex.MODELS.items():
    cfg = json.loads((ex.ROOT / hf / "config.json").read_text()); text = run_all.text_of(key); ids = {s: [a["by_model"][key]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    L, h = cfg["num_hidden_layers"], cfg["num_key_value_heads"]; vals = L * h * 128 * 2 * 64 * 511; model = 2 * (ex.ROOT / gguf).stat().st_size; r = 4 * 64 * 511 * 4096; x = 64 * 511 * h * 128 * 4
    print(key, "largest id", max(max(max(a) for s in ids.values() for a in s), max(map(max, text))), "of", cfg["vocab_size"], "articles", {s: (len(a), {len(x) for x in a}) for s, a in ids.items()}, f"| GB: model {model / 1e9:.1f}, Values {vals / 1e9:.1f}, five T x 4096 matrices {5 * r / 1e9:.1f}, one layer in FP32 twice {2 * x / 1e9:.1f}; basis of split_arm {(model + vals + 5 * r + 2 * x) / 1e9:.1f}", flush=True)
