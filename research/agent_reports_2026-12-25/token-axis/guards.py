"""Q2: which causal signal, read when a block stops being the newest, finds the old tokens that later queries need? Block 64, share s."""
import numpy as np, json
z = np.load("profile.npz"); dmg, att, sharp = z["tok_dmg"], z["tok_att"], z["tok_sharp"]   # [56, 8 query blocks, 512 tokens]
dev = json.load(open("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/j7_revision/dev_splits_v1.json"))
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/models/Qwen3-1.7B/tokenizer.json")
rng = np.random.default_rng(0); sig = {}
for n in (0, 1):
    ids = dev["tune"][n]["by_model"]["qwen3-1.7b"]["token_ids"]; txt = [tok.decode([t]) for t in ids]
    seen, new = set(), []
    for t in ids: new.append(0. if t in seen else 1. + t); seen.add(t)
    sig[n] = {"new": np.array(new), "rare id": np.array(ids, float), "delim": np.array([1. if not any(c.isalnum() for c in s) else 0. for s in txt]) + 1e-3 * rng.random(512),
              "digit or capital": np.array([1. if any(c.isdigit() or c.isupper() for c in s) else 0. for s in txt]) + 1e-3 * rng.random(512)}
res = {}
for e in range(56):
    for b in range(0, 6):                         # tokens of block b, guard set at the start of block b+1, needed by blocks b+2..7
        j = np.arange(max(1, 64 * b), 64 * b + 64)
        need, sh = dmg[e, b + 2:, j].sum(1), sharp[e, b + 2:, j].sum(1)
        allneed = dmg[:, b + 2:, :][:, :, j].sum(1)
        s = {"random": rng.random(len(j)), "past attention": att[e, b, j] / (64 - (j % 64)), "past attention, summed": att[e, b, j], "past damage": dmg[e, b, j],
             **{k: v[j] for k, v in sig[e % 2].items()}, "past attention, one set for all layers": (att[e % 2::2, b][:, j]).mean(0), "oracle": need}
        for k, x in s.items():
            for share in (3, 6, 13):
                top = np.argsort(-x, kind="stable")[:share]
                r = res.setdefault((k, share), np.zeros(4)); r += [need[top].sum(), need.sum(), sh[top].sum(), sh.sum()]
print("share of the later damage (lag >= 65) | share of the sharp old reads (p > 0.3, lag >= 128) that the guarded tokens receive")
print(f"{'signal':40}" + "".join(f"{s/64:>14.0%}" for s in (3, 6, 13)))
for k in dict.fromkeys(k for k, _ in res): print(f"{k:40}" + "".join(f"   {res[k,s][0]/res[k,s][1]:4.2f} | {res[k,s][2]/res[k,s][3]:4.2f}" for s in (3, 6, 13)))
print("sharp old reads per query and layer (16 heads):", sharp[:, 2:, 1:].sum() / (56 * 384), "; token 0:", sharp[:, 2:, 0].sum() / (56 * 384))
m = z["tok_maxold"][:, :, 1:]; print("largest attention an old token (not token 0) gets, median over layers of the maximum:", np.median(m.max((1, 2))))
w = np.zeros(8); c = np.zeros(8)
for q in range(8):
    for b in range(q + 1):
        j = np.arange(max(1, 64 * b), 64 * b + 64); w[q - b] += dmg[:, q, j].mean(); c[q - b] += 1
print("damage per token by age in blocks of 64 (stack, 3 bits):", (w / c / (w[0] / c[0])).round(4))
