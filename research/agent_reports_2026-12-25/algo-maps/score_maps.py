#!/usr/bin/env python3
"""EXPLORATORY: KL from the unquantized cache of the `w` maps (development articles only). Queue on the GPU:

    .venv/bin/python <this folder>/score_maps.py --model qwen3-1.7b --out <folder> [--articles 12] [--offset 0]

Uses the patched explore_kv_transforms.py next to this file and research/explore_allocation.py as it is.
`--offset 16384` moves all positions: the unquantized model is unchanged up to rounding, maps fitted on short texts are not.
"""
import argparse, json, sys
from pathlib import Path
REPO = Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant")
sys.path[:0] = [str(Path(__file__).parent), str(REPO / "research")]
import explore_kv_transforms as ex
assert hasattr(ex.S, "weighted")
ex.ROOT, ex.DEV = REPO, REPO / "benchmarks" / "j7_revision" / "dev_splits_v1.json"
import explore_allocation as al

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", choices=ex.MODELS, default="qwen3-1.7b"); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--articles", type=int, default=12); ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--device", default="mps"); args = ap.parse_args()
al.QUANTIZERS.clear()
al.QUANTIZERS.update({k: (k, "mid+clip") for k in ("rot", "diag", "full", "wdiag", "wdiagr", "wgroup", "wgroupr")})
ids = {s: [a["by_model"][args.model]["token_ids"] for a in json.loads(ex.DEV.read_text())[s]] for s in ("calibration", "tune", "validation")}
model, cfg = ex.load(args.model, args.device)
ex.S.weighted = True
maps = al.all_maps(model, cfg, ids, args.device)
n = cfg.num_hidden_layers
arms = {f"{q}_{k},{v}": (q, [(k, v)] * n, 0) for q in al.QUANTIZERS for k, v in ((2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (3, 16), (16, 3))}
if args.offset:
    rot = model.model.rotary_emb; plain = rot.forward
    rot.forward = lambda x, position_ids: plain(x, position_ids + args.offset)
args.out.mkdir(parents=True, exist_ok=True)
done = al.score(model, ids["validation"][: args.articles], arms, maps, args.device, args.out / f"maps_{args.model}_{args.offset}.json")
for a in arms:
    print(a, *(f"{sum(r[a][i] for r in done['rows']) / len(done['rows']):.5f}" for i in (0, 1)))
