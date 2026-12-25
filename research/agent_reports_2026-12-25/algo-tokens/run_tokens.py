#!/usr/bin/env python3
"""EXPLORATORY: KL from the unquantized cache for precision per token, next to uniform widths of the same bytes.

Needs explore_tokens.patch applied to explore_kv_transforms.py. Development articles only.
    python run_tokens.py --repo REPO --model qwen3-1.7b --out DIR [--harness explore_v9.py]     # MPS
    python run_tokens.py --repo REPO --check                                                    # CPU, no model
Arm = (mean bits or (K, V), rule or None, fixed size?). All arms use the `diag` maps. `+u`: Key length correction.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

UNIFORM = ["4,4", "3,3", "3,2", "2,2", "4,2"]
TOKEN = ["tk2-pos", "tk2.5-pos", "tk3-pos", "tk4-pos", "tk2-first", "tk3-first", "tk4-first", "tk3-one", "tk3-att0.5", "tc2-one", "tc2-pos", "tc3-one", "tc3-pos"]
ARMS = [a + t for a in UNIFORM for t in ("", "+u")] + [a + "+u" for a in TOKEN] + ["tk3-pos"]


def use(ex, arm, layers):
    name, *tag = arm.split("+")
    ex.S.code, ex.S.clip, ex.S.unb, ex.S.bits, ex.S.tok = "mid", True, "u" in tag, None, None
    if name[0] == "t":
        mean, rule = name[2:].split("-")
        ex.S.tok = float(mean), rule, name[1] == "c", 64
    else:
        ex.S.bits = [tuple(map(int, name.split(",")))] * layers


def off(ex):
    ex.S.bits = ex.S.tok = None


def check(ex):
    """Toy layer on the CPU: budget kept at every step, widths never grow, causal, exact at one width."""
    torch.manual_seed(0)
    H, T, d = 4, 256, 64
    q, k, v = torch.randn(1, 2 * H, T, d), torch.randn(1, H, T, d), torch.randn(1, H, T, d)
    cov = torch.eye(d, dtype=torch.float64).expand(H, d, d)
    ex.S.mk = ex.S.mv = {0: tuple(x.float() for x in ex.transform("diag", cov, cov, 1e-2))}
    mask = torch.full((T, T), -torch.inf).triu(1)[None, None]
    class Layer: layer_idx = 0
    run = lambda q, k, v: ex.attention(Layer, q, k, v, mask, d**-0.5)[0]
    for arm in ("tk2-pos+u", "tk3-pos+u", "tk3-att0.5+u", "tk2.5-first+u", "tc3-pos+u", "tc3-one", "tk4-one"):
        use(ex, arm, 1)
        mean, rule, fixed, block = ex.S.tok
        a, used = run(q, k, v), ex.S.used
        for n, u in enumerate(used):
            limit = min(8 * len(u), mean * T) if fixed else mean * len(u)
            assert int(u.sum()) <= limit + 1e-6 and int(u.min()) >= 1, (arm, n)
            assert limit - int(u.sum()) < 0.01 * limit + 2, (arm, n, "budget left over")
            assert n == 0 or bool((u[: len(used[n - 1])] <= used[n - 1]).all()), (arm, n, "a width grew")
        if not fixed:  # causal: changing the future leaves earlier outputs as they are
            q2, k2, v2 = (x.clone() for x in (q, k, v))
            for x in (q2, k2, v2):
                x[:, :, 192:] = torch.randn_like(x[:, :, 192:])
            assert torch.allclose(run(q2, k2, v2)[:, :192], a[:, :192], atol=1e-5), arm
    x = torch.randn(1, H, T, d)
    y = ex.cuttable(x, False)
    err = [float((y[:, b].transpose(0, 1)[None] - x).pow(2).sum() / x.pow(2).sum()) for b in range(8)]
    assert all(b < a for a, b in zip(err, err[1:])) and err[7] < 1e-3, err
    print("self-check passed; relative squared error at 1..8 bits:", [f"{e:.1e}" for e in err])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--harness", type=Path, default=Path(__file__).with_name("explore_v9.py"))
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ex", args.harness)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    if args.check:
        return check(ex)
    ex.ROOT = args.repo
    dev = json.loads((args.repo / "benchmarks/j7_revision/dev_splits_v1.json").read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    model, cfg = ex.load(args.model, "mps")
    ex.S.stats = {}
    ex.nll(model, ids["calibration"] + ids["tune"], "mps")
    stats, ex.S.stats = ex.S.stats, None
    ex.fit(model, cfg, stats, ["diag", "diag"], 1e-2, "mps")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"tokens_{args.model}.json"
    done = json.loads(path.read_text()) if path.exists() else {"status": "exploratory", "arms": args.arms, "rows": []}
    assert done["arms"] == args.arms, "other arms in " + str(path)
    for n, doc in enumerate(ids["validation"][: args.articles]):
        if n < len(done["rows"]):
            continue
        t0, x, row = time.time(), torch.tensor([doc], device="mps"), {}
        logp = lambda: torch.log_softmax(model(input_ids=x, use_cache=False).logits[0, :-1].float(), -1)
        off(ex)
        ref = logp()
        for arm in args.arms:
            use(ex, arm, cfg.num_hidden_layers)
            y = logp()
            kl = (ref.exp() * (ref - y)).sum(-1)
            row[arm] = float(kl.mean()), float(F.nll_loss(y, x[0, 1:])), [float(b.mean()) for b in kl.split(64)]  # KL, NLL, KL per 64 positions
        done["rows"].append(row)
        path.write_text(json.dumps(done), encoding="utf-8")
        print(f"article {n}: {time.time() - t0:.0f}s  " + "  ".join(f"{a} {row[a][0]:.4f}" for a in args.arms[:6]), flush=True)


if __name__ == "__main__":
    main()
