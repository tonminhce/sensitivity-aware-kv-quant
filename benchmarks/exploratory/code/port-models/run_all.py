#!/usr/bin/env python3
"""All arms of ours on the four local models, scored under the consistent ways to fill the cache of honest_all.py. Resumable.

    python run_all.py --model qwen3-4b --out DIR [--arms ...] [--texts 6] [--tokens 2048] [--band 2048_256_14_768:4096] [--read 0.001]
    python run_all.py --report --out DIR

arms   tcq tcqw white_v | mean wmean wmean_r wmean_n (latent_arm.py) | s0kAvB s256kAvB s1024kAvB (split_arm.py) | ckAvB: shared code with cheap reads (cheap_arm.py)
mixed    Keys and Values of the pass with codes, shared code z of the exact pass
prefill  the whole cache comes from the exact pass, only the reading token carries errors
own      everything comes from the pass with codes; z is repeated until it agrees with the pass that reads it (the last entry counts). Without a shared code: mixed
DIR/MODEL.json: rows[text][arm@s1n1_bits] = KL per block of 512 positions for each of the three, stored bits per value [last block, all], seconds.
--band is given for Qwen3-1.7B and scaled to the layers and Values of the model (band_fit.scaled).

Each family of arms (latent, split, cheap) replaces functions of published_arms.py. Here every family gets its own untouched copy of them and its own maps;
use() puts one family in place at a time, so the numbers are those of the programs that they come from."""
import argparse, hashlib, importlib, json, os, re, resource, sys, time
from pathlib import Path
import torch
import published_arms as pa
ex, P, A = pa.ex, pa.P, pa.A
NAMES, REGIME = ("ours", "attention", "quantized", "statistics", "fit_maps", "stored"), "s1n1"
UNTOUCHED = {n: getattr(pa, n) for n in NAMES}
ROUNDS, DEFAULT = 4, "tcq tcqw mean wmean wmean_r wmean_n s0k2v2 s256k2v2 s1024k2v2 ck2v2 ck2v1".split()


def put(funcs):
    for n, f in funcs.items(): setattr(pa, n, f)
    ex.attention = pa.attention


def family(arm): return "cheap" if re.fullmatch(r"ck\dv\d", arm) else "split" if re.fullmatch(r"s\d+k\dv\d", arm) else "latent" if arm in ("mean", "wmean", "wmean_r", "wmean_n") else None


class Part:
    "One family: its functions, its shared numbers L and its maps."

    def __init__(self, name, arms, model, cfg, text, windows, n, device):
        put(UNTOUCHED); P.arm = P.phase = None; P.vweight, P.root = {}, {}
        if name != "latent": sys.modules.pop("split_arm", None)  # split and cheap both change split_arm: each gets its own copy
        mod = importlib.import_module({"latent": "latent_arm", "split": "split_arm", "cheap": "cheap_arm"}[name]); s = getattr(mod, "s", mod); self.L = s.L; self.shared = lambda a: name != "latent" and a in s.ARMS and s.ARMS[a][0] > 0
        if name == "latent":
            for a in [a for a, r in s.ARMS.items() if r]: del s.ARMS[a]  # only rank 0 is asked for here
        else: s.L.text, s.GRID = text, {r: "" for r in sorted({s.ARMS[a][0] for a in arms if a in s.ARMS})}
        stats = pa.statistics(model, windows, device); pa.fit_maps(model, cfg, stats, n, device)
        used = {pa.OURS[a][0] for a in arms}; mine = lambda x: {k: v for k, v in x.items() if k in used}  # noqa: E731  (all maps of one family take 0.6 GB)
        self.funcs, self.maps, self.vweight, self.weight, self.root = {f: getattr(pa, f) for f in NAMES}, mine(P.maps), mine(P.vweight), mine(A.weight), {}
        assert set(self.maps) == used, used - set(self.maps); P.maps, P.vweight = {}, {}; A.weight.clear(); self.L.saved.clear()
        if device == "mps": torch.mps.empty_cache()  # noqa: E701

    def use(self):
        put({**self.funcs, "attention": attention, "quantized": quantized}); P.maps, P.vweight, P.root = self.maps, self.vweight, self.root; A.weight.clear(); A.weight.update(self.weight); C.part = self


class C: part = None; exact = {}; keep = False; use = False; query = False; z = None  # exact: layer -> Keys, Values (and Queries) of the exact pass  # noqa: E701,E702


def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    i, L = module.layer_idx, C.part.L
    if P.arm:
        if L.B: z = ((value[0] - L.mv[i]) * L.w[i]).transpose(0, 1).flatten(1) @ L.B[i]; C.z = z if i == 0 else C.z + z  # noqa: E701,E702
    elif C.keep: C.exact[i] = (key.half(), value.half(), *([query.half()] if C.query else []))  # noqa: E701
    return C.part.funcs["attention"](module, query, key, value, mask, scaling)


def quantized(name, x, bits, side, i, pos, query):
    if C.use: x, query = C.exact[i][side][:, :, -x.shape[2]:].float(), C.exact[i][2].float() if C.query else query
    return C.part.funcs["quantized"](name, x, bits, side, i, pos, query)


def exact_scan(scan):
    "In a prefill the weight of every Key comes from the exact pass as well."
    return lambda i, q, k, v, scaling, block: scan(i, *(x.float() for x in (C.exact[i][2], *C.exact[i][:2])), scaling, block) if C.use else scan(i, q, k, v, scaling, block)


def memory(device): return f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**(30 if sys.platform == 'darwin' else 20):.1f} GiB" + (f", GPU {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB now" if device == "mps" else "")


def run(key, arms, ids, text, n, count, bits, device, path, config):
    data = json.loads(path.read_text()) if path.exists() else {"config": config, "rows": {}}
    assert data["config"] == json.loads(json.dumps(config)), f"{path} was written with other settings or another version of the code"
    name = lambda a: f"{a}@{REGIME}_{bits}"; rows, articles = data["rows"], pa.texts(ids["validation"], n, count)  # noqa: E731,E702
    todo = lambda m: [a for a in arms if name(a) not in rows.get(str(m), {})]  # noqa: E731
    if not any(todo(m) for m in range(count)): return data  # noqa: E701
    t0 = time.time(); model, cfg = ex.load(key, device); heads = cfg.num_key_value_heads; d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    assert d == 128, "the 20 wider channels, the groups of 128 shared numbers and rel_arms.py are written for heads of 128"
    pa.watch(model); joined = sum(ids["calibration"] + ids["tune"], []); windows = [w for w in (joined[a : a + pa.FIT] for a in range(0, len(joined), pa.FIT)) if len(w) > pa.BLOCK]
    if any(family(a) == "cheap" for a in arms):
        import band_fit
        os.environ["BAND"], os.environ["READ"] = data["config"]["band"] or band_fit.scaled(config["spec"], cfg.num_hidden_layers, heads * d), str(config["read"]); print("shared code with cheap reads:", os.environ["BAND"], flush=True)
    groups = {}
    for a in arms: groups.setdefault(family(a), []).append(a)
    plain = groups.pop(None, []); first = next(iter(groups), "latent"); groups[first] = plain + groups.get(first, [])  # these do not depend on the family
    parts = {}
    with torch.no_grad():
        for g, a in groups.items(): parts[g] = Part(g, a, model, cfg, text, windows, n, device); print(f"fitted {g}, {time.time() - t0:.0f}s, {memory(device)}", flush=True)
        rel = sys.modules.get("rel_arms")
        if rel and not hasattr(rel, "plain_scan"): rel.plain_scan, rel.scan = rel.scan, exact_scan(rel.scan)
        C.query = any(rel and a in rel.NEW for a in arms)
        for m, ids_m in enumerate(articles):
            row, t0 = rows.setdefault(str(m), {}), time.time(); left = todo(m)
            for g, part in parts.items():
                mine = [a for a in groups[g] if a in left]
                if not mine: continue  # noqa: E701
                part.use(); L = part.L; C.keep = True; ref = pa.states(model, ids_m, device); C.keep = False; exact = L.z
                kl = lambda arm: pa.blocks(pa.losses(model, ids_m, ref, pa.states(model, ids_m, device, arm))[0])  # noqa: E731
                for a in mine:
                    arm, t1 = (a, REGIME, bits), time.time(); L.z = exact; r = {"mixed": kl(arm)}; z = C.z; C.use = True; r["prefill"] = kl(arm); C.use = False; r["own"] = [r["mixed"]]
                    if part.shared(a):
                        r["own"], L.z = [], z
                        for _ in range(ROUNDS): r["own"].append(kl(arm)); r["gap"] = float((C.z - L.z).norm() / (C.z - exact).norm()); L.z = C.z  # noqa: E702
                    L.z = exact; r["bits"], r["s"] = pa.stored(a, REGIME, bits, n, heads, d), round(time.time() - t1, 1)
                    assert all(x == x and abs(x) < 1e9 for k in ("mixed", "prefill") for x in r[k]), (a, r)
                    row[name(a)] = r; pa.write(path, data)
                    if device == "mps": torch.mps.empty_cache()  # noqa: E701
                    print(m, a, "KL x 1000 mixed / prefill / own", *(round(1e3 * sum(x) / len(x), 2) for x in (r["mixed"], r["prefill"], r["own"][-1])), "bits", round(r["bits"][1], 3), f"{r['s']}s", flush=True)
            if left: print(f"text {m}: {time.time() - t0:.0f}s, {memory(device)}", flush=True)  # noqa: E701
        if "cheap" in parts and (seen := sys.modules["cheap_arm"].Z.seen)[1]: print(f"shared numbers read at {1 - seen[0] / seen[1]:.3f} of the cached tokens")  # noqa: E701
    return data


def report(folder):
    for path in sorted(folder.glob("*.json")):
        rows = json.loads(path.read_text())["rows"]; print(path.stem, "KL x 1000, mean over texts: mixed / prefill / own | bits per value | texts")
        for a in dict.fromkeys(a for r in rows.values() for a in r):
            full = [r[a] for r in rows.values() if a in r]; mean = lambda f: sum(sum(f(r)) / len(f(r)) for r in full) / len(full) * 1e3  # noqa: E731
            print(f"  {a:20} {mean(lambda r: r['mixed']):8.2f} {mean(lambda r: r['prefill']):8.2f} {mean(lambda r: r['own'][-1]):8.2f} | {full[0]['bits'][1]:.3f} | {len(full)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=ex.MODELS); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--arms", nargs="+", default=DEFAULT); ap.add_argument("--texts", type=int, default=6); ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--bits", type=int, default=2, help="for tcq, tcqw and the mean arms"); ap.add_argument("--band", default="2048_256_14_768:4096", help="as for Qwen3-1.7B"); ap.add_argument("--exact-band", help="taken as it is, not scaled"); ap.add_argument("--read", type=float, default=.001)
    ap.add_argument("--device", default="mps"); ap.add_argument("--report", action="store_true"); args = ap.parse_args(argv)
    if args.report: return report(args.out)
    known = [a for a in args.arms if not (a in ("tcq", "tcqw", "white_v") or family(a))]; assert args.model and not known, f"unknown arms {known}"
    args.out.mkdir(parents=True, exist_ok=True); dev = json.loads(ex.DEV.read_text(encoding="utf-8")); ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    here = Path(__file__).parent; code = {p.name: hashlib.sha1(p.read_bytes()).hexdigest() for p in sorted(here.glob("*.py")) if not p.name.startswith(("test_", "tiny", "diag_"))}
    config = {"model": args.model, "device": args.device, "tokens": args.tokens, "bits": args.bits, "spec": args.band, "band": args.exact_band, "read": args.read, "code": code}
    return run(args.model, args.arms, ids, text_of(args.model), args.tokens, args.texts, args.bits, args.device, args.out / f"{args.model}.json", config)


def text_of(key):
    "The fitting text of split_arm.py (wiki.valid.raw) without its module, so that no family is touched."
    from transformers import AutoTokenizer
    raw = (ex.ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.valid.raw").read_text(encoding="utf-8")
    ids = AutoTokenizer.from_pretrained(str(ex.ROOT / ex.MODELS[key][0]), local_files_only=True)(raw[: 32768 * 7], add_special_tokens=False)["input_ids"]
    assert len(ids) >= 32768; return [ids[a : a + 512] for a in range(0, 32768, 512)]  # noqa: E702


if __name__ == "__main__":
    main()
