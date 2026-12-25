"""End to end on a tiny random model with the real config: python test_models.py MODEL [new|honest|cheap|latent]
new: run_all.py; honest: S/swarm/round5/honest_all.py; cheap: the same with the shared code with cheap reads; latent: latent_arm.py. same: compares their files."""
import sys, json, time, resource; key, what = sys.argv[1:3]
import tiny; from tiny import *
out = HERE / "tiny" / "out"; out.mkdir(parents=True, exist_ok=True); t0 = time.time(); ARMS = sys.argv[3:] or "tcq tcqw mean wmean wmean_r wmean_n s0k2v2 s256k2v2 s1024k2v2 ck2v2".split()
done = lambda: print(f"{what} {key}: {time.time() - t0:.0f}s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB", flush=True)
if what != "same": tiny.setup(key)
if what == "new":
    import run_all; run_all.text_of = tiny.text
    run_all.main(["--model", key, "--out", str(out / "new"), "--device", "cpu", "--tokens", "1024", "--texts", "1", "--arms", *ARMS]); done()
elif what in ("honest", "cheap"):  # the original program with cpu instead of mps and 1,024 tokens
    if what == "cheap": import band_fit, os; os.environ["BAND"], os.environ["READ"] = band_fit.scaled("2048_256_14_768:4096", LAYERS, 1024), "0.001"
    import split_arm; split_arm.text = tiny.text; code = (HERE / "../round5/honest_all.py").read_text(); assert code.count('"mps"') and code.count("n = 2048") == 1; code = code.replace('"mps"', '"cpu"').replace("n = 2048", "n = 1024").replace("qwen3-1.7b", key); assert code.count("[0].mean()), 2)") == 1; code = code.replace("[0].mean()), 2)", "[0].mean()), 12)")
    sys.argv = ["honest_all.py", str(out / f"{what}_{key}.json"), "1", *([a.replace("c", "s" + os.environ["BAND"].split("_")[0], 1) for a in ("ck2v2",)] if what == "cheap" else ("tcqw", "s0k2v2", "s256k2v2", "s1024k2v2"))]; exec(compile(code, "honest_all.py", "exec"), {"__name__": "honest"}); done()
elif what == "latent":
    import latent_arm; sys.argv = ["latent_arm.py", "--model", key, "--out", str(out / "latent"), "--lengths", "1024", "--texts", "1", "--bits", "2", "--regimes", "s1n1", "--device", "cpu", "--arms", "tcq", "tcqw", "mean", "wmean", "wmean_r", "wmean_n"]; pa.main(); done()
else:
    load = lambda p: json.loads((out / p).read_text()); new = load(f"new/{key}.json")["rows"]["0"]; mean = lambda x: 1e3 * float(torch.tensor(x, dtype=torch.float64).mean())
    for name in ("honest", "cheap"):
        if (out / f"{name}_{key}.json").exists():
            for a, r in load(f"{name}_{key}.json")["0"].items():
                b = new[("ck" + a.split("k")[1] if name == "cheap" else a) + "@s1n1_2"]; old = [r["mixed"], r["prefill"], *r["own"]]; mine = [mean(b["mixed"]), mean(b["prefill"]), *([mean(x) for x in b["own"]] if r["own"] else [])]; gap = max(abs(x / y - 1) for x, y in zip(old, mine)); print(name, a, [round(x, 5) for x in old], "largest relative difference", gap, "same" if len(old) == len(mine) and gap < 1e-8 else f"DIFFERENT {mine}")
    if (out / f"latent/{key}.json").exists():
        for a, r in load(f"latent/{key}.json")["rows"]["1024"][0].items():
            if a != "f16": print("latent", a, [round(1e3 * x, 3) for x in r["kl"]], "same" if r["kl"] == new[a]["mixed"] and r["bits"] == new[a]["bits"] else f"DIFFERENT {new[a]['mixed']} {new[a]['bits']} {r['bits']}")
