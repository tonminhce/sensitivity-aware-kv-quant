"Does run_all.py give the earlier numbers on the real Qwen3-1.7B (text 0)? Exit code 1 if not: then the other models must wait."
import json, sys
S = "/private/tmp/claude-501/s/395372284326/scratchpad/"
mean, load, bad = lambda x: 1e3 * sum(x) / len(x), lambda f: json.load(open(S + f)), 0
new, old = load("ex34/check/qwen3-1.7b.json")["rows"]["0"], load("ex28/qwen3-1.7b.json")["0"]
want = {(a, k): old[a][k] for a in ("tcqw", "s0k2v2", "s1024k2v2") for k in ("mixed", "prefill")}
want["white_v", "mixed"] = mean(load("ex24/2048/qwen3-1.7b.json")["rows"]["2048"][0]["white_v@s1n1_2"]["kl"])
want["wmean", "mixed"] = mean(load("ex26/qwen3-1.7b.json")["rows"]["2048"][0]["wmean@s1n1_2"]["kl"])
for (a, k), v in want.items():
    u = mean(new[f"{a}@s1n1_2"][k]); bad += abs(u / v - 1) > 0.01; print(a, k, round(u, 2), round(v, 2))
sys.exit(bad > 0)
