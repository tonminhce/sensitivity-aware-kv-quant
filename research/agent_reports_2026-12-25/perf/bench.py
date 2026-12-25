#!/usr/bin/env python3
"""Decode-attention benchmark under AGENTS.md rule 11. Run it on an idle machine.

    python bench.py                 # full protocol, 3 contexts x 11 formats x 10 repetitions
    python bench.py --smoke         # tiny run to test the script; the result is marked an anecdote

Rule 11: (a) >= 5 repetitions per configuration, here 10; (b) every per-step sample is stored;
(c) the load that *other* processes put on the machine is recorded over every measurement window;
(d) results are paired ratios inside one run with a 95% t interval over repetitions.
Every repetition runs all formats of a context in a new random order, one process per format, so
that heat and slow drifts hit all formats alike. A result with fewer than 5 repetitions or with other
load above the limit gets `"claim_allowed": false`.
"""
import argparse, ctypes, hashlib, json, math, os, platform, random, resource, statistics, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = HERE / "kvkern/target/release/bench"
FORMATS = "f16 k8v4 k4v4 mid4 f16x k8v4x i4 i4x i4xh i3x i3xh".split()
# Every comparison is planned here; `mid4` and `k4v4` are the paths of the engine today.
# `f16x` and `k8v4x` have kernels of the same quality as `i4x`: only they support a claim about bytes.
PAIRS = [("i4x", "f16x"), ("i4x", "k8v4x"), ("i4x", "mid4"), ("i4x", "f16"), ("i4x", "k8v4"), ("i4x", "k4v4"), ("i4", "i4x"), ("i4xh", "i4x"),
         ("i3x", "i4x"), ("i3xh", "i4xh")]
MAX_OTHER = 0.05  # median share of all cores used by other processes
T95 = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 11: 2.201, 14: 2.145, 19: 2.093, 29: 2.045}


def machine_ticks():
    """(busy, total) CPU time of the whole machine in ticks since boot."""
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        lib.mach_host_self.restype = ctypes.c_uint
        info, count = (ctypes.c_uint * 4)(), ctypes.c_uint(4)  # user, system, idle, nice
        if lib.host_statistics(lib.mach_host_self(), 3, info, ctypes.byref(count)) != 0:  # HOST_CPU_LOAD_INFO
            raise OSError("host_statistics failed")
        return info[0] + info[1] + info[3], sum(info)
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v) - v[3] - v[4], sum(v)


class Window:
    """Share of all cores used over a window, in total and by processes other than our children."""

    def __enter__(self):
        self.t, self.ticks, self.own = time.time(), machine_ticks(), self.children()
        return self

    @staticmethod
    def children():
        r = resource.getrusage(resource.RUSAGE_CHILDREN)
        return r.ru_utime + r.ru_stime

    def __exit__(self, *_):
        dt = time.time() - self.t
        busy, total = ((b - a) & 0xFFFFFFFF for a, b in zip(self.ticks, machine_ticks()))  # 32-bit on macOS
        self.busy = busy / total if total else math.nan
        self.other = max(0.0, self.busy - (self.children() - self.own) / (dt * os.cpu_count()))


def interval(logs):
    n = len(logs)
    m = statistics.fmean(logs)
    if n < 2:
        return math.exp(m), None, None
    t = T95.get(n - 1) or min((v for k, v in T95.items() if k <= n - 1), default=12.706)
    h = t * statistics.stdev(logs) / math.sqrt(n)
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def out(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--tokens", type=int, default=8, help="timed decode steps per process, after one warm-up")
    p.add_argument("--ctx", type=int, nargs="+", default=[1024, 4096, 32768])
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--q-heads", type=int, default=16)
    p.add_argument("--threads", type=int, default=4, help="4 = performance cores of the M4")
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--formats", nargs="+", default=FORMATS)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.reps, a.tokens, a.ctx, a.layers, a.threads = 2, 2, [1024], 2, 2
    with Window() as w:
        time.sleep(1 if a.smoke else 20)
    if w.busy > MAX_OTHER and not a.smoke:
        sys.exit(f"machine is busy ({w.busy:.0%} of all cores over 20 s); stop other work first")

    rng, rows = random.Random(a.seed), []
    shape = ["--layers", a.layers, "--kv-heads", a.kv_heads, "--q-heads", a.q_heads, "--threads", a.threads,
             "--tokens", a.tokens]
    for rep in range(a.reps):
        for ctx in rng.sample(a.ctx, len(a.ctx)):
            for order, fmt in enumerate(rng.sample(a.formats, len(a.formats))):
                with Window() as w:
                    r = subprocess.run([str(x) for x in [BIN, "--ctx", ctx, *shape, "--formats", fmt]],
                                       capture_output=True, text=True, check=True)
                rows.append({"rep": rep, "ctx": ctx, "order": order, "other_load": round(w.other, 4),
                             "busy": round(w.busy, 4), **json.loads(r.stdout)})
                print(rep, ctx, fmt, f"{statistics.median(rows[-1]['ns_per_token']) / 1e6:.2f} ms", flush=True)

    ms = {(r["ctx"], r["format"], r["rep"]): statistics.median(r["ns_per_token"]) / 1e6 for r in rows}
    loads = [r["other_load"] for r in rows]
    result = {
        "claim_allowed": a.reps >= 5 and statistics.median(loads) <= MAX_OTHER and not a.smoke,
        "other_load_median_max": [statistics.median(loads), max(loads)],
        "created": datetime.now(timezone.utc).isoformat(), "args": vars(a),
        "host": {"platform": platform.platform(), "cpu": out(["sysctl", "-n", "machdep.cpu.brand_string"]),
                 "cores": os.cpu_count(), "rustc": out(["rustc", "--version"]),
                 "power": out(["pmset", "-g", "therm"])},
        "binary_sha256": hashlib.sha256(BIN.read_bytes()).hexdigest(),
        "ms_per_token": [], "time_ratio": [], "samples": rows,
    }
    for ctx in a.ctx:
        for f in a.formats:
            m, lo, hi = interval([math.log(ms[ctx, f, r]) for r in range(a.reps)])
            result["ms_per_token"].append({"ctx": ctx, "format": f, "geomean": m, "ci95": [lo, hi]})
        for x, y in PAIRS:
            if x in a.formats and y in a.formats:
                m, lo, hi = interval([math.log(ms[ctx, x, r] / ms[ctx, y, r]) for r in range(a.reps)])
                result["time_ratio"].append({"ctx": ctx, "pair": f"{x} / {y}", "geomean": m, "ci95": [lo, hi]})
    path = HERE / "results" / f"bench_{datetime.now():%Y%m%d_%H%M%S}{'_smoke' if a.smoke else ''}.json"
    path.parent.mkdir(exist_ok=True)
    with open(path, "x") as f:  # never overwrite
        json.dump(result, f, indent=1)
    print("ANECDOTE, no claim allowed" if not result["claim_allowed"] else "claim allowed", path)
    for r in result["time_ratio"]:
        print(r["ctx"], r["pair"], r["geomean"], r["ci95"])


if __name__ == "__main__":
    main()
