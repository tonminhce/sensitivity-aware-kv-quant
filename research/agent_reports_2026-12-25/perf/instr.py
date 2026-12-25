"""Retired instructions and cycles per (Query row, stored token) of each format, from `time -l`.

Instruction counts hardly depend on other load; cycle counts do and are printed only as anecdotes.
Two runs that differ only in the number of decode steps are subtracted, so set-up cancels.
"""
import re, subprocess, sys
B = __file__.rsplit("/", 1)[0] + "/kvkern/target/release/bench"
def run(fmt, tokens, layers, ctx):
    p = subprocess.run(["/usr/bin/time", "-l", B, "--ctx", str(ctx), "--layers", str(layers), "--threads", "1",
                        "--tokens", str(tokens), "--formats", fmt], capture_output=True, text=True, check=True)
    g = lambda k: int(re.search(r"(\d+)\s+" + k, p.stderr)[1])
    return g("instructions retired"), g("cycles elapsed")
ctx, layers = 1024, 2
for fmt in sys.argv[1:] or ("f16 k8v4 k4v4 mid4 f16x k8v4x i4 i4x i4xh i3 i3x i3xh maps_dense maps_hadamard_today"
                            " maps_hadamard_new encode_today").split():
    per_token = fmt.startswith(("maps", "encode"))
    lo, hi = (100, 1100) if per_token else (2, 22)
    a, b = run(fmt, lo, layers, ctx), run(fmt, hi, layers, ctx)
    n = (hi - lo) * layers * (1 if per_token else 16 * ctx)
    print(f"{fmt:20s} instructions per {'layer and token' if per_token else 'row and token  '} {(b[0]-a[0])/n:9.1f}"
          f"   cycles (anecdote) {(b[1]-a[1])/n:9.1f}")
