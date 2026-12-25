"""Attention output error on the real tensors with the runner's own code (run_token_axis.ladder). Usage: sim.py OUT.json arm ...
28 cells: layer i with article tune(i % 2); --both uses all 56."""
from common import *
import run_token_axis as ta
both = "--both" in sys.argv; args = [a for a in sys.argv[1:] if a != "--both"]; out, arms = args[0], args[1:]
dev = json.loads(ex.DEV.read_text()); ids = [dev["tune"][n]["by_model"]["qwen3-1.7b"]["token_ids"] for n in (0, 1)]
mask = torch.full((T, T), -torch.inf).triu(1)[None, None]; res, t0 = {a: [] for a in arms}, time.time()
for i in range(NL):
    o = wo(i); mk, mv, W = maps(i, o); ex.S.mk, ex.S.mv, A.weight["tdiag"] = {i: mk}, {i: mv}, {i: W}
    for n in (0, 1) if both else (i % 2,):
        q, k, v = tensors(i, f"tune{n}"); ta.set_signals(ids[n], torch.rand(T))      # surprise is not known offline
        run = lambda f: f(q, k, v, mask, D ** -0.5, i)[0].transpose(0, 1).reshape(T, 2048) @ o.T
        ref = run(ta.exact); N = ref.pow(2).sum(-1)
        for a in arms:
            ta.P.arm = ta.parse(a); r = (run(ta.ladder) - ref).pow(2).sum(-1) / N
            res[a].append([float(x.mean()) for x in r.split(64)])
    print(i, f"{time.time()-t0:.0f}s", flush=True)
json.dump(res, open(out, "w"))
base = lambda a: np.array(res[a]).mean(0) if a in res else None
print(f"{'arm':28}{'error':>9}{'pos 256-511':>12}   ratio to stack:u of the same mean: all | 256-511 | cells better")
for a in arms:
    e = np.array(res[a]); m = a.split(":")[2]; u = res.get(f"stack:u:{m}")
    s = "" if u is None else f"{e.mean()/np.mean(u):6.2f} | {e[:,4:].mean()/np.array(u)[:,4:].mean():5.2f} | {(e[:,4:].mean(1) < np.array(u)[:,4:].mean(1)).sum()}/{len(e)}"
    print(f"{a:28}{e.mean():9.5f}{e[:,4:].mean():12.5f}   {s}")
