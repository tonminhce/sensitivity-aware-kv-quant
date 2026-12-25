"""End-to-end rehearsal of lock/run/crash/resume/analyze with synthetic articles; the real harness is replaced where it needs a model."""
import importlib.util, json, shutil, sys, time, types
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(2)
W=Path(__file__).parent; R=Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant")
F=W/"fake"; shutil.rmtree(F,ignore_errors=True); (F/"research").mkdir(parents=True)
src=sys.argv[1]
shutil.copy(W/src,F/"research/run_stage7_conditioning.py"); shutil.copy("/private/tmp/claude-501/s/395372284326/scratchpad/explore_v8.py",F/"research/explore_kv_transforms.py")
for d in ("benchmarks/exploratory","benchmarks/baselines","benchmarks/j7_revision","models"): (F/d).mkdir(parents=True)
shutil.copy(R/"benchmarks/baselines/j7_confirm_ppl_windows_x86_64.json",F/"benchmarks/baselines")
M=("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"); Q="diag,diag:mid+clip"; K="none,none:kivi"
rng=np.random.default_rng(0); heads={"qwen3-1.7b":8,"smollm3-3b":4,"phi4-mini":8,"qwen3-4b":8}; dev={}
for m in M:
    shutil.copy(R/f"benchmarks/exploratory/ex6_{m}.json",F/"benchmarks/exploratory"); d=json.loads((F/f"benchmarks/exploratory/ex6_{m}.json").read_text()); A=dict(d["arms"]); al=d["allocations"]
    x7={k.replace("none,none:mid+clip",K):v for k,v in A.items() if k.endswith("none,none:mid+clip")}; a7={k.replace("none,none:mid+clip",K):v for k,v in al.items() if k.endswith("none,none:mid+clip")}
    h=heads[m]; x8,a8={},{}
    for q,bs in ((Q,("2.5","3","3.5","4")),("rot,rot:mid+clip",("3","4"))):
        for b in bs: x8[f"hp{b}:{q}"]=A[f"dp{b}:{q}"]; a8[f"hp{b}:{q}"]=[[[k]*h,[v]*h] for k,v in al[f"dp{b}:{q}"]]
    for n,x,a in (("ex7",x7,a7),("ex8",x8,a8)): (F/f"benchmarks/exploratory/{n}_{m}.json").write_text(json.dumps({"arms":x,"allocations":a}))
    dev[m]=(A|x7|x8)
art=[{"article_id":f"fake{i}","by_model":{m:{"token_ids":[i,j]} for j,m in enumerate(M)}} for i in range(120)]
(F/"benchmarks/j7_revision/sealed_test_splits_v1.json").write_text(json.dumps({"test_ppl":art}))
(F/"benchmarks/j7_revision/dev_splits_v1.json").write_text(json.dumps({"calibration":art[:2],"tune":art[2:4],"validation":art[4:10]}))
spec=importlib.util.spec_from_file_location("s7",F/"research/run_stage7_conditioning.py"); s7=importlib.util.module_from_spec(spec); spec.loader.exec_module(s7); ex=s7.ex
assert ex.ROOT==F.resolve()
for m in M:
    p=F/ex.MODELS[m][1]; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(m)
s7.lock(); L=json.loads(s7.LOCK.read_text())
runs={m:sum(len(a["constants"]) for a in L["models"][m]["arms"].values()) for m in M}; print("arms",{m:len(L["models"][m]["arms"]) for m in M},"runs per article",runs)
for m in M:
    for n,a in L["models"][m]["arms"].items():
        lab=n.split("_")[-1]
        if lab[:2] in("dp","hp"): assert abs(a["mean_bits"]-float(lab[2:]))<1e-9,(m,n,a["mean_bits"])
        elif lab[0]=="u": assert abs(a["mean_bits"]-float(lab[1:]))<1e-9,(m,n,a["mean_bits"])
pick=rng.integers(0,24,60); cur={}; calls=[0]; crash=[None]
HALF={"qwen3-1.7b":14,"smollm3-3b":18,"phi4-mini":16,"qwen3-4b":18}
def loss(m):  # development losses, resampled, for the arm that the harness state describes
    A=dev[m]; b=ex.S.bits; kinds=cur["kinds"]; q=f"{kinds},{kinds}"+{"max":"","mid":":mid+clip","kivi":":kivi"}[ex.S.code]
    if q.startswith("full"): q=Q
    if b[0]==(16,16): return A["16,16:none,none"]
    if all(x==b[0] for x in b) and not isinstance(b[0][0],list):
        return A[f"{b[0][0]},{b[0][1]}:{q}"]
    for k,al in ((k,v) for f in("ex6","ex7","ex8") for k,v in json.loads((F/f"benchmarks/exploratory/{f}_{m}.json").read_text())["allocations"].items()):
        if k.split(":",1)[1]==q and [tuple(x) for x in al]==b: return A[k]
    return A[f"8,4*scale*{HALF[m]}+4,4:{q}"] if sum(x==(8,4) for x in b) else [x+.003 for x in A[f"8,4*scale*{HALF[m]}+4,4:{q}"]]
def nll(model,docs,device):
    if ex.S.stats is not None:
        ex.S.stats[0]={x:torch.ones(1,2,2,dtype=torch.float64) for x in "qkv"}; return []
    calls[0]+=1
    if crash[0] and calls[0]==crash[0]: raise KeyboardInterrupt
    v=np.array(loss(cur["m"]))[pick]; return (v+rng.normal(0,.004,60)).tolist()
def fit(model,cfg,stats,kinds,eps,device): cur["kinds"]=kinds[0]; ex.S.mk={0:(torch.eye(2),torch.eye(2))} if kinds[0]!="none" else {}; ex.S.mv=dict(ex.S.mk)
ex.load=lambda m,d:(cur.update(m=m) or None,None); ex.nll=nll; ex.fit=fit
import contextlib,io
def quiet(f,*a):
    with contextlib.redirect_stdout(io.StringIO()): f(*a)
crash[0]=7
try: quiet(s7.run,M[0],0,None)
except KeyboardInterrupt: print("crashed after",len(json.loads((F/"benchmarks/baselines"/f"j9_conditioning_{M[0]}_macos_arm64.json").read_text())["nll"]),"stored results")
crash[0]=None; calls[0]=0
for m in M: quiet(s7.run,m,0,None)
r=json.loads((F/"benchmarks/baselines"/f"j9_conditioning_{M[0]}_macos_arm64.json").read_text()); print("after resume",len(r["nll"]),"sessions",len(r.get("sessions",[]))); assert len(r["nll"])==runs[M[0]]
t=time.time(); s7.analyze(); print(f"analyze {time.time()-t:.0f}s")
# truncated file, as after a crash in the middle of write_text
p=F/"benchmarks/baselines"/f"j9_conditioning_{M[0]}_macos_arm64.json"; full=p.read_text()
# a loss that is NaN
bad=json.loads(full); bad["nll"]["paper_dp3:x1.0"][0]=float("nan"); p.write_text(json.dumps(bad))
try: quiet(s7.analyze); a=json.loads((F/"benchmarks/baselines/j9_conditioning_analysis_macos_arm64.json").read_text()); print("NaN accepted: C1",a["models"][M[0]]["contrasts"]["C1"])
except AssertionError as e: print("NaN refused:",e)
p.write_text(full)
