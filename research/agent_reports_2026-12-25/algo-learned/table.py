import json, numpy as np
R = {}
for b in (2, 3, 4):
    for l in open(f"b{b}.jsonl"):
        x = json.loads(l); R[b, x["layer"], x["arm"]] = x
layers = sorted({k[1] for k in R}); arms = ["full", "bal", "c", "d", "dcr", "d@256"]
lr = lambda b, a, key="test_err", base="diag": np.array([np.log(R[b, i, a][key] / R[b, i, base][key]) for i in layers])
g = lambda b, a: np.mean([np.log(R[b, i, a]["test_err"]) for i in layers])
print("nats of error per bit for diag: 2->3", round(g(2, "diag") - g(3, "diag"), 3), " 3->4", round(g(3, "diag") - g(4, "diag"), 3))
for b in (2, 3, 4):
    slope = (g(2, "diag") - g(4, "diag")) / 2
    for a in ["rot"] + [x for x in arms if (b, 0, x) in R]:
        d = lr(b, a); h = 2.052 * d.std(ddof=1) / np.sqrt(len(d))
        print(b, f"{a:6} test ratio {np.exp(d.mean()):.3f} [{np.exp(d.mean()-h):.3f}, {np.exp(d.mean()+h):.3f}]  fit {np.exp(lr(b,a,'fit').mean()):.3f}  worth {-d.mean()/slope:+.3f} bit   vs full {np.exp(lr(b,a,base='full').mean()):.3f}")
print("\nper layer: test error of diag, then ratios to diag")
print("| layer | " + " | ".join(f"{b}b diag | " + " | ".join(f"{a}" for a in arms[:5]) for b in (2, 3, 4)) + " |")
print("|---" * 19 + "|")
for i in layers: print(f"| {i} | " + " | ".join(f"{R[b,i,'diag']['test_err']:.4f} | " + " | ".join(f"{R[b,i,a]['test_err']/R[b,i,'diag']['test_err']:.2f}" for a in arms[:5]) for b in (2, 3, 4)) + " |")
