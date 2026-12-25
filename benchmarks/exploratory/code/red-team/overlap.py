"Do articles that are scored or used for the maps appear in the text of the basis (wiki.valid.raw)?  13-token windows, as in contamination checks."
import json, sys; sys.path.insert(0,"../round5")
import torch; torch.set_num_threads(1)
import split_arm as s
dev=json.loads(s.pa.ex.DEV.read_text()); base=sum(s.text("qwen3-1.7b"),[]); grams=lambda x,n:{tuple(x[i:i+n]) for i in range(len(x)-n+1)}
G={n:grams(base,n) for n in (8,13)}; print("basis tokens",len(base))
sets={k:[a["by_model"]["qwen3-1.7b"]["token_ids"] for a in dev[k]] for k in ("calibration","tune","validation")}
print({k:sorted({len(a) for a in v}) for k,v in sets.items()}, "ids", {k:[a["article_id"] for a in dev[k]][:3] for k in sets})
for k,v in sets.items():
    for n in G: print(k,n,"share of windows also in the basis text", [round(len(grams(a,n)&G[n])/len(grams(a,n)),4) for a in v])
f=set.union(*[grams(a,13) for a in sets["calibration"]+sets["tune"]]); print("validation in calibration+tune, 13:",[len(grams(a,13)&f) for a in sets["validation"]])
