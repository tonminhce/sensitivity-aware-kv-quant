import json,numpy as np
S="/private/tmp/claude-501/s/395372284326/scratchpad/"
for m in ("qwen3-1.7b","smollm3-3b","qwen3-4b","phi4-mini"):
    a=json.load(open(S+f"ex6_{m}.json"))["arms"]; r=None
    b=json.load(open(S+f"ex5_{m}.json"))["arms"]
    ref=np.array(a.get("16,16:none,none") or b["16,16:none,none"])
    print(m, {k:round(100*float(np.mean(np.array(v)-ref[:len(v)])),1) for k,v in a.items() if "diag" in k and not k.startswith("dp")})
