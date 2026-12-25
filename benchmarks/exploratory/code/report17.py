"""python report17.py DIR: bits saved at 4096 tokens per range of positions, pairs of arms that hold the same bytes at the end."""
import json, sys, numpy as np
from pathlib import Path
T = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 12: 2.201}
PAIRS = [("stack:pos:3.125:f3", "stack:u:3.125"), ("stack:pos:3.125:f3:fix", "stack:u:3.125"), ("stack:pos:3.125:f3:fix", "stack:pos:3.125:f3"),
         ("stack:u:3.125:late", "stack:u:3.125"), ("stack:pos:3.125:f3:late", "stack:pos:3.125:f3"), ("stack:pos:3.125:f3:len", "stack:pos:3.125:f3"),
         ("stack:pos:2.125:f2", "stack:u:2.125"), ("stack:pos:2.125:f2:fix", "stack:pos:2.125:f2"), ("stack:u:3", "tdiag:u:3")]
for p in sorted(Path(sys.argv[1]).glob("*/arms_4096.json")):
    rows = json.loads(p.read_text())["rows"]; full = max(map(len, rows), default=0); rows = [r for r in rows if len(r) == full and full > 4]
    print(p.parent.name, len(rows), "articles; KL x1000 whole text:", {a: round(1000 * np.mean([r[a][0] for r in rows]), 1) for a in (rows[0] if rows else {}) if a != "f16"})
    if len(rows) < 2: continue
    b = lambda a: np.array([r[a][2] for r in rows])  # noqa: E731  article x 64 positions
    for a, u in [p for p in PAIRS if set(p) <= set(rows[0])]:
        out = []
        for lo, hi in ((4, 8), (16, 32), (32, 56), (56, 64)):
            d = np.log(b(u)[:, lo:hi].mean(1) / b(a)[:, lo:hi].mean(1)) / (2 * np.log(2)); h = T.get(len(d), 2.2) * d.std(ddof=1) / len(d) ** .5
            out.append(f"{lo*64}-{hi*64-1}: {d.mean():+.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}]")
        print(f"  {a:24} vs {u:20}", "  ".join(out))
