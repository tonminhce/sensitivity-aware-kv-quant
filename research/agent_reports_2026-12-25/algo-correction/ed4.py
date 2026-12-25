t = open("report.md").read(); i = t.index("- `shaped_rounding.patch`"); j = t.index("- `python research/explore_allocation.py check`")
t = t[:i] + """- `shaped_rounding.patch`: against `research/explore_allocation.py` of 09:43. Apply to a copy, or in the repo root, with `patch -p1`. New step, needs no `fisher` tables and writes its own file `shaped.json`:
  `python research/explore_allocation.py shaped --model qwen3-1.7b --out DIR --articles 12`. 54 arms: `diag`, `rot`, `diag_shape`, `diag_center`, `diag_center_shape`, `rot_shape` at uniform 2,2 3,2 3,3 4,3 4,4 5,4,
  and `_skip1` (first token exact) for three of them. The steps `fisher` and `arms` keep their arms. No float64 on the device. Dynamic-program arms for shaped codes would need new `fisher` tables: not done.
""" + t[j:]
open("report.md", "w").write(t)
