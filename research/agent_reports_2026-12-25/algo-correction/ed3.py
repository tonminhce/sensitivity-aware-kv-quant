t = open("mkpatch.py").read()
i = t.index("sub('''    pairs = lambda flat'''"); j = t.index("sub('key=lambda k: list(QUANTIZERS).index'")
t = t[:i] + """sub('''# --------------------------------------------------------------------------- scoring
''', '''def shaped_arms(n):
    "Uniform schedules of the SHAPED quantizers with their controls; needs no `fisher` tables."
    arms = {}
    for q in ("diag", "rot", *SHAPED):
        for k, v in ((2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4)):
            arms[f"{q}_{k},{v}"] = (q, [(k, v)] * n, 0)
            if q in ("diag", "diag_shape", "diag_center_shape"):
                arms[f"{q}_{k},{v}_skip1"] = (q, [(k, v)] * n, 1)
    return arms


# --------------------------------------------------------------------------- scoring
''')
sub('choices=("fisher", "arms", "check")', 'choices=("fisher", "arms", "shaped", "check")')
sub('''        fisher(model, cfg, ids, maps, device, out, args.samples)
''', '''        fisher(model, cfg, ids, maps, device, out, args.samples)
    elif args.step == "shaped":
        score(model, ids["validation"][: args.articles], shaped_arms(cfg.num_hidden_layers), maps, device, out / "shaped.json")
''')
""" + t[j:]
open("mkpatch.py", "w").write(t)
