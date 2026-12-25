t = open("check_patch.py").read()
t = t.replace('ex.nll = lambda *a: [run(f"calibration{c}", i) for c in (0, 1) for i in range(len(LAYERS))]\n', '''MOM = np.load(R / "moments.npz")
def fake_nll(*a):
    [run(f"calibration{c}", i) for c in (0, 1) for i in range(len(LAYERS))]
    if "small" not in sys.argv:  # second moments of the full calibration set, as the harness collects them
        for i, L in enumerate(LAYERS): ex.S.stats[i].update({x: torch.from_numpy(MOM[f"L{L:02d}_{x}"]).double() for x in "qkv"}, n=1)
ex.nll = fake_nll
''')
open("check_patch.py", "w").write(t)
