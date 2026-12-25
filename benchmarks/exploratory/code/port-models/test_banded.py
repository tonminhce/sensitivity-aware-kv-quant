"The whole program with layers that read different blocks (the tiny models have only 4 layers, so the scaled shape lets them read everything)."
import sys, tiny; from tiny import *; import run_all; key = sys.argv[1]; tiny.setup(key); run_all.text_of = tiny.text
run_all.main(["--model", key, "--out", str(HERE / "tiny/out/banded"), "--device", "cpu", "--tokens", "1024", "--texts", "1", "--exact-band", "448_64_6_192:585", "--arms", "s0k2v2", "ck2v2"]); run_all.main(["--report", "--out", str(HERE / "tiny/out/banded")])
u = sys.modules["cheap_arm"].Z.D; print("numbers read per layer", [int((d.abs().amax(0) > 0).sum()) for d in u.values()])
