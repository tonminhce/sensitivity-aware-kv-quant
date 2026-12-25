import sys; from lib import *
tag, R, it = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); name = f"pca{R}_{tag}"
if not os.path.exists(f"{OUT}{tag}.npz"): prep(tag == "prep_diag"); print("prep", rss(), flush=True)
if os.path.exists(f"{OUT}{name}_E.npy"): Z = encode(name, "fit", None, tag); r = rms(Z); Z /= r.astype(np.float16)
else: Z = np.random.default_rng(0).standard_normal((32 * 511, R), np.float32).astype(np.float16)
Z = [Z]; als(name, np.ones((L, R), bool), Z, it=it, tag=tag); print("left on test", left(name, tag=tag).sum(), rss())
