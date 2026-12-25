"""Second moments of q, k, v predicted from the weights alone. Reads single tensors of the GGUF file through mmap."""
from common import *
import inspect
src = inspect.getsource(ex.read_gguf).replace("def read_gguf(path: Path)", "def read_some(path, want)").replace(
    "    for name, shape, kind, offset in infos:\n", "    for name, shape, kind, offset in infos:\n        if not want(name): continue\n")
ns = dict(vars(ex)); exec(src, ns); read_some = ns["read_some"]
P = Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf")
if __name__ == "__main__":
    t = {}
    # covariance of the token embeddings (uniform over the vocabulary, RMS-normalized rows), decoded in blocks of rows straight from the file
    seen = {}
    want = lambda n: n.startswith("blk.") and n.split(".", 2)[2] in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight")
    out = {}
    def flush(l, w):
        g = w["attn_norm"]
        for n in "qkv":
            W = (w[f"attn_{n}"] * g).reshape(H, -1, d, 2048)
            C = torch.einsum("hgax,hgbx->hab", W, W) / W.shape[1]
            out[f"L{l:02d}_{n}"] = C.numpy()
            if n != "v": out[f"L{l:02d}_{n}norm"] = w[f"attn_{n}_norm"].numpy()
    cur, buf = 0, {}
    for name, x in read_some(P, want):
        _, l, n, _ = name.split("."); l = int(l)
        x = x.rows(slice(None)) if isinstance(x, ex.Packed) else x
        if l == 0: np.save(Path(__file__).parent / f"w0_{n}.npy", x.numpy())
        buf.setdefault(l, {})[n] = x
        if len(buf[l]) == 6: flush(l, buf.pop(l)); print(l, end=" ", flush=True)
    assert not buf and len(out) == 28 * 5
    np.savez(Path(__file__).parent / "weight_cov.npz", **out)
