"""The two recipes to run on a model. Side(layer, "k" or "v", fitting windows, tensor, error weight)(bits, recipe) -> what the reader sees.
Tensors are [8 KV heads, tokens, 128] float32 on the CPU; the error weight is the position-averaged second moment of the Queries, or W_O'W_O."""
from extra import *
LEAN = ({**KL, "one": 1, "pred": "s32"}, {**VL, "one": 1, "pred": "s32"})                        # chain, restart every 32 tokens
OPEN = ({"mean": "post", "map": "gtd", "lam": .01, "src": "npz"}, {"w": 1, "map": "gtd", "lam": .03, "src": "npz"})  # no chain: every token alone
if __name__ == "__main__":
    L = Layer(9, "tune1")
    for r in (LEAN, OPEN):
        for S, o in zip((L.K, L.V), r):
            x, S.cache = S.x, {}; a = S(3, o); y = x.clone(); y[:, 300:] = torch.randn_like(y[:, 300:]); S.x = y; b = S(3, o); S.x = x
            assert torch.equal(a[:, :300], b[:, :300]), "a stored token depends on a later one"
            j = torch.arange(320, 352); y = x.clone(); y[:, :320] = 0; S.x = y; c = S(3, o); S.x = x
            assert torch.allclose(a[:, j], c[:, j], atol=1e-5), "a segment depends on earlier segments"
    print("causal, segments independent; layer 9 error x 1000:", [round(1e3 * L.err(L.K(3, k), L.V(3, v)), 2) for k, v in (LEAN, OPEN, ({}, {"w": 0}))])
