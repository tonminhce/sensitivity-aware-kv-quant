"""Query moment before the rotary embedding and its average over positions, for a model that scales the embedding and rotates 3/4 of the channels."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/stack2")
import torch, types
import explore_stack as es
torch.manual_seed(0)
h, d, T, s = 12, 32, 4000, 1.19024  # 24 rotated channels, 8 not; factor on cos and sin as in Phi-4-mini
ang = torch.rand(T, h) * 6.28
es.ex.S.rotary = lambda layer, at, dev: (ang.cos() * s, ang.sin() * s)
q0 = torch.randn(1, 2, T, d) * torch.linspace(.5, 2, d)
q = es.rotate(q0, ang.cos() * s, ang.sin() * s)
es.ex.S.stats, es.FULL = {}, es.FULL
es.INNER = lambda *a, **k: None
es.attention(types.SimpleNamespace(layer_idx=0), q, torch.zeros(1, 1, T, d), None)
want = (q0[0].reshape(1, -1, d).double().transpose(-1, -2) @ q0[0].reshape(1, -1, d).double() / (2 * T)).diagonal(dim1=-2, dim2=-1)[0]
got = es.FULL[0].diagonal(dim1=-2, dim2=-1)[0]
r = got / want; print("rotated channels %.3f..%.3f  unrotated %.3f..%.3f" % (r[:24].min(), r[:24].max(), r[24:].min(), r[24:].max()))
assert (r - 1).abs().max() < 1e-3, "wrong moment"
