"Peak of split_arm.basis on synthetic Values against the count: Values at 16 bits + k matrices tokens x rank in FP32."
import tiny, torch, resource, split_arm as s; from types import SimpleNamespace as NS
s.TOP, n, L = 2048, 6132, 3; o = torch.randn(256, 2048); model = NS(model=NS(layers=[NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda a: o[a])))) for _ in range(L)]))
for i in range(L): s.L.v[i] = [torch.randn(511, 1024).half() for _ in range(n // 511)]; s.L.k[i] = torch.zeros(1, 8, 1, 128)
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
a = rss(); s.basis(model, "cpu"); b = rss(); print(f"before {a:.0f} MB, peak {b:.0f} MB, growth {b - a:.0f} MB = {(b - a) / (n * 2048 * 4 / 1e6):.1f} matrices of {n * 2048 * 4 / 1e6:.0f} MB")
