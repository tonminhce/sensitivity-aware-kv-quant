import sys, re, types, numpy as np, torch
torch.set_num_threads(2)
W=sys.argv[2]
if sys.argv[1]=="gen":
    g=torch.Generator().manual_seed(1)
    x=torch.randn(4000,128,generator=g)*torch.exp(3*torch.randn(4000,1,generator=g))
    x[1000:2000]*=torch.exp(torch.randn(128,generator=g))
    x[2000:2010]=0
    x.numpy().astype("<f4").tofile(f"{W}/x.f32")
else:
    src=open("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/research/explore_kv_transforms.py").read()
    a=src.index("class S:"); b=src.index("def kivi(")
    ns={"torch":torch}; exec(src[a:b],ns); ns["S"].code="mid"; ns["S"].clip=True
    x=torch.from_numpy(np.fromfile(f"{W}/x.f32","<f4").reshape(-1,128).copy())
    for bits in (2,3,4,8):
        y=ns["quant"](x,bits).numpy(); r=np.fromfile(f"{W}/y{bits}.f32","<f4").reshape(-1,128)
        d=np.abs(y-r).max(1)/np.maximum(np.abs(x.numpy()).max(1),1e-30)
        print(f"PARITY {bits} bits: rows {len(y)}, rows with any bit difference {(y!=r).any(1).sum()}, largest relative difference {d.max():.2e}")
