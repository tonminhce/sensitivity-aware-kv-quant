from real import *
print('L side | AM/GM of the error weight (dB) | token rms spread (octaves min..max) | best lag-1 rho, gain dB | centring gain dB')
for L in range(0,28,3):
    a=Layer(L)
    for side,x,c in ((0,a.k,'k'),(1,a.v,'v')):
        m,inv=diag(a,side,0); w=(a.mom['q'] if side==0 else a.w); W=inv.double().transpose(-1,-2)@w@inv.double(); e=torch.linalg.eigvalsh(W).clamp(min=1e-12)
        y=x@m.transpose(-1,-2); r=torch.log2(rms(y))[:,1:]; rng=(r-r.median(1,keepdim=True).values)
        mu=torch.cat([arr(f'calibration{i}_L{L:02d}_{c}.npy') for i in (0,1)],1)[:,8:].mean(1,keepdim=True)@m.transpose(-1,-2)
        rel=lambda z:float((z.square().sum(-1)/y[:,8:].square().sum(-1)).mean()); cen=-10*math.log10(rel(y[:,8:]-mu))
        rho=float((y[:,8:]*y[:,7:-1]).sum()/y[:,7:-1].square().sum()); g1=-10*math.log10(rel(y[:,8:]-rho*y[:,7:-1]))
        print(f"{L:2d} {c} | {10*math.log10(float((e.mean(-1)/e.log().mean(-1).exp()).mean())):5.2f} | {float(rng.min()):6.2f} .. {float(rng.max()):5.2f} | {rho:5.2f} {g1:5.2f} | {cen:5.2f}",flush=True)
