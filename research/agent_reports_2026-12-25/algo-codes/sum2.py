import json,sys,numpy as np
r=json.load(open(sys.argv[1])); base=sys.argv[2] if len(sys.argv)>2 else 'mid'
names=[k[:-2] for k in r if k.endswith(':2')]
for b in '23':
    n=len(r[f'{base}:{b}']); B=np.array([x[2:] for x in r[f'{base}:{b}']][:n])
    print(f'{b} bits, {n} layer runs; geometric-mean ratio to {base} [95% interval over layers], and layers better:  KL of attention | output error, K only | output error, V only')
    for k in names:
        A=np.array([x[2:] for x in r[f'{k}:{b}']]); m=min(len(A),n); l=np.log(A[:m]/B[:m]); mu,se=l.mean(0),l.std(0,ddof=1)/m**.5
        print(f'  {k:10}',' | '.join(f'{np.exp(mu[i]):.3f} [{np.exp(mu[i]-2.05*se[i]):.3f},{np.exp(mu[i]+2.05*se[i]):.3f}] {int((l[:,i]<0).sum()):2d}/{m}' for i in range(3)), '| sum-of-layers', ' '.join(f'{A[:m,i].sum()/B[:m,i].sum():.3f}' for i in range(3)))
