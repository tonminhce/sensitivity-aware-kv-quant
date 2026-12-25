"""Failure of the 4^-b law and the level/spread split of the gain, all models."""
import numpy as np
from tables import load, MODELS, Q, delta
lg=np.log2
print('log2 [ KL(b) / (KL(8) 4^(8-b)) ]: mean +- sd over tensors, b=2,3,4 ; and for the sum')
for q in Q:
    for m in MODELS:
        T=load(m)[1][q].reshape(-1,4); x=lg(T[:,:3]/(T[:,3:]*4.**np.array([6,5,4]))); y=lg(T.sum(0)[:3]/(T.sum(0)[3]*4.**np.array([6,5,4])))
        print(f"{q:6}{m:12}",' '.join(f'{a:+.2f}+-{s:.2f}' for a,s in zip(x.mean(0),x.std(0))),'| sum',np.round(y,2))
print('gain at 4 bits in the law: G = U (1-2^(-2 Delta)); level and spread factors against diag')
for m in MODELS:
    T=load(m)[1]; f=lambda q:(T[q][:,:,2].sum(),1-4**-delta(T[q][:,:,2].ravel()))
    Ud,sd=f('diag')
    for q in ('paper','mid','rot','diag'):
        U,s=f(q); g=U*s; bx=lambda tau:4+.5*lg(g/tau)
        print(f"{m:12}{q:6} U {100*U:8.2f} factor {s:.2f} G {100*g:8.2f} | reduction by conditioning: total x{g/(Ud*sd):7.1f} = level x{U/Ud:6.1f} * spread x{s/sd:.2f} (level share of log {np.log(U/Ud)/np.log(g/(Ud*sd)) if q!='diag' else float('nan'):.2f}) | crossover tau=.01: {bx(.01):.2f}, with 0.5 nats per nat of KL {bx(.02):.2f}")
