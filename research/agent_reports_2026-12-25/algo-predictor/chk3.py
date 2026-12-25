from chk2 import *
def index(m,mode,n,res=res):
    """second-order index per layer: (I_K, I_V)[L,b], both 0.5*Gamma*noise"""
    t,(q,k,v,w)=res[m,mode]; s=scalars(m); gh=int(np.load(f'feat_{m}.npz')['g']); K,V=t[n]
    G=s['grad_k_norm_kvmix']**2/ (s['P2_Q_rms']**2) /1.   # d*||gK||^2/(d*q_rms^2)
    sig=(w*v).sum(-1).mean(1)
    # channel-weighted eta is already q-weighted: Gamma*eta = ||gK||^2 * sum_i (q_i/tr q) e_i
    return .5*G[:,None]*K.mean(1), .5*G[:,None]*V.mean(1)/sig[:,None], G, V.mean(1)/sig[:,None], K.mean(1)
if __name__=='__main__':
    for (m,mode) in res:
        print('==',m,mode)
        for n in QZ:
            D=meas(m,n); IK,IV,G,nv,ek=index(m,mode,n)
            f=lambda b:'b%d K rho %.2f logratio med %.2f sd %.2f | V rho %.2f (G only %.2f) logratio med %.2f sd %.2f'%(BITS[b],sp(IK[:,b],D[:,0,b]),np.median(np.log(D[:,0,b]/IK[:,b])),np.std(np.log(D[:,0,b]/IK[:,b])),sp(IV[:,b],D[:,1,b]),sp(G,D[:,1,b]),np.median(np.log(D[:,1,b]/IV[:,b])),np.std(np.log(D[:,1,b]/IV[:,b])))
            print(n.ljust(20),'\n   '.join(f(b) for b in range(3)))
