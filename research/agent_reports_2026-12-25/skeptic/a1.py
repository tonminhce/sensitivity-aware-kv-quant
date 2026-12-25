import json,numpy as np,sys
R='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/'
M=('qwen3-1.7b','smollm3-3b','qwen3-4b','phi4-mini')
Q=('none,none','none,none:mid+clip','rot,rot:mid+clip','diag,diag:mid+clip')
S={'none,none':'paper','none,none:mid+clip':'mid','rot,rot:mid+clip':'rot','diag,diag:mid+clip':'diag','full,full:mid+clip':'full'}
B=(2,3,4,8)
def load(m,e='ex6'): return json.load(open(f'{R}{e}_{m}.json'))
def tab(d,q): return np.array([[[s[str(b)] for b in B] for s in row] for row in d['measured'][q]])  # L,2,4
def pred(t,bits): return sum(t[i,s,B.index(bits[i][s])] for i in range(len(t)) for s in (0,1))
U={2.5:('3,2','2,3'),3:('3,3','4,2'),3.5:('4,3','3,4'),4:('4,4',),5:('8,2',)}
def sched(s,L): return [tuple(map(int,s.split(',')))]*L
UA=('2,3','3,2','3,3','4,2','3,4','4,3','4,4','8,2')
if __name__=='__main__':
    print('A. predicted KL sum x100 and realised dNLL x100 (diag, rot)')
    for q in Q:
        print('==',S[q])
        for m in M:
            d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; t=tab(d,q); L=len(t); out=[]
            for b in U:
                dp=d['allocations'][f'dp{b}:{q}']; pd=100*pred(t,dp); rd=100*(A[f'dp{b}:{q}']-F).mean()
                us=[(100*pred(t,[tuple(map(int,u.split(',')))]*L),100*(A[f'{u}:{q}']-F).mean(),u) for u in U[b]]
                p=min(us); r=min(us,key=lambda x:x[1])
                out.append(f"{b}: pred dp {pd:.2f} u {p[0]:.2f}({p[2]}) gain {pd-p[0]:+.2f} ratio {pd/p[0]:.2f} | real dp {rd:.2f} best-u {r[1]:.2f}({r[2]}) gain {rd-r[1]:+.2f}; vs KL-chosen u {rd-p[1]:+.2f}")
            print(m); print('   '+'\n   '.join(out))
