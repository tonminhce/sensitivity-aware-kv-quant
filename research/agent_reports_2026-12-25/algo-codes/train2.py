from codes import *
import time
res={}
for m in (2,3,4,5,6,7,8):
    t=time.time()
    res[m]={b:lloyd_tied(m,b,iters=12 if m<7 else 6,n=1200 if m<6 else 400) for b in (2,3,4,5)}
    print(m,round(time.time()-t),'s',{b:[round(float(v),3) for v in t_] for b,t_ in res[m].items() if b<4},flush=True)
    torch.save(res,'tied.pt')
