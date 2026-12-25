import torch,time,sys
from codes import *
t0=time.time(); res={}
for m in (0,2,3,4,6):
    res[m]=train_tables(m,(2,3,4),iters=25 if m<6 else 12,n=1500 if m<6 else 700,tries=1 if m==0 else (8 if m<6 else 3))
    print(m,round(time.time()-t0),'s',flush=True)
    torch.save(res,'tables.pt')
