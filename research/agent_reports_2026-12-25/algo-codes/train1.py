from codes import *
res={}
for m in (2,3,4,5,6):
    res[m]={b:lloyd1(m,b,iters=20,n=1500 if m<5 else 800) for b in (2,3,4)}
    torch.save(res,'tables1.pt')
