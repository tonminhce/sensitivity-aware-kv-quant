from codes import *
res={}
W={2:1.02,3:1.15,4:1.3,5:1.45}
for m in (3,4,6):
    res[m]={b:lloyd1(m,b,iters=30 if m<6 else 20,n=2500 if m<6 else 1000,wide=W[b],seed=5) for b in (2,3,4,5)}
    torch.save(res,'tables1.pt')
def sq(b):
    lv=torch.special.ndtri((torch.arange(2**b)+.5)/2**b)*W[b]; x=torch.randn(4000,D,generator=torch.Generator().manual_seed(3)); x=(x/rms(x)).flatten()
    for _ in range(300 if b<5 else 600):
        i=torch.bucketize(x,(lv[1:]+lv[:-1])/2); c=torch.zeros(2**b).index_add_(0,i,torch.ones_like(x)); lv=torch.zeros(2**b).index_add_(0,i,x)/c; lv=(lv-lv.flip(0))/2
    print('Lloyd-Max',b,float((lv[torch.bucketize(x,(lv[1:]+lv[:-1])/2)]-x).square().mean())); return lv
res[0]={b:sq(b) for b in (2,3,4,5)}
torch.save(res,'tables1.pt')
