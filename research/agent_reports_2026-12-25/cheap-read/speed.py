import os,time,resource
import numpy as np, torch
torch.set_num_threads(1)
print("rss after import", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
a=torch.randn(16352,1024); q=torch.randn(16352,4096)
for _ in range(3):
    t=time.time(); b=a.T@q; print("torch gemm GF", 2*16352*1024*4096/(time.time()-t)/1e9)
an,qn=a.numpy(),q.numpy(); t=time.time(); b=an.T@qn; print("numpy GF", 2*16352*1024*4096/(time.time()-t)/1e9)
c=torch.randn(4096,8192); c=c@c.T
t=time.time(); torch.linalg.cholesky(c); print("chol 4096", time.time()-t)
t=time.time(); torch.linalg.eigh(c[:2048,:2048]); print("eigh 2048 f32", time.time()-t)
print("rss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
