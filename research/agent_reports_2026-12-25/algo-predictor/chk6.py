from chk3 import *
X=[]
for (m,mode) in res:
    if mode=='true': continue
    mm=(m,'true') if m=='qwen3-1.7b' else (m,'est')
    for n in QZ:
        D=meas(m,n); IK,IV,G,nv,ek=index(*mm,n)
        for i in range(len(D)):
            for b in range(4):
                X.append((list(TAG).index(m),list(QZ).index(n),i,0,b,ek[i,b],IK[i,b],D[i,0,b])); X.append((list(TAG).index(m),list(QZ).index(n),i,1,b,nv[i,b],IV[i,b],D[i,1,b]))
X=np.array(X); np.save('X.npy',X)
lr=np.log(np.maximum(X[:,7],1e-7)/X[:,6])
for side,nm in ((0,'K eta'),(1,'V nsr')):
    for lo,hi in [(0,1e-4),(1e-4,1e-3),(1e-3,.01),(.01,.03),(.03,.1),(.1,.3),(.3,1),(1,3),(3,10),(10,1000)]:
        z=(X[:,3]==side)&(X[:,5]>=lo)&(X[:,5]<hi)
        if z.sum()>4: print(nm,lo,hi,z.sum(),'median logratio %.2f sd %.2f'%(np.median(lr[z]),lr[z].std()),' per model',[round(float(np.median(lr[z&(X[:,0]==j)])),2) if (z&(X[:,0]==j)).sum()>2 else None for j in range(4)])
# layer 0 and last layer residuals, across-bit correlation of residuals
for side in (0,1):
    a={}
    for b in range(3):
        z=(X[:,3]==side)&(X[:,4]==b)&(X[:,1]>=2); a[b]=lr[z]
    print('side',side,'resid corr b2-b3 %.2f b3-b4 %.2f'%(np.corrcoef(a[0],a[1])[0,1],np.corrcoef(a[1],a[2])[0,1]))
    q=[lr[(X[:,3]==side)&(X[:,4]==2)&(X[:,1]==j)] for j in range(4)]; print(' across quantizers',np.round(np.corrcoef(q),2)[0:4].tolist())
    for i in (0,1,2): print('  layer',i,np.round([np.median(lr[(X[:,3]==side)&(X[:,2]==i)&(X[:,0]==j)&(X[:,1]>=2)&(X[:,4]<3)]) for j in range(4)],2))
