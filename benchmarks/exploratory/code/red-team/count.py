import sys; sys.path.insert(0,"../round5")
import split_arm as s
s.L.B=dict.fromkeys(range(28)); n=2048; V=28*8*256; q=n*(n+1)//2; ex=2*n-1
for a in ("s256k2v2","s256k2v0","s1024k1v1","s4096k2v0","s4096k3v2"):
    R,k,v=s.ARMS[a]; packed=28*8*((128*k+32)+(128*v+32 if v else 0))+4*R
    counted=(s.stored(a,"s1n1",2,n,8)[1]*V*q-ex*V*16)/(q-ex); print(a,"packed bits per coded token",packed,"counted",round(counted,1),"over-count",round(counted/packed-1,5), "bits/value now",round(s.stored(a,"s1n1",2,n,8)[1],3),"| B table, numbers",28*1024*R,"= x cached values at 2048 tokens:",round(28*1024*R/(V*n),3),"| bits READ per value and step", round(k+v and ((128*k+32)+(128*v+32 if v else 0))/256+4*R/(8*256),2))
