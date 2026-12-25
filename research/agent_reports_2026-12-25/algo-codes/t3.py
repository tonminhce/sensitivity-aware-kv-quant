from codes import *
for wide in (1.15,1.3,1.45,1.6):
    print('wide',wide); 
    for b in (2,3,4,5): lloyd_tied(3,b,iters=15,wide=wide)
    for b in (3,4): lloyd1(3,b,iters=15,n=1200,wide=wide)
