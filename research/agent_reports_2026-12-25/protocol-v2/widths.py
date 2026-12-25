"""Which widths the ex11 age rule really uses, and how far below the budget it stays (512 tokens)."""
import sys, torch
src=open(sys.argv[1]+'/benchmarks/exploratory/code/run_tokens_harness.py').read()
a=src.index('AGE = ('); b=src.index('def token_attention('); c=src.index('def cuttable('); e=src.index('def token_bits(')
exec('import torch\n'+src[a:c]+src[e:b])
err=code_tables(128)[1]
for mean in (3,4):
    cap=torch.full((512,),8); low=[]
    for t0 in range(0,512,64):
        t1=t0+64; age=t0//64-torch.arange(t1)//64
        w=torch.tensor(AGE,dtype=torch.float64)[age.clamp(max=3)]*(1-1e-6*torch.arange(t1)/512); w[0]=FIRST
        bits=token_bits(w,mean*t1,cap[:t1],err); cap[:t1]=bits; low.append(round(mean-float(bits.double().mean()),4))
    print(mean,'bits; last step, widths and counts:',{int(x):int((bits==x).sum()) for x in bits.unique()},'newest block',float(bits[-64:].double().mean()),'below budget per step',low)
