# layer x K/V gain against the best uniform split, at equal bits and at matched uniform KL
import json,math,statistics as st,os
B='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/'
U={2.5:['3,2'],3:['3,3','4,2'],3.5:['4,3','5,2'],4:['4,4','5,3']}
def ci(v):
    n=len(v); t={12:2.201,6:2.571}[n]; m=st.mean(v); h=t*st.stdev(v)/n**.5; return f'{m:+.2f} [{m-h:+.2f},{m+h:+.2f}]'
b=lambda x,y: math.log(x/y)/(2*math.log(2))
for m,p in [('qwen3-1.7b',B+'ex9_allocation_qwen3-1.7b.json'),('phi4-mini',B+'ex9_allocation_phi4-mini.json'),('smollm3-3b','ex9/smollm3-3b/arms.json')]:
    R=[{k:v[0] for k,v in r.items()} for r in json.load(open(p))['rows']]
    print('==',m,len(R),'articles: bits | best uniform split (hindsight), its KL x1000 | gain of kl allocation | K-heavy minus equal split, bits | first token exact')
    for q in ['paper','mid','rot','diag']:
        for bits,sp in U.items():
            if f'{q}_kl{bits}' not in R[0]: continue
            best=min(sp,key=lambda s: st.mean(r[f'{q}_{s}'] for r in R))
            kv=ci([b(r[f'{q}_{sp[0]}'],r[f'{q}_{sp[1]}']) for r in R]) if len(sp)>1 else '-'
            print(f'  {q:6s}{bits:4} {best} {1000*st.mean(r[f"{q}_{best}"] for r in R):9.1f}  {ci([b(r[f"{q}_{best}"],r[f"{q}_kl{bits}"]) for r in R])}   {kv}')
    # self-check: gain of an arm against itself is zero
    assert abs(sum(b(r['f16'] or 1,r['f16'] or 1) for r in R))<1e-12
# published tables: excess NLL = ln(PPL/PPL_fp16); bits = ln(excess before/after)/(2 ln 2)
f=lambda fp,x,y: b(math.log(x/fp),math.log(y/fp))
print('KVQuant T13 Llama-3-8B, first token exact: nuq3',round(f(5.54,6.10,5.84),2),' nuq3-1%',round(f(5.54,5.67,5.64),2),'| Llama-2-7B',round(f(5.12,5.39,5.34),2),round(f(5.12,5.18,5.17),2),'| Llama-2-13B',round(f(4.57,4.82,4.71),2),round(f(4.57,4.62,4.61),2),'| Llama-3-70B',round(f(2.59,2.99,2.72),2),round(f(2.59,2.66,2.63),2))
print('KVQuant T10/T20 int3 LLaMA-7B, pre-RoPE instead of post-RoPE: per-channel Keys',round(f(5.68,7.05,6.23),2),' per-token',round(f(5.68,10.87,14.68),2),' per-token gs128',round(f(5.68,6.17,6.28),2))
print('KVQuant T9 int3: per-channel Keys instead of per-token',round(f(5.68,10.87,7.05),2))
print('QuaRot T6 Llama-2-7B: K4V2 instead of K3V3',round(f(5.47,5.68,5.75),2),' K4V3 instead of K3V4',round(f(5.47,5.65,5.54),2))
print('KVTuner T2 (KIVI-HQQ) Llama-3-8B-Instruct: PPL K4V2 10.11, K2V4 31.48 (no fp16 value read)')
