"""V32 vs forced PyTorch Flash SDPA, same FP16 inputs and BNHD output contract."""
import argparse
import csv
import statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from flash_attention import flash_attention


def timing(fn,warmup,iters,repeats):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(repeats):
        a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters): fn()
        b.record(); b.synchronize(); samples.append(a.elapsed_time(b)/iters)
    return statistics.median(samples),min(samples),max(samples)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--warmup',type=int,default=20); p.add_argument('--iters',type=int,default=100); p.add_argument('--repeats',type=int,default=3); p.add_argument('--quick',action='store_true'); args=p.parse_args()
    assert args.warmup>=0 and args.iters>0 and args.repeats>0
    torch.manual_seed(42)
    print('GPU:',torch.cuda.get_device_name(), 'Torch:',torch.__version__, 'CUDA:',torch.version.cuda, 'CC:',torch.cuda.get_device_capability())
    # 26 configurations, each with 2 layouts x 3 methods = 156 tests.
    cases=[('MHA',4,8,8,N,64,False) for N in (1024,4096)]
    cases += [('GQA',4,8,2,N,D,False) for N in (256,1024,4096) for D in (32,64,128)]
    cases += [('causal_GQA',4,8,2,N,D,True) for N in (256,1024,4096) for D in (32,64,128)]
    cases += [('Qwen_prefill',1,14,2,N,64,True) for N in (37,150,513,1027,2048,4096)]
    assert len(cases)==26
    if args.quick: cases=[cases[i] for i in (0,2,11,20)]
    path=Path(__file__).with_name('benchmark_transformer_quick.csv' if args.quick else 'benchmark_transformer.csv')
    fields=['suite','B','Hq','Hkv','N','D','causal','method','layout','warps','time_ms','min_ms','max_ms','effective_TFLOPS','status','error','speedup_vs_sdpa']
    count=0; skipped=0
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for suite,B,Hq,Hkv,N,D,causal in cases:
            nc=tuple(torch.randn(B,N,h,D,device='cuda',dtype=torch.float16).transpose(1,2) for h in (Hq,Hkv,Hkv))
            cont=tuple(x.contiguous() for x in nc)
            # Both layouts contain identical logical Q/K/V values.
            methods=[]
            def sdpa(xs):
                return F.scaled_dot_product_attention(*xs,dropout_p=0.,is_causal=causal,enable_gqa=Hq!=Hkv).transpose(1,2).contiguous()
            for layout,xs,suffix in (('BHND',cont,''),('BNHD_view',nc,'_strided')):
                for w in (2,4):
                    methods.append((f'V32_{w}W{suffix}',layout,w,lambda w=w,xs=xs:flash_attention(*xs,w,causal)))
                methods.append((f'SDPA_flash{suffix}',layout,'',lambda xs=xs:sdpa(xs)))
            print(f'\n{suite}: B={B} Hq/Hkv={Hq}/{Hkv} N={N} D={D} causal={causal}',flush=True)
            results=[]
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for name,layout,w,fn in methods:
                    row=dict(suite=suite,B=B,Hq=Hq,Hkv=Hkv,N=N,D=D,causal=causal,method=name,layout=layout,warps=w)
                    try:
                        o=fn(); torch.cuda.synchronize()
                    except RuntimeError as e:
                        # Only allow unavailable forced Flash backend to be skipped; never silently fallback.
                        msg=str(e).lower()
                        if name.startswith('SDPA') and ('no available kernel' in msg or 'no viable backend' in msg):
                            results.append(dict(row,status='UNSUPPORTED',error=str(e))); skipped+=1; print(name,'UNSUPPORTED',e); continue
                        raise
                    assert o.shape==(B,N,Hq,D) and o.dtype==torch.float16 and o.is_contiguous()
                    assert torch.isfinite(o).all().item()
                    del o
                    ms,lo,hi=timing(fn,args.warmup,args.iters,args.repeats)
                    pairs=N*(N+1)//2 if causal else N*N
                    tf=4*B*Hq*pairs*D/(ms*1e9)
                    results.append(dict(row,time_ms=ms,min_ms=lo,max_ms=hi,effective_TFLOPS=tf,status='OK')); count+=1
                    print(f'{name:30s} {ms:10.6f} ms {tf:9.3f} effective TFLOPS',flush=True)
            # Speedup uses the SDPA baseline with the same input layout.
            baselines={r['layout']:r['time_ms'] for r in results if r['method'].startswith('SDPA') and r['status']=='OK'}
            for r in results:
                if r['status']=='OK' and r['layout'] in baselines:
                    r['speedup_vs_sdpa']=baselines[r['layout']]/r['time_ms']
                writer.writerow(r)
            f.flush()
    assert count+skipped==len(cases)*6
    print(f'FINISHED: {count} timed, {skipped} unsupported, {len(cases)*6} planned; CSV={path}')

if __name__=='__main__': main()
