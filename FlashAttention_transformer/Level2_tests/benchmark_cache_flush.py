"""Level 2 CUDA Graph cache sensitivity: same FP16 BNHD output contract as benchmark.py."""
import argparse
import csv
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from flash_attention import flash_attention


def timing_pair(fn, flush_buffer, warmup, iters, repeats):
    # External events become actual event record nodes in the graph.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, event_sets = {}, {}
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
        flush_buffer.add_(1)
    stream.synchronize()
    for mode in ('warm', 'cold'):
        events = [(torch.cuda.Event(enable_timing=True, external=True),
                   torch.cuda.Event(enable_timing=True, external=True))
                  for _ in range(iters)]
        with torch.cuda.stream(stream):
            for a, b in events:
                a.record(); b.record()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for a, b in events:
                if mode == 'cold':
                    flush_buffer.add_(1)
                a.record()
                fn()
                b.record()
        graphs[mode], event_sets[mode] = graph, events
    samples = {'warm': [], 'cold': []}
    with torch.cuda.stream(stream):
        for rep in range(repeats):
            modes = ('warm', 'cold') if rep % 2 == 0 else ('cold', 'warm')
            for mode in modes:
                # One untimed replay warms the graph's own memory addresses.
                graphs[mode].replay()
                stream.synchronize()
                graphs[mode].replay()
                stream.synchronize()
                times = [a.elapsed_time(b) for a, b in event_sets[mode]]
                if not all(t > 0 for t in times):
                    raise RuntimeError('Invalid graph event timing')
                samples[mode].append(statistics.mean(times))
    torch.cuda.current_stream().wait_stream(stream)
    return samples


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iters', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--flush-mib', type=int, default=256)
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    assert args.warmup > 0 and args.iters > 0 and args.repeats > 0 and args.flush_mib > 0
    torch.manual_seed(42)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    l2 = getattr(props, 'L2_cache_size', getattr(props, 'l2_cache_size', None))
    flush_bytes = args.flush_mib * 1024**2
    if l2 and flush_bytes < 4*l2:
        raise ValueError('Use a flush buffer at least four times the reported L2 size.')
    print('GPU:', props.name, 'Torch:', torch.__version__, 'CUDA:', torch.version.cuda,
          'CC:', torch.cuda.get_device_capability(), 'L2 bytes:', l2,
          'flush MiB:', args.flush_mib, 'settings:', vars(args), flush=True)
    flush_buffer = torch.zeros(flush_bytes // 4, dtype=torch.int32, device='cuda')
    flush_buffer.add_(1)
    torch.cuda.synchronize()
    cases = [('MHA', 4, 8, 8, n, 64, False) for n in (256, 1024, 2048, 4096)]
    cases += [('GQA', 4, 8, 2, 4096, 64, False),
              ('causal_GQA', 4, 8, 2, 4096, 64, True),
              ('Qwen_prefill', 1, 14, 2, 150, 64, True),
              ('Qwen_prefill', 1, 14, 2, 4096, 64, True)]
    cases = [cases[0], cases[6]]
    if args.quick:
        cases = cases[:1]
    out = Path(__file__).resolve().parent / ('level2_cache_graph_quick_results' if args.quick else 'level2_cache_graph_results')
    out.mkdir(exist_ok=True)
    fields = ['suite','B','Hq','Hkv','N','D','causal','method','layout','warps','cache',
              'flush_mib','time_ms','min_ms','max_ms','repeat_means_ms','effective_TFLOPS',
              'status','error','speedup_vs_sdpa','cache_penalty_pct']
    comparison_fields = ['suite','B','Hq','Hkv','N','D','causal','layout','method',
                         'warm_ms','cold_ms','cache_penalty_pct','warm_speedup_vs_sdpa','cold_speedup_vs_sdpa']
    count = skipped = 0
    with (out/'benchmark_cache_graph.csv').open('w', newline='') as f, \
         (out/'cache_comparison.csv').open('w', newline='') as cf:
        writer = csv.DictWriter(f, fieldnames=fields)
        comparison = csv.DictWriter(cf, fieldnames=comparison_fields)
        writer.writeheader(); comparison.writeheader()
        for suite,B,Hq,Hkv,N,D,causal in cases:
            nc = tuple(torch.randn(B,N,h,D,device='cuda',dtype=torch.float16).transpose(1,2)
                       for h in (Hq,Hkv,Hkv))
            cont = tuple(x.contiguous() for x in nc)
            base = dict(suite=suite,B=B,Hq=Hq,Hkv=Hkv,N=N,D=D,causal=causal)
            print('\nCASE:', base, flush=True)
            results = []
            def sdpa(xs):
                return F.scaled_dot_product_attention(*xs, dropout_p=0., is_causal=causal,
                    enable_gqa=Hq!=Hkv).transpose(1,2).contiguous()
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for layout,xs,suffix in (('BHND',cont,''),('BNHD_view',nc,'_strided')):
                    methods = [(f'V32_4W{suffix}',4,lambda: flash_attention(*xs,4,causal)),
                               (f'SDPA_flash{suffix}','',lambda: sdpa(xs))]
                    for name,w,fn in methods:
                        row = dict(base,method=name,layout=layout,warps=w,flush_mib=args.flush_mib)
                        try:
                            o = fn()
                            torch.cuda.synchronize()
                        except RuntimeError as e:
                            msg = str(e).lower()
                            if name.startswith('SDPA') and ('no available kernel' in msg or 'no viable backend' in msg):
                                for mode in ('warm','cold'):
                                    results.append(dict(row,cache=mode,status='UNSUPPORTED',error=str(e)))
                                skipped += 2
                                print(name, 'UNSUPPORTED', e, flush=True)
                                continue
                            raise
                        assert o.shape == (B,N,Hq,D) and o.dtype == torch.float16 and o.is_contiguous()
                        assert torch.isfinite(o).all().item()
                        del o
                        samples = timing_pair(fn,flush_buffer,args.warmup,args.iters,args.repeats)
                        warm,cold = (statistics.median(samples[m]) for m in ('warm','cold'))
                        penalty = (cold/warm-1)*100
                        pairs = N*(N+1)//2 if causal else N*N
                        for mode,ms in (('warm',warm),('cold',cold)):
                            results.append(dict(row,cache=mode,time_ms=ms,min_ms=min(samples[mode]),
                                max_ms=max(samples[mode]),repeat_means_ms=';'.join(map(str,samples[mode])),
                                effective_TFLOPS=4*B*Hq*pairs*D/(ms*1e9),status='OK',cache_penalty_pct=penalty))
                            count += 1
                        print(f'{name:28s} warm={warm:.6f} ms cold={cold:.6f} ms penalty={penalty:+.2f}%',flush=True)
            baselines = {(r['layout'],r['cache']):r['time_ms'] for r in results
                         if r['method'].startswith('SDPA') and r['status']=='OK'}
            pairs_by_method = {}
            for r in results:
                key = (r['layout'],r['cache'])
                if r['status']=='OK':
                    if key in baselines:
                        r['speedup_vs_sdpa'] = baselines[key]/r['time_ms']
                    pairs_by_method.setdefault((r['layout'],r['method']),{})[r['cache']] = r
                writer.writerow(r)
            for (layout,name),pair in pairs_by_method.items():
                if 'warm' not in pair or 'cold' not in pair:
                    continue
                a,b = pair['warm'],pair['cold']
                comparison.writerow(dict(base,layout=layout,method=name,warm_ms=a['time_ms'],
                    cold_ms=b['time_ms'],cache_penalty_pct=b['cache_penalty_pct'],
                    warm_speedup_vs_sdpa=a.get('speedup_vs_sdpa',''),cold_speedup_vs_sdpa=b.get('speedup_vs_sdpa','')))
            f.flush(); cf.flush()
    assert count+skipped == len(cases)*8
    print(f'FINISHED: {count} timed, {skipped} unsupported, {len(cases)*8} planned; results={out}',flush=True)


if __name__ == '__main__':
    main()
