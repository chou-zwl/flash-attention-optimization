"""End-to-end GPU timing; synthetic unpadded prompts, cached greedy decode."""
import argparse,csv,statistics
import torch
from transformers import AutoModelForCausalLM
from transformers_adapter import register_backend,STATS


def timed(fn):
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record(); result=fn(); end.record(); end.synchronize()
    return result,start.elapsed_time(end)


def run(model,ids,steps):
    # TTFT includes full prefill and first greedy token selection, not tokenization.
    def prefill():
        o=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=True,logits_to_keep=1)
        return o.past_key_values,o.logits[:,-1:].argmax(-1)
    (cache,token),ttft=timed(prefill)
    def decode():
        nonlocal cache,token
        for i in range(steps-1):
            mask=torch.ones((ids.shape[0],ids.shape[1]+i+1),device=ids.device,dtype=ids.dtype)
            o=model(input_ids=token,attention_mask=mask,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=o.past_key_values; token=o.logits[:,-1:].argmax(-1)
    _,decode_ms=timed(decode)
    return ttft,decode_ms

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B'); p.add_argument('--warps',type=int,default=4); p.add_argument('--steps',type=int,default=32); p.add_argument('--repeats',type=int,default=5); a=p.parse_args()
    assert a.steps>=2 and a.repeats>=1
    backend=register_backend(a.warps)
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    torch.manual_seed(42)
    fields=['B','N','backend','warps','ttft_ms','decode_ms_per_token','tokens_per_s','peak_allocated_MiB','v32_calls','fallback_calls']
    with open('benchmark_model.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for n in (37,128,256,513,1024,2048,4096):
            ids=torch.randint(0,model.config.vocab_size,(1,n),device='cuda')
            for name in ('sdpa',backend):
                model.set_attn_implementation(name)
                for _ in range(2): run(model,ids,a.steps)
                samples=[]; peaks=[]; STATS.clear()
                for _ in range(a.repeats):
                    torch.cuda.reset_peak_memory_stats()
                    samples.append(run(model,ids,a.steps))
                    peaks.append(torch.cuda.max_memory_allocated()/2**20)
                t=statistics.median(x[0] for x in samples); d=statistics.median(x[1] for x in samples)
                total=statistics.median(sum(x) for x in samples)
                if name==backend:
                    assert STATS['v32']==a.repeats*model.config.num_hidden_layers, STATS
                    assert STATS['sdpa']==a.repeats*(a.steps-1)*model.config.num_hidden_layers, STATS
                row=dict(B=1,N=n,backend=name,warps=a.warps if name==backend else '',ttft_ms=t,decode_ms_per_token=d/(a.steps-1),tokens_per_s=a.steps*1000/total,peak_allocated_MiB=max(peaks),v32_calls=STATS['v32'],fallback_calls=STATS['sdpa'])
                writer.writerow(row); f.flush(); print(row,flush=True)

if __name__=='__main__': main()
