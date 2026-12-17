import csv
import statistics
import time
import torch
from dispatch import MODES
from model_utils import parser, load_model, prefill, decode
from transformers_adapter import select_mode, check_calls, STATS

def timed(fn):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall = time.perf_counter()
    start.record(); result = fn(); end.record(); end.synchronize()
    return result, start.elapsed_time(end), (time.perf_counter()-wall)*1000

def run(model, ids, steps):
    def first():
        cache, logits = prefill(model, ids)
        return cache, logits.argmax(-1)
    (cache, token), ttft, wall_first = timed(first)
    def rest():
        nonlocal cache, token
        for i in range(steps-1):
            cache, logits = decode(model, token, cache, ids.shape[1]+i+1)
            token = logits.argmax(-1)
    _, dt, wall_rest = timed(rest)
    return ttft, dt, wall_first, wall_rest

@torch.inference_mode()
def main():
    p = parser(); p.add_argument('--repeats', type=int, default=5); p.add_argument('--warmup', type=int, default=2); a = p.parse_args()
    if a.steps < 2 or a.repeats < 1 or a.warmup < 1:
        p.error('Invalid benchmark counts')
    model = load_model(a); layers = model.config.num_hidden_layers
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
    fields = ['N','mode','prefill_warps','decode_warps','splits','ttft_ms','tpot_ms','tokens_per_s','wall_ttft_ms','wall_tpot_ms','wall_tokens_per_s','peak_allocated_MiB','v32_calls','v11_calls','adapter_sdpa_calls']
    with open('benchmark_model.csv','w',newline='') as f:
        w = csv.writer(f); w.writerow(fields)
        for n in (37,128,256,513,1024,2048,4096):
            ids = torch.randint(0,model.config.vocab_size,(1,n),device='cuda')
            for mode in MODES:
                for _ in range(a.warmup):
                    select_mode(model,mode); run(model,ids,a.steps); check_calls(mode,layers,a.steps)
                samples, peaks = [], []
                for _ in range(a.repeats):
                    select_mode(model,mode); torch.cuda.reset_peak_memory_stats()
                    samples.append(run(model,ids,a.steps)); check_calls(mode,layers,a.steps)
                    peaks.append(torch.cuda.max_memory_allocated()/2**20)
                t,d,wt,wd = [statistics.median(x[i] for x in samples) for i in range(4)]
                row = [n,mode,a.prefill_warps,a.decode_warps,a.splits,t,d/(a.steps-1),a.steps*1000/statistics.median(x[0]+x[1] for x in samples),wt,wd/(a.steps-1),a.steps*1000/statistics.median(x[2]+x[3] for x in samples),max(peaks),STATS['v32'],STATS['v11'],STATS['sdpa']]
                w.writerow(row); f.flush(); print(dict(zip(fields,row)),flush=True)

if __name__ == '__main__': main()
