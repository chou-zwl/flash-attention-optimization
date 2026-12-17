"""Reproduce Task 14 N=150 and inspect teacher-forced and greedy divergence."""
import csv
from pathlib import Path
import torch
from dispatch import MODES
from model_utils import parser, load_model
from test_model import trajectory

@torch.inference_mode()
def main():
    p = parser()
    p.set_defaults(steps=16)
    a = p.parse_args()
    if a.steps < 2:
        p.error('steps must be >= 2')
    model = load_model(a)
    torch.manual_seed(42)
    # Replay earlier cases, including their forward calls, to preserve RNG order.
    for n in (17, 65, 150):
        ids = torch.randint(0, model.config.vocab_size, (1, n), device='cuda')
        ref, tokens = trajectory(model, ids, 'baseline', a.steps)
        if n == 150:
            break
        for mode in MODES[1:]:
            trajectory(model, ids, mode, a.steps, tokens)
            trajectory(model, ids, mode, a.steps)
    path = Path('results_light')
    path.mkdir(exist_ok=True)
    fields = ['mode','step','phase','kv_len','input_token','ref_top1','ref_top2','custom_top1','ref_top1_logit','ref_top2_logit','ref_margin','custom_logit_at_ref_top1','ref_logit_at_custom_top1','custom_logit_at_custom_top1','ref_pair_margin','custom_pair_margin','pair_margin_change','max_abs','rel_l2','finite','top1_match','greedy_token','greedy_match']
    print('GPU:', torch.cuda.get_device_name(0), 'settings:', vars(a), flush=True)
    print('N=150 prompt IDs:', ids.cpu().tolist(), flush=True)
    with (path/'diagnose_n150.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for mode in MODES[1:]:
            out, _ = trajectory(model, ids, mode, a.steps, tokens)
            _, greedy = trajectory(model, ids, mode, a.steps)
            mismatches, greedy_mismatches = [], []
            for i in range(a.steps):
                r, x = ref[0,i], out[0,i]
                vals, inds = r.topk(2)
                # argmax is used for parity with the original test, including ties.
                b, c = int(r.argmax()), int(x.argmax())
                t = int(inds[1] if int(inds[0]) == b else inds[0])
                diff = x-r
                rm = float(r[b]-r[c]); xm = float(x[b]-x[c])
                g = int(greedy[i].item())
                row = dict(mode=mode,step=i,phase='prefill' if i==0 else 'decode',kv_len=150+i,input_token=int(tokens[i-1].item()) if i else '',ref_top1=b,ref_top2=t,custom_top1=c,ref_top1_logit=float(r[b]),ref_top2_logit=float(r[t]),ref_margin=float(r[b]-r[t]),custom_logit_at_ref_top1=float(x[b]),ref_logit_at_custom_top1=float(r[c]),custom_logit_at_custom_top1=float(x[c]),ref_pair_margin=rm,custom_pair_margin=xm,pair_margin_change=xm-rm,max_abs=float(diff.abs().max()),rel_l2=float(diff.norm()/r.norm().clamp_min(1e-12)),finite=bool(torch.isfinite(x).all()),top1_match=b==c,greedy_token=g,greedy_match=b==g)
                w.writerow(row)
                if b != c:
                    mismatches.append(i)
                    print('FORCED MISMATCH:', row, flush=True)
                if b != g:
                    greedy_mismatches.append(i)
            for phase,r,x in [('prefill',ref[:,:1],out[:,:1]),('decode',ref[:,1:],out[:,1:])]:
                diff=x-r
                rel=float(diff.norm()/r.norm().clamp_min(1e-12))
                top1=float((x.argmax(-1)==r.argmax(-1)).float().mean())
                passed=bool(torch.isfinite(x).all()) and rel<=.01 and top1>=.95
                print(mode,phase,'max_abs=',float(diff.abs().max()),'rel_l2=',rel,'top1=',top1,'status=', 'PASS' if passed else 'FAIL',flush=True)
            print(mode,'forced mismatch steps:',mismatches,'greedy mismatch steps:',greedy_mismatches,flush=True)
            f.flush()
    print('Saved:',path/'diagnose_n150.csv',flush=True)

if __name__ == '__main__':
    main()
