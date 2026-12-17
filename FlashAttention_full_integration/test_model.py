"""Teacher-forced logits and independent greedy generation."""
import csv
import torch
from dispatch import MODES
from model_utils import parser, load_model, prefill, decode
from transformers_adapter import select_mode, check_calls

@torch.inference_mode()
def trajectory(model, ids, mode, steps, forced=None):
    select_mode(model, mode)
    cache, logits = prefill(model, ids)
    scores, tokens = [logits.float()], [logits.argmax(-1)]
    for i in range(steps-1):
        token = tokens[-1] if forced is None else forced[i]
        cache, logits = decode(model, token, cache, ids.shape[1]+i+1)
        scores.append(logits.float())
        tokens.append(logits.argmax(-1))
    check_calls(mode, model.config.num_hidden_layers, steps)
    return torch.cat(scores, dim=1), tokens

@torch.inference_mode()
def main():
    p = parser(); p.set_defaults(steps=16); a = p.parse_args()
    if a.steps < 2:
        p.error('steps must be >= 2')
    model = load_model(a)
    torch.manual_seed(42)
    failed = 0
    with open('model_correctness.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['N','mode','phase','max_abs','rel_l2','top1','greedy_exact','status'])
        for n in (17,65,150,513,1024):
            ids = torch.randint(0, model.config.vocab_size, (1,n), device='cuda')
            ref, tokens = trajectory(model, ids, 'baseline', a.steps)
            for mode in MODES[1:]:
                out, _ = trajectory(model, ids, mode, a.steps, tokens)
                _, greedy = trajectory(model, ids, mode, a.steps)
                exact = torch.equal(torch.cat(tokens,1), torch.cat(greedy,1))
                for phase, r, x in [('prefill',ref[:,:1],out[:,:1]), ('decode',ref[:,1:],out[:,1:])]:
                    diff = x-r
                    rel = (diff.norm()/r.norm().clamp_min(1e-12)).item()
                    top1 = (x.argmax(-1)==r.argmax(-1)).float().mean().item()
                    passed = bool(torch.isfinite(x).all()) and rel <= .01 and top1 >= .95
                    failed += not passed
                    row = [n,mode,phase,diff.abs().max().item(),rel,top1,exact,'PASS' if passed else 'FAIL']
                    w.writerow(row); f.flush(); print(row, flush=True)
    if failed:
        raise SystemExit(1)

if __name__ == '__main__': main()
