"""Compare identical Qwen weights with SDPA and V32, including cached generation."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers_adapter import register_backend, STATS

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B'); p.add_argument('--warps',type=int,default=4); a=p.parse_args()
    backend=register_backend(a.warps)
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    tok=AutoTokenizer.from_pretrained(a.model)
    torch.manual_seed(42)
    for n in (17,65,150,513,1024):
        ids=torch.randint(0,model.config.vocab_size,(1,n),device='cuda')
        model.set_attn_implementation('sdpa')
        ref=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits.float()
        model.set_attn_implementation(backend); STATS.clear()
        out=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits.float()
        diff=out-ref; rel=(diff.norm()/ref.norm().clamp_min(1e-12)).item()
        top1=(out.argmax(-1)==ref.argmax(-1)).float().mean().item()
        top5=(out.topk(5).indices.unsqueeze(-1)==ref.topk(5).indices.unsqueeze(-2)).any(-1).float().mean().item()
        print(f'N={n} max_abs={diff.abs().max().item():.6f} relL2={rel:.6f} top1={top1:.4f} top5_overlap={top5:.4f} calls={dict(STATS)}')
        assert STATS['v32']==model.config.num_hidden_layers, 'Prefill did not use V32 in every layer'
        assert torch.isfinite(out).all() and rel<=0.01 and top1>=0.95
        del ref,out,diff
    ids=tok('Explain how GPU parallel computing works.',return_tensors='pt').input_ids.cuda()
    results=[]
    for name in ('sdpa',backend):
        model.set_attn_implementation(name); STATS.clear()
        out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=16,do_sample=False,use_cache=True)
        results.append(out)
        print(name,dict(STATS),tok.decode(out[0],skip_special_tokens=True))
        if name==backend: assert STATS['v32']>0 and STATS['sdpa']>0, 'Expected prefill and decode paths'
    print('Greedy exact match:',torch.equal(*results))
    # Greedy divergence can result from near-tied logits; report separately from numeric checks.

if __name__=='__main__': main()
