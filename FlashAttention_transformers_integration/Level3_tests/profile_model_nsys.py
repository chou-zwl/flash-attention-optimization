"""Level 3 NSYS profiling for Qwen2.5-0.5B (Transformers 4.57.1).
Run beside the final transformers_adapter.py and Level 2 extension.
Capture with nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi
--capture-range-end=stop -o level3 python profile_model_nsys.py
"""
import argparse
from contextlib import contextmanager
import torch
from transformers import AutoModelForCausalLM
from transformers_adapter import register_backend, STATS


@contextmanager
def nvtx(name, enabled=True):
    if enabled:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if enabled:
            torch.cuda.nvtx.range_pop()


def install_hooks(model):
    """Mark non-overlapping leaf modules and enclosing attention/MLP modules."""
    handles = []
    names = {'self_attn', 'mlp', 'q_proj', 'k_proj', 'v_proj', 'o_proj',
             'gate_proj', 'up_proj', 'down_proj', 'input_layernorm',
             'post_attention_layernorm', 'norm', 'rotary_emb', 'lm_head', 'embed_tokens'}
    for name, module in model.named_modules():
        if name.rsplit('.', 1)[-1] not in names:
            continue
        def pre(mod, args, label=name):
            torch.cuda.nvtx.range_push(label)
        def post(mod, args, output):
            torch.cuda.nvtx.range_pop()
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post, always_call=True))
    return handles


def run(model, ids, steps, mark=False):
    with nvtx('Prefill', mark):
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        token = out.logits[:, -1:].argmax(-1)
    with nvtx('Decode', mark):
        for i in range(steps - 1):
            with nvtx(f'Decode_step_{i+1}', mark):
                mask = torch.ones((ids.shape[0], ids.shape[1]+i+1),
                                  device=ids.device, dtype=ids.dtype)
                out = model(input_ids=token, attention_mask=mask,
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                token = out.logits[:, -1:].argmax(-1)


def check_calls(name, backend, layers, steps):
    if name == backend:
        expected = {'v32': layers, 'sdpa': layers*(steps-1)}
        if dict(STATS) != expected:
            raise RuntimeError(f'Unexpected backend dispatch: {dict(STATS)} != {expected}')


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--no-module-nvtx', action='store_true',
                   help='Disable module hooks for a less instrumented timeline')
    args = p.parse_args()
    if args.warmup < 1 or args.steps < 2:
        p.error('warmup >= 1 and steps >= 2 required')
    backend = register_backend(4)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    layers = model.config.num_hidden_layers
    torch.manual_seed(42)
    prompts = {n: torch.randint(0, model.config.vocab_size, (1,n), device='cuda')
               for n in (150,1024,4096)}
    cases = [(n,name) for n in prompts for name in ('sdpa',backend)]
    # Warm up every case before capture, including the custom kernel.
    for n,name in cases:
        model.set_attn_implementation(name)
        for _ in range(args.warmup):
            STATS.clear()
            run(model,prompts[n],args.steps)
            check_calls(name,backend,layers,args.steps)
        torch.cuda.synchronize()
        print(f'Warmup complete: N={n} {name}', flush=True)
    handles = [] if args.no_module_nvtx else install_hooks(model)
    results = []
    torch.cuda.synchronize()
    try:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
        try:
            for n,name in cases:
                model.set_attn_implementation(name)
                STATS.clear()
                with nvtx(f'N{n}_{name}'):
                    run(model,prompts[n],args.steps,mark=True)
                    # Deliberate boundary, not part of model inference.
                    with nvtx('profile_boundary_sync'):
                        torch.cuda.synchronize()
                check_calls(name,backend,layers,args.steps)
                results.append((n,name,dict(STATS)))
        finally:
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    finally:
        for h in handles:
            h.remove()
    for n,name,counts in results:
        print(f'N={n} backend={name} adapter_calls={counts}',flush=True)
    print('All six profiling scenarios completed.',flush=True)


if __name__ == '__main__':
    main()
