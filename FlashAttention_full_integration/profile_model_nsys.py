import torch
from contextlib import contextmanager
from dispatch import MODES
from model_utils import parser, load_model, prefill, decode
from transformers_adapter import select_mode, check_calls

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
        cache, logits = prefill(model, ids)
        token = logits.argmax(-1)
    with nvtx('Decode', mark):
        for i in range(steps-1):
            with nvtx(f'Decode_step_{i+1}', mark):
                cache, logits = decode(model, token, cache, ids.shape[1]+i+1)
                token = logits.argmax(-1)

@torch.inference_mode()
def main():
    p = parser(); p.set_defaults(steps=8); p.add_argument('--no-module-nvtx', action='store_true'); a = p.parse_args()
    if a.steps < 2: p.error('steps must be >= 2')
    model = load_model(a); layers = model.config.num_hidden_layers
    torch.manual_seed(42)
    prompts = {n: torch.randint(0,model.config.vocab_size,(1,n),device='cuda') for n in (150,1024,4096)}
    for n, ids in prompts.items():
        for mode in MODES:
            select_mode(model,mode); run(model,ids,a.steps); check_calls(mode,layers,a.steps)
    torch.cuda.synchronize()
    handles = [] if a.no_module_nvtx else install_hooks(model)
    try:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
        try:
            for n, ids in prompts.items():
                for mode in MODES:
                    select_mode(model,mode)
                    with nvtx(f'N{n}_{mode}'):
                        run(model,ids,a.steps,True)
                        torch.cuda.synchronize()
                    check_calls(mode,layers,a.steps)
        finally:
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    finally:
        for h in handles: h.remove()

if __name__ == '__main__': main()
