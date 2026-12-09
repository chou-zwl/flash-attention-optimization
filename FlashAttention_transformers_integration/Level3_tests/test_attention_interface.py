"""Check registration, output layout and dispatch independently of model weights."""
import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers_adapter import register_backend, STATS
from transformers.integrations.sdpa_attention import sdpa_attention_forward

class MockAttention(nn.Module):
    is_causal = True
    num_key_value_groups = 7

@torch.inference_mode()
def main():
    torch.manual_seed(42)
    fn = ALL_ATTENTION_FUNCTIONS[register_backend()]
    module = MockAttention().eval()
    def tensor(h,n,dtype=torch.float16):
        return torch.randn(2,n,h,64,device='cuda',dtype=dtype).transpose(1,2)
    for name,n,m,masked,dtype,expected in [
        ('prefill',150,150,False,torch.float16,'v32'),
        ('short prefill',17,17,False,torch.float16,'v32'),
        ('decode',1,151,False,torch.float16,'sdpa'),
        ('padding mask',37,37,True,torch.float16,'sdpa'),
        ('fp32',37,37,False,torch.float32,'sdpa')]:
        q,k,v = tensor(14,n,dtype),tensor(2,m,dtype),tensor(2,m,dtype)
        mask = None
        if masked:
            mask = torch.ones(2,1,n,m,device='cuda',dtype=torch.bool).tril()
            mask[0,:,:, -1] = False
        STATS.clear()
        out,w = fn(module,q,k,v,mask,scaling=0.125)
        ref,_ = sdpa_attention_forward(module,q,k,v,mask,scaling=0.125)
        torch.cuda.synchronize()
        assert STATS == {expected:1}, STATS
        assert out.shape == (2,n,14,64) and out.dtype == dtype and w is None
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out,ref,atol=0.005,rtol=0.005)
        print(f'PASS {name}: {dict(STATS)}')

if __name__ == '__main__': main()
