"""V32 transformer adaptation: full FP64 reference, no GPU timing."""
import itertools
import math
import torch
from flash_attention import flash_attention, flash_attn_cuda


def inputs(B, Hq, Hkv, N, D, layout):
    def make(H, kind):
        if kind == 'BHND':
            return torch.randn(B,H,N,D,device='cuda',dtype=torch.float16)
        if kind == 'BNHD':
            return torch.randn(B,N,H,D,device='cuda',dtype=torch.float16).transpose(1,2)
        if kind == 'padded':
            return torch.randn(B,H,N,D+8,device='cuda',dtype=torch.float16)[...,:D]
        if kind == 'offset':
            return torch.randn(B,H,N,D+8,device='cuda',dtype=torch.float16)[...,8:]
        if kind == 'token_slice':
            return torch.randn(B,H,2*N,D,device='cuda',dtype=torch.float16)[:,:,::2,:]
        raise ValueError(kind)
    kinds = ('BNHD','padded','offset') if layout == 'mixed' else (layout,)*3
    return tuple(make(h,k) for h,k in zip((Hq,Hkv,Hkv),kinds))


def reference(q,k,v,causal):
    group=q.shape[1]//k.shape[1]
    q=q.double(); k=k.double().repeat_interleave(group,dim=1); v=v.double().repeat_interleave(group,dim=1)
    s=(q@k.transpose(-1,-2))/math.sqrt(q.shape[-1])
    if causal:
        mask=torch.ones(q.shape[2],k.shape[2],device=q.device,dtype=torch.bool).triu(1)
        s.masked_fill_(mask,float('-inf'))
    return (s.softmax(-1)@v).transpose(1,2).contiguous()


def check(o,ref):
    assert o.shape==ref.shape and o.device==ref.device
    assert o.dtype==torch.float16 and o.is_contiguous()
    assert torch.isfinite(o).all().item(), 'nonfinite output'
    diff=o.double()-ref
    ma=diff.abs().max().item()
    rel=(diff.norm()/ref.norm().clamp_min(1e-12)).item()
    # FP16 output rounding and FP16 P packing are included in error.
    assert ma<=0.005 and rel<=0.002, f'max_abs={ma:.6g}, rel_l2={rel:.6g}'
    return ma,rel


@torch.no_grad()
def main():
    torch.manual_seed(42)
    print('GPU:',torch.cuda.get_device_name(), 'Torch:',torch.__version__, 'CUDA:',torch.version.cuda)
    count=0; worst=[0.,0.]
    def run(q,k,v,causal,label):
        nonlocal count
        ref=reference(q,k,v,causal)
        for w in (2,4):
            o=flash_attention(q,k,v,warps=w,causal=causal)
            torch.cuda.synchronize()
            ma,rel=check(o,ref)
            worst[0]=max(worst[0],ma); worst[1]=max(worst[1],rel)
            count+=1
            print(f'PASS {count:03d} {label} causal={causal} W={w} max_abs={ma:.6g} rel_l2={rel:.6g}',flush=True)
    # 64 boundary cases: 48 at D=64, 16 at D=32/128.
    boundary=[(N,64,c) for N in (1,15,16,17,31,32,33,63,64,65,150,257) for c in (False,True)]
    boundary += [(N,D,c) for N in (33,150) for D in (32,128) for c in (False,True)]
    assert len(boundary)*2==64
    for N,D,c in boundary:
        run(*inputs(2,4,2,N,D,'BNHD'),c,f'boundary N={N} D={D}')
    # MHA/GQA/MQA and Qwen2.5-like 14/2; independently strided inputs.
    for (hq,hkv),layout,c in itertools.product(((4,4),(8,2),(8,1),(14,2)),('BHND','BNHD','mixed','token_slice'),(False,True)):
        run(*inputs(2,hq,hkv,150,64,layout),c,f'heads={hq}/{hkv} {layout}')
    for N,D in ((512,32),(1024,64),(1027,128)):
        for c in (False,True):
            run(*inputs(2,8,2,N,D,'BNHD'),c,f'long N={N} D={D}')
    # Deterministic causal check: zero Q/K -> prefix mean of V.
    q,k,v=inputs(2,4,2,65,64,'BNHD'); q.zero_(); k.zero_()
    run(q,k,v,True,'zero-score prefix mean')
    run(q,k,v,False,'zero-score global mean')
    # Non-default stream: producer, extension, consumer on same stream.
    for w in (2,4):
        stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            q,k,v=inputs(2,14,2,65,64,'BNHD')
            if hasattr(torch.cuda,'_sleep'): torch.cuda._sleep(10000000)
            q.normal_(); k.normal_(); v.normal_()
            o=flash_attention(q,k,v,w,True); consumer=o.float()*2+1
            ref=reference(q,k,v,True)
        torch.cuda.current_stream().wait_stream(stream)
        check(o,ref)
        torch.testing.assert_close(consumer,o.float()*2+1,rtol=0,atol=0)
        count+=1; print(f'PASS {count:03d} non-default stream W={w}')
    q,k,v=inputs(2,4,2,65,64,'BHND')
    def reject(name,args,expected):
        nonlocal count
        try: flash_attn_cuda.attention(*args)
        except RuntimeError as e:
            assert expected in str(e), f'{name}: unexpected error {e}'
        else: raise AssertionError(f'{name}: accepted invalid input')
        count+=1; print(f'PASS {count:03d} reject {name}')
    bad=[('CPU',(q.cpu(),k,v,4,False),'CUDA tensors'),('FP32',(q.float(),k,v,4,False),'FP16'),('rank',(q[0],k,v,4,False),'4D'),('KV shape',(q,k,v[:,:,:-1],4,False),'same shape'),('N mismatch',(q[:,:,:-1],k,v,4,False),'same B, N and D'),('B mismatch',(q[:1],k,v,4,False),'same B, N and D'),('GQA ratio',(q[:,:3],k,v,4,False),'divisible'),('zero N',(q[:,:,:0],k[:,:,:0],v[:,:,:0],4,False),'positive'),('zero B',(q[:0],k[:0],v[:0],4,False),'positive'),('zero Hq',(q[:,:0],k,v,4,False),'positive'),('zero Hkv',(q,k[:,:0],v[:,:0],4,False),'positive'),('warps',(q,k,v,3,False),'warps'),('D',(q[...,:48],k[...,:48],v[...,:48],4,False),'Head dimension')]
    def alloc(*shape): return torch.empty(shape,device='cuda',dtype=torch.float16)
    bad += [('last stride',(alloc(2,4,65,128)[...,::2],k,v,4,False),'last dimension stride'),('unaligned pointer',(alloc(2,4,65,65)[...,1:],k,v,4,False),'16-byte aligned'),('unaligned stride',(alloc(2,4,65,65)[...,:64],k,v,4,False),'multiple of 8')]
    for name,args,msg in bad: reject(name,args,msg)
    assert count==162, f'unexpected test count: {count}'
    print(f'ALL {count} TESTS PASSED; worst full-reference max_abs={worst[0]:.6g}, rel_l2={worst[1]:.6g}')

if __name__=='__main__': main()
