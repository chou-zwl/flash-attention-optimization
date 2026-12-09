import ctypes as C
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
lib=C.CDLL(str(Path(__file__).resolve().parent/'input.so'))
lib.fill.argtypes=[C.c_void_p]*3+[C.c_size_t]
lib.fill.restype=None
print(f'GPU={torch.cuda.get_device_name()} torch={torch.__version__} backend=SDPA_FLASH',flush=True)
print('B,H,N,M,d,baseline,status,max_native,rmse_native,rel_native,ms,TFLOPS,iters',flush=True)
with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
 for d in (32,64,128):
  for n in (256,512,1024,2048,4096):
   shape=(4,8,n,d); a=[np.empty(shape,np.float32) for _ in range(3)]
   lib.fill(*(x.ctypes.data for x in a),math.prod(shape))
   q,k,v=[torch.from_numpy(x).to(device='cuda',dtype=torch.float16).contiguous() for x in a]
   def launch(): return F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False)
   o=launch(); torch.cuda.synchronize(); errs=[]; refs=[]
   for b in range(4):
    for h in range(8):
     rows=[(b*8+h)%n,n-1]; Q=q[b,h,rows,:].double(); K=k[b,h,:,:].double(); V=v[b,h,:,:].double()
     ref=(Q@K.T/math.sqrt(d)).softmax(-1)@V
     errs.append((o[b,h,rows,:].double()-ref).flatten()); refs.append(ref.flatten())
   e=torch.cat(errs); r=torch.cat(refs); mx=e.abs().max().item(); rm=e.square().mean().sqrt().item(); rel=(e.norm()/r.norm().clamp_min(1e-30)).item()
   passed=bool(torch.isfinite(o).all()) and mx<2e-3 and rel<1e-2
   ms=0; iters=0
   if passed:
    for _ in range(3): launch()
    torch.cuda.synchronize(); start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
    def timed(i):
     start.record()
     for _ in range(i): launch()
     end.record(); end.synchronize(); return start.elapsed_time(end)/i
    iters=max(3,min(100,int(100/max(timed(1),.001))))
    ms=sorted(timed(iters) for _ in range(3))[1]
   print(f'4,8,{n},{n},{d},pytorch_sdpa_flash,{"PASS" if passed else "FAIL"},{mx:.9g},{rm:.9g},{rel:.9g},{ms:.6f},{128*n*n*d/(ms*1e9) if ms else 0:.6f},{iters}',flush=True)
   del q,k,v,o,a
