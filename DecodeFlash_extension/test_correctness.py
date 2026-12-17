import csv
import math
from pathlib import Path

import torch
from decode_attention import decode_attention

DEVICE, DTYPE = 'cuda', torch.float16
WARPS = [1, 2, 4, 8]
SPLITS = [1, 2, 4, 8, 16, 32, 64]
ATOL, RTOL, REL_LIMIT = 2e-3, 2e-2, 2e-3
RESULT_DIR = Path('results_correctness')
FIELDS = ['name', 'B', 'Hq', 'Hkv', 'N', 'D', 'warps', 'splits', 'scale',
          'q_stride', 'k_stride', 'v_stride', 'max_abs', 'rel_l2', 'finite', 'status', 'error']
RESULTS = []

def make_tensor(B, H, N, D, layout):
    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=DTYPE)
    if layout == 'contiguous':
        return rand(B, H, N, D)
    if layout == 'strided':
        return rand(B, N, H, D).transpose(1, 2)
    if layout == 'padded':
        return rand(B, H, N, D + 8)[..., :D]
    if layout == 'offset':
        return rand(B, H, N, D + 16)[..., 8:8 + D]
    raise ValueError(layout)

def make_inputs(B, Hq, Hkv, N, D, layouts=('contiguous',) * 3):
    return (make_tensor(B, Hq, 1, D, layouts[0]),
            make_tensor(B, Hkv, N, D, layouts[1]),
            make_tensor(B, Hkv, N, D, layouts[2]))

def reference_attention(q, k, v, scale):
    group = q.size(1) // k.size(1)
    k64 = k.double().repeat_interleave(group, dim=1)
    v64 = v.double().repeat_interleave(group, dim=1)
    scores = (q.double() @ k64.transpose(-2, -1)) * scale
    return (scores.softmax(dim=-1) @ v64).transpose(1, 2)

def record(row):
    RESULTS.append(row)
    with (RESULT_DIR / 'correctness.csv').open('a', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
    print(f"{row['status']} | {row['name']} | W={row.get('warps', '')} "
          f"S={row.get('splits', '')} | abs={row.get('max_abs', '')} "
          f"rel={row.get('rel_l2', '')} {row.get('error', '')}", flush=True)

def metadata(name, q, k, v, w, s, scale):
    B, Hq, _, D = q.shape
    return dict(name=name, B=B, Hq=Hq, Hkv=k.size(1), N=k.size(2), D=D,
                warps=w, splits=s, scale=scale, q_stride=str(q.stride()),
                k_stride=str(k.stride()), v_stride=str(v.stride()), status='FAIL')

def check(out, ref, row):
    diff = out.double() - ref
    finite = bool(torch.isfinite(out).all().item())
    rel = (diff.norm() / ref.norm().clamp_min(1e-12)).item()
    passed = finite and rel <= REL_LIMIT and torch.allclose(out.double(), ref, atol=ATOL, rtol=RTOL)
    row.update(max_abs=diff.abs().max().item(), rel_l2=rel, finite=finite,
               status='PASS' if passed else 'FAIL')

def run_case(name, q, k, v, w, s, scale, ref):
    row = metadata(name, q, k, v, w, s, scale)
    try:
        out = decode_attention(q, k, v, warps=w, splits=s, scale=scale)
        torch.cuda.synchronize()
        assert out.shape == ref.shape and out.dtype == DTYPE
        assert out.device == q.device and out.is_contiguous()
        check(out, ref, row)
    except Exception as e:
        row['error'] = str(e)
    record(row)

def sweep(name, inputs, configs, scale=None):
    q, k, v = inputs
    scale = 1 / math.sqrt(q.size(-1)) if scale is None else scale
    ref = reference_attention(q, k, v, scale)
    for w, s in configs:
        run_case(name, q, k, v, w, s, scale, ref)

def test_all_configs():
    cases = [
        ('mha_d64', 1, 4, 4, 128, 64), ('gqa_g2', 2, 8, 4, 513, 64),
        ('gqa_g4', 4, 8, 2, 1024, 64), ('qwen_g7', 1, 14, 2, 1025, 64),
        ('gqa_g8', 2, 16, 2, 4097, 64), ('mha_d128', 2, 4, 4, 257, 128),
        ('gqa_d128', 4, 8, 2, 1027, 128), ('single_token', 1, 14, 2, 1, 64),
        ('empty_splits', 1, 14, 2, 7, 64), ('tail_d128', 2, 8, 2, 17, 128),
    ]
    for name, *shape in cases:
        sweep(name, make_inputs(*shape), [(w, s) for w in WARPS for s in SPLITS])

def test_layouts():
    layouts = [
        ('all_strided', ('strided',) * 3),
        ('mixed_k_contiguous', ('contiguous', 'contiguous', 'strided')),
        ('mixed_v_contiguous', ('contiguous', 'strided', 'contiguous')),
        ('all_padded', ('padded',) * 3), ('all_offset', ('offset',) * 3),
        ('mixed_all', ('offset', 'padded', 'strided')),
    ]
    for D in [64, 128]:
        for name, layout in layouts:
            sweep(name, make_inputs(2, 14, 2, 1025, D, layout),
                  [(w, s) for w in [2, 4, 8] for s in [1, 8, 32]])

def test_sequence_lengths():
    lengths = [1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
               511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 16384]
    for N in lengths:
        sweep('arbitrary_length', make_inputs(1, 14, 2, N, 64), [(1, 1), (4, 8), (8, 64)])

def test_custom_scale():
    inputs = make_inputs(2, 14, 2, 1025, 64)
    for scale in [0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0]:
        sweep('custom_scale', inputs, [(4, 8)], scale)

def test_stream():
    stream = torch.cuda.Stream()
    outputs = []
    scale = 0.125
    with torch.cuda.stream(stream):
        q, k, v = make_inputs(2, 14, 2, 1025, 64, ('padded', 'strided', 'contiguous'))
        ref = reference_attention(q, k, v, scale)
        for i in range(32):
            # Different queries expose accidental workspace overwrites.
            qi = q if i == 0 else q * (1 + i / 64)
            ri = ref if i == 0 else reference_attention(qi, k, v, scale)
            out = decode_attention(qi, k, v, warps=4, splits=8, scale=scale)
            outputs.append((out.float() * 2, ri * 2))
    stream.synchronize()
    for i, (out, expected) in enumerate(outputs):
        row = metadata(f'stream_reuse_{i}', q, k, v, 4, 8, scale)
        check(out / 2, expected / 2, row)
        record(row)

def test_invalid_inputs():
    q, k, v = make_inputs(1, 14, 2, 129, 64)
    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=DTYPE)
    cases = [
        ('cpu', (q.cpu(), k, v), {}), ('fp32', (q.float(), k, v), {}),
        ('bf16', (q.bfloat16(), k.bfloat16(), v.bfloat16()), {}),
        ('ndim', (q.squeeze(2), k, v), {'scale': 0.125}),
        ('nq', (q.repeat(1, 1, 2, 1), k, v), {}),
        ('batch', (q.repeat(2, 1, 1, 1), k, v), {}),
        ('kv_shape', (q, k, v[:, :, :-1]), {}),
        ('group_division', (q[:, :13], k, v), {}),
        ('group_size', (q, k[:, :1], v[:, :1]), {}),
        ('head_dim', (q[..., :32], k[..., :32], v[..., :32]), {}),
        ('empty_kv', (q, k[:, :, :0], v[:, :, :0]), {}),
        ('warps', (q, k, v), {'warps': 3}),
        ('splits_zero', (q, k, v), {'splits': 0}),
        ('splits_large', (q, k, v), {'splits': 65}),
        ('scale', (q, k, v), {'scale': -1.0}),
        ('scale_nan', (q, k, v), {'scale': float('nan')}),
        ('last_stride', (q, rand(1, 2, 129, 128)[..., ::2], v), {}),
        ('k_pointer_alignment', (q, rand(1, 2, 129, 72)[..., 1:65], v), {}),
        ('k_stride_alignment', (q, rand(1, 2, 129, 65)[..., :64], v), {}),
        ('q_pointer_alignment', (rand(1, 14, 1, 66)[..., 1:65], k, v), {}),
    ]
    for name, args, kwargs in cases:
        row = dict(name='invalid_' + name, status='FAIL')
        try:
            decode_attention(*args, **kwargs)
        except RuntimeError as e:
            row.update(status='PASS', error=str(e))
        else:
            torch.cuda.synchronize()
            row['error'] = 'Expected RuntimeError but call succeeded'
        record(row)

@torch.inference_mode()
def main():
    torch.manual_seed(42)
    RESULT_DIR.mkdir(exist_ok=True)
    with (RESULT_DIR / 'correctness.csv').open('w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
    for test in [test_all_configs, test_layouts, test_sequence_lengths,
                 test_custom_scale, test_stream, test_invalid_inputs]:
        test()
    passed = sum(r['status'] == 'PASS' for r in RESULTS)
    numeric = [r for r in RESULTS if 'rel_l2' in r]
    summary = (f'Total: {len(RESULTS)}\nPassed: {passed}\nFailed: {len(RESULTS)-passed}\n'
               f'Max absolute error: {max(r["max_abs"] for r in numeric):.8e}\n'
               f'Max relative L2: {max(r["rel_l2"] for r in numeric):.8e}\n')
    print(summary)
    (RESULT_DIR / 'summary.txt').write_text(summary, encoding='utf-8')
    if passed != len(RESULTS) or len(RESULTS) != 521:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
