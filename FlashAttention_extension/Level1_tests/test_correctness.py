import math
import torch
from flash_attention import flash_attention
from flash_attention import flash_attn_cuda
from flash_attention import _prepare_tensor
def reference_attention(q, k, v):
    D = q.shape[-1]
    q = q.double()
    k = k.double()
    v = v.double()
    scores = torch.matmul(
        q, k.transpose(-2, -1)
    ) / math.sqrt(D)
    p = torch.softmax(scores, dim=-1)
    o = torch.matmul(p, v)
    return o
def check_output(o, ref, expected_dtype=torch.float16):
    assert o.shape == ref.shape, "Shape mismatch"
    assert o.dtype == expected_dtype, "Dtype mismatch"
    assert o.device == ref.device, "Device mismatch"
    assert o.is_contiguous(), "Output is not contiguous"
    assert torch.isfinite(o).all().item(), \
        "Output contains NaN or Inf"
    diff = o.double() - ref
    max_abs = diff.abs().max().item()
    rel_l2 = (
        torch.linalg.vector_norm(diff)
        / torch.linalg.vector_norm(ref).clamp_min(1e-12)
    ).item()
    passed = max_abs < 1e-3 and rel_l2 < 1e-3
    return passed, max_abs, rel_l2

@torch.no_grad() #表示函数内部不记录自动求导计算图
def test_case(B, H, N, D, warps):
    shape = (B, H, N, D)
    q = torch.randn(
        shape, device="cuda", dtype=torch.float16
    )
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    # 高精度参考结果
    ref = reference_attention(q, k, v)
    # 调用 V32
    o = flash_attention(q, k, v, warps=warps)
    # 检查计算结果
    passed, max_abs, rel_l2 = check_output(o, ref)
    status = "PASS" if passed else "FAIL"
    print(
        f"B={B}, H={H}, N={N}, D={D}, "
        f"W={warps} | "
        f"max_abs={max_abs:.6e} | "
        f"rel_l2={rel_l2:.6e} | "
        f"{status}"
    )
    return passed
# 4. 批量正确性测试
def test_basic():
    torch.manual_seed(42)
    shapes = [
        (1, 1, 64, 32),
        (1, 1, 256, 64),
        (2, 3, 256, 128),
        (4, 8, 512, 32),
        (4, 8, 512, 64),
        (4, 8, 1024, 128),
    ]
    warp_configs = [2, 4]
    total = 0
    passed = 0
    print("\n========== Basic Correctness Test ==========")
    for B, H, N, D in shapes:
        for warps in warp_configs:
            total += 1
            if test_case(B, H, N, D, warps):
                passed += 1
    print("--------------------------------------------")
    print(f"Passed: {passed}/{total}")
    print("--------------------------------------------")
    assert passed == total, "Basic correctness test failed"
# 检查 Tensor 预处理行为
@torch.no_grad()
def test_prepare_tensor():
    print("\n========== Tensor Preparation Test ==========")
    # 情况一：连续且16B对齐
    x = torch.randn(
        (2, 4, 256, 64),
        device="cuda",
        dtype=torch.float16
    )
    y = _prepare_tensor(x)
    assert y.is_contiguous()
    assert y.data_ptr() % 16 == 0
    assert y.data_ptr() == x.data_ptr()
    assert torch.equal(x, y)
    print("Contiguous and aligned: PASS")
    # 情况二：非连续 Tensor
    x = torch.randn(
        (2, 256, 4, 64),
        device="cuda",
        dtype=torch.float16
    ).transpose(1, 2)
    assert not x.is_contiguous()
    y = _prepare_tensor(x)
    assert y.is_contiguous()
    assert y.data_ptr() % 16 == 0
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(x, y)
    print("Non-contiguous: PASS")
    # 情况三：连续但非16B对齐
    x = torch.randn(
        2 * 4 * 256 * 64 + 1,
        device="cuda",
        dtype=torch.float16
    )[1:].view(2, 4, 256, 64)
    assert x.is_contiguous()
    assert x.data_ptr() % 16 != 0
    y = _prepare_tensor(x)
    assert y.is_contiguous()
    assert y.data_ptr() % 16 == 0
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(x, y)
    print("Contiguous but misaligned: PASS")
# 非连续输入的Attention正确性测试
@torch.no_grad()
def test_non_contiguous():

    print("\n========== Non-contiguous Input Test ==========")

    B, H, N, D = 2, 4, 256, 64

    def make_tensor():
        return torch.randn(
            (B, N, H, D),
            device="cuda",
            dtype=torch.float16
        ).transpose(1, 2)

    q = make_tensor()
    k = make_tensor()
    v = make_tensor()

    assert not q.is_contiguous()
    assert not k.is_contiguous()
    assert not v.is_contiguous()

    ref = reference_attention(q, k, v)

    for warps in [2, 4]:

        o = flash_attention(q, k, v, warps=warps)

        passed, max_abs, rel_l2 = check_output(o, ref)

        status = "PASS" if passed else "FAIL"

        print(
            f"W={warps} | "
            f"max_abs={max_abs:.6e} | "
            f"rel_l2={rel_l2:.6e} | "
            f"{status}"
        )

        assert passed, "Non-contiguous input test failed"


# 非对齐输入的Attention正确性测试
@torch.no_grad()
def test_misaligned():

    print("\n========== Misaligned Input Test ==========")

    B, H, N, D = 2, 4, 256, 64

    def make_tensor():
        return torch.randn(
            B * H * N * D + 1,
            device="cuda",
            dtype=torch.float16
        )[1:].view(B, H, N, D)

    q = make_tensor()
    k = make_tensor()
    v = make_tensor()

    assert q.is_contiguous()
    assert k.is_contiguous()
    assert v.is_contiguous()

    assert q.data_ptr() % 16 != 0
    assert k.data_ptr() % 16 != 0
    assert v.data_ptr() % 16 != 0

    ref = reference_attention(q, k, v)

    for warps in [2, 4]:

        o = flash_attention(q, k, v, warps=warps)

        passed, max_abs, rel_l2 = check_output(o, ref)

        status = "PASS" if passed else "FAIL"

        print(
            f"W={warps} | "
            f"max_abs={max_abs:.6e} | "
            f"rel_l2={rel_l2:.6e} | "
            f"{status}"
        )

        assert passed, "Misaligned input test failed"
# 非默认 CUDA Stream 测试
@torch.no_grad()
def test_cuda_stream():
    print("\n========== CUDA Stream Test ==========")
    B, H, N, D = 2, 4, 256, 64
    shape = (B, H, N, D)
    # 获取原来的 Current Stream
    original_stream = torch.cuda.current_stream()
    # 创建非默认 Stream
    stream = torch.cuda.Stream()
    assert stream != original_stream
    for warps in [2, 4]:
        # 临时切换 Current Stream
        with torch.cuda.stream(stream):
            assert torch.cuda.current_stream() == stream
            # 初始化输入
            q = torch.zeros(
                shape,
                device="cuda",
                dtype=torch.float16
            )
            k = torch.zeros_like(q)
            v = torch.zeros_like(q)
            # 插入 GPU 延迟，增加发现 Stream 错误的概率
            torch.cuda._sleep(20_000_000)
            # Producer：生成实际输入
            q.normal_()
            k.normal_()
            v.normal_()
            # 调用 V32
            o = flash_attention(q, k, v, warps=warps)
            # Consumer：立即使用 V32 的输出
            result = o.float() * 2.0 + 1.0
            # 高精度参考结果
            ref = reference_attention(q, k, v)
            ref_result = ref * 2.0 + 1.0
        # 检查 Current Stream 是否恢复
        assert torch.cuda.current_stream() == original_stream
        # 建立跨 Stream 依赖
        original_stream.wait_stream(stream)
        # 检查 V32 原始输出
        passed1, max_abs1, rel_l2_1 = check_output(o, ref)
        # 检查后续消费者的输出
        passed2, max_abs2, rel_l2_2 = check_output(
            result, ref_result, expected_dtype=torch.float32
        )
        passed = passed1 and passed2
        status = "PASS" if passed else "FAIL"
        print(
            f"W={warps} | "
            f"output_max_abs={max_abs1:.6e} | "
            f"output_rel_l2={rel_l2_1:.6e} | "
            f"consumer_max_abs={max_abs2:.6e} | "
            f"consumer_rel_l2={rel_l2_2:.6e} | "
            f"{status}"
        )
        assert passed, "CUDA Stream test failed"
# 10. 检查是否抛出预期异常
def expect_error(name, func, expected_message):

    try:
        func()

    except RuntimeError as e:

        assert expected_message in str(e), (
            f"{name}: unexpected error message: {e}"
        )

        print(f"{name}: PASS")
        return

    raise AssertionError(
        f"{name}: expected RuntimeError, but no error occurred"
    )


# 11. 非法输入测试
@torch.no_grad()
def test_invalid_inputs():
    print("\n========== Invalid Input Test ==========")
    def make_tensor(shape, dtype=torch.float16, device="cuda"):
        return torch.randn(
            shape,
            dtype=dtype,
            device=device
        )
    # 合法输入
    shape = (2, 4, 256, 64)
    q = make_tensor(shape)
    k = make_tensor(shape)
    v = make_tensor(shape)
    # 1. CPU Tensor
    q_cpu = q.cpu()
    expect_error(
        "CPU tensor",
        lambda: flash_attn_cuda.attention(q_cpu, k, v, 4),
        "Q, K, V must be CUDA tensors"
    )
    # 2. FP32 Tensor
    q_fp32 = q.float()
    expect_error(
        "Invalid dtype",
        lambda: flash_attn_cuda.attention(q_fp32, k, v, 4),
        "Q, K, V must be FP16"
    )
    # 3. 三维 Tensor
    q_3d = make_tensor((4, 256, 64))
    expect_error(
        "Invalid dimensions",
        lambda: flash_attn_cuda.attention(q_3d, k, v, 4),
        "Q, K, V must be 4D tensors"
    )
    # 4. QKV Shape 不一致
    k_wrong = make_tensor((2, 4, 128, 64))
    expect_error(
        "Shape mismatch",
        lambda: flash_attn_cuda.attention(q, k_wrong, v, 4),
        "Q, K, V must have the same shape"
    )
    # 5-8. 非法 B、H、N
    invalid_shapes = [
        ("Zero batch", (0, 4, 256, 64)),
        ("Zero heads", (2, 0, 256, 64)),
        ("Zero sequence length", (2, 4, 0, 64)),
        ("Invalid sequence length", (2, 4, 65, 64)),
    ]
    for name, bad_shape in invalid_shapes:
        a = make_tensor(bad_shape)
        b = make_tensor(bad_shape)
        c = make_tensor(bad_shape)
        expect_error(
            name,
            lambda: flash_attn_cuda.attention(a, b, c, 4),
            "B and H must be positive"
        )
    # 9. 非法 Head Dimension
    a = make_tensor((2, 4, 256, 96))
    b = make_tensor((2, 4, 256, 96))
    c = make_tensor((2, 4, 256, 96))
    expect_error(
        "Invalid head dimension",
        lambda: flash_attn_cuda.attention(a, b, c, 4),
        "Head dimension must be 32, 64 or 128"
    )
    # 10. 非法 Warp 数量
    expect_error(
        "Invalid warp count",
        lambda: flash_attn_cuda.attention(q, k, v, 3),
        "warps must be 2 or 4"
    )
    # 11. 非连续 Tensor
    q_nc = make_tensor(
        (2, 256, 4, 64)
    ).transpose(1, 2)
    assert not q_nc.is_contiguous()
    expect_error(
        "Non-contiguous tensor",
        lambda: flash_attn_cuda.attention(q_nc, k, v, 4),
        "Q, K, V must be contiguous"
    )
    # 12. 非16B对齐 Tensor
    q_misaligned = make_tensor(
        (2 * 4 * 256 * 64 + 1,)
    )[1:].view(shape)
    assert q_misaligned.is_contiguous()
    assert q_misaligned.data_ptr() % 16 != 0
    expect_error(
        "Misaligned tensor",
        lambda: flash_attn_cuda.attention(
            q_misaligned, k, v, 4
        ),
        "Q, K, V must be 16-byte aligned"
    )
    print("--------------------------------------------")
    print("Invalid input tests: 12/12 PASS")
    print("--------------------------------------------")
# 程序入口
if __name__ == "__main__":
    test_basic()
    test_prepare_tensor()
    test_non_contiguous()
    test_misaligned()
    test_cuda_stream()
    test_invalid_inputs()

    print("\n============================================")
    print("ALL CORRECTNESS TESTS PASSED")
    print("============================================")