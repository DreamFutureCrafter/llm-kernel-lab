import torch
import pytest
from llm_kernel_lab import vector_add
from llm_kernel_lab.validation import assert_tensors_close

@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (17,),
        (1024,),
        (1025,),
        (3,257),
    ],
)

def test_vector_add_matches_torch(shape: tuple[int, ...]):  #测试不同大小张量计算结果准确性
    torch.manual_seed(42)
    input_a = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    input_b = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    expected = input_a + input_b

    actual = vector_add(
        input_a,
        input_b,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

def test_vector_add_supports_empty_tensor():        #测试0张量情况
    input_a = torch.empty(
        0,
        device="cuda",
        dtype=torch.float32,
    )

    input_b = torch.empty_like(
        input_a
    )

    actual = vector_add(
        input_a,
        input_b,
    )

    assert actual.shape == (0,)
    assert actual.dtype == torch.float32
    assert actual.device.type == "cuda"

def test_vector_add_uses_current_stream():          #测试cuda stream
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        input_a = torch.randn(4096, device="cuda", dtype=torch.float32)
        input_b = torch.randn(4096, device="cuda", dtype=torch.float32)
        actual = vector_add(input_a, input_b)   
        expected = input_a + input_b
    stream.synchronize()

    assert_tensors_close(actual, expected)

def test_vector_add_rejects_cpu_tensor() -> None:       #测试当接收cpu张量，是否能给出异常信息
    input_a = torch.randn(16,dtype=torch.float32)
    input_b = torch.randn(16,dtype=torch.float32,)

    with pytest.raises(RuntimeError,match="input_a must be a CUDA tensor"):
        vector_add(input_a,input_b)

def test_vector_add_rejects_wrong_shape() -> None:      #测试不同大小张量是否能给出异常信息
    input_a = torch.randn(16,device="cuda",dtype=torch.float32,)
    input_b = torch.randn(17,device="cuda",dtype=torch.float32,)
    with pytest.raises(RuntimeError,match="must have the same shape"):
        vector_add(input_a,input_b)

def test_vector_add_rejects_float16() -> None:          #测试张量精度不符合要求时，是否提出异常
    input_a = torch.randn(16,device="cuda",dtype=torch.float16,)
    input_b = torch.randn(16,device="cuda",dtype=torch.float16,)
    with pytest.raises(RuntimeError,match="input_a must use torch.float32"):
        vector_add(input_a,input_b)

def test_vector_add_rejects_noncontiguous_input() -> None:  #测试张量内存不连续时，异常处理情况
    input_a = torch.randn(4, 8,device="cuda",dtype=torch.float32).transpose(0, 1)

    input_b = torch.randn(4,8,device="cuda",dtype=torch.float32).transpose(0, 1)

    assert not input_a.is_contiguous()
    assert not input_b.is_contiguous()

    with pytest.raises(RuntimeError,match="input_a must be contiguous"):
        vector_add(input_a,input_b)