import importlib
import torch

from llm_kernel_lab import vector_add

def main()->None:
    extension = importlib.import_module("llm_kernel_lab._C")
    print("Extension")
    print("---------")
    print("Path:", extension.__file__)
    print("CUDA device:", torch.cuda.get_device_name(0))

    torch.manual_seed(42)

    input_a = torch.randn(
        1025,
        device="cuda",
        dtype=torch.float32,
    )

    input_b = torch.randn(
        1025,
        device="cuda",
        dtype=torch.float32,
    )

    expected = input_a + input_b

    actual = vector_add(
        input_a,
        input_b,
    )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

    max_absolute_error = torch.max(torch.abs(actual - expected)).item()

    print("Shape:", tuple(actual.shape))
    print("Dtype:", actual.dtype)
    print("Device:", actual.device)
    print("Maximum absolute error:", max_absolute_error)
    print("Vector Add CUDA extension passed.")

if __name__ == "__main__":
    main()