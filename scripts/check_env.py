import os
import shutil
import subprocess

import torch
from torch.utils.cpp_extension import CUDA_HOME

def run_command(command: list[str]) ->str:
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return completed.stdout.strip()

def main():
    print("Python environment")
    print("------------------")
    print("Python:", shutil.which("python"))
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA_HOME environment variable:", os.environ.get("CUDA_HOME"))
    print("PyTorch detected CUDA_HOME:", CUDA_HOME)
    print("nvcc:", shutil.which("nvcc"))

    nvcc_path = shutil.which("nvcc")

    if nvcc_path is not None:
        print()
        print(run_command([nvcc_path, "--version"]))

    if not torch.cuda.is_available():
        raise RuntimeError("Pytorch cannot access the CUDA GPU.")

    device_id = torch.cuda.current_device()

    properties = torch.cuda.get_device_properties(device_id)

    print()
    print("GPU information")
    print("---------------")
    print("Device ID:", device_id)
    print("GPU:", properties.name)
    print("Compute capability:",f"{properties.major}.{properties.minor}")
    print("Total memory:",f"{properties.total_memory / 1024**3:.2f} GiB")
    print("Multiprocessor count:",properties.multi_processor_count)

    input_tensor = torch.arange(16, dtype=torch.float32, device="cuda")
    output_tensor = input_tensor * 2.0

    torch.cuda.synchronize()
    expected = torch.arange(16, dtype=torch.float32, device="cuda") * 2.0

    torch.testing.assert_close(output_tensor, expected)

    print()
    print("CUDA tensor test passed.")

if __name__ == "__main__":
    main()
