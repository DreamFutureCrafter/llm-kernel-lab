import torch

def vector_add(input_a: torch.Tensor, input_b: torch.Tensor)->torch.Tensor:
    """
    Add two contiguous CUDA FP32 tensors element by element.
    The operation is implemented by the llm_kernel_lab CUDAextension rather than torch.add.
    """

    try:
        from . import _C
    except ImportError as error:
        raise RuntimeError("llm_kernel_lab CUDA extension is not built. Run the editable installation command first.")from error
    
    return _C.vector_add(input_a, input_b)
