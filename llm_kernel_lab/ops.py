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

def rowwise_softmax(input_tensor: torch.Tensor)->torch.Tensor:
    """
    Compute numerically stable Softmax over the final dimension.
    The current CUDA baseline supports contiguous CUDA tensorswith the torch.float32 dtype.
    """
    try:
        from . import _C
    except ImportError as error:
        raise RuntimeError("llm_kernel_lab CUDA extension is not built. Run the editable installation command first.") from error
    return _C.rowwise_softmax(input_tensor)

def rowwise_softmax_block(input_tensor: torch.Tensor)->torch.Tensor:
    """
    Compute numerically stable Softmax over the final dimension.
    This function calls the Day 5 block-per-row CUDA implementation using Shared Memory Reduction.
    """
    try:
        from . import _C
    except ImportError as error:
        raise RuntimeError(
            "llm_kernel_lab CUDA extension is not built. "
            "Run the editable installation command first."
        ) from error

    return _C.rowwise_softmax_block(input_tensor)

def rowwise_softmax_warp(
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """
    Call the Day 6 warp-per-row CUDA Softmax implementation.
    """
    try:
        from . import _C
    except ImportError as error:
        raise RuntimeError(
            "llm_kernel_lab CUDA extension is not built. "
            "Run the editable installation command first."
        ) from error

    return _C.rowwise_softmax_warp(input_tensor)