import torch

def stable_softmax_reference(input_tensor: torch.Tensor)->torch.Tensor:
    """
    Compute numerically stable softmax over the last dimension.
    Intermediate calculations are performed in FP32, and the final
    output is converted back to the input dtype.
    """
    if input_tensor.ndim < 1:
        raise TypeError("input_tensor must have at least one dimension.")

    if not input_tensor.is_floating_point():
        raise TypeError("input_tensor must use a floating-point dtype")

    input_float = input_tensor.float()

    max_values = torch.max(input_float,dim = -1, keepdim=True).values

    shifted = input_float - max_values
    numerator = torch.exp(shifted)
    denominator = torch.sum(numerator, dim = -1, keepdim=True)

    output = numerator / denominator

    return output.to(input_tensor.dtype)    #转回原dtype

def rms_norm_reference(input_tensor: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6)->torch.Tensor:
    """
    Apply RMSNorm over the last dimension.

    Input and weight are converted to FP32 for intermediate
    calculations. The result is converted back to the input dtype.
    """
    if input_tensor.ndim < 1:
        raise ValueError("input_tensor must have at least one dimension")

    if not input_tensor.is_floating_point():
        raise TypeError("input_tensor must use a floating-point dtype")

    if weight.ndim != 1:
        raise ValueError("weight must be a one-dimensional tensor")

    hidden_size = input_tensor.shape[-1]

    if weight.numel() != hidden_size:
        raise ValueError("weight size must equal input hidden size")
    if weight.device != input_tensor.device:
        raise ValueError("weight and input_tensor must be on the same device")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    input_float = input_tensor.float()
    weight_float = weight.float()

    square_values = input_float * input_float

    mean_square = torch.mean(square_values, dim=-1, keepdim=True)

    inverse_root_mean_square = torch.rsqrt(mean_square + epsilon)

    normalized = (input_float * inverse_root_mean_square)
    output = normalized * weight_float

    return output.to(input_tensor.dtype)