#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def(
        "vector_add",
        &vector_add,
        "FP32 CUDA Vector Add"
    );

    module.def(
        "rowwise_softmax",
        &rowwise_softmax,
        "Stable FP32 CUDA row-wise Softmax baseline"
    );

    module.def(
        "rowwise_softmax_block",
        &rowwise_softmax_block,
        "Stable FP32 CUDA block-per-row Softmax"
    );

    module.def(
        "rowwise_softmax_warp",
        &rowwise_softmax_warp,
        "Stable FP32 CUDA warp-per-row Softmax"
    );

    module.def(
        "rowwise_softmax_auto",
        &rowwise_softmax_auto,
        "Automatically dispatched FP32 CUDA row-wise Softmax"
    );

    module.def(
        "rms_norm_block",
        &rms_norm_block,
        "FP32 CUDA block-per-row RMSNorm"
    );

    module.def(
        "rms_norm_warp",
        &rms_norm_warp,
        "FP32 CUDA warp-per-row RMSNorm"
    );
}