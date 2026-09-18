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
}