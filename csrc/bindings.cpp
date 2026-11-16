#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("vector_add", &vector_add, "FP32 CUDA Vector Add");
    module.def("rowwise_softmax", &rowwise_softmax, "Stable FP32 CUDA row-wise Softmax baseline");
    module.def("rowwise_softmax_block", &rowwise_softmax_block, "Stable FP32 CUDA block-per-row Softmax");
    module.def("rowwise_softmax_warp", &rowwise_softmax_warp, "Stable FP32 CUDA warp-per-row Softmax");
    module.def("rowwise_softmax_auto", &rowwise_softmax_auto, "Automatically dispatched FP32 CUDA row-wise Softmax");
    module.def(
        "rms_norm_block", 
        &rms_norm_block, 
        "CUDA Block RMSNorm with FP32 intermediate arithmetic",
        pybind11::arg("input_tensor"),  //设定传入参数的默认值，pybind11 依靠 py::arg 才知道默认值
        pybind11::arg("weight"),
        pybind11::arg("epsilon") = 1e-6
    );
    module.def(
        "rms_norm_warp", 
        &rms_norm_warp, 
        "CUDA Warp RMSNorm with optional vectorized access",
        pybind11::arg("input_tensor"),
        pybind11::arg("weight"),
        pybind11::arg("epsilon") = 1e-6,
        pybind11::arg("vectorized") = false
    );
    module.def(
        "fused_add_rms_norm",
        &fused_add_rms_norm,
        "Out-of-place fused residual add and RMSNorm",
        pybind11::arg("input_tensor"),
        pybind11::arg("residual"),
        pybind11::arg("weight"),
        pybind11::arg("epsilon") = 1e-6,
        pybind11::arg("cache_values") = true
    );
    
    module.def(
        "rope",
        &rope,
        "Out-of-place FP32 RoPE with adjacent element pairs",
        pybind11::arg("input_tensor"),
        pybind11::arg("cos_cache"),
        pybind11::arg("sin_cache"),
        pybind11::arg("start_pos") = 0
    );

    module.def(
        "rope_optimized", &rope_optimized,
        "Mixed-precision RoPE with optional vectorized access",
        pybind11::arg("input_tensor"),
        pybind11::arg("cos_cache"),
        pybind11::arg("sin_cache"),
        pybind11::arg("start_pos") = 0,
        pybind11::arg("vectorized") = false
    );

    module.def(
        "kv_cache_append_", &kv_cache_append_,
        "Write new keys and values into contiguous caches in place",
        pybind11::arg("key_tensor"), pybind11::arg("value_tensor"),
        pybind11::arg("key_cache"), pybind11::arg("value_cache"),
        pybind11::arg("start_pos")
    );

    module.def(
        "fused_rope_kv_cache_append_", &fused_rope_kv_cache_append_,
        "Rotate raw K and write K/V directly into contiguous caches",
        pybind11::arg("key_tensor"), pybind11::arg("value_tensor"),
        pybind11::arg("key_cache"), pybind11::arg("value_cache"),
        pybind11::arg("cos_cache"), pybind11::arg("sin_cache"),
        pybind11::arg("start_pos")
    );

    module.def(
        "decode_attention_baseline", &decode_attention_baseline,
        "Single-token decode attention over a contiguous KV cache",
        pybind11::arg("query_tensor"), pybind11::arg("key_cache"),
        pybind11::arg("value_cache"), pybind11::arg("valid_length")
    );

    module.def(
        "decode_attention_online",
        &decode_attention_online,
        "Tiled online decode attention with optional split-KV",
        pybind11::arg("query_tensor"),
        pybind11::arg("key_cache"),
        pybind11::arg("value_cache"),
        pybind11::arg("valid_length"),
        pybind11::arg("num_splits") = 1
    );
    
    module.def(
        "decode_attention_gqa", &decode_attention_gqa,
        "Single-token grouped-query attention with per-request KV lengths",
        pybind11::arg("query_tensor"),
        pybind11::arg("key_cache"),
        pybind11::arg("value_cache"),
        pybind11::arg("valid_lengths"),
        pybind11::arg("num_splits") = 1
    );
}