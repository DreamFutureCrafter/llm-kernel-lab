# LLM Inference Kernel Lab：20 个学习日计划

## 项目目标

面向 LLM 推理场景，完成：

- Python 可调用的 CUDA / Triton 算子。
- 明确的数值规则与输入约束。
- 正确性和边界测试。
- 可复现的性能测量。
- 基于 Nsight 的性能解释。
- 与 Transformer 推理流程的联系。
- 清晰的代码地图和阶段报告。

项目不以替代 cuBLAS、复刻完整 vLLM，
或所有形状超过成熟框架实现为目标。

## 总体安排

| 学习日 | 内容 | 状态 |
|---|---|---|
| Day 1 | 项目目录、环境与 PyTorch 参考实现 | 已完成 |
| Day 2 | C++ / CUDA Extension 与 Vector Add | 已完成 |
| Day 3 | 测试、CUDA Event Benchmark 与元数据 | 已完成 |
| Day 4–7 | Stable Softmax：基础、并行归约、Triton 与整理 | 已完成 |
| Day 8 | FP32 RMSNorm：Block、Warp 与 Nsight 入门 | 已完成 |
| Day 9 | FP16/BF16、FP32 累积、向量化访存 | 已完成 |
| Day 10 | Residual Add + RMSNorm，reread/cache 对照 | 已完成 |
| Day 11 | Triton RMSNorm、融合对照与阶段总结 | 进行中 |
| Day 12 | RoPE 在模型中的位置、公式、布局与基础实现 | 待开始 |
| Day 13 | RoPE 低精度、访存优化与 Q/K 形状 | 待开始 |
| Day 14 | 连续 KV Cache Append 与边界测试 | 待开始 |
| Day 15 | RoPE + KV Cache Append 融合 | 待开始 |
| Day 16 | Decode Attention 参考与基础实现 | 待开始 |
| Day 17 | K/V 分块读取与 Online Softmax | 待开始 |
| Day 18 | GQA、变长与边界处理 | 待开始 |
| Day 19 | 综合 Nsight 分析与性能整理 | 待开始 |
| Day 20 | 文档、复现流程、项目总结与发布检查 | 待开始 |

## 范围控制

- 首先完成 Forward 推理路径。
- KV Cache 首先使用连续布局，不在本项目中完整实现 PagedAttention。
- Decode Attention 首先限定为单 token decode 场景。
- 不要求每个算子都同时拥有全部实现变体。
- 不因个别形状的极限优化无限延长阶段。
- 其他 GPU 的测试属于补充验证，。

## 完成标准

- 代码可运行，公开接口清晰。
- 正确性测试与数值语义一致。
- 关键边界有测试。
- Benchmark 记录环境、参数和原始数据。
- 性能结论区分事实、假设与不确定性。
- 至少有代表性的 Nsight Systems / Compute 分析。
- 文档能够解释算子在推理流程中的位置。
- GitHub 中保留源码、测试、脚本和整理后的结论。
- 不提交编译产物、缓存和原始 profiler 大文件。