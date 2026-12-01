## 项目目标
面向 LLM 推理场景，完成：
- Python 可调用的 CUDA / Triton 算子。
- 明确的数值规则与输入约束。
- 正确性和边界测试。
- 可复现的性能测量。
- 基于 Nsight 的性能解释。

## 总体安排

| 学习日 | 内容 | 状态 |
|---|---|---|
| Day 1 | 项目目录、环境与 PyTorch 参考实现 | 完成 |
| Day 2 | C++ / CUDA Extension 与 Vector Add | 完成 |
| Day 3 | 测试、CUDA Event Benchmark 与元数据 | 完成 |
| Day 4–7 | Stable Softmax：基础、并行归约、Triton 与整理 | 完成 |
| Day 8 | FP32 RMSNorm：Block、Warp 与 Nsight 性能分析 | 完成 |
| Day 9 | FP16/BF16、FP32 累积、向量化访存 | 完成 |
| Day 10 | Residual Add + RMSNorm，reread/cache 对照 | 完成 |
| Day 11 | Triton RMSNorm、融合对照与阶段总结 | 完成 |
| Day 12 | RoPE 在模型中的位置、公式、布局与基础实现 |完成|
| Day 13 | RoPE 低精度、访存优化与 Q/K 形状 | 完成 |
| Day 14 | 连续 KV Cache Append 与边界测试 | 完成 |
| Day 15 | RoPE + KV Cache Append 融合 | 完成 |
| Day 16 | Decode Attention 参考与基础实现 | 完成 |
| Day 17 | K/V 分块读取与 Online Softmax | 完成 |
| Day 18 | GQA、变长与边界处理 | 完成 |
