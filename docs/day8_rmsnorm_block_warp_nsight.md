## 1. 今日内容
同一天完成 Block 和 Warp 两种 FP32 RMSNorm，
建立正确性、性能与 Nsight 分析记录

## 2. 两种线程映射
Block：一个 Block 处理一行，Shared Memory 归约。
Warp：一个 Warp 处理一行，Shuffle 归约。

## 3. 调用链
Python API → C++ Binding → 输入检查 → CUDA Launcher → GPU Kernel。


## 4. Benchmark

Shape	    实现	Median (us)	P90 (us)	CV (%)
4096×32	    torch	23.091	28.907	14.76
4096×32	    block	48.845	50.673	8.71
4096×32	    warp	14.025	17.316	14.78
4096×128	torch	24.048	33.665	23.29
4096×128	block	51.610	55.439	16.02
4096×128	warp	14.643	19.082	19.60
4096×1024	torch	134.554	149.277	10.48
4096×1024	block	130.867	136.046	3.57
4096×1024	warp	111.386	121.180	15.80
128×4096	torch	19.763	23.624	13.15
128×4096	block	16.384	21.991	19.64
128×4096	warp	23.133	29.445	14.98

## 5. Nsight Systems
- NVTX 区间：measure_{impl}_{rows}x{hidden_size}
- Kernel 次数：区间内各 10 次
Block：55633.7 ns = 55.6 μs
 Warp：7512.2 ns = 7.5 μs

- CPU 调用与 GPU 执行关系：
Block 版 API 汇总：cudaDeviceSynchronize 占 74.1%（345 μs），说明 GPU 是瓶颈，CPU 在等
Warp 版 API 汇总：cudaLaunchKernel 占 97.6%（445 μs），说明 CPU 是瓶颈，GPU 在等

- 与普通 Benchmark 方向是否一致：
nsys 纯 kernel：warp 快 7.4 倍
benchmark 端到端：warp 快 3.5 倍
差距原因是 CPU launch 开销对小 kernel 影响巨大

## 6. Nsight Compute
- 实际 Grid：(4096, 1, 1)。
- 实际 Block：(256, 1, 1)。
- GPU SM 数：24。
- 寄存器：24 个/线程。
- 静态 Shared Memory：约 1.02 KB/Block。
- 理论 Occupancy：100%；实际 Achieved Occupancy：85.48%。
- Duration：52.96 μs。它与本次 Nsight Systems 的 Block 单次约 55.63 μs处于相近量级，但不能把不同工具的数值当作严格同条件对照。
这些数据至少说明：Block 版并不是因为 Occupancy 极低才慢。其 Grid 也没有“Block 溢出”；大量 Block 会分批在 SM 上执行。下一步应关注每行由 256 个线程协作时的有效工作量、Shared Memory/同步成本，以及 Warp 版对应的实际配置和资源使用。
Warp 报告的 Grid、Block、寄存器、Occupancy 等数据：待补。目前不能把“Warp 在 128×4096 时 Block 数太少、填不满 SM”写成已证实原因；它只是一个合理假设，需要结合 Warp 的 Grid、waves per SM 和时间线验证。Nsight Compute 采集可能采用多次 replay，其耗时不应替代常规 Benchmark 作为最终性能数字。

## 7. 当前结论和局限
- 适合 Block：
少行长列（如 128×4096）
Warp 版启动的 block 数太少，填不满 SM

- 适合 Warp：
短列多行（4096×32、4096×128）：大胜 3.5 倍
长列多行（4096×1024）：仍胜 17%
行数 >= 512 时几乎总选 warp

- 局限：
只支持 FP32 Forward
没有shape dispatch（用户需手动选）
没有 FP16 / BF16
没有融合 Residual Add
ncu 下时长不等于真实性能
单阈值方案无法同时满足 4096×1024 和 128×4096

## 8. 待解决问题
FP16/BF16 输入时，平方、求和与归一化如何使用 FP32 中间值累积，再转换为输出 dtype？
weight 允许哪些 dtype？若与输入 dtype 不同，在哪里转换，正确性容差如何设置？
连续元素读取能否向量化？需满足什么对齐和 hidden size 条件；不满足时如何安全回退？
补齐 Warp 版 Nsight Compute 数据，并增加边界 Shape，之后再设计和验证 shape dispatch。