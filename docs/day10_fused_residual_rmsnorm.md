## 1. 今日内容
实现非原地 Fused Residual Add + RMSNorm，比较：
- unfused_scalar：torch.add + 标量 CUDA RMSNorm。
- unfused_vec：torch.add + 向量化请求 CUDA RMSNorm。
- fused_reread：融合为一个 kernel，但归约后重新读取输入。
- fused_cache：融合并尝试缓存每线程的中间值。

今天的重点：
1. 明确融合前后的数值语义。
2. 区分减少 kernel launch 与减少数据读取。
3. 分析缓存中间值带来的寄存器代价。
4. 使用 Benchmark 和 Nsight 验证实际效果。


## 2. 两种融合策略
### fused_reread
第一遍：
- 读取 input 和 residual。
- 相加并按输入 dtype 舍入。
- 转回 FP32，计算平方和。
归约完成后，第二遍：
- 重新读取 input 和 residual。
- 重新计算相加结果。
- 得到residual_output 和 output_tensor。

特点：
- 一个 kernel。
- 每线程不需要长期保存整组中间值。
- 存在重复读取和重复计算。

### fused_cache
第一遍：
- 读取 input 和 residual。
- 计算舍入后的相加结果。
- 将中间值保存在每线程局部数组中。
- 计算平方和。
归约完成后：
- 使用保存的中间值。
- 写出两个输出。

当前限制：
- hidden_size <= 1024 才使用缓存路径。
- 每线程最多保存 32 个 FP32 值。
- 超过 1024 时自动回退到 reread。

## 3. 逻辑读写量
设总元素数为 N，每个元素占 B 字节。
忽略 weight，按源码算法路径估算：
| 路径 | 逻辑读写量 |
| Add + 两遍读取 RMSNorm | 6NB |
| fused_reread | 6NB |
| fused_cache，无额外局部内存流量时 | 4NB |

- 两个 kernel 合成一个，不一定减少逻辑读写量。
- 逻辑读写量不等于实际 DRAM 流量。
- 缓存、编译器行为、内存事务和 spilling 都可能影响实测结果。

## 4. Benchmark 结果

单位：μs。
| dtype | Shape | unfused_scalar | unfused_vec | fused_reread | fused_cache |
|---|---|---:|---:|---:|---:|
| FP16 | 1×128 | 27.161 | 25.170 | 15.032 | 13.681 |
| FP16 | 32×128 | 26.117 | 25.293 | 13.505 | 14.484 |
| FP16 | 17×257 | 26.890 | 28.584 | 14.899 | 16.450 |
| FP16 | 9×1025 | 25.236 | 25.513 | 14.863 | 15.186 |
| FP16 | 4096×1024 | 148.397 | 154.130 | 117.166 | 141.030 |
| FP16 | 128×4096 | 33.510 | 26.543 | 30.413 | 31.104 |
| FP16 | 4096×4096 | 770.097 | 772.066 | 663.804 | 663.654 |
| FP32 | 4096×1024 | 311.245 | 318.643 | 314.266 | 306.662 |
| BF16 | 4096×1024 | 145.203 | 156.493 | 117.734 | 149.166 |

### 改变顺序后的 FP16 medium 复测

| 实现 | 第一轮 | 更换顺序后 |
|---|---:|---:|
| unfused_scalar | 148.397 | 193.562 |
| unfused_vec | 154.130 | 162.176 |
| fused_reread | 117.166 | 119.347 |
| fused_cache | 141.030 | 140.058 |

- reread 两轮都快于 cache。
- cache 比 reread 慢约 17%～20%。
- unfused_scalar 跨轮明显变慢，导致加速比变化。

### 波动与结论边界
- 部分小形状 CV 较高，不适合根据一两微秒差异制定选择阈值。
- BF16 cache 的 CV 为 58.01%，不适合精确定量比较。
- FP16 large 的 CV 约 0.93%～1.94%，本轮较稳定。
- FP16 large 中 reread 约 1.16× 加速，延迟减少约 13.8%。
- FP32 medium 暂未观察到明确收益。
- long 中融合未胜过向量化未融合基线，但后者 CV 较高

## 5. 回退路径：不要把请求名称当作实际 kernel
以下形状的 hidden_size > 1024：
- 9×1025。
- 128×4096。
- 4096×4096。
不会执行缓存版本

因此 large 中：
fused_reread = 663.804 μs
fused_cache  = 663.654 μs
表示两种请求执行相同路径，结果接近。

## 6. Nsight Systems：确认融合及其收益
测试条件：
- FP16。
- 4096×1024。
- 正式 NVTX 区间内 10 次逻辑调用。
- 不包含预热。

### Kernel 数量与平均时间
| 路径 | Kernel | 次数 | 平均时间 |
|---|---|---:|---:|
| 未融合 | Add | 10 | 98.778 μs |
| 未融合 | RMSNorm | 10 | 43.632 μs |
| 融合 cache | Fused kernel | 10 | 138.039 μs |

一次未融合逻辑操作的 kernel 时间之和：98.778 + 43.632 = 142.410 μs。
与 cache 比较：142.410 / 138.039 ≈ 1.032×。
本次捕获中，kernel 执行时间之和减少约 3.1%。

### Kernel 间隙
| 10 次逻辑操作的时间口径 | 未融合 | cache |
|---|---:|---:|
| 目标 kernel 时间之和 | 1424.101 μs | 1380.392 μs |
| 首个 kernel 开始到最后一个结束 | 1457.485 μs | 1396.203 μs |
| 目标 kernel 间隙总量 | 33.384 μs | 15.811 μs |
本次捕获中：
- kernel 时间之和略降。
- kernel 间隙总量下降。
- 整段目标 kernel 序列跨度缩短约 4.2%。


## 7. Nsight Compute：资源与指令对比

条件：FP16、4096×1024。

| 指标 | fused_reread | fused_cache |
|---|---:|---:|
| Grid | 512 | 512 |
| Block Size | 256 | 256 |
| Registers / Thread | 39 | 88 |
| Executed Instructions | 4489216 | 3829760 |
| Block Limit Registers | 6 | 2 |
| Theoretical Active Warps / SM | 48 | 16 |
| Theoretical Occupancy | 100% | 33.33% |
| Achieved Occupancy | 92.52% | 32.11% |
| Achieved Active Warps / SM | 44.41 | 15.41 |
| Waves Per SM | 3.56 | 10.67 |
| Local Spilling Requests | 0 | 0 |
| Shared Spilling Requests | 0 | 0 |

缓存版执行指令数减少约 14.7%。

但每线程寄存器从 39 增加到 88，
导致每 SM 理论驻留 Block 数从 6 降到 2。

## 8. 为什么缓存版理论 Occupancy 只有 33.33%
每个 Block 有：256 / 32 = 8 个 Warp。
reread 的资源限制：min(24, 6, 16, 6) = 6 Blocks/SM。
min(block limit SM, block limit registers, block limit shared mem, block limit warps)
- 4060gpu sm = 24； 
- block limit registers：每线程寄存器39（ncu读取）、每block线程数256、每block寄存器数256*39、每sm寄存器总数65536（硬件总资源固定）、block可驻留数量（一个sm中）65536/256/39=6.56=6
- block limit shared mem ： ncu读到16
- block limit warps： 每个block的warp数量 256线程/32 = 8， 每个sm最多48warp（硬件约束），则48/8=6，所以是6个block 
- 一个sm可容纳：最多 24 个 block、最多 48 个 warp、最多 1536 个线程
所以：6 × 8 = 48 Warps/SM。
理论 Occupancy：48 / 48 = 100%。

cache 的资源限制：min(24, 2, 16, 6) = 2 Blocks/SM。
所以：2 × 8 = 16 Warps/SM。
理论 Occupancy：16 / 48 = 33.33%。
寄存器已经成为 cache 版理论驻留数量的限制因素。

## 9. 为什么指令更少，仍然可能更慢
缓存版：
收益：
- 减少重复读取。
- 减少部分重复计算和执行指令。

代价：
- 中间值需要跨越归约长期存活。
- 寄存器需求增加。
- 可驻留 Warp 数减少。
- 隐藏内存等待和指令依赖的能力可能下降。

## 10. 结论

1. 缓存版执行指令数减少约 14.7%。
2. 缓存版寄存器需求显著增加。
3. 寄存器限制使理论 Occupancy 降至 33.33%。
4. 所采集 spilling 请求指标均为 0。
5. 缓存版并非当前 FP16 medium 的最快实现。
6. 优化收益依赖 shape、dtype 和运行条件。
7. 缓存版退化中，访存等待与指令依赖各占多大作用。
