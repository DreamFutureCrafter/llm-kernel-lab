## 1. 优化目标与实现

Day 16 的 long 场景为 B=1、H=8、D=128、L=2048。PV 阶段只有 8 个 block，每个线程沿 2048 个 token 累加。
今天把 QK、Softmax 和 PV 融合，每次处理 64 个 token，使用 FP32 维护最大值 m、指数和 l 和未归一化输出 u。
分别测试 1、4、8 个序列分段。多段实现先写出局部 m、l、u，再统一指数尺度并合并。

## 2. Benchmark 结果

以下均为同轮完整算子调用的 Median，单位为 μs。`seed` 表示测量顺序种子。
场景	        B / L	    baseline	online_1	online_4	online_8	SDPA
short	        1 / 32	    30.024	    14.623	    19.973	    6.103	    29.844
medium	        1 / 512	    36.299	    42.189	    24.909	    22.886	    38.221
long，seed 42	1 / 2048	91.282	    176.589	    38.810	    47.154	    39.442
long，seed 7	1 / 2048	111.050	    150.982	    51.942	    30.922	    45.363
batch8	        8 / 2048	337.433	    307.271	    342.570	    312.702	    380.826

- short 单段相对 baseline 加速 2.05×
- medium 四段、八段相对 baseline 分别加速 1.46×、1.59×。两者 CV 都约 39%，且四段 P90 更低，最优段数仍有不确定性。
- long 单段两次都慢于 baseline。四段相对 baseline 加速 2.35×、2.14×，八段加速 1.94×、3.59×
- batch8 单段为 307.271 μs，相对 baseline 加速 1.10×，八段为 312.702 μs

## 3. Nsight Systems 与 Nsight Compute
long 场景采集 10 次调用。baseline 的 QK、Softmax、PV 共执行 30 个 kernel，平均每次调用的 kernel 时长之和为 125.081 μs，其中 PV 占 78.7%。`online_1` 每次只启动一个 kernel，但平均耗时升至 164.268 μs。

online_8 每次执行一个 partial 和一个 merge，分别耗时 28.015 μs、1.806 μs，合计 29.822 μs。
相对单段，主计算节省约 136.253 μs，合并占两段 kernel 执行时间的 6.1%。
trace 中有两次阶段间隙超过 77 μs，因此单独记录 kernel 执行时间与调用跨度。

主计算从单段变为八段后，grid 从 8 增至 64，每个 block 的工作从 32 个 tile 降到 4 个。
两者均使用 48 个寄存器/线程、8.46 kB 静态 shared memory/block，理论 Occupancy 同为 83.33%，spilling 请求均为零。
实际 Occupancy 从 16.66% 升至 43.72%，访存吞吐从 48.29 升至 208.28 GB/s。

5. 结论

今天解决了单 batch 长序列的并行度问题。 
单段融合节省了工作空间，但 long 场景耗时上升。
沿序列拆分后，更多 block 分担 K/V 读取与累加，四段和八段在两轮中均快于 Day 16 baseline。