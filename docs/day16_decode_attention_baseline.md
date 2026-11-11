## 1.内容
完成基于连续 KV Cache 的单token Decode Attention baseline
将 QK、Softmax、PV 三个阶段串联起来，并与 PyTorch 参考实现及 SDPA 比较

## 2. benchmark
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Query: (1, 1, 8, 128) Cache: (1, 2048, 8, 128)
Valid length: 32 Order: ['cuda_baseline', 'torch_reference', 'torch_sdpa']
Score + probability workspace: 2048 bytes
Implementation     Median(us)    P90(us)    CV(%)   vsRef   vsSDPA     MaxAbs
torch_reference      158.586    196.903    13.58   1.000    0.203  0.000e+00
  cuda_baseline       30.403     43.800    22.72   5.216    1.057  2.384e-07
     torch_sdpa       32.132     37.070    10.03   4.935    1.000  4.883e-04

Query: (1, 1, 8, 128) Cache: (1, 2048, 8, 128)
Valid length: 512 Order: ['cuda_baseline', 'torch_reference', 'torch_sdpa']
Score + probability workspace: 32768 bytes
Implementation     Median(us)    P90(us)    CV(%)   vsRef   vsSDPA     MaxAbs
torch_reference      168.781    200.996    21.55   1.000    0.256  0.000e+00
  cuda_baseline       40.394     63.667    31.25   4.178    1.071  3.052e-05
     torch_sdpa       43.258     66.303    26.20   3.902    1.000  1.221e-04

Query: (1, 1, 8, 128) Cache: (1, 2048, 8, 128)
Valid length: 2048 Order: ['cuda_baseline', 'torch_reference', 'torch_sdpa']
Score + probability workspace: 131072 bytes
Implementation     Median(us)    P90(us)    CV(%)   vsRef   vsSDPA     MaxAbs
torch_reference      201.062    280.586    20.23   1.000    0.190  0.000e+00
  cuda_baseline      110.336    113.422     8.26   1.822    0.345  1.907e-06
     torch_sdpa       38.118     42.063     9.49   5.275    1.000  6.104e-05

Query: (8, 1, 8, 128) Cache: (8, 2048, 8, 128)
Valid length: 2048 Order: ['cuda_baseline', 'torch_reference', 'torch_sdpa']
Score + probability workspace: 1048576 bytes
Implementation     Median(us)    P90(us)    CV(%)   vsRef   vsSDPA     MaxAbs
torch_reference     2813.107   2865.152     2.35   1.000    0.138  0.000e+00
  cuda_baseline      412.186    454.111     9.93   6.825    0.945  6.104e-05
     torch_sdpa      389.421    422.488     4.17   7.224    1.000  6.104e-05


Query: (1, 1, 8, 128) Cache: (1, 2048, 8, 128)
Valid length: 2048 Order: ['torch_sdpa', 'torch_reference', 'cuda_baseline']
Score + probability workspace: 131072 bytes
Implementation     Median(us)    P90(us)    CV(%)   vsRef   vsSDPA     MaxAbs
torch_reference      208.461    255.867    13.03   1.000    0.211  0.000e+00
  cuda_baseline       91.849    111.364    10.31   2.270    0.479  1.907e-06
     torch_sdpa       43.981     62.833    19.71   4.740    1.000  6.104e-05

- 在短、中序列（Valid Length ≤ 512）时，CUDA Baseline 速度更快，略高于PyTorch 的 SDPA；但随着序列拉长到 2048，CUDA Baseline 中间结果写回全局显存的 IO 瓶颈被无限放大，性能相较sdpa落后很多

## 3. nsight
阶段	                            次数	        平均每次耗时	占三个阶段总耗时
QK 分数计算	                        10	            22.038 μs	        18.66%
Softmax	                            10	            4.527 μs	        3.83%
PV 加权求和	                        10	            91.511 μs	        77.50%
每次 Attention 的 kernel 耗时之和	—	            118.076 μs	          100%
- 主要平静在于PV加权求和
一个 block 处理一个 batch 中的一个 head，一个线程负责一个输出维度，每个线程遍历全部有效 token，累加结果
总共只有8个block，无法充分利用24个SM；每个线程存在很长的串行累加链；并行度不足


## 4. 结论
优化方向：优先沿序列维度拆分工作，缩短单线程累加链，并结合 Online Softmax 探索融合计算
