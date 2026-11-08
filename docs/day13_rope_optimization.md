## 1. 内容
- 低精度rope实现
- 向量化访存实现

## 2. benchmark结果
decode一般数据规模小、prefill数据规模大
dtype: fp32 order_seed: 42  prefill阶段
             Shape   Implementation  Median(us)     P90(us)    CV(%)  vsScalar      MaxAbs
      1x128x32x128  torch_reference     131.482     205.250    35.51     0.122   0.000e+00
      1x128x32x128      cuda_scalar      16.099      22.195    23.00     1.000   4.768e-07
      1x128x32x128      cuda_vector      12.666      21.192    27.02     1.271   4.768e-07
      1x128x32x128   day12_baseline      17.254      26.236    35.05     0.933   4.768e-07
      4x512x32x128  torch_reference    1866.854    1887.268     1.44     0.174   0.000e+00
      4x512x32x128      cuda_scalar     325.171     343.014     3.91     1.000   4.768e-07
      4x512x32x128      cuda_vector     317.793     326.955     1.47     1.023   4.768e-07
      4x512x32x128   day12_baseline     325.268     338.957     2.24     1.000   4.768e-07
       4x512x8x128  torch_reference     144.868     227.362    27.00     0.250   0.000e+00
       4x512x8x128      cuda_scalar      36.147      50.213    20.36     1.000   4.768e-07
       4x512x8x128      cuda_vector      64.841     164.900    89.44     0.557   4.768e-07
       4x512x8x128   day12_baseline      34.276      63.652    46.09     1.055   4.768e-07

dtype: fp16 order_seed: 42  prefill阶段
             Shape   Implementation  Median(us)     P90(us)    CV(%)  vsScalar      MaxAbs
      1x128x32x128  torch_reference     163.000     218.209    21.70     0.102   0.000e+00
      1x128x32x128      cuda_scalar      16.665      22.200    19.23     1.000   9.766e-04
      1x128x32x128      cuda_vector      17.256      44.272    53.22     0.966   9.766e-04
      4x512x32x128  torch_reference    2312.569    2409.108     2.31     0.062   0.000e+00
      4x512x32x128      cuda_scalar     142.992     159.487     5.74     1.000   1.953e-03
      4x512x32x128      cuda_vector     156.722     163.660     2.80     0.912   1.953e-03
       4x512x8x128  torch_reference     201.344     214.837    12.68     0.222   0.000e+00
       4x512x8x128      cuda_scalar      44.621      59.878    26.59     1.000   1.953e-03
       4x512x8x128      cuda_vector      13.491      30.966    49.25     3.307   1.953e-03

dtype: bf16 order_seed: 42  prefill阶段 
             Shape   Implementation  Median(us)     P90(us)    CV(%)  vsScalar      MaxAbs
      1x128x32x128  torch_reference     164.888     242.253    35.91     0.219   0.000e+00
      1x128x32x128      cuda_scalar      36.151      49.541    26.70     1.000   1.953e-03
      1x128x32x128      cuda_vector      13.565      19.067    27.74     2.665   1.953e-03
      4x512x32x128  torch_reference    2325.884    2495.560     5.18     0.066   0.000e+00
      4x512x32x128      cuda_scalar     153.902     159.314     5.35     1.000   1.562e-02
      4x512x32x128      cuda_vector     160.102     164.269     3.01     0.961   1.562e-02
       4x512x8x128  torch_reference     209.869     283.233    20.37     0.364   0.000e+00
       4x512x8x128      cuda_scalar      76.442     122.650    47.65     1.000   1.562e-02
       4x512x8x128      cuda_vector      13.158      17.270    17.90     5.809   1.562e-02

dtype: fp16 order_seed: 42  decode阶段
             Shape   Implementation  Median(us)     P90(us)    CV(%)  vsScalar      MaxAbs
        1x1x32x128  torch_reference     175.805     201.335    11.39     0.075   0.000e+00
        1x1x32x128      cuda_scalar      13.197      16.615    21.94     1.000   4.768e-07
        1x1x32x128      cuda_vector      14.756      17.994    18.21     0.894   4.768e-07
        8x1x32x128  torch_reference     159.442     172.490     6.41     0.096   0.000e+00
        8x1x32x128      cuda_scalar      15.259      20.343    18.63     1.000   9.766e-04
        8x1x32x128      cuda_vector      13.116      16.380    19.30     1.163   9.766e-04

dtype: fp16 order_seed: 42  不规则shape
             Shape   Implementation  Median(us)     P90(us)    CV(%)  vsScalar      MaxAbs
          2x7x3x10  torch_reference     159.790     195.870    12.10     0.081   0.000e+00
          2x7x3x10      cuda_scalar      12.873      15.928    15.04     1.000   0.000e+00
          2x7x3x10      cuda_vector      13.580      16.708    12.40     0.948   0.000e+00
         2x17x5x96  torch_reference     146.324     160.124     5.63     0.107   0.000e+00
         2x17x5x96      cuda_scalar      15.713      20.538    35.75     1.000   9.766e-04
         2x17x5x96      cuda_vector      13.870      16.601    11.58     1.133   9.766e-04

- 大 prefill 的主要收益来自低精度，向量化下，FP16 和 BF16 相对 FP32计算速度块2倍以上
- 向量化收益有限，主要提升来自低精度

## 3.  nsight结果
  void <unnamed>::rope_grouped_kernel<Half, 4, 1>(const T1 *, const float *, const float *, T1 *, long, long, long, long, long) (4096, 1, 1)x(256, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: Memory Workload Analysis
    --------------------------------------- ----------- ------------
    Metric Name                             Metric Unit Metric Value
    --------------------------------------- ----------- ------------
    Local Memory Spilling Requests                                 0
    Local Memory Spilling Request Overhead            %            0
    L2 Sector Promotion Misses                        %            0
    Shared Memory Spilling Requests                                0
    Shared Memory Spilling Request Overhead           %            0
    Memory Throughput                           Gbyte/s       243.71
    Mem Busy                                          %        25.48
    Max Bandwidth                                     %        95.35
    L1/TEX Hit Rate                                   %        64.76
    L2 Persisting Size                            Mbyte         6.29
    L2 Compression Success Rate                       %            0
    L2 Compression Ratio                                           0
    L2 Compression Input Sectors                 sector            0
    L2 Hit Rate                                       %        51.28
    Mem Pipes Busy                                    %        20.98
    --------------------------------------- ----------- ------------

    Section: Instruction Statistics
    ---------------------------------------- ----------- ------------
    Metric Name                              Metric Unit Metric Value
    ---------------------------------------- ----------- ------------
    Local Memory Spilling Requests                  byte            0
    Shared Memory Spilling Requests                 byte            0
    Avg. Executed Instructions Per Scheduler        inst     49834.67
    Executed Instructions                           inst      4784128
    Avg. Issued Instructions Per Scheduler          inst     49895.59
    Issued Instructions                             inst      4789977
    ---------------------------------------- ----------- ------------
                                                                                  

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   256
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   4096
    Registers Per Thread             register/thread              26
    Shared Memory Configuration Size           Kbyte           16.38
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM              24
    Stack Size                                                  1024
    Threads                                   thread         1048576
    # TPCs                                                        12
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                               28.44
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            8
    Block Limit Shared Mem                block           16
    Block Limit Warps                     block            6
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        89.98
    Achieved Active Warps Per SM           warp        43.19
    ------------------------------- ----------- ------------
## 4. 结论
- 优化动机： Day 12 的 RoPE 每处理一对 FP32 元素，只做一次二维旋转，却需要读取输入、读取旋转系数并写回输出。大 prefill 上，基线的理论 Occupancy 已达 100%，也未观察到寄存器溢出。因此，Day 13 选择从访存入手，验证两个想法：降低输入输出精度能否减少数据搬运，打包读写能否通过减少访存指令进一步缩短耗时。
- 优化结果： 
a. 在 4×512×32×128 上，保持 FP32 时，分组标量版从 325.268 μs 变为 325.171 μs，基本持平；向量版为 317.793 μs，本轮延迟降低约 2.3%。
b. 采用 FP16 输入输出、保留 FP32 旋转计算后，输入与输出的逻辑读写量从 64 MiB 降到 32 MiB，标量版耗时降至 142.992 μs，相对昨天基线加速 2.27×；BF16 标量版为 153.902 μs，加速 2.11×。
c. RoPE 以 FP16/BF16 存储、FP32 计算，在本次大 prefill 上将延迟降低约一半, 对该 FP16 形状，实测应优先选标量路径。
