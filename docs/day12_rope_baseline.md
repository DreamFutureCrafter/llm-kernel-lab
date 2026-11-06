## 1. 完成内容
RoPE基础实现
构建cos/sin表、pytorch和cuda实现；采用一个线程处理一对相邻元素
nsight分析线程、occ等情况

## 2. benchmark分析
PyTorch: 2.12.1+cu132
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Dtype: fp32
Layout: [B, S, H, D], adjacent pairs
start_pos: 37
theta: 500000.0

             Shape    Implementation   Median(us)      P90(us)     CV(%)   Speedup       MaxAbs
        1x1x32x128   torch_reference      156.723      175.548      6.78     1.000    0.000e+00
        1x1x32x128     cuda_baseline       19.404       26.607     22.77     8.077    2.384e-07
        8x1x32x128   torch_reference      162.017      177.673      5.89     1.000    0.000e+00
        8x1x32x128     cuda_baseline       19.014       19.575      2.67     8.521    4.768e-07

## 3. nsight
- Section: Memory Workload Analysis
    --------------------------------------- ----------- ------------
    Metric Name                             Metric Unit Metric Value
    --------------------------------------- ----------- ------------
    Local Memory Spilling Requests                                 0
    Local Memory Spilling Request Overhead            %            0
    L2 Sector Promotion Misses                        %            0
    Shared Memory Spilling Requests                                0
    Shared Memory Spilling Request Overhead           %            0
    Memory Throughput                           Gbyte/s       229.63
    Mem Busy                                          %        17.63
    Max Bandwidth                                     %        89.78
    L1/TEX Hit Rate                                   %        54.47
    L2 Persisting Size                            Mbyte         6.29
    L2 Compression Success Rate                       %            0
    L2 Compression Ratio                                           0
    L2 Compression Input Sectors                 sector            0
    L2 Hit Rate                                       %        54.32
    Mem Pipes Busy                                    %        17.99
    --------------------------------------- ----------- ------------


- Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   256
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                  16384
    Registers Per Thread             register/thread              24
    Shared Memory Configuration Size           Kbyte           16.38
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM              24
    Stack Size                                                  1024
    Threads                                   thread         4194304
    # TPCs                                                        12
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                              113.78
    -------------------------------- --------------- ---------------

- Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           10
    Block Limit Shared Mem                block           16
    Block Limit Warps                     block            6
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        82.28
    Achieved Active Warps Per SM           warp        39.49
    ------------------------------- ----------- ------------
