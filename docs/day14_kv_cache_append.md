## 1. 内容
实现kv cache append
对比pytorch中采用两次copy_的做法的性能差异
## 2.benchmark
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Input: (1, 1, 8, 128) Cache: (1, 2048, 8, 128)
dtype: fp16 start_pos: 1535 order: ['cuda_append', 'torch_copy']
Logical bytes per call: 8192
Implementation   Median(us)    P90(us)    CV(%)    GB/s    vsTorch
    torch_copy       33.643     43.643    16.15     0.24     1.000
   cuda_append       13.518     23.767    45.22     0.61     2.489

Input: (8, 1, 8, 128) Cache: (8, 2048, 8, 128)
dtype: fp16 start_pos: 1535 order: ['cuda_append', 'torch_copy']
Logical bytes per call: 65536
Implementation   Median(us)    P90(us)    CV(%)    GB/s    vsTorch
    torch_copy       33.797     50.072    24.89     1.94     1.000
   cuda_append       10.460     14.526    25.78     6.27     3.231

Input: (8, 512, 8, 128) Cache: (8, 2048, 8, 128)
dtype: fp16 start_pos: 128 order: ['cuda_append', 'torch_copy']
Logical bytes per call: 33554432
Implementation   Median(us)    P90(us)    CV(%)    GB/s    vsTorch
    torch_copy      117.909    188.728    24.98   284.58     1.000
   cuda_append      122.622    129.125     3.30   273.64     0.962

Input: (2, 7, 3, 5) Cache: (2, 32, 3, 5)
dtype: fp16 start_pos: 13 order: ['cuda_append', 'torch_copy']
Logical bytes per call: 1680
Implementation   Median(us)    P90(us)    CV(%)    GB/s    vsTorch
    torch_copy       29.604     35.739    28.95     0.06     1.000
   cuda_append       14.955     17.266    23.11     0.11     1.979


## 3. nsight

实测项目	                        PyTorch torch_copy	                CUDA cuda_append
GPU kernel	                at::native::elementwise_kernel…	        kv_cache_append_kernel<c10::Half>
10 次 Append 产生的 kernel 数	            20	                                10
每次 Append 的 kernel 数	                2	                                1
Grid / Block	                        16 / 128	                        32 / 256
10 次 Append 的 kernel 执行时长之和	        46.912 μs	                    15.008 μs
平均每次 Append 的 kernel 执行时长之和	    4.691 μs	                        1.501 μs

- 自定义 CUDA Append 成功将 K/V 两次独立复制合并为一次 GPU Kernel 执行，减少了 Kernel 启动次数，并在当前 Decode8 工作负载下表现出更低的设备执行时间。

Section: Memory Workload Analysis
    --------------------------------------- ----------- ------------
    Metric Name                             Metric Unit Metric Value
    --------------------------------------- ----------- ------------
    Local Memory Spilling Requests                                 0
    Local Memory Spilling Request Overhead            %            0
    L2 Sector Promotion Misses                        %            0
    Shared Memory Spilling Requests                                0
    Shared Memory Spilling Request Overhead           %            0
    Memory Throughput                           Gbyte/s       217.90
    Mem Busy                                          %        12.58
    Max Bandwidth                                     %        85.22
    L1/TEX Hit Rate                                   %        20.61
    L2 Persisting Size                            Mbyte         6.29
    L2 Compression Success Rate                       %            0
    L2 Compression Ratio                                           0
    L2 Compression Input Sectors                 sector            0
    L2 Hit Rate                                       %        45.11
    Mem Pipes Busy                                    %        21.71
    --------------------------------------- ----------- ------------

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   256
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                  16384
    Registers Per Thread             register/thread              28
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

## 4. 结论
- 把 K、V 分别写入缓存的两次操作合并成一个 CUDA kernel，每次 Append 的 kernel 启动次数从 2 次降到 1 次。本轮 decode1 和 decode8 分别加速 2.49× 和 3.23×。大 prefill 仍需搬运同样多的数据，Median 比 PyTorch 慢约 4%（CUDA Kernel 每个线程只复制一对 K/V 元素，还需要计算 cache_index，可能产生额外的索引和访存指令开销）。
- 后续优化方向： 将 K 的 RoPE 旋转与 KV Cache 写入融合，让旋转后的 K 直接写入缓存。在本次 FP16 prefill 形状下，预计可省去中间 写入和读取耗时。