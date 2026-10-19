## 1. 主要内容
- day10：缓存中间值减少了部分指令调用，但是增加了寄存器压力，每线程寄存器占用增多（从 39 个飙升到 88 个），导致warp数量减少，驻留block减少，从而导致occupancy从100%跌至33%，并发度太低，导致 GPU 无法隐藏访存延迟，所以整体速度反而降低了
- day11：验证降低每个线程寄存器需求后，能否获得更低的延迟 

## 2. triton编程回顾
- BLOCK_SIZE并非线程数量，指一个program处理的逻辑向量长度
- program等价于cuda的block，triton中不需要人为分配线程
- num_warps参与该program执行的warp数量

## 3. 部分benchmark结果
- 仅rmsnorm，fp16， 4096*1024：CUDA 向量化实现的中位延迟最低
实现	            Median/μs	    CV
CUDA scalar	        29.926	    21.88%
CUDA vectorized	    21.553	    17.35%
Triton 2 Warp	    42.394	    7.83%
Triton 4 Warp	    48.998	    21.76%
Triton 8 Warp	    42.773	    38.50%

- 融合rmsnorm，fp16，4096*1024：CUDA reread 优于 Triton 实现
实现	            order-seed=42	    order-seed=7
unfused_scalar	    146.125	            160.819
unfused_vec	        159.770	            161.408
CUDA reread	        120.704	            124.258
CUDA cache	        147.043	            144.358
Triton 2 Warp	    161.741	            164.582
Triton 4 Warp	    161.658	            162.864
Triton 8 Warp	    162.120	            169.677

- 融合rmsnorm，fp16，4096*4096：两轮大尺寸测试都观察到 Triton 相对未融合 scalar 基线的优势，但相对 CUDA 的精确收益仍不够稳健
实现	            第一轮 Median	第二轮 Median	第二轮 CV
unfused_scalar	    802.227	    765.738	        0.94%
unfused_vec	        796.390	    769.741	        7.34%
CUDA reread	        691.328	    698.496	        40.36%
CUDA cache 请求	    736.966	    652.723	        1.34%
Triton 2 Warp	    653.901	    632.698	        1.69%
Triton 4 Warp	    665.855	    638.793	        3.27%
Triton 8 Warp	    662.144	    638.899	        1.96%
cache_values=True 且 hidden_size <= 1024时采用cache

## 4. nsys
- fp16，4096*1024，融合rmsnorm
指标	             CUDA reread	            Triton 4 Warp
Kernel 次数	            10	                        10
平均持续时间 / μs	     159.937	            162.415
中位持续时间 / μs	    128.823	                164.097
最小持续时间 / μs	    120.400	                141.823
最大持续时间 / μs	    400.442	                175.311
- 存在长尾效应：CUDA 有一次约 400 μs 的调用，明显拉高平均值。
- 中位数与普通 benchmark 的方向一致，CUDA reread 更快。

- 提交间隙
指标	                CUDA reread	        Triton 4 Warp
区间跨度/μs	            1616.430	            1640.964
Kernel持续时间之和/μs	 1599.373	            1624.150
中间空隙/μs	            17.057	                16.814
中间空隙约占 1%，目标 kernel 序列基本连续，排除cpu提交间隙差异导致速度较慢

## 5.优化方向
如果 Kernel 跑得很快（比如向量化后的 22 μs 甚至更短），而 CPU 每次提交 Kernel 都要花 10~20 μs。那么 CPU 提交指令的速度，就赶不上 GPU 执行的速度，GPU 经常处于“空闲等待”状态（挨饿），时间线上全是空隙。
- CUDA Graph：批处理版的任务提交机制，通过capture、instantiate、launch使得cpu花费极小的开销，能使gpu内部自动来纳许把数个kernel一次性跑完
优点：cpu开销极小、gpu吞吐量高、kernel之间衔接紧密、完全兼容动态显存
缺点：不支持动态控制流（如果图里有if或者循环次数改变，就不适用。因此适合静态图）、capture期间分配的显存不能被别的操作覆盖
- 将更多工作合并为一次调用
- 预分配输出（已经采用到的，如output_tensor = torch.empty_like(input_tensor) ）

## 6. ncu
fp16、4096*1024、融合rmsnorm
指标	                            Triton 4 Warp	        Triton 8 Warp（单个warp/block）
Grid Size	                            4096	                4096
Block Size	                            128	                    256
Registers Per Thread	                30	                    24
Dynamic Shared Memory / Block	        16 B	                32 B
Static Shared Memory / Block	         0	                     0
Executed Instructions	                1,703,936	            2,686,976
Theoretical Occupancy	                100%	                100%
Achieved Occupancy	                    93.63%	                99.28%
Achieved Active Warps / SM	            44.94	                47.66
Local Memory Spilling Requests	        0	                        0
Shared Memory Spilling Requests	        0	                        0
- 找最小限制项，而不是只看一个资源
限制项	                4 Warp	8 Warp（整个sm）
Block Limit SM	        24	    24
Block Limit Registers	16	    10
Block Limit Shared Mem	28	    14
Block Limit Warps	    12	    6
（每个block的寄存器数量必须是256倍数，不够会向上补齐；每个sm有32bit寄存器即65535个）

## 7. 显存、吞吐和共享内存
指标	            4 Warp	        8 Warp
DRAM Throughput	    93.74%	        94.08%
Compute Throughput	13.73%	        32.57%
Duration	        85.63 μs	    85.09 μs
8 Warp 的执行指令数增加约 57.7%，但时间只降低约 0.63%，指令数量、Occupancy 和最终耗时并非简单的线性关系。

## 8. 为什么 NCU 是约 85 μs，nsys 是约 162 μs
不同 Profiler 工具的测量环境不同，导致绝对时间不能直接相减或等价对比
- ncu 为了收集底层的性能指标（比如 DRAM 吞吐率、指令数），无法在真实运行中一次性全部采集完。它必须把同一个 Kernel “重放”（Replay） 9 次，重放的9次改变了运行条件（锁频、独占环境、冷热缓存差异等）
- 真实（nsys 或 benchmark）环境下，因为时钟可能没那么高，或者 L2 缓存被其他任务干扰等因素导致实际环境中比ncu的理想环境差一些。