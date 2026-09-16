# Project Day 3 Notes


## 1. Repeated samples
一次测量不可信因为：GPU 动态频率/温度与功耗限制/后台任务干扰/缓存状态变化/Python 调度抖动

## 2. Mean, median and P90
- Mean	算术平均，容易被长尾拉高
- Median	中位数，50% 分位，抗异常值，主要性能数字
- P90	    90%分位，观察长尾，90% 的样本 ≤ 这个值

## 3. Standard deviation and CV
- 标准差（std）：样本围绕均值的绝对波动。
- CV（coefficient of variation）：std / mean，无量纲
    < 5%	稳定，可信
    5% ~ 10%	略波动
    10% ~ 20%	波动明显
    > 20%	不可靠，先查环境

## 4. Iterations per sample
- kernel 单次可能只有 5~10 μs，而 CUDA Event 记录本身就有一定的开销
- 每次采样跑 100~1000 次，取平均来摊销

## 5. Cache effects
- 小张量的有效带宽不能视为 DRAM 带宽：小张量可能完全命中 L2 缓存（RTX 4060 Laptop 的 L2 约 24 MB）。缓存带宽远高于显存带宽。另外，小张量的耗时主要由 kernel launch 开销主导。
试验结果：
17 元素：0.015 GB/s（launch 开销主导）
1024 元素：1.0 GB/s（同上）
1048576 元素：800 GB/s（L2 命中）
16777216 元素：210 GB/s（显存）

## 6. Results

Environment
-----------
PyTorch: 2.12.1+cu132
PyTorch CUDA: 13.2
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Compute capability: 8.9

    Elements     Implementation    Median (us)     P90 (us)         GB/s     CV (%)
------------------------------------------------------------------------------------
          17          torch.add         13.838       16.592        0.015      15.74
          17     cuda_extension         14.661       16.629        0.014      12.70
        1024     cuda_extension         14.283       16.511        0.860      13.76
        1024          torch.add         11.914       14.874        1.031      16.39
       65536          torch.add         11.469       15.926       68.571      24.73
       65536     cuda_extension         11.505       14.743       68.358      14.94
     1048576     cuda_extension         17.884       18.793      703.597       9.22
     1048576          torch.add         15.744       17.517      799.220       8.66
    16777216          torch.add        925.210      935.040      217.601       1.17
    16777216     cuda_extension        957.950      964.147      210.164       0.57

## 7. Unexpected results
- 1048576元素加法带宽接近800GB/s远超过其它组
RTX 4060 Laptop 的理论显存带宽约 272 GB/s，但 1M 元素测出 700~1000 GB/s。
经分析可能原因如下（还没有使用Nsight Compute 的 L2/DRAM 指标直接验证）：1M FP32 = 4 MB ，输入+输出共 12 MB，L2=24MB，可以完全存储12MB数据，L2读取速度远比显存快；进而分析得到前边的小规模数据也是访问L2缓存，但是因为数据规模太小，每次读取字节量小，kernel启动的固定开销较大，导致测出的带宽较小。

## 8. Environment
项目	                    值
GPU	                NVIDIA GeForce RTX 4060 Laptop GPU
Pre-benchmark GPU snapshot:P0, 42°C, 12W/80W, GPU-Util 4%	        
显存使用	        1532 MiB / 8188 MiB
PyTorch	            2.12.1+cu132
PyTorch CUDA	    13.2
CUDA Toolkit	    13.2
Compute Capability	8.9
测试时间	         2026-09-16 16:03（本地）/ 08:03 UTC
操作系统	         WSL2 Ubuntu