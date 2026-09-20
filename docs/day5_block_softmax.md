1. day5完成内容：
一个block负责一行数据：行最大值、指数和及输出归一化
2. baseline问题：
一个线程负责一行数据：行数少时并行度极低，长行需要大量串行循环，同一warp内线程跨行读取导致访存开销大
3. 目前仍存在的问题：
- 固定使用256线程，导致短行也要启用完整block
- 每次max/sum归约后需要多轮同步，树形归约到最后几步只剩很少线程在工作，但仍然要使用shared mem和__sync
- expf仍然计算两次，只支持fp32及连续张量

Environment
-----------
PyTorch: 2.12.1+cu132
PyTorch CUDA: 13.2
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Compute capability: 8.9

           Shape     Implementation    Median (us)     P90 (us)         Rows/s     CV (%)   vs Torch    vs Base
--------------------------------------------------------------------------------------------------------------------
            1x17      torch.softmax         14.933       17.268      66965.814      12.78      1.000          -
            1x17      cuda_baseline         12.207       13.310      81920.800       8.48      1.223      1.000
            1x17         cuda_block         11.139       13.118      89776.665      10.23      1.341      1.096
          1x4096      torch.softmax         11.541       17.270      86645.743      50.79      1.000          -
          1x4096      cuda_baseline        282.232      288.883       3543.187       1.11      0.041      1.000
          1x4096         cuda_block         11.927       18.888      83840.172      20.96      0.968     23.662
          32x128      torch.softmax         13.226       16.529    2419497.318      24.96      1.000          -
          32x128      cuda_baseline         24.013       25.567    1332638.626       3.08      0.551      1.000
          32x128         cuda_block         11.531       14.318    2775041.243      11.73      1.147      2.082
          32x257      torch.softmax         10.895       14.266    2937202.619      14.78      1.000          -
          32x257      cuda_baseline         26.541       28.472    1205661.820       3.16      0.410      1.000
          32x257         cuda_block         11.617       14.922    2754517.351      12.46      0.938      2.285
        128x1024      torch.softmax         10.291       11.681   12437810.787       9.66      1.000          -
        128x1024      cuda_baseline        236.948      245.774     540202.911       1.89      0.043      1.000
        128x1024         cuda_block         36.787       56.685    3479471.123      26.60      0.280      6.441
       4096x1024      torch.softmax        123.792      130.145   33087760.481       7.70      1.000          -
       4096x1024      cuda_baseline        681.450      719.164    6010715.944       3.69      0.182      1.000
       4096x1024         cuda_block        115.200      176.230   35555557.086      29.06      1.075      5.915

vs Torch = torch latency / implementation latency.
vs Base = baseline latency / implementation latency.
A value above 1.0 means the implementation is faster.