## 1.内容
在一个kernel中完成k旋转及写入目标缓存，并把v写入对应缓存
相对于fp16 的[8,512,8,128]，一份k为8mib，因此省掉8mib临时写入和8mib读取

## 2. benchmark
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Input: (1, 1, 8, 128) Cache: (1, 2048, 8, 128)
dtype: fp16 start_pos: 1535 order: ['split_vector', 'split_scalar', 'fused']
Saved logical intermediate K bytes: 4096
Implementation    Median(us)    P90(us)    CV(%)   vsSplitScalar   K_MaxAbs
  split_scalar       28.656     31.155    16.25           1.000  9.766e-04
  split_vector       27.945     30.265     7.34           1.025  9.766e-04
         fused       13.061     17.800    24.39           2.194  9.766e-04
Fused vs faster tested split: 2.140x

Input: (8, 1, 8, 128) Cache: (8, 2048, 8, 128)
dtype: fp16 start_pos: 1535 order: ['split_vector', 'split_scalar', 'fused']
Saved logical intermediate K bytes: 32768
Implementation    Median(us)    P90(us)    CV(%)   vsSplitScalar   K_MaxAbs
  split_scalar       22.916     28.771    13.32           1.000  9.766e-04
  split_vector       25.742     32.330    38.06           0.890  9.766e-04
         fused        8.657     10.909    17.28           2.647  9.766e-04
Fused vs faster tested split: 2.647x

Input: (8, 512, 8, 128) Cache: (8, 2048, 8, 128)
dtype: fp16 start_pos: 128 order: ['split_vector', 'split_scalar', 'fused']
Saved logical intermediate K bytes: 16777216
Implementation    Median(us)    P90(us)    CV(%)   vsSplitScalar   K_MaxAbs
  split_scalar      213.501    237.993     9.82           1.000  1.953e-03
  split_vector      199.962    214.431     4.22           1.068  1.953e-03
         fused      165.658    182.805     6.51           1.289  1.953e-03
Fused vs faster tested split: 1.207x

Input: (8, 512, 8, 128) Cache: (8, 2048, 8, 128)
dtype: fp16 start_pos: 128 order: ['fused', 'split_scalar', 'split_vector']
Saved logical intermediate K bytes: 16777216
Implementation    Median(us)    P90(us)    CV(%)   vsSplitScalar   K_MaxAbs
  split_scalar      217.288    230.216     8.26           1.000  1.953e-03
  split_vector      167.217    182.489     6.55           1.299  1.953e-03
         fused      222.669    241.669     7.48           0.976  1.953e-03
Fused vs faster tested split: 0.751x

Input: (8, 512, 8, 128) Cache: (8, 2048, 8, 128)
dtype: bf16 start_pos: 128 order: ['split_vector', 'split_scalar', 'fused']
Saved logical intermediate K bytes: 16777216
Implementation    Median(us)    P90(us)    CV(%)   vsSplitScalar   K_MaxAbs
  split_scalar      195.810    205.941     4.16           1.000  1.562e-02
  split_vector      181.959    195.661     3.29           1.076  1.562e-02
         fused      169.011    190.223     7.67           1.159  1.562e-02
Fused vs faster tested split: 1.077x

- FP16 prefill 对运行条件敏感，调换执行顺序后，`fused` 从 165.658 μs 变到 222.669 μs，同时 split_vector 从 199.962 μs 变到 167.217 μs

## 3. nsight
同一 FP16 prefill 下，报告中的 DRAM 字节数按十进制 MB 近似换算：
指标	            分步 RoPE       分步 Append	        分步合计	        融合
DRAM 读取	        9.18 MB	         18.39 MB	       27.57 MB	         17.21 MB
DRAM 写入	        约 0.112 MB	      6.75 MB	       约 6.86 MB	      13.75 MB
DRAM 读写合计	    约 9.29 MB	      25.14 MB	       约 34.43 MB	      30.96 MB
融合的 DRAM 读取减少约 10.36 MB，写入增加约 6.89 MB，净流量减少约 3.47 MB（10.1%）

## 4. 结论
把 K 的 RoPE 旋转和 KV Cache 写入合并，省去一次 kernel 提交及中间 K 的写回、重读。
FP16 decode1 和 decode8 相对较快分步路径分别加速 2.14× 和 2.65×。
大 prefill 虽然省去了 16 MiB 中间 K 逻辑流量，但两轮 FP16 计时一快一慢。