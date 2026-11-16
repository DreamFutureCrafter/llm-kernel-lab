## 1. 内容
完成GQA优化
8 个 Query 头、2 个 KV 头。
Query 头 0～3 读取 KV 头 0，Query 头 4～7 读取 KV 头 1。
`direct` 根据头编号直接寻址，`expanded` 使用预先展开到 8 个头的等价 K/V 作为对照。

## 2. 显存和访存收益
NCU采自，混合长度、`num_splits=4` 
指标	                        展开 K/V expanded	紧凑 K/V direct	        变化
按完整张量形状计算的 K+V 容量	    32 MiB	            8 MiB	            减少 75%
partial 的 DRAM 读取量	          10.803 MB	         3.440 MB	        减少 68.2%
partial 的 L2 命中率	          1.60%	              70.39%	         提高 68.79 个百分点

- L2 命中率上升，同时 DRAM 读取量下降

## 3. benchmark
场景	                            direct	            对照实现	        观察
MHA 等长，S=4	                    106.134	            MHA·105.111	      新旧路径相差约 1%
GQA 等长，S=4	                    102.477	            expanded·110.003  本轮 direct 延迟降低 6.8%
GQA 混合长度，S=4，先测 expanded	 52.627	             expanded·52.910	direct 快 0.283 μs
GQA 混合长度，S=4，先测 direct	     50.381	            expanded·50.226	   direct 慢 0.155 μs
GQA 混合长度，S=1	                149.145	            expanded·148.555	两种布局耗时接近
- 速度提升主要源于token分段

## 4. nsight
在混合长度、S=4 的采集中，每次 decode 先运行 partial 分段计算，再运行 merge 合并。两种实现各采集 10 次。
阶段	    expanded 中位耗时	direct 中位耗时	占各自 GPU kernel 总时间
partial	    47.666 μs	        45.778 μs	            96.3%
merge	    1.952 μs	        1.760 μs	            3.7%
- 虽然KV数据共享了，但是计算量并没有减少，所以GQA优化前后kernel耗时差别不大，主要提升在于访存方面

## 5. 总结
GQA能够优化KV存储需要的显存容量和减少访存量，进而提高访存速度。
