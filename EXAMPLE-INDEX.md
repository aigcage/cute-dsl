# 示例索引

按章节查找 [CuTe DSL GPU 编程教程](https://www.aigcage.com/tutorial/cute-dsl/) 的配套示例。文件名前缀对应正文的小节编号。

第 11 章的脚本演示 Attention 数学、CuTe DSL 教学 kernel 与公开 FlashAttention-4 接口。接口检查脚本需要单独安装 [FlashAttention](https://github.com/Dao-AILab/flash-attention)。上游依赖的许可说明见其[仓库](https://github.com/Dao-AILab/flash-attention/blob/616b0e8abab13b87b01525b3916d5a863ab02ae0/LICENSE)。

| 文件 | 执行环境 | 检查内容 |
|---|---|---|
| [1-3-2-hello-world.py](chp1/1-3-2-hello-world.py) | CUDA | 单线程设备打印，完整compile/launch/synchronize |
| [1-4-6-vector-add.py](chp1/1-4-6-vector-add.py) | CUDA | 连续FP32一维加法，含尾块，n=1/127/128/129/1003 |
| [2-5-1-jit-contracts.py](chp2/2-5-1-jit-contracts.py) | CUDA | 一维动态长度callable复用；修改数值、地址和长度，再将静态tile从128改到256 |
| [2-7-1-graph-replay.py](chp2/2-7-1-graph-replay.py) | CUDA | compile/warmup后capture、保持地址修改数据、replay |
| [2-8-tvm-ffi-aot.py](chp2/2-8-tvm-ffi-aot.py) | Linux + CUDA | 导出 TVM FFI 共享库，启动新进程加载并检查输出 |
| [4-6-layout-algebra.py](chp4/4-6-layout-algebra.py) | GPU + 主机参考 | GPU检查 composition、divide、product、inverse 与 swizzle 等 layout 映射 |
| [5-1-layout-add-math.py](chp5/5-1-layout-add-math.py) | GPU + 主机参考 | GPU检查三种 layout 加法；主机计算独立参考 |
| [5-1-layout-add.py](chp5/5-1-layout-add.py) | CUDA | 相同六个底层元素、三组layout、固定2×3输出 |
| [5-4-2-2-row-reduce.py](chp5/5-4-2-2-row-reduce.py) | CUDA | 8×8 FP32；四lane一行，线程局部和接warp交换 |
| [5-4-2-3-block-reduce.py](chp5/5-4-2-3-block-reduce.py) | CUDA | 8×64 FP32；两个warp一行，经SMEM合并partial |
| [5-4-4-tensor-operations.py](chp5/5-4-4-tensor-operations.py) | CUDA | 固定4×6 FP32输入；元素与切片打印、连续转置输出、四线程寄存器分块计算 |
| [5-5-3-layout-and-partition.py](chp5/5-5-3-layout-and-partition.py) | GPU + 主机参考 | GPU检查 128 线程 TV 映射；主机参考覆盖 nested 与尾块 |
| [5-5-3-tensor-views-math.py](chp5/5-5-3-tensor-views-math.py) | GPU + 主机参考 | GPU检查切片、转置及四线程分块计算 |
| [5-5-3-tiled-add.py](chp5/5-5-3-tiled-add.py) | CUDA | 连续FP32二维TV加法，M%16=0、N%128=0，输入采用完整tile |
| [6-3-2-copy-coordinates.py](chp6/6-3-2-copy-coordinates.py) | GPU + 主机参考 | GPU检查 SMEM 交接、reader/writer 归属；主机参考检查 vec2 对齐 |
| [6-3-2-copy-shared.py](chp6/6-3-2-copy-shared.py) | CUDA | 固定8×8 FP32；reader将输入GMEM搬到SMEM，同一CTA同步后按writer分区写回GMEM |
| [6-4-1-vec2-store.py](chp6/6-4-1-vec2-store.py) | CUDA | 沿用8×8 FP32输入和reader阶段；writer逐元素读SMEM，以64bit atom一次写回两个相邻FP32 |
| [6-4-2-tail-add.py](chp6/6-4-2-tail-add.py) | CUDA | 16×128 TV计划；覆盖1×1、完整tile和双向尾块，predicate同时保护读取与写入 |
| [6-4-3-retile.py](chp6/6-4-3-retile.py) | CUDA | 8×8 FP32；标量读入并加1，将已有fragment retile后用64bit atom写回 |
| [6-6-3-tma-load.py](chp6/6-6-3-tma-load.py) | CUDA | 固定64×64 FP32；TMA descriptor、partition、事务barrier与普通输出，需支持TMA的设备 |
| [6-6-4-pipeline-model.py](chp6/6-6-4-pipeline-model.py) | GPU + 主机参考 | 主机检查所有权负例，GPU执行五块两 slot TMA 传输；需 SM90+ |
| [6-6-4-tma-two-stage.py](chp6/6-6-4-tma-two-stage.py) | CUDA | 固定64×320 FP32；五个64×64 tile、两个SMEM slot、每slot一个事务barrier，CTA同步后复用 |
| [6-6-5-tma-roundtrip.py](chp6/6-6-5-tma-roundtrip.py) | CUDA | 固定8×8 FP32；TMA load/store；分别验证纯搬运和线程加1，需SM90+及匹配工具链 |
| [6-6-6-tma-grid-copy.py](chp6/6-6-6-tma-grid-copy.py) | CUDA | SM90+；一般大小的FP32矩阵、多CTA grid、完整及尾部tile、按布局计算SMEM |
| [6-6-6-tma-grid-copy-replay.py](chp6/6-6-6-tma-grid-copy-replay.py) | CUDA | 固定输入、输出缓冲区，准备一次 CUDA Graph，更新输入后逐轮验证重放。B300 上完整 tile、尾 tile、单行三组通过 |
| [6-7-7-tma-grid-transpose.py](chp6/6-7-7-tma-grid-transpose.py) | CUDA | SM90+。两个 CTA 各处理一行的三个 tile，使用双 stage TMA 输入和输出。B300 上数值、100 轮随机输入、racecheck 与 synccheck 通过；验证报告记录 memcheck 环境限制 |
| [6-7-10-tma-persistent-transpose.py](chp6/6-7-10-tma-persistent-transpose.py) | CUDA | SM90+；真实静态persistent scheduler、自动stage容量计算、输入输出pipeline、尾块转置和计时 |
| [6-7-11-tma-planning-math.py](chp6/6-7-11-tma-planning-math.py) | GPU + 主机参考 | 主机参考检查预算和 72 组覆盖；GPU执行默认 persistent TMA 转置，需 SM90+ |
| [6-8-2-learning-models.py](chp6/6-8-2-learning-models.py) | GPU + 主机参考 | GPU检查 swizzle 映射与逆；主机参考检查 lane、尾块与 online 状态 |
| [6-8-6-bf16-bank-math.py](chp6/6-8-6-bf16-bank-math.py) | GPU + 主机参考 | GPU检查三种 BF16 SMEM 布局的数据；主机模型预测 bank 冲突，需 SM80+ |
| [6-8-7-bf16-smem-benchmark.py](chp6/6-8-7-bf16-smem-benchmark.py) | CUDA | 需 SM80+。固定 BF16 标量列读取，比较 `plain64`、`padded66`、`sw128`。B300 上三版数值、Event 计时及 SMEM 硬件计数均已验证 |
| [7-4-transpose-profile.py](chp7/7-4-transpose-profile.py) | CUDA | FP32 行连续矩阵转置。比较直接读写、SMEM 分块、padding 和连续拷贝。B300 数值、计时与硬件计数已验证 |
| [7-4-4-cluster-rmsnorm-math.py](chp7/7-4-4-cluster-rmsnorm-math.py) | 主机参考 | 宽行的列分配、跨 CTA 局部平方和与分段写回 |
| [7-5-polynomial-profile.py](chp7/lab/7-5-polynomial-profile.py) | CUDA | FP32 多项式逐点评估。比较 Horner 和四条独立链。B300 数值、计时、SASS 和 CTA 线程数扫描已验证 |
| [7-5-distance-profile.py](chp7/7-5-distance-profile.py) | CUDA | 批量 FP32 平方欧氏距离。比较单条累加链与四条独立累加链。B300 数值、计时与调度计数已验证 |
| [8-1-1-2-scalar-gemm.py](chp8/8-1-1-2-scalar-gemm.py) | CUDA | FP32、每线程计算一个输出，2×4与4×4输入得到手算矩阵；含完整compile/launch/reference |
| [8-9-3-tiled-gemm-math.py](chp8/8-9-3-tiled-gemm-math.py) | GPU + 主机参考 | GPU检查分块标量 GEMM 与尾块；主机参考检查 stage 与资源预算 |
| [8-12-1-minimal-mma.py](chp8/8-12-1-minimal-mma.py) | CUDA | 第8.12.1节一次MMA；一个K16 stage，128×16、256×16 FP16输入，经普通SMEM写入完成一次MMA，FP32输出全为32 |
| [8-12-2-tcgen05-gemm.py](chp8/8-12-2-tcgen05-gemm.py) | CUDA | 第8.12.2节完整TMA GEMM；K64每stage、四stage TMA；覆盖K64/K128/K256，M%128=0、N%256=0、K%64=0 |
| [8-12-3-tiled-mma-layouts.py](chp8/8-12-3-tiled-mma-layouts.py) | CUDA | 同一份 K16 GEMM 的五种 CTA/TiledMma 映射。离线断言分区、MMA 指令和完成事件，GPU 入口逐元素核对结果 |
| [9-2-5-grouped-gemm-descriptors.py](chp9/9-2-5-grouped-gemm-descriptors.py) | 主机参考 | Grouped tile 坐标、描述符更新与复用、逐 tile 地址 |
| [10-1-2-1-pipeline-exchange.py](chp10/10-1-2-1-pipeline-exchange.py) | CUDA | 两个SMEM slot、五轮任务；普通线程producer/consumer与tail |
| [10-7-1-1-split-k.py](chp10/10-7-1-1-split-k.py) | CUDA | SM100；K=512分四份，FP32 workspace，一次最终α/β epilogue；依赖辅助模块 |
| [10-8-1-split-stream-k-math.py](chp10/10-8-1-split-stream-k-math.py) | GPU + 主机参考 | GPU检查 Split-K 和按线性工作分片的 Stream-K 合并；主机参考检查覆盖 |
| [10-10-9-fp8-blockwise-math.py](chp10/10-10-9-fp8-blockwise-math.py) | 主机参考 | 逐 K128 段计算局部乘积并缩放，对照反量化后的直接 GEMM |
| [10-12-7-benchmark-gemm.py](chp10/10-12-7-benchmark-gemm.py) | CUDA | SM100完整固定CUTLASS仓库；同输入比较四版，也支持版本0的stage2/3/4实验 |
| [11-2-1-online-attention.py](chp11/11-2-1-online-attention.py) | CUDA | FP32、D=Dv=8、noncausal、Sk>0；每query一warp、每轮32key，O与LSE比较float64 reference |
| [11-10-6-attention-split-math.py](chp11/11-10-6-attention-split-math.py) | GPU + 主机参考 | GPU检查 LSE 合并与空 split；主机参考检查 causal/varlen/page 坐标 |
| [11-13-1-attention-math.py](chp11/11-13-1-attention-math.py) | GPU + 主机参考 | GPU检查 online attention 前向与置换；主机参考检查 mean 恢复和反向有限差分 |
| [11-13-3-fa4-smoke.py](chp11/11-13-3-fa4-smoke.py) | CUDA | 公开FA4前向/反向；257序列、FP16/BF16、causal开关 |
| [11-14-3-mla-decode-math.py](chp11/11-14-3-mla-decode-math.py) | 主机参考 | 乱序物理页、变长缓存与 Split-KV 的 O/LSE 合并 |
| [distributed-all-reduce-math.py](appendix/distributed-all-reduce-math.py) | 主机参考 | 两个 rank 的 K 切分、输出分段所有权和结果归并 |
