# CuTe DSL GPU 编程教程：配套代码

本仓库是 [CuTe DSL GPU 编程教程](https://www.aigcage.com/tutorial/cute-dsl/)的配套代码，结合教程中的章节讲解 Layout、Tensor、数据搬运、同步、GPU Kernel 与 GEMM 的实现和优化。示例文件名前缀对应教程中的节号，例如 `chp6/6-4-3-retile.py` 对应第 6.4.3 节。

**[阅读在线教程](https://www.aigcage.com/tutorial/cute-dsl/)** · **[从第 1 章开始](https://www.aigcage.com/tutorial/cute-dsl/01-introduction.html)**

在线教程更新于 2026-12-02，包含 11 章和两个附录。建议结合正文中的数据布局、线程分工和计算过程阅读代码；每个示例的具体输入、输出和设备要求以文件及对应章节为准。

## 示例目录

[查看按小节排列的全部示例](EXAMPLE-INDEX.md)。

| 目录 | 对应内容 | 阅读入口 |
| --- | --- | --- |
| [chp1](chp1) | 入门、向量加法 | [第 1 章：CuTe DSL 入门](https://www.aigcage.com/tutorial/cute-dsl/01-introduction.html) |
| [chp2](chp2) | JIT、CUDA Graph 和 AOT | [第 2 章：基本语法与程序结构](https://www.aigcage.com/tutorial/cute-dsl/02-cute-dsl-syntax.html) |
| [chp4](chp4) | Layout Algebra | [第 4 章：Layout Algebra](https://www.aigcage.com/tutorial/cute-dsl/04-layout-algebra.html) |
| [chp5](chp5) | Tensor、分区与归约 | [第 5 章：Tensor](https://www.aigcage.com/tutorial/cute-dsl/05-tensor.html) |
| [chp6](chp6) | Copy、TMA、Pipeline 和 Swizzle | [第 6 章：Copy](https://www.aigcage.com/tutorial/cute-dsl/06-copy.html) |
| [chp7](chp7) | 转置、距离计算与 Kernel 优化 | [第 7 章：普通 Kernel 的性能优化](https://www.aigcage.com/tutorial/cute-dsl/07-kernel-optimization.html) |
| [chp8](chp8) | 分块 GEMM、MMA 和 tcgen05 | [第 8 章：GEMM](https://www.aigcage.com/tutorial/cute-dsl/08-gemm.html) |
| [chp9](chp9) | Grouped GEMM 描述符 | [第 9 章：GEMM 优化基础设施](https://www.aigcage.com/tutorial/cute-dsl/09-gemm-infrastructure.html) |
| [chp10](chp10) | GEMM 优化模型与基准 | [第 10 章：GEMM 优化](https://www.aigcage.com/tutorial/cute-dsl/10-gemm-optimization.html) |
| [chp11](chp11) | FlashAttention-4 教学示例与 MLA 解码 | [第 11 章：解读 FlashAttention-4](https://www.aigcage.com/tutorial/cute-dsl/11-flashattention4.html) |
| [appendix](appendix) | 分布式 all-reduce 数学模型 | [目录与附录](https://www.aigcage.com/tutorial/cute-dsl/) |

[第 3 章：Layout 基础](https://www.aigcage.com/tutorial/cute-dsl/03-layout.html)结合其他章节的示例讲解，不设单独的代码目录。完整的程序与章节对应关系也可在教程附录 A 中查阅。

## 环境准备

大多数 GPU 示例需要 Linux、NVIDIA GPU、兼容的 NVIDIA 驱动和 CUDA 版 PyTorch，以及 CuTe DSL 和 `cuda.bindings`。教程采用 `nvidia-cutlass-dsl==4.6.1` 作为基线；CUDA 13 环境可按兼容性选择 `nvidia-cutlass-dsl[cu13]==4.6.1`。请根据目标机器的 CUDA、驱动与 Python 版本选择兼容的软件组合。

TMA 示例需要支持 TMA 的设备（SM90 或更新架构）；`tcgen05` 示例需要 Blackwell 架构。部分实验还有额外的尺寸、依赖或架构限制，运行前请查看相应文件的说明。

## 运行示例

克隆仓库并进入目录：

```bash
git clone https://github.com/aigcage/cute-dsl.git
cd cute-dsl
```

在已准备好 CUDA、PyTorch 和 CuTe DSL 的机器上，可以从向量加法开始：

```bash
python chp1/1-4-6-vector-add.py
```

该示例检查不同长度的 FP32 向量加法，包括不足一个线程块和尾块的情况；每组比较通过后输出 `PASS scalar add` 和对应长度。

无需 GPU 或第三方 Python 包，可以运行分布式 all-reduce 的数学模型：

```bash
python appendix/distributed-all-reduce-math.py
```

[第 10 章 GEMM 基准](chp10/10-12-7-benchmark-gemm.py)需要 Blackwell GPU，以及位于固定提交 `e05f953a5b3d38adc240df2ff928e0421c2abba3` 的完整 CUTLASS checkout。运行时需用 `--cutlass-root` 指定该目录；参数和输入尺寸约束见程序本身。

## 版本与引用

本仓库目前只有 `master` 分支，教程中的配套代码链接统一指向 `master`。该分支会继续更新；复现实验时，建议记录本地的提交号和软硬件环境。示例中的验证范围、运行结果和性能结论应结合具体硬件与软件环境理解。

作者：杜凌霄 · 联系方式：[aigcage@gmail.com](mailto:aigcage@gmail.com)

© 2026 杜凌霄。教程中的原创文字与图表欢迎转载和分享，请注明作者、教程名称和原文链接。第三方内容及代码遵循各自的许可和文件中的版权声明。
