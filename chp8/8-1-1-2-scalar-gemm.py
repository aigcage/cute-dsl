"""One output per thread, FP32 AB.T. CUDA compilation/execution pending."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def scalar_gemm_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    index = block * 32 + tid
    m = cute.size(a, mode=[0])
    n = cute.size(b, mode=[0])
    if index < m * n:
        row, col = index // n, index % n
        acc = cutlass.Float32(0.0)
        for k in cutlass.range(cute.size(a, mode=[1])):
            acc += a[row, k] * b[col, k]
        c[row, col] = acc


@cute.jit
def launch_scalar_gemm(
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream
):
    scalar_gemm_kernel(a, b, c).launch(
        grid=(cute.ceil_div(cute.size(c), 32), 1, 1),
        block=(32, 1, 1), stream=stream,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    a = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]],
                     device="cuda", dtype=torch.float32)
    b = torch.tensor([[2, 0, 1, 1], [1, 1, 0, 2],
                      [0, 1, 2, 1], [1, 0, 0, 1]],
                     device="cuda", dtype=torch.float32)
    c = torch.full((2, 4), float("nan"), device="cuda", dtype=torch.float32)
    views = [from_dlpack(t, assumed_align=16) for t in (a, b, c)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_scalar_gemm, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    expected = torch.tensor([[9, 11, 12, 5], [25, 27, 28, 13]],
                            device="cuda", dtype=torch.float32)
    torch.testing.assert_close(c, expected, rtol=0, atol=0)
    torch.testing.assert_close(c, a @ b.T, rtol=0, atol=0)
    print(c.cpu())
    print("PASS scalar GEMM: one output per thread")


if __name__ == "__main__":
    main()
