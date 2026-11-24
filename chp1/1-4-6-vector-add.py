"""Minimal scalar CuTe-DSL exercise. Source-reviewed; GPU execution unverified."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def add_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    index = bx * 128 + tx
    if index < a.shape[0]:
        c[index] = a[index] + b[index]


@cute.jit
def launch_add(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
    add_kernel(a, b, c).launch(
        grid=(cute.ceil_div(a.shape[0], 128), 1, 1),
        block=(128, 1, 1), stream=stream,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This exercise requires Linux, CUDA and an NVIDIA GPU.")
    torch.manual_seed(7)
    for n in (1, 127, 128, 129, 1003):
        a = torch.randn(n, device="cuda", dtype=torch.float32)
        b = torch.randn_like(a)
        c = torch.empty_like(a)
        views = [from_dlpack(t) for t in (a, b, c)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(launch_add, *views, stream)
        compiled(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(c, a+b, rtol=0, atol=0)
        print("PASS scalar add", n)


if __name__ == "__main__":
    main()
