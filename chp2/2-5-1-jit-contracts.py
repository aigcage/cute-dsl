"""Reuse dynamic-length compilation and specialize a static tile. CUDA pending."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def add_kernel(a: cute.Tensor, c: cute.Tensor, tile: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    i = bid * tile + tid
    if i < a.shape[0]:
        c[i] = a[i] + 1.0


@cute.jit
def launch(a: cute.Tensor, c: cute.Tensor,
           tile: cutlass.Constexpr, stream: cuda.CUstream):
    print("[generation] tile", tile, "layout", a.layout)
    add_kernel(a, c, tile).launch(
        grid=(cute.ceil_div(a.shape[0], tile), 1, 1),
        block=(tile, 1, 1), stream=stream,
    )


def dynamic_view(tensor):
    return from_dlpack(tensor).mark_layout_dynamic(leading_dim=0)


def main():
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    a = torch.arange(129, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    compiled = cute.compile(launch, dynamic_view(a), dynamic_view(c), 128, stream)
    compiled(dynamic_view(a), dynamic_view(c), stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, a + 1, rtol=0, atol=0)
    a.fill_(7)
    compiled(dynamic_view(a), dynamic_view(c), stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, a + 1, rtol=0, atol=0)
    for n in (1, 257, 1003):
        x = torch.arange(n, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        compiled(dynamic_view(x), dynamic_view(y), stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(y, x + 1, rtol=0, atol=0)
        print("PASS reused callable", n)
    other = cute.compile(launch, dynamic_view(a), dynamic_view(c), 256, stream)
    other(dynamic_view(a), dynamic_view(c), stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, a + 1, rtol=0, atol=0)


if __name__ == "__main__":
    main()
