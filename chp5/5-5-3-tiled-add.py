"""TV composition add on complete 16x128 tiles; CUDA execution unverified.

Contract: contiguous 2D FP32 inputs, identical shape, M divisible by 16,
N divisible by 128. This teaching version does not support boundary tiles.
"""
import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

@cute.kernel
def tiled_add_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
                     tv: cute.Layout):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    tile_a = a[((None, None), bid)]
    tile_b = b[((None, None), bid)]
    tile_c = c[((None, None), bid)]
    values_a = cute.composition(tile_a, tv)[(tid, None)]
    values_b = cute.composition(tile_b, tv)[(tid, None)]
    values_c = cute.composition(tile_c, tv)[(tid, None)]
    values_c.store(values_a.load() + values_b.load())

@cute.jit
def launch_tiled_add(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
                     stream: cuda.CUstream):
    threads = cute.make_layout((4, 32), stride=(32, 1))
    values = cute.make_layout((4, 4), stride=(4, 1))
    tile, tv = cute.make_layout_tv(threads, values)
    ga = cute.zipped_divide(a, tile)
    gb = cute.zipped_divide(b, tile)
    gc = cute.zipped_divide(c, tile)
    tiled_add_kernel(ga, gb, gc, tv).launch(
        grid=(cute.size(gc, mode=[1]), 1, 1), block=(128, 1, 1), stream=stream)

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Linux CUDA with matching CuTe DSL dependencies is required.")
    torch.manual_seed(9)
    for m, n in [(16, 128), (32, 256), (48, 384)]:
        assert m % 16 == 0 and n % 128 == 0
        a = torch.randn(m, n, device="cuda", dtype=torch.float32)
        b = torch.randn_like(a)
        c = torch.empty_like(a)
        views = [from_dlpack(x, assumed_align=16) for x in (a, b, c)]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(launch_tiled_add, *views, stream)
        compiled(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(c, a+b, rtol=0, atol=0)
        print("PASS complete-tile TV add", m, n)

if __name__ == "__main__":
    main()
