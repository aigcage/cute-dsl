"""Scalar Copy predicates on complete and partial 16x128 tiles. CUDA pending."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def add_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
               coords: cute.Tensor, shape: cute.Shape,
               threads: cute.Layout, values: cute.Layout):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    coord = ((None, None), bid)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=32
    )
    plan = cute.make_tiled_copy_tv(atom, threads, values).get_slice(tid)
    source_a = plan.partition_S(a[coord])
    source_b = plan.partition_S(b[coord])
    target = plan.partition_D(c[coord])
    positions = plan.partition_S(coords[coord])
    valid = cute.make_rmem_tensor(positions.shape, cutlass.Boolean)
    for v in cutlass.range_constexpr(cute.size(valid)):
        valid[v] = cute.elem_less(positions[v], shape)
    ra = cute.make_fragment_like(source_a)
    rb = cute.make_fragment_like(source_b)
    rc = cute.make_fragment_like(target)
    ra.fill(0)
    rb.fill(0)
    cute.copy(atom, source_a, ra, pred=valid)
    cute.copy(atom, source_b, rb, pred=valid)
    rc.store(ra.load() + rb.load())
    cute.copy(atom, rc, target, pred=valid)


@cute.jit
def launch(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
    threads = cute.make_layout((4, 32), stride=(32, 1))
    values = cute.make_layout((4, 4), stride=(4, 1))
    tile, _ = cute.make_layout_tv(threads, values)
    ga, gb, gc = [cute.zipped_divide(t, tile) for t in (a, b, c)]
    coords = cute.zipped_divide(cute.make_identity_tensor(c.shape), tile)
    add_kernel(ga, gb, gc, coords, c.shape, threads, values).launch(
        grid=(cute.size(gc, mode=[1]), 1, 1), block=(128, 1, 1), stream=stream
    )


def main():
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for m, n in [(1, 1), (16, 128), (19, 133), (33, 257)]:
        a = torch.arange(m * n, device="cuda", dtype=torch.float32).reshape(m, n)
        b = torch.ones_like(a)
        c = torch.full_like(a, float("nan"))
        views = [from_dlpack(t, assumed_align=16) for t in (a, b, c)]
        compiled = cute.compile(launch, *views, stream)
        compiled(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(c, a + b, rtol=0, atol=0)
        print("PASS tail add", m, n)


if __name__ == "__main__":
    main()
