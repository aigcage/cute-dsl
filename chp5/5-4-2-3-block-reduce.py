"""A 64-element row spans two warps; merge their sums through SMEM. CUDA pending."""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def row_sum_kernel(matrix: cute.Tensor, output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    warp, lane = tid // 32, tid % 32
    partials = utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_layout(2), byte_alignment=16
    )
    value = matrix[row, tid]
    for bit in cutlass.range_constexpr(5):
        value = value + cute.arch.shuffle_sync_bfly(value, offset=1 << bit)
    if lane == 0:
        partials[warp] = value
    cute.arch.sync_threads()
    if tid == 0:
        output[row] = partials[0] + partials[1]


@cute.jit
def launch(matrix: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    row_sum_kernel(matrix, output).launch(
        grid=(8, 1, 1), block=(64, 1, 1), smem=16, stream=stream
    )


def main():
    matrix = torch.arange(1, 513, device="cuda", dtype=torch.float32).reshape(8, 64)
    output = torch.empty(8, device="cuda", dtype=torch.float32)
    views = [from_dlpack(t) for t in (matrix, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, matrix.sum(dim=1), rtol=0, atol=0)
    print(output.cpu().tolist())


if __name__ == "__main__":
    main()
