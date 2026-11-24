"""Compare three FP32 transposes and measure a separate continuous-copy reference.

Requires CUDA PyTorch, CuTe DSL
and cuda.bindings. Run python 7-4-transpose-profile.py --help for dimensions
and timing controls.
"""
import argparse
from statistics import median

import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def transpose_direct_kernel(
    source: cute.Tensor, output: cute.Tensor, copy_only: cutlass.Constexpr[bool]
):
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    m = cute.size(source, mode=[0])
    n = cute.size(source, mode=[1])
    col = bx * 32 + tx
    for step in cutlass.range_constexpr(4):
        row = by * 32 + ty + step * 8
        if (row < m) & (col < n):
            value = source[row, col]
            if cutlass.const_expr(copy_only):
                output[row, col] = value
            else:
                output[col, row] = value


@cute.kernel
def transpose_tiled_kernel(
    source: cute.Tensor, output: cute.Tensor, pitch: cutlass.Constexpr[int]
):
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    m = cute.size(source, mode=[0])
    n = cute.size(source, mode=[1])
    tile = utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_layout((32, 32), stride=(pitch, 1)),
        byte_alignment=16,
    )

    col = bx * 32 + tx
    for step in cutlass.range_constexpr(4):
        r = ty + step * 8
        row = by * 32 + r
        if (row < m) & (col < n):
            tile[r, tx] = source[row, col]
    cute.arch.sync_threads()

    out_col = by * 32 + tx
    for step in cutlass.range_constexpr(4):
        r = ty + step * 8
        out_row = bx * 32 + r
        if (out_row < n) & (out_col < m):
            output[out_row, out_col] = tile[tx, r]


@cute.jit
def launch_transpose(
    source: cute.Tensor, output: cute.Tensor, pitch: cutlass.Constexpr[int],
    copy_only: cutlass.Constexpr[bool], stream: cuda.CUstream,
):
    grid = (cute.ceil_div(cute.size(source, mode=[1]), 32),
            cute.ceil_div(cute.size(source, mode=[0]), 32), 1)
    block = (32, 8, 1)
    if cutlass.const_expr(pitch == 0):
        transpose_direct_kernel(source, output, copy_only).launch(
            grid=grid, block=block, stream=stream,
        )
    else:
        transpose_tiled_kernel(source, output, pitch).launch(
            grid=grid, block=block, smem=32 * pitch * 4, stream=stream,
        )


def measure(call, repeats, iterations):
    samples_us = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            call()
        stop.record()
        stop.synchronize()
        samples_us.append(start.elapsed_time(stop) * 1000 / iterations)
    return samples_us


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("direct", "tiled", "padded", "copy"), default="direct")
    parser.add_argument("--m", type=int, default=8192, help="rows of input")
    parser.add_argument("--n", type=int, default=8192, help="columns of input")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50, help="launches per timing sample")
    parser.add_argument("--repeats", type=int, default=5, help="number of timing samples")
    parser.add_argument("--profile-only", action="store_true",
                        help="mark one launch with NVTX after validation and warmup")
    args = parser.parse_args()
    if min(args.m, args.n, args.iterations, args.repeats) < 1 or args.warmup < 0:
        parser.error("dimensions, iterations and repeats must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and compatible CuTe DSL environment are required.")

    torch.manual_seed(7)
    source = torch.rand((args.m, args.n), device="cuda", dtype=torch.float32)
    copy_only = args.case == "copy"
    output_shape = (args.m, args.n) if copy_only else (args.n, args.m)
    output = torch.full(output_shape, float("nan"), device="cuda", dtype=torch.float32)
    source_view, output_view = (from_dlpack(t, assumed_align=16) for t in (source, output))
    pitch = {"direct": 0, "tiled": 32, "padded": 33, "copy": 0}[args.case]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_transpose, source_view, output_view, pitch, copy_only, stream)

    def call():
        compiled(source_view, output_view, stream)

    call()
    operation = "copy" if copy_only else "transpose"
    if not torch.equal(output, source if copy_only else source.T.contiguous()):
        raise AssertionError(f"{operation} differs from the exact reference")
    print(f"PASS {operation} case={args.case} M={args.m} N={args.n}", flush=True)

    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    if args.profile_only:
        torch.cuda.nvtx.range_push("chapter7")
        try:
            call()
        finally:
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        return

    samples_us = measure(call, args.repeats, args.iterations)
    median_us = median(samples_us)
    logical_bytes = 2 * args.m * args.n * 4
    print(f"samples_us={samples_us} median_us={median_us:.3f} "
          f"logical_GBps={logical_bytes / (median_us * 1000):.3f}")


if __name__ == "__main__":
    main()
