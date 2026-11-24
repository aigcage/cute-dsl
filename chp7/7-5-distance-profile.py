"""Compare two FP32 accumulation orders for batched squared distances.

Queries are [Q,D], candidates are [D,N], and output is [Q,N].
Run python 7-5-distance-profile.py --help for
dimensions and timing controls.
"""
import argparse
from statistics import median

import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def distance_kernel(
    queries: cute.Tensor, candidates: cute.Tensor, scores: cute.Tensor,
    threads: cutlass.Constexpr[int], ilp4: cutlass.Constexpr[bool],
):
    tx, _, _ = cute.arch.thread_idx()
    bx, q, _ = cute.arch.block_idx()
    n = bx * threads + tx
    features = cute.size(candidates, mode=[0])
    if n < cute.size(candidates, mode=[1]):
        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        acc2 = cutlass.Float32(0.0)
        acc3 = cutlass.Float32(0.0)
        for group in cutlass.range(features // 4):
            k = group * 4
            d0 = queries[q, k] - candidates[k, n]
            d1 = queries[q, k + 1] - candidates[k + 1, n]
            d2 = queries[q, k + 2] - candidates[k + 2, n]
            d3 = queries[q, k + 3] - candidates[k + 3, n]
            acc0 += d0 * d0
            if cutlass.const_expr(ilp4):
                acc1 += d1 * d1
                acc2 += d2 * d2
                acc3 += d3 * d3
            else:
                acc0 += d1 * d1
                acc0 += d2 * d2
                acc0 += d3 * d3
        if cutlass.const_expr(ilp4):
            acc0 = (acc0 + acc1) + (acc2 + acc3)
        for k in cutlass.range(features // 4 * 4, features):
            delta = queries[q, k] - candidates[k, n]
            acc0 += delta * delta
        scores[q, n] = acc0


@cute.jit
def launch_distance(
    queries: cute.Tensor, candidates: cute.Tensor, scores: cute.Tensor,
    threads: cutlass.Constexpr[int], ilp4: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    grid = (cute.ceil_div(cute.size(candidates, mode=[1]), threads),
            cute.size(queries, mode=[0]), 1)
    distance_kernel(queries, candidates, scores, threads, ilp4).launch(
        grid=grid, block=(threads, 1, 1), stream=stream,
    )


def reference_f64(queries, candidates):
    candidates64 = candidates.to(torch.float64)
    rows = []
    for query in queries.to(torch.float64):
        rows.append((query[:, None] - candidates64).square_().sum(dim=0))
    return torch.stack(rows)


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
    parser.add_argument("--case", choices=("chain", "ilp4"), default="chain")
    parser.add_argument("--queries", "--q", type=int, default=128, help="number of query vectors")
    parser.add_argument("--candidates", "--n", type=int, default=4096, help="number of candidate vectors")
    parser.add_argument("--features", "--d", type=int, default=256, help="features per vector")
    parser.add_argument("--threads", type=int, choices=(128, 256), default=128)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50, help="launches per timing sample")
    parser.add_argument("--repeats", type=int, default=5, help="number of timing samples")
    parser.add_argument("--profile-only", action="store_true",
                        help="mark one launch with NVTX after validation and warmup")
    args = parser.parse_args()
    q, n, d = args.queries, args.candidates, args.features
    if min(q, n, d, args.iterations, args.repeats) < 1 or args.warmup < 0:
        parser.error("dimensions, iterations and repeats must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and compatible CuTe DSL environment are required.")

    torch.manual_seed(7)
    queries = torch.empty((q, d), device="cuda", dtype=torch.float32).uniform_(-1, 1)
    candidates = torch.empty((d, n), device="cuda", dtype=torch.float32).uniform_(-1, 1)
    scores = torch.full((q, n), float("nan"), device="cuda", dtype=torch.float32)
    views = [from_dlpack(t, assumed_align=16) for t in (queries, candidates, scores)]
    ilp4 = args.case == "ilp4"
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_distance, *views, args.threads, ilp4, stream)

    def call():
        compiled(*views, stream)

    call()
    expected = reference_f64(queries, candidates)
    torch.testing.assert_close(scores.to(torch.float64), expected, rtol=5e-5, atol=2e-6)
    del expected
    print(f"PASS distance case={args.case} Q={q} N={n} D={d} threads={args.threads}", flush=True)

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
    print(f"samples_us={samples_us} median_us={median(samples_us):.3f}")


if __name__ == "__main__":
    main()
