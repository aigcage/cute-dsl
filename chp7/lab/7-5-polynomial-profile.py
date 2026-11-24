"""Compare a single FP32 Horner chain with four interleaved polynomial chains.

The coefficients are fixed at compile time, and each thread evaluates one
input. CUDA numerical checks, timing, and profiling require a GPU.
"""
import argparse
from statistics import median

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import math
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op


DEGREES = (31, 63, 127)
THREADS = (64, 128, 256)
RTOL = 2e-5
ATOL = 2e-5


def coefficients_for(degree):
    """Return coefficients in increasing power order, exactly representable in FP32."""
    return tuple((2 * ((73 * i + 19) % 131) - 131) / 128.0 for i in range(degree + 1))


@dsl_user_op
def fma_f32(a, b, c, *, loc=None, ip=None):
    """Generate one fused FP32 multiply-add."""
    lhs = cutlass.Float32(a).ir_value(loc=loc, ip=ip)
    rhs = cutlass.Float32(b).ir_value(loc=loc, ip=ip)
    addend = cutlass.Float32(c).ir_value(loc=loc, ip=ip)
    return cutlass.Float32(math.fma(lhs, rhs, addend, loc=loc, ip=ip))


@cute.kernel
def polynomial_kernel(
    source: cute.Tensor,
    output: cute.Tensor,
    coefficients: cutlass.Constexpr,
    threads: cutlass.Constexpr[int],
    split4: cutlass.Constexpr[bool],
):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    index = bx * threads + tx
    if index < cute.size(source):
        x = source[index]
        degree = len(coefficients) - 1
        if cutlass.const_expr(split4):
            x2 = x * x
            x4 = x2 * x2
            # Q_j(z) has the coefficients at indices j, j+4, j+8, ...
            q0 = cutlass.Float32(coefficients[degree - 3])
            q1 = cutlass.Float32(coefficients[degree - 2])
            q2 = cutlass.Float32(coefficients[degree - 1])
            q3 = cutlass.Float32(coefficients[degree])
            for step in cutlass.range_constexpr((degree + 1) // 4 - 1):
                k = degree - 7 - 4 * step
                q0 = fma_f32(q0, x4, coefficients[k])
                q1 = fma_f32(q1, x4, coefficients[k + 1])
                q2 = fma_f32(q2, x4, coefficients[k + 2])
                q3 = fma_f32(q3, x4, coefficients[k + 3])
            result = fma_f32(q3, x, q2)
            result = fma_f32(result, x, q1)
            result = fma_f32(result, x, q0)
        else:
            result = cutlass.Float32(coefficients[degree])
            for step in cutlass.range_constexpr(degree):
                result = fma_f32(result, x, coefficients[degree - 1 - step])
        output[index] = result


@cute.jit
def launch_polynomial(
    source: cute.Tensor,
    output: cute.Tensor,
    coefficients: cutlass.Constexpr,
    threads: cutlass.Constexpr[int],
    split4: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    polynomial_kernel(source, output, coefficients, threads, split4).launch(
        grid=(cute.ceil_div(cute.size(source), threads), 1, 1),
        block=(threads, 1, 1),
        stream=stream,
    )


def reference_f64(source, coefficients):
    x = source.to(torch.float64)
    value = torch.full_like(x, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return value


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
    parser.add_argument("--case", choices=("horner", "split4"), default="horner")
    parser.add_argument("--elements", type=int, default=1048576)
    parser.add_argument("--degree", type=int, choices=DEGREES, default=127)
    parser.add_argument("--threads", type=int, choices=THREADS, default=128)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50, help="launches per timing sample")
    parser.add_argument("--repeats", type=int, default=5, help="number of timing samples")
    parser.add_argument(
        "--profile-only", action="store_true", help="mark one launch with NVTX after checking and warming up"
    )
    args = parser.parse_args()
    if min(args.elements, args.iterations, args.repeats) < 1 or args.warmup < 0:
        parser.error("elements, iterations and repeats must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and compatible CuTe DSL environment are required.")

    torch.manual_seed(7)
    source = torch.empty(args.elements, device="cuda", dtype=torch.float32).uniform_(-1, 1)
    endpoints = torch.tensor((-1.0, 0.0, 1.0), device=source.device, dtype=torch.float32)
    check_points = min(args.elements, endpoints.numel())
    source[:check_points] = endpoints[:check_points]
    output = torch.full_like(source, float("nan"))
    coefficients = coefficients_for(args.degree)
    views = [from_dlpack(tensor, assumed_align=16) for tensor in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    split4 = args.case == "split4"
    compiled = cute.compile(launch_polynomial, *views, coefficients, args.threads, split4, stream)

    def call():
        compiled(*views, stream)

    call()
    expected = reference_f64(source, coefficients)
    actual = output.to(torch.float64)
    torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
    max_abs_error = (actual - expected).abs().max().item()
    del expected, actual
    print(
        f"PASS polynomial case={args.case} elements={args.elements} degree={args.degree} "
        f"threads={args.threads} max_abs_error={max_abs_error:.6e} "
        f"rtol={RTOL:g} atol={ATOL:g}",
        flush=True,
    )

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
