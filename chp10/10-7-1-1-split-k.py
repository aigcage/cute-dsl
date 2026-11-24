"""tcgen05 partial GEMMs followed by one DSL FP32 workspace reduction."""
import importlib.util
from pathlib import Path
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


def load_baseline():
    path = Path(__file__).parent / "support" / "10-7-1-1-split-k-gemm-fp32.py"
    spec = importlib.util.spec_from_file_location("teaching_gemm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cute.kernel
def combine_kernel(partials: cute.Tensor, old: cute.Tensor, output: cute.Tensor,
                   count: cutlass.Constexpr, alpha: cutlass.Float32,
                   beta: cutlass.Float32):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    i = bid * 128 + tid
    m, n = output.shape
    if i < m * n:
        row, col = i // n, i % n
        total = cutlass.Float32(0)
        for p in cutlass.range_constexpr(count):
            total += partials[p, row, col]
        output[row, col] = alpha * total + beta * old[row, col]


@cute.jit
def launch_combine(partials: cute.Tensor, old: cute.Tensor, output: cute.Tensor,
                   count: cutlass.Constexpr, alpha: cutlass.Float32,
                   beta: cutlass.Float32, stream: cuda.CUstream):
    combine_kernel(partials, old, output, count, alpha, beta).launch(
        grid=(cute.ceil_div(cute.size(output), 128), 1, 1),
        block=(128, 1, 1), stream=stream,
    )


def run_case(gemm, m, n, k, count, alpha=2.0, beta=0.5):
    if count <= 0 or min(m, n, k) <= 0 or m % 128 or n % 256 or k % (64 * count):
        raise ValueError("Use M%128=N%256=0 and K%(64*positive split_count)=0.")
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.25
    b = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.25
    old = torch.randn(m, n, device="cuda", dtype=torch.float32)
    partials = torch.full((count, m, n), float("nan"), device="cuda", dtype=torch.float32)
    output = torch.full_like(old, float("nan"))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    # The z grid coordinate selects a split; the output view is (M,N,P).
    first = [from_dlpack(t, assumed_align=32) for t in (a, b, partials.permute(1, 2, 0))]
    compiled = cute.compile(gemm.host_function, *first, count, stream)
    compiled(*first, stream)
    torch.cuda.synchronize()
    # Check every K slice before reduction: incorrect split ranges or missing
    # workspace tiles must not hide in the final combined output.
    split_k = k // count
    for p in range(count):
        begin, end = p * split_k, (p + 1) * split_k
        expected = a[:, begin:end].float() @ b[:, begin:end].float().T
        torch.testing.assert_close(partials[p], expected, rtol=1e-3, atol=1e-3)
    views = [from_dlpack(t) for t in (partials, old, output)]
    combine = cute.compile(launch_combine, *views, count, alpha, beta, stream)
    combine(*views, alpha, beta, stream)
    torch.cuda.synchronize()
    reference = alpha * (a.float() @ b.float().T) + beta * old
    torch.testing.assert_close(output, reference, rtol=1e-3, atol=1e-3)


def main():
    torch.manual_seed(23)
    run_case(load_baseline(), 128, 256, 512, 4)
    print("PASS four FP32 partials and one final epilogue")


if __name__ == "__main__":
    main()
