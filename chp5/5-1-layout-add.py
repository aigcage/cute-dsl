"""Same six backing elements, three logical addition results. CUDA unverified."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def add_matrix(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    if tid < 6:
        row, col = tid // 3, tid % 3
        c[row, col] = a[row, col] + b[row, col]


@cute.jit
def launch(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    a_column: cutlass.Constexpr[bool],
    b_column: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    if cutlass.const_expr(a_column):
        la = cute.make_layout((2, 3), stride=(1, 2))
    else:
        la = cute.make_layout((2, 3), stride=(3, 1))
    if cutlass.const_expr(b_column):
        lb = cute.make_layout((2, 3), stride=(1, 2))
    else:
        lb = cute.make_layout((2, 3), stride=(3, 1))
    lc = cute.make_layout((2, 3), stride=(3, 1))
    av = cute.make_tensor(a.iterator, la)
    bv = cute.make_tensor(b.iterator, lb)
    cv = cute.make_tensor(c.iterator, lc)
    add_matrix(av, bv, cv).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    a = torch.arange(6, device="cuda", dtype=torch.float32)
    b = torch.tensor([10, 20, 30, 40, 50, 60], device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    views = [from_dlpack(x) for x in (a, b, c)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cases = [
        (False, False, [[10, 21, 32], [43, 54, 65]]),
        (False, True, [[10, 31, 52], [23, 44, 65]]),
        (True, True, [[10, 32, 54], [21, 43, 65]]),
    ]
    for ac, bc, expected in cases:
        compiled = cute.compile(launch, *views, ac, bc, stream)
        # Constexpr flags specialize the program and are omitted from its runtime ABI.
        compiled(*views, stream)
        torch.cuda.synchronize()
        reference = torch.tensor(expected, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(c.reshape(2, 3), reference, rtol=0, atol=0)
        print("a_column", ac, "b_column", bc, "result", c.reshape(2, 3).cpu().tolist())


if __name__ == "__main__":
    main()
