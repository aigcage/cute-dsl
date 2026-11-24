"""CuTe layout-dependent GPU addition, checked against CPU address arithmetic.

Target: SM80+ with matching CuTe DSL/CUDA; device execution unverified.
Expected: three lines starting with `GPU PASS layout-add`, one for each layout pair.
"""


def matrix_view(data, stride):
    return [[data[r * stride[0] + c * stride[1]] for c in range(3)] for r in range(2)]


def cpu_reference():
    a, b = list(range(6)), [10, 20, 30, 40, 50, 60]
    cases = [
        ((3, 1), (3, 1), [[10, 21, 32], [43, 54, 65]]),
        ((3, 1), (1, 2), [[10, 31, 52], [23, 44, 65]]),
        ((1, 2), (1, 2), [[10, 32, 54], [21, 43, 65]]),
    ]
    for sa, sb, expected in cases:
        av, bv = matrix_view(a, sa), matrix_view(b, sb)
        out = [[av[i][j] + bv[i][j] for j in range(3)] for i in range(2)]
        assert out == expected
        print(sa, sb, out)
    print(
        "CPU REFERENCE PASS: identical backing storage, different layouts, different logical additions"
    )



import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def add_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    if tid < 6:
        r, c = tid // 3, tid % 3
        out[r, c] = a[r, c] + b[r, c]


@cute.jit
def launch(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor,
           a_column: cutlass.Constexpr[bool], b_column: cutlass.Constexpr[bool],
           stream: cuda.CUstream):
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
    ov = cute.make_tensor(out.iterator, lc)
    add_kernel(av, bv, ov).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def main():
    cpu_reference()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and matching CuTe DSL environment are required")
    a = torch.arange(6, device="cuda", dtype=torch.float32)
    b = torch.tensor([10, 20, 30, 40, 50, 60], device="cuda", dtype=torch.float32)
    out = torch.empty_like(a)
    av, bv, ov = [from_dlpack(x) for x in (a, b, out)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for a_col, b_col in [(False, False), (False, True), (True, True)]:
        compiled = cute.compile(launch, av, bv, ov, a_col, b_col, stream)
        compiled(av, bv, ov, stream)
        torch.cuda.synchronize()
        sa = (1, 2) if a_col else (3, 1)
        sb = (1, 2) if b_col else (3, 1)
        ar, br = matrix_view(list(range(6)), sa), matrix_view([10, 20, 30, 40, 50, 60], sb)
        expected = torch.tensor([[ar[i][j] + br[i][j] for j in range(3)]
                                 for i in range(2)], dtype=torch.float32)
        torch.testing.assert_close(out.reshape(2, 3).cpu(), expected, rtol=0, atol=0)
        print("GPU PASS layout-add", sa, sb, out.reshape(2, 3).cpu().tolist())


if __name__ == "__main__":
    main()
