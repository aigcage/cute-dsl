"""CuTe tensor views and tiled GPU computation with CPU reference.

Target: SM80+ with matching CuTe DSL/CUDA; device execution unverified.
Expected: GPU PASS tensor views: tiled arithmetic, transpose, row/column and scalar indexing
"""


def cpu_reference():
    backing = list(range(24))

    def matrix(r, c):
        return backing[6 * r + c]

    def scalar(k):
        return matrix(k % 4, k // 4)

    assert matrix(1, 2) == 8
    assert scalar(5) == 7
    assert scalar(8) == 2
    assert [matrix(1, c) for c in range(6)] == [6, 7, 8, 9, 10, 11]
    assert [matrix(r, 2) for r in range(4)] == [2, 8, 14, 20]
    transpose = [matrix(r, c) for c in range(6) for r in range(4)]
    assert transpose == [0, 6, 12, 18, 1, 7, 13, 19, 2, 8, 14, 20,
                         3, 9, 15, 21, 4, 10, 16, 22, 5, 11, 17, 23]

    output = [None] * 24
    owners = [0] * 24
    for tid in range(4):
        br, bc = tid // 2, tid % 2
        fragment = [matrix(2 * br + u, 3 * bc + v)
                    for u in range(2) for v in range(3)]
        if tid == 3:
            assert fragment == [15, 16, 17, 21, 22, 23]
        result = [2 * x + 1 for x in fragment]
        for u in range(2):
            for v in range(3):
                addr = 6 * (2 * br + u) + 3 * bc + v
                output[addr] = result[3 * u + v]
                owners[addr] += 1
    assert owners == [1] * 24
    assert output == [2 * x + 1 for x in backing]
    print("CPU REFERENCE PASS: scalar coordinates, slices, transpose, register-tile arithmetic and unique writes")



import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def tensor_kernel(source: cute.Tensor, output: cute.Tensor,
                  transposed: cute.Tensor, slices: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    if tid < 4:
        br, bc = tid // 2, tid % 2
        for v in cutlass.range_constexpr(6):
            r, c = 2 * br + v // 3, 3 * bc + v % 3
            value = source[r, c]
            output[6 * r + c] = 2 * value + 1
            transposed[4 * c + r] = value
    if tid == 0:
        row = source[(1, None)]
        col = source[(None, 2)]
        for j in cutlass.range_constexpr(6):
            slices[j] = row[j]
        for i in cutlass.range_constexpr(4):
            slices[6 + i] = col[i]
        slices[10] = source[5]
        slices[11] = source[8]


@cute.jit
def launch(source: cute.Tensor, output: cute.Tensor, transposed: cute.Tensor,
           slices: cute.Tensor, stream: cuda.CUstream):
    matrix = cute.make_tensor(source.iterator, cute.make_layout((4, 6), stride=(6, 1)))
    tensor_kernel(matrix, output, transposed, slices).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def main():
    cpu_reference()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and matching CuTe DSL environment are required")
    source = torch.arange(24, device="cuda", dtype=torch.int32)
    output, transposed = torch.full_like(source, -1), torch.full_like(source, -1)
    slices = torch.empty(12, device="cuda", dtype=torch.int32)
    views = [from_dlpack(x) for x in (source, output, transposed, slices)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    data = torch.arange(24, dtype=torch.int32)
    torch.testing.assert_close(output.cpu(), 2 * data + 1, rtol=0, atol=0)
    torch.testing.assert_close(transposed.cpu(), data.reshape(4, 6).t().contiguous().view(-1), rtol=0, atol=0)
    expected_slices = torch.tensor([6, 7, 8, 9, 10, 11, 2, 8, 14, 20, 7, 2], dtype=torch.int32)
    torch.testing.assert_close(slices.cpu(), expected_slices, rtol=0, atol=0)
    print("GPU PASS tensor views: tiled arithmetic, transpose, row/column and scalar indexing")


if __name__ == "__main__":
    main()
