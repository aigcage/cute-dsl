"""Eight rows per warp, four lanes per row. CUDA execution pending."""
import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.jit
def sum_four_lanes(value):
    value = value + cute.arch.shuffle_sync_bfly(value, offset=1)
    value = value + cute.arch.shuffle_sync_bfly(value, offset=2)
    return value


@cute.kernel
def row_sum_kernel(matrix: cute.Tensor, output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    row, lane_in_row = tid // 4, tid % 4
    value = matrix[row, lane_in_row] + matrix[row, lane_in_row + 4]
    total = sum_four_lanes(value)
    if lane_in_row == 0:
        output[row] = total


@cute.jit
def launch(matrix: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    row_sum_kernel(matrix, output).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )


def main():
    matrix = torch.arange(1, 65, device="cuda", dtype=torch.float32).reshape(8, 8)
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
