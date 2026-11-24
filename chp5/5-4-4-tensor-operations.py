"""Access, transpose and register-tile operations. CUDA execution unverified."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def inspect_kernel(matrix: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    if tx == 0:
        cute.printf("matrix[1, 2] = {}\n", matrix[1, 2])
        cute.printf("matrix[5] = {}\n", matrix[5])
        row = matrix[1, None]
        column = matrix[None, 2]
        cute.print_tensor(row)
        cute.print_tensor(column)
        tile = cute.local_tile(matrix, (2, 3), (1, 1))
        cute.print_tensor(tile)


@cute.kernel
def transpose_kernel(matrix: cute.Tensor, output: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    if tx < 24:
        r, c = tx // 6, tx % 6
        transposed = cute.make_tensor(
            matrix.iterator, cute.select(matrix.layout, mode=[1, 0])
        )
        output[c, r] = transposed[c, r]


@cute.kernel
def tile_affine_kernel(matrix: cute.Tensor, output: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    if tx < 4:
        block_coord = (tx // 2, tx % 2)
        source = cute.local_tile(matrix, (2, 3), block_coord)
        target = cute.local_tile(output, (2, 3), block_coord)
        fragment = cute.make_rmem_tensor(
            cute.make_layout((2, 3), stride=(3, 1)), cutlass.Float32
        )
        fragment.store(source.load())
        values = fragment.load()
        fragment.store(values * cutlass.Float32(2.0) + cutlass.Float32(1.0))
        target.store(fragment.load())


@cute.jit
def launch_operations(
    matrix: cute.Tensor,
    transposed: cute.Tensor,
    affine: cute.Tensor,
    stream: cuda.CUstream,
):
    inspect_kernel(matrix).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
    transpose_kernel(matrix, transposed).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )
    tile_affine_kernel(matrix, affine).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    matrix = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6)
    transposed = torch.empty((6, 4), device="cuda", dtype=torch.float32)
    affine = torch.empty_like(matrix)
    views = [from_dlpack(t) for t in (matrix, transposed, affine)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_operations, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(transposed, matrix.T.contiguous(), rtol=0, atol=0)
    torch.testing.assert_close(affine, matrix * 2 + 1, rtol=0, atol=0)
    print("transpose:", transposed.cpu().tolist())
    print("tile affine:", affine.cpu().tolist())
    print("PASS tensor operations")


if __name__ == "__main__":
    main()
