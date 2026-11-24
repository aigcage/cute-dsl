"""One 64x64 FP32 TMA load, followed by ordinary SMEM -> GMEM stores.

Requires a TMA-capable GPU and matching DSL toolchain. CUDA execution unverified.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.struct
class SharedStorage:
    barrier: cute.struct.MemRange[cutlass.Int64, 1]
    data: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 4096], 128]


@cute.kernel
def tma_load_kernel(
    atom: cute.CopyAtom,
    tma_tensor: cute.Tensor,
    output: cute.Tensor,
    smem_layout: cute.Layout,
):
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.warp_idx()
    storage = utils.SmemAllocator().allocate(SharedStorage)
    barrier = storage.barrier.data_ptr()
    shared = storage.data.get_tensor(smem_layout)

    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(barrier, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()

    global_tile = cute.local_tile(tma_tensor, (64, 64), (0, 0))
    shared_view, global_view = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(shared, 0, 2),
        cute.group_modes(global_tile, 0, 2),
    )
    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_expect_tx(barrier, 16384)
        cute.copy(atom, global_view, shared_view, tma_bar_ptr=barrier)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(barrier)
    cute.arch.mbarrier_wait(barrier, 0)

    for v in cutlass.range_constexpr(32):
        linear = tid + 128 * v
        r, c = linear // 64, linear % 64
        output[r, c] = shared[r, c]


@cute.jit
def launch_tma(source: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    smem_layout = cute.make_layout((64, 64), stride=(64, 1))
    atom, tma_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), source, smem_layout, (64, 64)
    )
    tma_load_kernel(atom, tma_tensor, output, smem_layout).launch(
        grid=(1, 1, 1), block=(128, 1, 1),
        smem=SharedStorage.size_in_bytes(), stream=stream,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    source = torch.arange(4096, device="cuda", dtype=torch.float32).reshape(64, 64)
    output = torch.empty_like(source)
    views = [from_dlpack(t, assumed_align=16) for t in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_tma, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source, rtol=0, atol=0)
    print("PASS one-tile TMA load and ordinary SMEM -> GMEM stores")


if __name__ == "__main__":
    main()
