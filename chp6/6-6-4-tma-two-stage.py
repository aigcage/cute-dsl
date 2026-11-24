"""Five 64x64 FP32 tiles through two SMEM slots and two TMA barriers.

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
    full_barriers: cute.struct.MemRange[cutlass.Int64, 2]
    data: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8192], 128]


@cute.kernel
def tma_two_stage_kernel(
    atom: cute.CopyAtom,
    tma_tensor: cute.Tensor,
    output: cute.Tensor,
    smem_layout: cute.Layout,
):
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.warp_idx()
    storage = utils.SmemAllocator().allocate(SharedStorage)
    barrier_base = storage.full_barriers.data_ptr()
    shared = storage.data.get_tensor(smem_layout)

    # One producer arrival per transfer; TMA completes the byte count.
    if warp == 0:
        with cute.arch.elect_one():
            for slot in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(barrier_base + slot, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()

    # GMEM retains five logical K tiles; SMEM retains two physical slots.
    global_tiles = cute.local_tile(tma_tensor, (64, 64), (0, None))
    shared_view, global_view = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(shared, 0, 2),
        cute.group_modes(global_tiles, 0, 2),
    )

    # Fill both initially empty slots with tile 0 and tile 1.
    if warp == 0:
        for initial_tile in cutlass.range_constexpr(2):
            barrier_for_this_slot = barrier_base + initial_tile
            with cute.arch.elect_one():
                cute.arch.mbarrier_expect_tx(barrier_for_this_slot, 16384)
            cute.copy(
                atom,
                global_view[(None, initial_tile)],
                shared_view[(None, initial_tile)],
                tma_bar_ptr=barrier_for_this_slot,
            )
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(barrier_for_this_slot)

    for logical_tile in cutlass.range(5):
        slot = logical_tile % 2
        phase = (logical_tile // 2) % 2
        barrier_for_this_slot = barrier_base + slot
        cute.arch.mbarrier_wait(barrier_for_this_slot, phase)

        # All 128 threads consume the tile: 32 FP32 elements per thread.
        for v in cutlass.range_constexpr(32):
            linear = tid + 128 * v
            row, col = linear // 64, linear % 64
            output[row, 64 * logical_tile + col] = shared[row, col, slot]

        # This CTA barrier releases the consumed slot for the next TMA load.
        cute.arch.sync_threads()
        next_tile = logical_tile + 2
        if next_tile < 5:
            if warp == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_expect_tx(barrier_for_this_slot, 16384)
                cute.copy(
                    atom,
                    global_view[(None, next_tile)],
                    shared_view[(None, slot)],
                    tma_bar_ptr=barrier_for_this_slot,
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(barrier_for_this_slot)


@cute.jit
def launch_tma_two_stage(
    source: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream
):
    smem_layout = cute.make_layout((64, 64, 2), stride=(64, 1, 4096))
    atom, tma_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), source, smem_layout, (64, 64)
    )
    tma_two_stage_kernel(atom, tma_tensor, output, smem_layout).launch(
        grid=(1, 1, 1), block=(128, 1, 1),
        smem=SharedStorage.size_in_bytes(), stream=stream,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    source = torch.arange(20480, device="cuda", dtype=torch.float32).reshape(64, 320)
    output = torch.full_like(source, float("nan"))
    views = [from_dlpack(t, assumed_align=16) for t in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_tma_two_stage, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source, rtol=0, atol=0)
    print("PASS two-stage TMA: shape=(64, 320), tiles=5, slots=2")


if __name__ == "__main__":
    main()
