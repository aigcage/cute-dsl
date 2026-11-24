"""Transpose a fixed FP32 matrix with a static grid and two TMA stages."""

import torch
from cuda.bindings import driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack


ROWS, COLS = 128, 192
TILE_M, TILE_N = 64, 64
STAGES = 2
COMPUTE_THREADS = 128
GRID = (2, 1, 1)


@cute.struct
class SharedStorage:
    load_barriers: cute.struct.MemRange[cutlass.Int64, 2 * STAGES]
    a: cute.struct.Align[
        cute.struct.MemRange[cutlass.Float32, TILE_M * TILE_N * STAGES], 128
    ]
    b: cute.struct.Align[
        cute.struct.MemRange[cutlass.Float32, TILE_M * TILE_N * STAGES], 128
    ]


@cute.kernel
def grid_transpose_kernel(
    load_atom: cute.CopyAtom,
    load_tensor: cute.Tensor,
    store_atom: cute.CopyAtom,
    store_tensor: cute.Tensor,
    a_layout: cute.Layout,
    b_layout: cute.Layout,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_m, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    compute_sync = pipeline.NamedBarrier(barrier_id=1, num_threads=COMPUTE_THREADS)

    storage = utils.SmemAllocator().allocate(SharedStorage)
    shared_a = storage.a.get_tensor(a_layout)
    shared_b = storage.b.get_tensor(b_layout)
    load_pipe = pipeline.PipelineTmaAsync.create(
        barrier_storage=storage.load_barriers.data_ptr(),
        num_stages=STAGES,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        # Each consumer warp signals one arrival.
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
        tx_count=TILE_M * TILE_N * 4,
        cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
    )
    store_pipe = pipeline.PipelineTmaStore.create(
        num_stages=STAGES,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
    )

    all_input = cute.local_tile(load_tensor, (TILE_M, TILE_N), (None, None))
    all_output = cute.local_tile(store_tensor, (TILE_N, TILE_M), (None, None))
    s_in, g_in = cpasync.tma_partition(
        load_atom, 0, cute.make_layout(1),
        cute.group_modes(shared_a, 0, 2), cute.group_modes(all_input, 0, 2),
    )
    s_out, g_out = cpasync.tma_partition(
        store_atom, 0, cute.make_layout(1),
        cute.group_modes(shared_b, 0, 2), cute.group_modes(all_output, 0, 2),
    )

    if warp == 0:
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
        for tile_n in cutlass.range(COLS // TILE_N):
            load_pipe.producer_acquire(state)
            cute.copy(
                load_atom, g_in[None, tile_m, tile_n], s_in[None, state.index],
                tma_bar_ptr=load_pipe.producer_get_barrier(state),
            )
            state.advance()
        load_pipe.producer_tail(state)

    if warp > 0:
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
        compute_tid = tid - 32
        values_per_thread = TILE_M * TILE_N // COMPUTE_THREADS
        fragment = cute.make_rmem_tensor((values_per_thread,), cutlass.Float32)
        for tile_n in cutlass.range(COLS // TILE_N):
            slot = state.index
            load_pipe.consumer_wait(state)
            for v in cutlass.range_constexpr(values_per_thread):
                linear = compute_tid + COMPUTE_THREADS * v
                row, col = linear // TILE_N, linear % TILE_N
                fragment[v] = shared_a[row, col, slot]
            cute.arch.sync_warp()
            load_pipe.consumer_release(state)

            for v in cutlass.range_constexpr(values_per_thread):
                linear = compute_tid + COMPUTE_THREADS * v
                row, col = linear // TILE_N, linear % TILE_N
                shared_b[col, row, slot] = fragment[v]
            cute.arch.fence_proxy("async.shared", space="cta")
            compute_sync.arrive_and_wait()
            if warp == 1:
                cute.copy(store_atom, s_out[None, slot], g_out[None, tile_n, tile_m])
                store_pipe.producer_commit()
                store_pipe.producer_acquire()
            compute_sync.arrive_and_wait()
            state.advance()
        if warp == 1:
            store_pipe.producer_tail()
            cute.arch.cp_async_bulk_wait_group(0)
        compute_sync.arrive_and_wait()
    cute.arch.sync_threads()


@cute.jit
def launch_grid_transpose(source: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    a_layout = cute.make_layout(
        (TILE_M, TILE_N, STAGES), stride=(TILE_N, 1, TILE_M * TILE_N)
    )
    b_layout = cute.make_layout(
        (TILE_N, TILE_M, STAGES), stride=(TILE_M, 1, TILE_M * TILE_N)
    )
    a_one = cute.slice_(a_layout, (None, None, 0))
    b_one = cute.slice_(b_layout, (None, None, 0))
    load_atom, load_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), source, a_one, (TILE_M, TILE_N)
    )
    store_atom, store_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), output, b_one, (TILE_N, TILE_M)
    )
    grid_transpose_kernel(
        load_atom, load_tensor, store_atom, store_tensor, a_layout, b_layout
    ).launch(
        grid=GRID, block=(160, 1, 1), cluster=(1, 1, 1),
        smem=SharedStorage.size_in_bytes(), stream=stream,
    )


def main():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("This example requires SM90+ and a matching DSL toolchain.")
    source = torch.arange(ROWS * COLS, device="cuda", dtype=torch.float32).reshape(ROWS, COLS)
    output = torch.full((COLS, ROWS), float("nan"), device="cuda", dtype=torch.float32)
    source_view = from_dlpack(source, assumed_align=16)
    output_view = from_dlpack(output, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_grid_transpose, source_view, output_view, stream)
    compiled(source_view, output_view, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source.t(), rtol=0, atol=0)
    print(f"PASS shape={tuple(source.shape)} output={tuple(output.shape)} grid={GRID} "
          f"stages={STAGES} smem/CTA={SharedStorage.size_in_bytes()}")


if __name__ == "__main__":
    main()
