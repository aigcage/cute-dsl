"""Persistent, warp-specialized TMA transpose. Requires SM90+.

Uses CUTLASS StaticPersistentTileScheduler, PipelineTmaAsync and PipelineTmaStore.
The plain layouts expose synchronization and storage costs; they are not tuned.
"""
import argparse
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


def storage_bytes(tile_m, tile_n, stages):
    # Two Int64 load barriers per slot, followed by two aligned FP32 arrays.
    header = ((16 * stages + 127) // 128) * 128
    return header + 2 * tile_m * tile_n * 4 * stages


def choose_stages(tile_m, tile_n, budget, tiles_per_worker, requested=0):
    feasible = [s for s in range(1, 9)
                if storage_bytes(tile_m, tile_n, s) <= budget]
    if requested:
        if requested not in feasible:
            raise ValueError("Requested stages exceed the budget or supported range 1..8.")
        return requested
    if not feasible:
        raise ValueError("One stage pair exceeds the budget; reduce the tile or raise the budget.")
    # A capacity/work-count starting point; benchmark explicit stage counts next.
    return min(max(feasible), max(1, tiles_per_worker))


class PersistentTranspose:
    def __init__(self, tile_m, tile_n, stages, budget, workers):
        self.bm, self.bn = tile_m, tile_n
        self.stages, self.budget, self.workers = stages, budget, workers
        self.compute_threads = 128
        self.compute_sync = pipeline.NamedBarrier(barrier_id=1, num_threads=128)

    @cute.jit
    def __call__(self, source: cute.Tensor, output: cute.Tensor,
                 stream: cuda.CUstream):
        bm, bn, stages = self.bm, self.bn, self.stages
        # A: (row, col, slot); B: (col, row, slot).
        a_layout = cute.make_layout((bm, bn, stages), stride=(bn, 1, bm * bn))
        b_layout = cute.make_layout((bn, bm, stages), stride=(bm, 1, bm * bn))
        a_one = cute.slice_(a_layout, (None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, 0))
        self.tx_bytes = bm * bn * 4

        @cute.struct
        class SharedStorage:
            load_barriers: cute.struct.MemRange[cutlass.Int64, 2 * stages]
            a: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(a_layout)], 128
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(b_layout)], 128
            ]

        self.storage_type = SharedStorage
        self.smem_bytes = SharedStorage.size_in_bytes()
        # Keep budget rejection in Python rather than staging a device branch.
        if cutlass.const_expr(self.smem_bytes > self.budget):
            raise ValueError("Actual aligned SharedStorage exceeds the selected budget.")
        load_atom, load_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), source, a_one, (bm, bn)
        )
        store_atom, store_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), output, b_one, (bn, bm)
        )
        self.tile_counts = (cute.ceil_div(source.shape[0], bm),
                            cute.ceil_div(source.shape[1], bn), 1)
        params = utils.PersistentTileSchedulerParams(self.tile_counts, (1, 1, 1))
        self.grid = utils.StaticPersistentTileScheduler.get_grid_shape(params, self.workers)
        self.kernel(load_atom, load_tensor, store_atom, store_tensor,
                    a_layout, b_layout, params).launch(
            grid=self.grid, block=(160, 1, 1), cluster=(1, 1, 1),
            smem=self.smem_bytes, stream=stream,
        )

    @cute.kernel
    def kernel(self, load_atom: cute.CopyAtom, load_tensor: cute.Tensor,
               store_atom: cute.CopyAtom, store_tensor: cute.Tensor,
               a_layout: cute.Layout, b_layout: cute.Layout,
               params: utils.PersistentTileSchedulerParams):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        storage = utils.SmemAllocator().allocate(self.storage_type)
        shared_a = storage.a.get_tensor(a_layout)
        shared_b = storage.b.get_tensor(b_layout)
        load_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.load_barriers.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            # Default non-multicast mode signals once per consumer warp.
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            tx_count=self.tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        store_pipe = pipeline.PipelineTmaStore.create(
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        )
        all_input = cute.local_tile(load_tensor, (self.bm, self.bn), (None, None))
        all_output = cute.local_tile(store_tensor, (self.bn, self.bm), (None, None))
        s_in, g_in = cpasync.tma_partition(
            load_atom, 0, cute.make_layout(1),
            cute.group_modes(shared_a, 0, 2), cute.group_modes(all_input, 0, 2),
        )
        s_out, g_out = cpasync.tma_partition(
            store_atom, 0, cute.make_layout(1),
            cute.group_modes(shared_b, 0, 2), cute.group_modes(all_output, 0, 2),
        )

        if warp == 0:
            scheduler = utils.StaticPersistentTileScheduler.create(
                params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work = scheduler.initial_work_tile_info()
            state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.stages
            )
            while work.is_valid_tile:
                tile_m, tile_n, _ = work.tile_idx
                load_pipe.producer_acquire(state)
                cute.copy(load_atom, g_in[None, tile_m, tile_n],
                          s_in[None, state.index],
                          tma_bar_ptr=load_pipe.producer_get_barrier(state))
                state.advance()
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            load_pipe.producer_tail(state)

        if warp > 0:
            scheduler = utils.StaticPersistentTileScheduler.create(
                params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work = scheduler.initial_work_tile_info()
            state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.stages
            )
            compute_tid = tid - 32
            values_per_thread = self.bm * self.bn // self.compute_threads
            fragment = cute.make_rmem_tensor((values_per_thread,), cutlass.Float32)
            while work.is_valid_tile:
                tile_m, tile_n, _ = work.tile_idx
                slot = state.index
                load_pipe.consumer_wait(state)
                for v in cutlass.range_constexpr(values_per_thread):
                    linear = compute_tid + self.compute_threads * v
                    r, c = linear // self.bn, linear % self.bn
                    fragment[v] = shared_a[r, c, slot]
                cute.arch.sync_warp()
                load_pipe.consumer_release(state)

                # The prior iteration's store acquire has freed this output slot.
                for v in cutlass.range_constexpr(values_per_thread):
                    linear = compute_tid + self.compute_threads * v
                    r, c = linear // self.bn, linear % self.bn
                    shared_b[c, r, slot] = fragment[v]
                cute.arch.fence_proxy("async.shared", space="cta")
                self.compute_sync.arrive_and_wait()
                if warp == 1:
                    cute.copy(store_atom, s_out[None, slot],
                              g_out[None, tile_n, tile_m])
                    store_pipe.producer_commit()
                    store_pipe.producer_acquire()
                self.compute_sync.arrive_and_wait()
                state.advance()
                scheduler.advance_to_next_work()
                work = scheduler.get_current_work()
            if warp == 1:
                store_pipe.producer_tail()
                cute.arch.cp_async_bulk_wait_group(0)
            self.compute_sync.arrive_and_wait()
        cute.arch.sync_threads()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=260)
    parser.add_argument("--n", type=int, default=388)
    parser.add_argument("--tile-m", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--tile-n", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--stages", type=int, default=0, help="0: capacity-based initial choice")
    parser.add_argument("--budget-kib", type=int, default=96)
    parser.add_argument("--workers", type=int, default=0, help="0: cap at the device SM count")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if min(args.m, args.n) <= 0 or args.m % 4 or args.n % 4:
        raise ValueError("Use positive M and N divisible by 4 for both FP32 row strides.")
    if args.workers < 0 or args.budget_kib <= 0 or args.iters <= 0:
        raise ValueError("Use nonnegative workers and positive budget/iters.")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("This example requires SM90+ and a matching DSL toolchain.")
    source = torch.randn((args.m, args.n), device="cuda", dtype=torch.float32)
    output = torch.full((args.n, args.m), float("nan"), device="cuda", dtype=torch.float32)
    error, device = cuda.cuDeviceGet(torch.cuda.current_device())
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(error)
    error, limit = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        device,
    )
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(error)
    budget = min(args.budget_kib * 1024, int(limit))
    tiles = ((args.m + args.tile_m - 1) // args.tile_m
             * ((args.n + args.tile_n - 1) // args.tile_n))
    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    workers = min(tiles, args.workers or sm_count)
    stages = choose_stages(args.tile_m, args.tile_n, budget,
                           (tiles + workers - 1) // workers, args.stages)
    op = PersistentTranspose(args.tile_m, args.tile_n, stages, budget, workers)
    views = [from_dlpack(t, assumed_align=16) for t in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(op, *views, stream)
    for _ in range(3):
        source.normal_()
        output.fill_(float("nan"))
        compiled(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, source.t(), rtol=0, atol=0)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        compiled(*views, stream)
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / args.iters
    gb_s = 2 * source.numel() * source.element_size() / (ms * 1e6)
    print(f"PASS shape={tuple(source.shape)} tiles={op.tile_counts} grid={op.grid} "
          f"stages={stages} smem/CTA={op.smem_bytes} budget={budget}")
    print(f"Time={ms:.6f} ms, logical read+write bandwidth={gb_s:.3f} GB/s")


if __name__ == "__main__":
    main()
