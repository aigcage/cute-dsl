"""Multi-CTA FP32 TMA copy, including edge tiles. Requires SM90+."""
import argparse
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


class TmaGridCopy:
    def __init__(self, tile_m, tile_n, smem_limit):
        self.tile = (tile_m, tile_n)
        self.smem_limit = smem_limit

    @cute.jit
    def __call__(self, source: cute.Tensor, output: cute.Tensor,
                 stream: cuda.CUstream):
        bm, bn = self.tile
        layout = cute.make_layout(self.tile, stride=(bn, 1))
        self.tx_bytes = cute.size(self.tile) * source.element_type.width // 8
        dtype = source.element_type

        @cute.struct
        class SharedStorage:
            barrier: cute.struct.MemRange[cutlass.Int64, 1]
            data: cute.struct.Align[
                cute.struct.MemRange[dtype, cute.cosize(layout)], 128
            ]

        self.storage_type = SharedStorage
        self.smem_bytes = SharedStorage.size_in_bytes()
        # Storage size and the device limit are generation-time Python values.
        if cutlass.const_expr(self.smem_bytes > self.smem_limit):
            raise ValueError("The tile exceeds the per-CTA shared-memory limit.")
        load_atom, load_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), source, layout, self.tile
        )
        store_atom, store_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), output, layout, self.tile
        )
        self.grid = (cute.ceil_div(source.shape[0], bm),
                     cute.ceil_div(source.shape[1], bn), 1)
        self.kernel(load_atom, load_tensor, store_atom, store_tensor, layout).launch(
            grid=self.grid, block=(32, 1, 1), smem=self.smem_bytes, stream=stream
        )

    @cute.kernel
    def kernel(self, load_atom: cute.CopyAtom, load_tensor: cute.Tensor,
               store_atom: cute.CopyAtom, store_tensor: cute.Tensor,
               layout: cute.Layout):
        tile_m, tile_n, _ = cute.arch.block_idx()
        storage = utils.SmemAllocator().allocate(self.storage_type)
        barrier = storage.barrier.data_ptr()
        shared = storage.data.get_tensor(layout)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(barrier, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        g_in = cute.local_tile(load_tensor, self.tile, (tile_m, tile_n))
        g_out = cute.local_tile(store_tensor, self.tile, (tile_m, tile_n))
        s_in, g_in = cpasync.tma_partition(
            load_atom, 0, cute.make_layout(1),
            cute.group_modes(shared, 0, 2), cute.group_modes(g_in, 0, 2)
        )
        s_out, g_out = cpasync.tma_partition(
            store_atom, 0, cute.make_layout(1),
            cute.group_modes(shared, 0, 2), cute.group_modes(g_out, 0, 2)
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_expect_tx(barrier, self.tx_bytes)
        cute.copy(load_atom, g_in, s_in, tma_bar_ptr=barrier)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(barrier)
        cute.arch.mbarrier_wait(barrier, 0)
        cute.copy(store_atom, s_out, g_out)
        cute.arch.cp_async_bulk_commit_group()
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=260)
    parser.add_argument("--n", type=int, default=388)
    parser.add_argument("--tile-m", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--tile-n", type=int, choices=(32, 64, 128), default=64)
    args = parser.parse_args()
    if min(args.m, args.n) <= 0 or args.n % 4:
        raise ValueError("Use M > 0 and N > 0 with N divisible by 4 (FP32 row stride).")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("This example requires SM90+ and a matching DSL toolchain.")
    source = torch.randn((args.m, args.n), device="cuda", dtype=torch.float32)
    output = torch.full_like(source, float("nan"))
    error, device = cuda.cuDeviceGet(torch.cuda.current_device())
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(error)
    error, limit = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        device,
    )
    if error != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(error)
    op = TmaGridCopy(args.tile_m, args.tile_n, int(limit))
    views = [from_dlpack(t, assumed_align=16) for t in (source, output)]
    if args.m == 1:
        # Preserve the row mode for TMA: folding a static singleton produces
        # an unsuitable 1-D tensor-map tile in the DSL 4.6.1 lowering.
        views = [v.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
                 for v in views]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(op, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source, rtol=0, atol=0)
    grid = ((args.m + args.tile_m - 1) // args.tile_m,
            (args.n + args.tile_n - 1) // args.tile_n, 1)
    print(f"PASS shape={tuple(source.shape)} grid={grid} "
          f"tile={op.tile} smem/CTA={op.smem_bytes} tx/tile={op.tx_bytes}")


if __name__ == "__main__":
    main()
