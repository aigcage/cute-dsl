"""8x8 FP32 TMA load/store, optionally adding one between transfers.

Requires SM90+ and a matching CuTe DSL toolchain. CUDA execution unverified.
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
    data: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 64], 128]


@cute.kernel
def tma_roundtrip_kernel(
    load_atom: cute.CopyAtom,
    load_tensor: cute.Tensor,
    store_atom: cute.CopyAtom,
    store_tensor: cute.Tensor,
    smem_layout: cute.Layout,
    add_one: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    storage = utils.SmemAllocator().allocate(SharedStorage)
    barrier = storage.barrier.data_ptr()
    shared = storage.data.get_tensor(smem_layout)

    # The CTA contains one warp; one lane initializes the load barrier.
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(barrier, 1)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()

    input_tile = cute.local_tile(load_tensor, (8, 8), (0, 0))
    output_tile = cute.local_tile(store_tensor, (8, 8), (0, 0))
    shared_load, global_load = cpasync.tma_partition(
        load_atom, 0, cute.make_layout(1),
        cute.group_modes(shared, 0, 2),
        cute.group_modes(input_tile, 0, 2),
    )
    shared_store, global_store = cpasync.tma_partition(
        store_atom, 0, cute.make_layout(1),
        cute.group_modes(shared, 0, 2),
        cute.group_modes(output_tile, 0, 2),
    )

    # The warp calls TMA copy; the DSL selects the issuing lane.
    with cute.arch.elect_one():
        cute.arch.mbarrier_expect_tx(barrier, 256)
    cute.copy(load_atom, global_load, shared_load, tma_bar_ptr=barrier)
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive(barrier)
    cute.arch.mbarrier_wait(barrier, 0)

    if cutlass.const_expr(add_one):
        # Each lane computes two values: tid and tid + 32.
        for v in cutlass.range_constexpr(2):
            linear = tid + 32 * v
            r, c = linear // 8, linear % 8
            value = shared[r, c]
            shared[r, c] = value + 1.0
        # Publish this thread's ordinary SMEM writes to the async proxy.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

    # Every lane commits and waits on its own group, including the issuing lane.
    cute.copy(store_atom, shared_store, global_store)
    cute.arch.cp_async_bulk_commit_group()
    cute.arch.cp_async_bulk_wait_group(0)
    cute.arch.sync_threads()


@cute.jit
def launch_tma_roundtrip(
    source: cute.Tensor,
    output: cute.Tensor,
    add_one: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    smem_layout = cute.make_layout((8, 8), stride=(8, 1))
    load_atom, load_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), source, smem_layout, (8, 8)
    )
    store_atom, store_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), output, smem_layout, (8, 8)
    )
    tma_roundtrip_kernel(
        load_atom, load_tensor, store_atom, store_tensor, smem_layout, add_one
    ).launch(
        grid=(1, 1, 1), block=(32, 1, 1),
        smem=SharedStorage.size_in_bytes(), stream=stream,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU with TMA support is required.")
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        raise RuntimeError("This example requires SM90 or newer (TMA).")
    print(f"GPU: {torch.cuda.get_device_name()}, SM{major}{minor}")
    source = torch.arange(64, device="cuda", dtype=torch.float32).reshape(8, 8)
    output = torch.empty_like(source)
    views = [from_dlpack(t, assumed_align=16) for t in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for add_one in (False, True):
        compiled = cute.compile(launch_tma_roundtrip, *views, add_one, stream)
        # Constexpr arguments are fixed at compilation and omitted here.
        compiled(*views, stream)
        torch.cuda.synchronize()
        expected = source + 1.0 if add_one else source
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        print(f"PASS add_one={add_one}: first row = {output[0].cpu().tolist()}")


if __name__ == "__main__":
    main()
