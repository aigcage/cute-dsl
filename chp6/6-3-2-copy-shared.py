"""Reader: GMEM -> RMEM -> SMEM; writer: SMEM -> RMEM -> GMEM.

Contract: one contiguous 8x8 FP32 tile, 32 threads. CUDA execution unverified.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def shared_copy_kernel(source: cute.Tensor, output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    smem_layout = cute.make_layout((8, 8), stride=(1, 8))
    shared = utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, smem_layout, byte_alignment=16
    )
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=32
    )

    # All 32 threads first read the input using the reader plan.
    reader_threads = cute.make_layout((4, 8), stride=(8, 1))
    reader_values = cute.make_layout((2, 1), stride=(1, 2))
    reader_plan = cute.make_tiled_copy_tv(atom, reader_threads, reader_values)
    reader = reader_plan.get_slice(tid)
    global_source = reader.partition_S(source)
    shared_target = reader.partition_D(shared)
    reader_fragment = cute.make_fragment_like(global_source)
    print("[generation] reader source", global_source.shape, global_source.layout)
    print("[generation] reader target", shared_target.shape, shared_target.layout)
    print("[generation] reader fragment", reader_fragment.shape, reader_fragment.layout)
    cute.copy(atom, global_source, reader_fragment)
    cute.copy(atom, reader_fragment, shared_target)

    cute.arch.sync_threads()

    # The same 32 threads then write the output using the writer plan.
    writer_threads = cute.make_layout((8, 4), stride=(4, 1))
    writer_values = cute.make_layout((1, 2), stride=(2, 1))
    writer_plan = cute.make_tiled_copy_tv(atom, writer_threads, writer_values)
    writer = writer_plan.get_slice(tid)
    shared_source = writer.partition_S(shared)
    global_target = writer.partition_D(output)
    writer_fragment = cute.make_fragment_like(shared_source)
    print("[generation] writer source", shared_source.shape, shared_source.layout)
    print("[generation] writer target", global_target.shape, global_target.layout)
    print("[generation] writer fragment", writer_fragment.shape, writer_fragment.layout)
    cute.copy(atom, shared_source, writer_fragment)
    cute.copy(atom, writer_fragment, global_target)


@cute.jit
def launch_copy(source: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    shared_copy_kernel(source, output).launch(
        grid=(1, 1, 1), block=(32, 1, 1), smem=256, stream=stream
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    source = torch.arange(64, device="cuda", dtype=torch.float32).reshape(8, 8)
    output = torch.empty_like(source)
    views = [from_dlpack(t, assumed_align=16) for t in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch_copy, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source, rtol=0, atol=0)
    print(output.cpu().tolist())
    print("PASS shared-memory copy: reader -> sync -> writer")


if __name__ == "__main__":
    main()
