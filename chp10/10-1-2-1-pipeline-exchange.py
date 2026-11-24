"""Two SMEM slots, five tasks, independent producer/consumer warps. CUDA pending."""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.struct
class SharedStorage:
    barriers: cute.struct.MemRange[cutlass.Int64, 4]
    values: cute.struct.MemRange[cutlass.Float32, 2]


@cute.kernel
def exchange_kernel(output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    storage = utils.SmemAllocator().allocate(SharedStorage)
    shared = storage.values.get_tensor(cute.make_layout(2))
    producer, consumer = pipeline.PipelineAsync.create(
        num_stages=2,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
        barrier_storage=storage.barriers.data_ptr(),
    ).make_participants()
    if tid == 0:
        for task in cutlass.range(5):
            empty = producer.acquire_and_advance()
            shared[empty.index] = cutlass.Float32(task + 1)
            empty.commit()
        producer.tail()
    if tid == 32:
        for task in cutlass.range(5):
            full = consumer.wait_and_advance()
            output[task] = 10 * shared[full.index]
            full.release()
    cute.arch.sync_threads()


@cute.jit
def launch(output: cute.Tensor, stream: cuda.CUstream):
    exchange_kernel(output).launch(
        grid=(1, 1, 1), block=(64, 1, 1),
        smem=SharedStorage.size_in_bytes(), stream=stream,
    )


def main():
    output = torch.empty(5, device="cuda", dtype=torch.float32)
    view = from_dlpack(output)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, view, stream)
    compiled(view, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, torch.arange(1, 6, device="cuda") * 10.0,
                               rtol=0, atol=0)
    print(output.cpu().tolist())


if __name__ == "__main__":
    main()
