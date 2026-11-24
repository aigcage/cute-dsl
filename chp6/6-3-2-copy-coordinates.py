"""Reader/writer coordinate reference and a real 8x8 shared-memory GPU copy."""


def main():
    source = list(range(64))
    shared = [None] * 64
    reader_owners = [None] * 64
    for reader_tid in range(32):
        tm, tn = divmod(reader_tid, 8)
        for value in range(2):
            r, c = 2 * tm + value, tn
            addr = r + 8 * c
            assert reader_owners[addr] is None
            shared[addr] = source[8 * r + c]
            reader_owners[addr] = (reader_tid, value)
    assert shared == [source[8 * r + c] for c in range(8) for r in range(8)]
    output = [None] * 64
    writer_owners = [None] * 64
    exchanged = 0
    for writer_tid in range(32):
        tm, tn = divmod(writer_tid, 4)
        for value in range(2):
            r, c = tm, 2 * tn + value
            assert output[8 * r + c] is None
            output[8 * r + c] = shared[r + 8 * c]
            writer_owners[8 * r + c] = (writer_tid, value)
            exchanged += reader_owners[r + 8 * c][0] != writer_tid
    assert output == source
    assert exchanged == 56
    assert reader_owners[17] == (2, 1) and shared[17] == 10
    assert writer_owners[10] == (5, 0) and output[10] == 10
    print("value 10: GMEM[10] --reader T2/V1--> SMEM[17] "
          "--writer T5/V0--> output GMEM[10]")
    print("PASS: reader/writer each cover 64 elements once; "
          "elements handed to a different thread:", exchanged)

    # The vec2 writer changes output operation width while keeping ownership.
    vec2_output = [None] * 64
    vec2_stores = 0
    for writer_tid in range(32):
        r, c = writer_tid // 4, 2 * (writer_tid % 4)
        src0, src1 = r + 8 * c, r + 8 * (c + 1)
        dst0, dst1 = 8 * r + c, 8 * r + c + 1
        assert src1 - src0 == 8 and dst1 - dst0 == 1
        assert (4 * dst0) % 8 == 0
        assert vec2_output[dst0] is None and vec2_output[dst1] is None
        vec2_output[dst0:dst1 + 1] = [shared[src0], shared[src1]]
        vec2_stores += 1
    assert vec2_stores == 32 and vec2_output == source
    print("PASS: 32 aligned vec2 stores cover all 64 FP32 output elements")


# GPU coverage: actual per-thread shared-memory reader/writer hand-off.
# The CPU model above separately proves the 32 vec2 address groups.
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def transfer(src: cute.Tensor, dst: cute.Tensor,
             readers: cute.Tensor, writers: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    shared = utils.SmemAllocator().allocate_tensor(
        cutlass.Int32, cute.make_layout(64), byte_alignment=16
    )
    for v in cutlass.range_constexpr(2):
        row, col = 2 * (tid // 8) + v, tid % 8
        offset = row + 8 * col
        shared[offset] = src[8 * row + col]
        readers[offset] = tid
    cute.arch.sync_threads()
    for v in cutlass.range_constexpr(2):
        row, col = tid // 4, 2 * (tid % 4) + v
        index = 8 * row + col
        dst[index] = shared[row + 8 * col]
        writers[index] = tid

@cute.jit
def launch(src: cute.Tensor, dst: cute.Tensor, readers: cute.Tensor,
           writers: cute.Tensor, stream: cuda.CUstream):
    transfer(src, dst, readers, writers).launch(
        grid=(1, 1, 1), block=(32, 1, 1), smem=256, stream=stream
    )

def run_gpu():

    if not torch.cuda.is_available():
        raise RuntimeError("A compatible CUDA GPU and CuTe DSL are required.")
    source = torch.arange(64, dtype=torch.int32, device="cuda")
    result, readers, writers = [torch.empty_like(source) for _ in range(3)]
    views = [from_dlpack(t, assumed_align=16) for t in (source, result, readers, writers)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, source, rtol=0, atol=0)
    reader_cpu, writer_cpu = readers.cpu().tolist(), writers.cpu().tolist()
    expected_readers = [None] * 64
    expected_writers = [None] * 64
    for tid in range(32):
        for v in range(2):
            expected_readers[2 * (tid // 8) + v + 8 * (tid % 8)] = tid
            expected_writers[8 * (tid // 4) + 2 * (tid % 4) + v] = tid
    assert reader_cpu == expected_readers and writer_cpu == expected_writers
    assert reader_cpu[17] == 2 and writer_cpu[10] == 5
    exchanged = sum(reader_cpu[r + 8 * c] != writer_cpu[8 * r + c]
                    for r in range(8) for c in range(8))
    assert exchanged == 56
    print("PASS GPU: SMEM copy, reader/writer ownership and 56 hand-offs")
    print("vec2 alignment/ownership is separately checked by the CPU reference")


if __name__ == "__main__":
    main()
    run_gpu()
