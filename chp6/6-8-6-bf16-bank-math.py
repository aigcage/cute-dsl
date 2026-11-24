"""BF16 shared-memory address reference and real GPU layout/value check.

Requests are specified explicitly. This checks address arithmetic, not emitted
GPU instructions, hardware request partitioning, or measured bank conflicts.
"""
from collections import defaultdict


def swizzle(x, b, m, s):
    assert x >= 0 and b >= 0 and m >= 0 and abs(s) >= b
    source = (x >> (m + max(s, 0))) & ((1 << b) - 1)
    return x ^ (source << (m - min(s, 0)))


def sw128(byte_address):
    return swizzle(byte_address, 3, 4, 3)


def bank_words(byte_addresses):
    """Distinct 4-byte words per bank in one explicitly specified read request.

    BF16 addresses within the same word count once: reads can broadcast a word.
    """
    words = defaultdict(set)
    for address in byte_addresses:
        word = address // 4
        words[word % 32].add(word)
    return words


def multiplicity(byte_addresses):
    return max((len(words) for words in bank_words(byte_addresses).values()), default=0)


def main():
    # The original 8x8 FP32 example is a permutation and its own inverse.
    toy = [swizzle(8 * r + c, 3, 0, 3) for r in range(8) for c in range(8)]
    assert sorted(toy) == list(range(64))
    assert all(swizzle(swizzle(x, 3, 0, 3), 3, 0, 3) == x for x in range(64))
    assert [swizzle(8 * r, 3, 0, 3) % 32 for r in range(8)] == [0, 9, 18, 27, 4, 13, 22, 31]

    # 32 lanes each read one consecutive BF16: two lanes share a 4-byte word.
    row = [2 * lane for lane in range(32)]
    assert len(bank_words(row)) == 16 and multiplicity(row) == 1

    # 32 lanes each read 16 bytes. Model four 8-lane, 128-byte requests.
    # Each lane's eight BF16 elements stay contiguous and 16-byte aligned.
    for begin in range(0, 32, 8):
        request = [16 * lane + 2 * j for lane in range(begin, begin + 8) for j in range(8)]
        assert len(bank_words(request)) == 32 and multiplicity(request) == 1

    # One scalar read instruction: lane r reads shared[r, c], for fixed c.
    for c in range(64):
        col64 = [2 * (64 * r + c) for r in range(32)]
        col66 = [2 * (66 * r + c) for r in range(32)]
        assert multiplicity(col64) == 32
        assert multiplicity(col66) == 1
        assert multiplicity([sw128(x) for x in col64]) == 4

    # An 8x64 BF16 swizzle period is 1024 bytes; a 16-byte chunk stays intact.
    for base in (0, 1024, 2048):
        physical = [sw128(base + 2 * e) for e in range(8 * 64)]
        assert sorted(physical) == list(range(base, base + 1024, 2))
        for e in range(8 * 64):
            byte_address = base + 2 * e
            assert sw128(sw128(byte_address)) == byte_address
            assert sw128(byte_address) & 15 == byte_address & 15
            # A BF16 element-offset calculation uses m=3, not byte m=4.
            assert sw128(byte_address) - base == 2 * swizzle(e, 3, 3, 3)
        for r in range(8):
            for chunk in range(8):
                for j in range(8):
                    expected = base + 128 * r + 16 * (chunk ^ r) + 2 * j
                    assert sw128(base + 128 * r + 16 * chunk + 2 * j) == expected
        for chunk in range(8):
            # One chosen 8-lane request: one 16-byte chunk from each row.
            original = [base + 128 * r + 16 * chunk + 2 * j for r in range(8) for j in range(8)]
            assert multiplicity(original) == 8
            assert multiplicity([sw128(x) for x in original]) == 1

    # Different aligned SMEM bases can carry different swizzle base offsets.
    assert (1024 // 128) % 8 == 0
    assert (1152 // 128) % 8 == 1
    assert sw128(1024 + 128) - 1024 == 144
    assert sw128(1152 + 128) - 1152 == 160
    assert sw128(1152) - 1152 == 16
    for r in range(8):
        for chunk in range(8):
            expected = 128 * r + 16 * (chunk ^ ((r + 1) % 8))
            assert sw128(1152 + 128 * r + 16 * chunk) - 1152 == expected

    print("PASS: FP32 toy bijection and inverse")
    print("PASS: BF16 contiguous scalar read: 1; each chosen 128-byte vector request: 1")
    print("PASS: BF16 32-lane scalar column, stride 64 / 66 / SW128: 32 / 1 / 4")
    print("PASS: 8-row 16-byte chunk request, plain / SW128: 8 / 1")
    print("PASS: SW128 bijection, intact chunks, byte/element units and base offsets")
    print("CPU model predicts conflicts; actual hardware conflict counts require profiling.")


import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def read_column(source: cute.Tensor, result: cute.Tensor,
                variant: cutlass.Constexpr, column: cutlass.Constexpr):
    lane, _, _ = cute.arch.thread_idx()
    shared = utils.SmemAllocator().allocate_tensor(
        cutlass.BFloat16, cute.make_layout(32 * 66), byte_alignment=128
    )
    for col in cutlass.range_constexpr(64):
        linear = lane * 64 + col
        physical = linear
        if cutlass.const_expr(variant == 1):
            physical = lane * 66 + col
        elif cutlass.const_expr(variant == 2):
            physical = linear ^ ((linear >> 3) & 0x38)
        shared[physical] = source[lane, col]
    cute.arch.sync_threads()
    linear = lane * 64 + column
    physical = linear
    if cutlass.const_expr(variant == 1):
        physical = lane * 66 + column
    elif cutlass.const_expr(variant == 2):
        physical = linear ^ ((linear >> 3) & 0x38)
    result[lane] = shared[physical]

@cute.jit
def launch(source: cute.Tensor, result: cute.Tensor,
           variant: cutlass.Constexpr, column: cutlass.Constexpr,
           stream: cuda.CUstream):
    read_column(source, result, variant, column).launch(
        grid=(1, 1, 1), block=(32, 1, 1), smem=32 * 66 * 2,
        stream=stream,
    )

def run_gpu():

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("BF16 shared-memory example requires an SM80+ CUDA GPU.")
    # Distinct normal BF16 bit patterns make misplaced elements observable.
    bits = torch.arange(2048, dtype=torch.int16, device="cuda") + 0x3C00
    source = bits.view(torch.bfloat16).reshape(32, 64)
    result = torch.empty(32, dtype=torch.bfloat16, device="cuda")
    source_view, result_view = [from_dlpack(t, assumed_align=16) for t in (source, result)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for variant in range(3):
        for column in (0, 1, 17, 63):
            compiled = cute.compile(launch, source_view, result_view, variant, column, stream)
            compiled(source_view, result_view, stream)
            torch.cuda.synchronize()
            torch.testing.assert_close(result, source[:, column], rtol=0, atol=0)
    print("PASS GPU: BF16 SMEM values for plain64, padded66, SW128 and four columns")
    print("Bank conflict multiplicities above are CPU predictions; hardware counts require profiling")


if __name__ == "__main__":
    main()
    run_gpu()
