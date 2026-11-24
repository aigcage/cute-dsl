"""CPU reference invariants and a real GPU Swizzle<3,0,3> mapping check."""
import math


def check_general_swizzle():
    # Mathematical model of Swizzle<B, M, S>, including both shift directions.
    def apply(x, b, m, s):
        assert x >= 0 and b >= 0 and m >= 0 and abs(s) >= b
        mask = (1 << b) - 1
        source_begin = m + max(s, 0)
        target_begin = m - min(s, 0)
        source = (x >> source_begin) & mask
        return x ^ (source << target_begin)

    assert apply(26, 3, 0, 3) == 25
    assert apply(8218, 3, 0, 3) == 8217
    assert apply((1 << 40) + 26, 3, 0, 3) == (1 << 40) + 25
    assert apply(26, 3, 0, -3) == 10
    assert apply(128, 3, 4, 3) == 144
    values = list(range(4096)) + [8192, 8218, (1 << 40) + 26, (1 << 63) - 1]
    for b, m, s in [(3, 0, 3), (3, 0, -3), (3, 4, 3), (3, 4, -3),
                    (2, 1, 5), (2, 1, -5), (0, 4, 3)]:
        mask = (1 << b) - 1
        source_begin = m + max(s, 0)
        target_begin = m - min(s, 0)
        target_mask = mask << target_begin
        for x in values:
            mapped = apply(x, b, m, s)
            assert (mapped ^ x) & ~target_mask == 0
            source = (x >> source_begin) & mask
            target = (x >> target_begin) & mask
            assert (mapped >> source_begin) & mask == source
            assert (mapped >> target_begin) & mask == target ^ source
            assert apply(mapped, b, m, s) == x
    print("PASS general Swizzle: both shifts, large integers, unchanged bits and inverse")


def check_smem_layout_addresses():
    # Source-derived K16/SW32 and K64/SW128 layouts; no DSL execution.
    sw128 = lambda address: address ^ ((address & 0x380) >> 3)
    sw32 = lambda address: address ^ ((address & 0x80) >> 3)
    assert sw32(128) == 144
    assert sw128(128) == 144
    assert sw128(128 + 2 * 64) == 288
    for bk, stages, swizzle in [(16, 1, sw32), (64, 4, sw128)]:
        for row_count in (128, 256):
            stage_elements = row_count * bk
            stage_bytes = stage_elements * 2
            for base in (0, 128, 1024):
                previous = set()
                for slot in range(stages):
                    physical = set()
                    for row in range(row_count):
                        for k_block in range(bk // 16):
                            for k_inner in range(16):
                                element = bk * row + k_inner + 16 * k_block + stage_elements * slot
                                address = base + 2 * element
                                mapped = swizzle(address)
                                assert swizzle(mapped) == address
                                assert mapped & 0xF == address & 0xF
                                physical.add(mapped)
                    stage_begin = base + slot * stage_bytes
                    assert physical == set(range(stage_begin, stage_begin + stage_bytes, 2))
                    assert not previous.intersection(physical)
                    previous.update(physical)
                assert len(previous) == stages * stage_elements
    print("PASS FP16 K16/SW32 single-stage and K64/SW128 four-stage address coverage")


def main():
    check_general_swizzle()
    check_smem_layout_addresses()
    rows = [list(range(1 + 8 * r, 9 + 8 * r)) for r in range(8)]
    local = [rows[t // 4][t % 4] + rows[t // 4][t % 4 + 4] for t in range(32)]
    for offset in (1, 2):
        local = [local[t] + local[t ^ offset] for t in range(32)]
    assert all(local[t] == sum(rows[t // 4]) for t in range(32))
    assert local[::4] == [36, 100, 164, 228, 292, 356, 420, 484]
    wide_rows = [list(range(1 + 64 * r, 65 + 64 * r)) for r in range(8)]
    for row in wide_rows:
        lane_values = row[:]
        for offset in (1, 2, 4, 8, 16):
            lane_values = [lane_values[t] + lane_values[(t // 32) * 32 + ((t % 32) ^ offset)]
                           for t in range(64)]
        assert lane_values[0] + lane_values[32] == sum(row)
    # Swizzle<3,0,3>: low three bits XOR bits three through five.
    swizzle = lambda x: x ^ ((x & 0b111000) >> 3)
    addresses = [swizzle(8 * r + c) for r in range(8) for c in range(8)]
    assert sorted(addresses) == list(range(64))
    assert all(swizzle(swizzle(x)) == x for x in range(64))
    assert [swizzle(8 * r) % 32 for r in range(8)] == [0, 9, 18, 27, 4, 13, 22, 31]
    # Partial storage coverage and alias: inverse only on reachable offsets.
    padded = [6 * r + c for c in range(3) for r in range(2)]
    assert padded == [0, 6, 1, 7, 2, 8]
    assert len(set(padded)) == 6 and max(padded) + 1 == 9
    alias = [c for r in range(2) for c in range(3)]
    assert len(alias) == 6 and len(set(alias)) == 3
    for m, n in [(1, 1), (19, 133), (33, 257)]:
        visited = []
        for bm in range((m + 15) // 16):
            for bn in range((n + 127) // 128):
                for t in range(128):
                    for v in range(16):
                        r = bm * 16 + 4 * (t // 32) + v // 4
                        c = bn * 128 + 4 * (t % 32) + v % 4
                        if r < m and c < n:
                            visited.append((r, c))
        assert len(visited) == m * n and len(set(visited)) == m * n
    scores, values = [0, math.log(3), math.log(6)], [2, 6, 10]
    maximum, denominator, numerator = -math.inf, 0, 0
    states = []
    for lo, hi in [(0, 2), (2, 3)]:
        new = max(maximum, max(scores[lo:hi]))
        alpha = 0 if lo == 0 else math.exp(maximum - new)
        weights = [math.exp(x - new) for x in scores[lo:hi]]
        denominator = alpha * denominator + sum(weights)
        numerator = alpha * numerator + sum(w * v for w, v in zip(weights, values[lo:hi]))
        maximum = new
        states.append((maximum, alpha, denominator, numerator))
    assert abs(numerator / denominator - 8) < 1e-12
    composed = lambda r, c: 2 * (1 + 3 * r + c)
    assert [[composed(r, c) for c in range(3)] for r in range(2)] == [[2, 4, 6], [8, 10, 12]]
    alpha = math.exp(-9 * math.log(2))
    assert abs(alpha - 1 / 512) < 1e-15
    assert abs((alpha * 2 + 10) / (alpha + 1) - (2 + 5120) / 513) < 1e-12
    print("row sums:", local[::4])
    print("online states:", states)
    print("PASS lane groups, swizzle permutation, layout domains, unique tails and online states")


import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def swizzle_kernel(mapped: cute.Tensor, inverse: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    x = bid * 128 + tid
    y = x ^ ((x & 0b111000) >> 3)
    mapped[x] = y
    inverse[x] = y ^ ((y & 0b111000) >> 3)

@cute.jit
def launch(mapped: cute.Tensor, inverse: cute.Tensor, stream: cuda.CUstream):
    swizzle_kernel(mapped, inverse).launch(
        grid=(32, 1, 1), block=(128, 1, 1), stream=stream
    )

def run_gpu():

    if not torch.cuda.is_available():
        raise RuntimeError("A compatible CUDA GPU and CuTe DSL are required.")
    mapped = torch.empty(4096, device="cuda", dtype=torch.int32)
    inverse = torch.empty_like(mapped)
    views = [from_dlpack(t, assumed_align=16) for t in (mapped, inverse)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    expected = torch.tensor([x ^ ((x & 0b111000) >> 3) for x in range(4096)],
                            dtype=torch.int32)
    torch.testing.assert_close(mapped.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(inverse.cpu(), torch.arange(4096, dtype=torch.int32),
                               rtol=0, atol=0)
    print("PASS GPU: Swizzle<3,0,3> mapping and inverse for 4096 offsets")
    print("Other layout, lane and online-state cases above are CPU references")


if __name__ == "__main__":
    main()
    run_gpu()
