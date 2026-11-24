"""CuTe TV layout on GPU, with CPU ownership and boundary reference.

Target: SM80+ with matching CuTe DSL/CUDA; device execution unverified.
Expected: GPU PASS 128-thread TV layout: 2048 positions; T37 V6 -> 357 -> 662
Nested small-layout and 19x133 tail checks remain CPU-only references.
"""
from itertools import product


def offset(coord, stride):
    if isinstance(coord, tuple):
        return sum(offset(c, s) for c, s in zip(coord, stride))
    return coord * stride


def tv_coord(thread, value):
    # 4x32 threads, each owns a 4x4 value tile; CTA tile is 16x128.
    tm, tn = divmod(thread, 32)
    vm, vn = divmod(value, 4)
    return 4 * tm + vm, 4 * tn + vn


def cpu_reference():
    shape, stride = (3, 4), (4, 1)
    addresses = [offset(c, stride) for c in product(range(3), range(4))]
    assert addresses == list(range(12))
    nested = [offset((i, (j, k)), (3, (1, 6)))
              for i, j, k in product(range(2), range(3), range(4))]
    assert sorted(nested) == list(range(24))
    owned = [tv_coord(t, v) for t in range(128) for v in range(16)]
    expected = set(product(range(16), range(128)))
    assert len(set(owned)) == 2048 and set(owned) == expected
    # Small TV layout: nested thread/value coordinates decode scalar IDs.
    for t in range(6):
        for v in range(4):
            tm, tn = divmod(t, 3)
            vm, vn = divmod(v, 2)
            m, n = 2 * tm + vm, 2 * tn + vn
            q = offset(((tn, tm), (vn, vm)), ((8, 2), (4, 1)))
            assert q == m + 4 * n
    assert offset(((1, 1), (1, 1)), ((8, 2), (4, 1))) == 15
    # Actual 16x128 TV: distinguish encoded T/V, logical index and storage.
    inverse_mn = {}
    for t in range(128):
        for v in range(16):
            tm, tn = divmod(t, 32)
            vm, vn = divmod(v, 4)
            m, n = tv_coord(t, v)
            q = offset(((tn, tm), (vn, vm)), ((64, 4), (16, 1)))
            encoded = offset(((vm, tm), (vn, tn)), ((512, 32), (128, 1)))
            assert q == m + 16 * n
            assert encoded == t + 128 * v
            assert q % 16 == m and q // 16 == n
            assert 128 * (q % 16) + q // 16 == 128 * m + n
            inverse_mn[encoded] = q
    assert sorted(inverse_mn) == list(range(2048))
    assert len(set(inverse_mn.values())) == 2048
    assert tv_coord(37, 6) == (5, 22)
    assert 37 + 128 * 6 == 805 and inverse_mn[805] == 357
    assert 128 * (357 % 16) + 357 // 16 == 662
    assert 532 + 2 + 128 == 662
    # Tile (16,128), last tile of an actual (19,133) matrix.
    valid = [(16 + m, 128 + n) for m, n in owned
             if 16 + m < 19 and 128 + n < 133]
    assert len(valid) == 15
    for t in (0, 1, 31, 32, 127):
        print(f"thread {t}: {[tv_coord(t, v) for v in range(16)]}")
    print("T37 V6: encoded=805, logical=357, storage=662")
    print("CPU REFERENCE PASS: addresses, nested layout, TV inverse, unique coverage, boundary coordinates")



import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def tv_kernel(source: cute.Tensor, values: cute.Tensor, coordinates: cute.Tensor,
              tv: cute.Layout):
    tid, _, _ = cute.arch.thread_idx()
    for v in cutlass.range_constexpr(16):
        q = tv((tid, v))
        row, col = q % 16, q // 16
        position = tid * 16 + v
        coordinates[position] = q
        values[position] = source[128 * row + col]


@cute.jit
def launch(source: cute.Tensor, values: cute.Tensor, coordinates: cute.Tensor,
           stream: cuda.CUstream):
    threads = cute.make_layout((4, 32), stride=(32, 1))
    per_thread = cute.make_layout((4, 4), stride=(4, 1))
    _, tv = cute.make_layout_tv(threads, per_thread)
    tv_kernel(source, values, coordinates, tv).launch(
        grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


def main():
    cpu_reference()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and matching CuTe DSL environment are required")
    source = torch.arange(2048, dtype=torch.int32, device="cuda")
    values, coords = torch.empty_like(source), torch.empty_like(source)
    views = [from_dlpack(x) for x in (source, values, coords)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    expected_coords, expected_values = [], []
    for tid in range(128):
        for v in range(16):
            row, col = tv_coord(tid, v)
            expected_coords.append(row + 16 * col)
            expected_values.append(128 * row + col)
    torch.testing.assert_close(coords.cpu(), torch.tensor(expected_coords, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(values.cpu(), torch.tensor(expected_values, dtype=torch.int32), rtol=0, atol=0)
    assert coords.cpu()[37 * 16 + 6].item() == 357
    assert values.cpu()[37 * 16 + 6].item() == 662
    print("GPU PASS 128-thread TV layout: 2048 positions; T37 V6 -> 357 -> 662")
    print("CPU reference additionally covers nested layouts, inverse ownership and 19x133 tails")


if __name__ == "__main__":
    main()
