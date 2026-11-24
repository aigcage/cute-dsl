"""CuTe layout algebra evaluated in a GPU kernel against CPU references.

Target: SM80+ with matching CuTe DSL/CUDA; device execution unverified.
Expected: GPU PASS layout algebra: compose, divide, coalesce, complement, products, inverse, swizzle
"""

def cpu_reference():
    compact = [i + 2*j for j in range(3) for i in range(2)]
    padded = [i + 4*j for j in range(3) for i in range(2)]
    assert compact == list(range(6))
    assert padded == [0, 1, 4, 5, 8, 9]
    composed = [2*(i+2*j) for j in range(3) for i in range(2)]
    assert composed == [2*k for k in range(6)]
    complement = [u+4*v for v in range(2) for u in range(2)]
    assert sorted(a+b for a in (0, 2) for b in complement) == list(range(8))
    pairs = []
    for br in range(2):
        for bc in range(2):
            for u in range(2):
                for v in range(3):
                    r, c = u+2*br, v+3*bc
                    offset = 6*u+v+12*br+3*bc
                    assert offset == r*6+c
                    pairs.append(offset)
    assert sorted(pairs) == list(range(24))
    blocked = lambda r, c: 5*(r%2)+(c%5)+10*(r//2)+30*(c//5)
    raked = lambda r, c: 5*(r//3)+(c//4)+10*(r%3)+30*(c%4)
    for mapping in (blocked, raked):
        assert sorted(mapping(r, c) for r in range(6) for c in range(20)) == list(range(120))
    assert [blocked(r, c) for r,c in [(0,0),(1,0),(0,1),(3,7)]] == [0,5,1,47]
    assert [raked(r, c) for r,c in [(0,0),(1,0),(0,1),(3,7)]] == [0,10,30,96]
    inverse = lambda y: y//3 + 2*(y%3)
    layout = lambda x: 3*(x%2) + x//2
    for k in range(6):
        assert inverse(layout(k)) == k
        assert layout(inverse(k)) == k
    swizzled = [8*r+(c^r) for r in range(8) for c in range(8)]
    assert sorted(swizzled) == list(range(64))
    assert 8*2+(5^2) == 23
    banks = [(8*r+(0^r)) % 32 for r in range(8)]
    assert len(set(banks)) == 8
    print("CPU REFERENCE PASS: coalesce, composition, complement, tiling, blocked/raked product, inverse, toy XOR swizzle")
    print("column0 banks:", banks)


import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def layout_kernel(source: cute.Tensor, out: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    compact = cute.make_layout((2, 3), stride=(1, 2))
    padded = cute.make_layout((2, 3), stride=(1, 4))
    lhs = cute.make_layout(12, stride=2)
    composed = cute.composition(lhs, compact)
    complement = cute.complement(cute.make_layout(2, stride=2), 8)
    divided = cute.zipped_divide(cute.make_layout((4, 6), stride=(6, 1)), (2, 3))
    block = cute.make_layout((2, 5), stride=(5, 1))
    repeat = cute.make_layout((3, 4), stride=(1, 3))
    blocked = cute.blocked_product(block, repeat)
    raked = cute.raked_product(block, repeat)
    row_major = cute.make_layout((2, 3), stride=(3, 1))
    inverse = cute.left_inverse(row_major)
    swizzled = cute.make_composed_layout(
        cute.make_swizzle(3, 0, 3), 0, cute.make_layout((8, 8), stride=(8, 1)))
    compact_coalesced = cute.coalesce(compact)
    padded_coalesced = cute.coalesce(padded)
    if tid < 6:
        coord = (tid % 2, tid // 2)
        out[tid] = source[compact(coord)]
        out[128 + tid] = source[padded(coord)]
        out[256 + tid] = source[composed(coord)]
        out[896 + tid] = source[inverse(row_major(coord))]
        out[1152 + tid] = source[compact_coalesced(tid)]
        out[1280 + tid] = source[padded_coalesced(coord)]
    if tid < 4:
        out[384 + tid] = source[complement(tid)]
    if tid < 24:
        inside, tile = tid % 6, tid // 6
        out[512 + tid] = source[divided(((inside // 3, inside % 3), (tile // 2, tile % 2)))]
    if tid < 120:
        r, c = tid // 20, tid % 20
        out[640 + tid] = source[blocked((r, c))]
        out[768 + tid] = source[raked((r, c))]
    if tid < 64:
        out[1024 + tid] = source[swizzled((tid // 8, tid % 8))]


@cute.jit
def launch(source: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
    layout_kernel(source, out).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


def main():
    cpu_reference()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU and matching CuTe DSL environment are required")
    source = torch.arange(128, device="cuda", dtype=torch.int32) * 3 + 7
    out = torch.full((11 * 128,), -1, device="cuda", dtype=torch.int32)
    views = [from_dlpack(x) for x in (source, out)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    result = out.cpu()
    refs = [
        [i + 2*j for j in range(3) for i in range(2)],
        [i + 4*j for j in range(3) for i in range(2)],
        [2*(i + 2*j) for j in range(3) for i in range(2)],
        [0, 1, 4, 5],
        [6*(i//3) + (i%3) + 12*(t//2) + 3*(t%2)
         for t in range(4) for i in range(6)],
        [5*(r%2) + c%5 + 10*(r//2) + 30*(c//5) for r in range(6) for c in range(20)],
        [5*(r//3) + c//4 + 10*(r%3) + 30*(c%4) for r in range(6) for c in range(20)],
        list(range(6)),
        [8*r + (c ^ r) for r in range(8) for c in range(8)],
        list(range(6)),
        [i + 4*j for j in range(3) for i in range(2)],
    ]
    for group, addresses in enumerate(refs):
        expected = torch.tensor([3 * x + 7 for x in addresses], dtype=torch.int32)
        torch.testing.assert_close(result[128*group:128*group+len(addresses)], expected, rtol=0, atol=0)
        assert (result[128*group+len(addresses):128*(group+1)] == -1).all()
    print("GPU PASS layout algebra: compose, divide, coalesce, complement, products, inverse, swizzle")


if __name__ == "__main__":
    main()
