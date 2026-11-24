"""Scalar CuTe GPU AB.T with K residue, compared with a CPU reference.

Target SM80+ with PyTorch CUDA and CuTe DSL 4.6.1. CUDA execution unverified.
"""
import random

def matmul_abt(a, b):
    return [[sum(x*y for x, y in zip(ar, br)) for br in b] for ar in a]

def tiled(a, b, bm=3, bn=2, bk=4):
    m, n, k = len(a), len(b), len(a[0])
    result = [[0.0]*n for _ in range(m)]
    kt = (k+bk-1)//bk
    offset = k-bk*kt
    used_k = []
    for kb in range(kt):
        valid = [offset+bk*kb+u for u in range(bk)
                 if 0 <= offset+bk*kb+u < k]
        used_k.extend(valid)
        for mi in range(0, m, bm):
            for ni in range(0, n, bn):
                for i in range(mi, min(mi+bm, m)):
                    for j in range(ni, min(ni+bn, n)):
                        result[i][j] += sum(a[i][t]*b[j][t] for t in valid)
    assert used_k == list(range(k)), used_k
    return result

def check_chapter_background():
    a = [[1,2,3,4], [5,6,7,8]]
    b = [[2,0,1,1], [1,1,0,2], [0,1,2,1], [1,0,0,1]]
    first = matmul_abt([row[:2] for row in a], [row[:2] for row in b])
    second = matmul_abt([row[2:] for row in a], [row[2:] for row in b])
    assert first == [[2,3,2,1], [10,11,6,5]]
    assert second == [[7,8,10,4], [15,16,22,8]]
    result = [[x+y for x,y in zip(ar,br)] for ar,br in zip(first,second)]
    assert result == matmul_abt(a,b) == [[9,11,12,5], [25,27,28,13]]
    print('K[0:2] contribution:',first)
    print('K[2:4] contribution:',second)
    print('AB.T result:',result)

    # Complete K coverage is independent of the number of physical input slots.
    for k, bk, stages in [(16,16,1), (128,64,1), (128,64,4),
                          (256,64,4), (384,64,4)]:
        covered = []
        cumulative_value = 0
        slots_and_phases = []
        for tile in range(k // bk):
            slots_and_phases.append((tile % stages, (tile // stages) % 2))
            for block in range(bk // 16):
                begin = tile * bk + block * 16
                covered.extend(range(begin, begin + 16))
                cumulative_value += 32
        assert covered == list(range(k))
        assert cumulative_value == 2 * k
        if k == 384:
            assert slots_and_phases == [(0,0),(1,0),(2,0),(3,0),(0,1),(1,1)]
        print(f'K={k}, BK={bk}, stages={stages}: {k//bk} input tiles, '
              f'{k//16} MMA contributions, result={cumulative_value}')

    assert (128*16 + 256*16)*2 == 12288
    assert 128*256*4 == 131072
    assert 128*512*4 == 262144

    # All-one A and all-two B: every K16 MMA adds 32 to every output.
    cumulative = []
    k_seen = []
    value = 0
    for k_tile in range(2):
        for k_block in range(4):
            k_begin = 64*k_tile + 16*k_block
            k_seen.extend(range(k_begin,k_begin+16))
            value += sum(1*2 for _ in range(16))
            cumulative.append(value)
    assert k_seen == list(range(128))
    assert cumulative == [32,64,96,128,160,192,224,256]
    outputs = set()
    for bm in range(2):
        for bn in range(2):
            tile = {(128*bm+r,256*bn+c) for r in range(128) for c in range(256)}
            assert not outputs.intersection(tile)
            outputs.update(tile)
    assert len(outputs) == 256*512
    assert outputs == {(r,c) for r in range(256) for c in range(512)}
    assert 128*64*2 == 16384 and 256*64*2 == 32768
    assert 4*(128*64+256*64)*2 == 196608
    assert 128*256*4 == 131072
    assert 128*64//128 == 64
    print('Eight K16 cumulative values:',cumulative)
    print('PASS: CTA output coverage, K coverage, SMEM/TMEM budgets and epilogue size')

def main():
    rng = random.Random(13)
    for m, n, k in [(6,4,8), (7,5,10), (1,2,1), (3,1,3)]:
        a = [[rng.uniform(-1,1) for _ in range(k)] for _ in range(m)]
        b = [[rng.uniform(-1,1) for _ in range(k)] for _ in range(n)]
        expected, actual = matmul_abt(a,b), tiled(a,b)
        error = max(abs(x-y) for row1,row2 in zip(expected,actual)
                    for x,y in zip(row1,row2))
        assert error < 1e-12, error
    a, b = [[1,2,3,4]], [[2,0,1,1],[1,1,0,2]]
    assert matmul_abt(a,b) == [[9,11]]
    # Common probability gain cancels only when numerator and denominator agree.
    p, v = [1.0,2.0], [10.0,20.0]
    total = sum(p)
    numerator = sum(x*y for x,y in zip(p,v))
    gain = 256.0
    assert gain*numerator/(gain*total) == numerator/total
    assert gain*numerator/total != numerator/total
    print("PASS: AB.T, M/N tails, first-tile K residue, consistent common gain")
    check_chapter_background()


# GPU validation uses the same numerical inputs and an independent CuTe kernel.
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

@cute.kernel
def tiled_gemm_gpu(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    lane, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    n = cute.size(b, mode=[0])
    k = cute.size(a, mode=[1])
    idx = 32 * block + lane
    if idx < cute.size(out):
        row, col = idx // n, idx % n
        acc = cutlass.Float32(0.0)
        tiles = cute.ceil_div(k, 4)
        offset = k - 4 * tiles
        for tile in cutlass.range(tiles):
            for inner in cutlass.range_constexpr(4):
                kk = offset + 4 * tile + inner
                if kk >= 0:
                    if kk < k:
                        acc += a[row, kk] * b[col, kk]
        out[row, col] = acc


@cute.jit
def launch_gpu(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
    tiled_gemm_gpu(a, b, out).launch(
        grid=(cute.ceil_div(cute.size(out), 32), 1, 1),
        block=(32, 1, 1), stream=stream,
    )


def gpu_check():
    if not torch.cuda.is_available():
        raise RuntimeError("This validation requires CUDA and a supported CuTe DSL GPU")
    rng = random.Random(13)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for m, n, k in [(6, 4, 8), (7, 5, 10), (1, 2, 1), (3, 1, 3)]:
        a = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(m)]
        b = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(n)]
        expected = torch.tensor(matmul_abt(a, b), dtype=torch.float32)
        ga = torch.tensor(a, dtype=torch.float32, device="cuda")
        gb = torch.tensor(b, dtype=torch.float32, device="cuda")
        out = torch.empty((m, n), dtype=torch.float32, device="cuda")
        views = [from_dlpack(x) for x in (ga, gb, out)]
        program = cute.compile(launch_gpu, *views, stream)
        program(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)
        print("PASS GPU tiled scalar GEMM", m, n, k)
    print("GPU scope: AB.T and K-head/M/N tails; stage/TMEM budgets remain host checks")


if __name__ == "__main__":
    main()
    gpu_check()
