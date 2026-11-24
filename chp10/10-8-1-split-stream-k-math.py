"""CuTe scalar Split-K/Stream-K work partition and reduction with CPU reference.

Target SM80+ with PyTorch CUDA and CuTe DSL 4.6.1. CUDA execution unverified.
"""


def boundaries(total, workers):
    return [(w * total // workers, (w + 1) * total // workers) for w in range(workers)]


def main():
    tiles, k, workers = 5, 7, 4
    a = [[t + q + 1 for q in range(k)] for t in range(tiles)]
    b = [q + 2 for q in range(k)]
    ref = [sum(x * y for x, y in zip(row, b)) for row in a]
    # Fixed Split-K: each output tile has three contributors.
    split = [
        sum(sum(a[t][q] * b[q] for q in range(lo, hi)) for lo, hi in boundaries(k, 3))
        for t in range(tiles)
    ]
    assert split == ref
    partials = [{} for _ in range(workers)]
    covered = []
    for w, (lo, hi) in enumerate(boundaries(tiles * k, workers)):
        work = []
        for u in range(lo, hi):
            t, q = divmod(u, k)
            partials[w][t] = partials[w].get(t, 0) + a[t][q] * b[q]
            covered.append(u)
            work.append((t, q))
        print("worker", w, "units", lo, hi, "work", work)
    out = [sum(p.get(t, 0) for p in partials) for t in range(tiles)]
    assert sorted(covered) == list(range(tiles * k))
    assert out == ref
    assert ref == [168, 203, 238, 273, 308]
    print("PASS: fixed Split-K and Stream-K reconstruct the same complete outputs")



# GPU validation uses the same numerical inputs and an independent CuTe kernel.
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

@cute.kernel
def partial_gpu(a: cute.Tensor, b: cute.Tensor, partials: cute.Tensor,
                stream_k: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    tiles = cute.size(a, mode=[0])
    k = cute.size(a, mode=[1])
    workers = cute.size(partials, mode=[0])
    if tid < workers * tiles:
        worker, tile = tid // tiles, tid % tiles
        acc = cutlass.Float32(0.0)
        if cutlass.const_expr(stream_k):
            total = tiles * k
            begin, end = worker * total // workers, (worker + 1) * total // workers
            for unit in cutlass.range(begin, end):
                if unit // k == tile:
                    q = unit % k
                    acc += a[tile, q] * b[q]
        else:
            begin, end = worker * k // workers, (worker + 1) * k // workers
            for q in cutlass.range(begin, end):
                acc += a[tile, q] * b[q]
        partials[worker, tile] = acc


@cute.kernel
def reduce_gpu(partials: cute.Tensor, output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    if tid < cute.size(output):
        acc = cutlass.Float32(0.0)
        for worker in cutlass.range(cute.size(partials, mode=[0])):
            acc += partials[worker, tid]
        output[tid] = acc


@cute.jit
def launch_gpu(a: cute.Tensor, b: cute.Tensor, partials: cute.Tensor,
               output: cute.Tensor, stream_k: cutlass.Constexpr, stream: cuda.CUstream):
    partial_gpu(a, b, partials, stream_k).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
    reduce_gpu(partials, output).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def gpu_check():
    if not torch.cuda.is_available():
        raise RuntimeError("This validation requires CUDA and a supported CuTe DSL GPU")
    tiles, k = 5, 7
    a = [[t + q + 1 for q in range(k)] for t in range(tiles)]
    b = [q + 2 for q in range(k)]
    reference = torch.tensor([sum(x * y for x, y in zip(row, b)) for row in a], dtype=torch.float32)
    ga = torch.tensor(a, dtype=torch.float32, device="cuda")
    gb = torch.tensor(b, dtype=torch.float32, device="cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for stream_k, workers in [(False, 3), (True, 4)]:
        expected_partials = [[0.0] * tiles for _ in range(workers)]
        if stream_k:
            for worker, (begin, end) in enumerate(boundaries(tiles * k, workers)):
                for unit in range(begin, end):
                    tile, q = divmod(unit, k)
                    expected_partials[worker][tile] += a[tile][q] * b[q]
        else:
            for worker, (begin, end) in enumerate(boundaries(k, workers)):
                for tile in range(tiles):
                    expected_partials[worker][tile] = sum(
                        a[tile][q] * b[q] for q in range(begin, end)
                    )
        partials = torch.empty((workers, tiles), dtype=torch.float32, device="cuda")
        out = torch.empty(tiles, dtype=torch.float32, device="cuda")
        views = [from_dlpack(x) for x in (ga, gb, partials, out)]
        program = cute.compile(launch_gpu, *views, stream_k, stream)
        program(*views, stream)
        torch.cuda.synchronize()
        # Split-K's Python sums are integers; the reference must match FP32
        # partials without disabling assert_close's dtype check.
        expected = torch.tensor(expected_partials, dtype=torch.float32)
        torch.testing.assert_close(partials.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=0)
        print("PASS GPU", "stream-k" if stream_k else "split-k", out.cpu().tolist())
    print("GPU scope: scalar worker ranges and reduction, not a persistent GPU scheduler")


if __name__ == "__main__":
    main()
    gpu_check()
