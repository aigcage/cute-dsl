"""CuTe online FP32 attention forward with a CPU float64 reference.

Target SM80+ with PyTorch CUDA and CuTe DSL 4.6.1. CUDA execution unverified.
"""
import math
import random


def transpose(a):
    return [list(x) for x in zip(*a)]


def mm(a, b):
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def close(a, b, tol=1e-10):
    err = max(abs(x-y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))
    assert err < tol, err
    return err


def dense(q, k, v):
    scale = len(q[0]) ** -0.5
    s = mm(q, transpose(k))
    p = []
    for row in s:
        row = [x * scale for x in row]
        mx = max(row)
        w = [math.exp(x - mx) for x in row]
        p.append([x / sum(w) for x in w])
    return mm(p, v), p


def streaming(q, k, v, tile=3, slack=0.0, demeaning=False, trace=False):
    output = []
    scale = len(q[0]) ** -0.5
    for qi, query in enumerate(q):
        reference, total = -math.inf, 0.0
        numerator = [0.0] * len(v[0])
        for start in range(0, len(k), tile):
            kb, vb = k[start:start+tile], v[start:start+tile]
            scores = [sum(x*y for x, y in zip(query, key)) * scale for key in kb]
            candidate = max(reference, max(scores))
            new_reference = candidate if reference == -math.inf or candidate-reference > slack else reference
            alpha = 0.0 if reference == -math.inf else math.exp(reference-new_reference)
            weights = [math.exp(x-new_reference) for x in scores]
            row_sum = sum(weights)
            if demeaning:
                mean = [sum(col)/len(vb) for col in zip(*vb)]
                residual = [[x-m for x, m in zip(row, mean)] for row in vb]
                term = [sum(w*row[d] for w, row in zip(weights, residual)) + row_sum*mean[d]
                        for d in range(len(mean))]
            else:
                term = [sum(w*row[d] for w, row in zip(weights, vb))
                        for d in range(len(v[0]))]
            numerator = [alpha*a+b for a, b in zip(numerator, term)]
            total = alpha*total + row_sum
            reference = new_reference
            if trace and qi == 0:
                print("tile", start//tile, "reference", round(reference, 6),
                      "alpha", round(alpha, 6), "normalizer", round(total, 6))
        output.append([a/total for a in numerator])
    return output


def backward(q, k, v, do):
    o, p = dense(q, k, v)
    dp = mm(do, transpose(v))
    delta = [sum(x*y for x, y in zip(a, b)) for a, b in zip(do, o)]
    ds = [[pk*(dpk-d) for pk, dpk in zip(pr, dpr)] for pr, dpr, d in zip(p, dp, delta)]
    scale = len(q[0]) ** -0.5
    dq = [[x*scale for x in row] for row in mm(ds, k)]
    dk = [[x*scale for x in row] for row in mm(transpose(ds), q)]
    return dq, dk, mm(transpose(p), do)


def loss(q, k, v, do):
    o, _ = dense(q, k, v)
    return sum(x*y for a, b in zip(o, do) for x, y in zip(a, b))


def main():
    rng = random.Random(7)
    def matrix(m, n):
        return [[rng.uniform(-2, 2) for _ in range(n)] for _ in range(m)]
    q, k, v = matrix(4, 3), matrix(7, 3), matrix(7, 2)
    ref, _ = dense(q, k, v)
    for tile in (1, 2, 3, 7):
        for slack in (0.0, 8*math.log(2)):
            close(ref, streaming(q, k, v, tile, slack))
            close(ref, streaming(q, k, v, tile, slack, demeaning=True))
    perm = [6, 0, 4, 2, 1, 5, 3]
    close(ref, dense(q, [k[i] for i in perm], [v[i] for i in perm])[0])
    do = matrix(4, 2)
    dq, dk, dv = backward(q, k, v, do)
    eps = 1e-5
    max_err = 0.0
    for values, grad in ((q, dq), (k, dk), (v, dv)):
        for i, row in enumerate(values):
            for j, old in enumerate(row):
                values[i][j] = old + eps
                hi = loss(q, k, v, do)
                values[i][j] = old - eps
                lo = loss(q, k, v, do)
                values[i][j] = old
                max_err = max(max_err, abs((hi-lo)/(2*eps)-grad[i][j]))
    assert max_err < 1e-7, max_err
    streaming(q, k, v, trace=True)
    print("PASS: tiling, conditional rescaling, mean restoration, permutation; gradient error", max_err)



# GPU validation uses the same numerical inputs and an independent CuTe kernel.
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

@cute.kernel
def online_gpu(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    dv = cute.size(v, mode=[1])
    if tid < cute.size(output):
        row, dim = tid // dv, tid % dv
        reference = cutlass.Float32(-float("inf"))
        total = cutlass.Float32(0.0)
        numerator = cutlass.Float32(0.0)
        for key in cutlass.range(cute.size(k, mode=[0])):
            score = cutlass.Float32(0.0)
            for axis in cutlass.range(cute.size(q, mode=[1])):
                score += q[row, axis] * k[key, axis]
            score *= cutlass.Float32(0.5773502691896258)
            new_reference = cute.arch.fmax(reference, score)
            alpha = cute.math.exp2((reference - new_reference) * cutlass.Float32(1.4426950408889634))
            weight = cute.math.exp2((score - new_reference) * cutlass.Float32(1.4426950408889634))
            numerator = alpha * numerator + weight * v[key, dim]
            total = alpha * total + weight
            reference = new_reference
        output[row, dim] = numerator / total


@cute.jit
def launch_gpu(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor,
               output: cute.Tensor, stream: cuda.CUstream):
    online_gpu(q, k, v, output).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def gpu_check():
    if not torch.cuda.is_available():
        raise RuntimeError("This validation requires CUDA and a supported CuTe DSL GPU")
    rng = random.Random(7)
    def matrix(m, n):
        return [[rng.uniform(-2, 2) for _ in range(n)] for _ in range(m)]
    q, k, v = matrix(4, 3), matrix(7, 3), matrix(7, 2)
    reference = torch.tensor(dense(q, k, v)[0], dtype=torch.float32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for order in [list(range(7)), [6, 0, 4, 2, 1, 5, 3]]:
        inputs = [torch.tensor(x, dtype=torch.float32, device="cuda") for x in
                  (q, [k[i] for i in order], [v[i] for i in order])]
        out = torch.empty((4, 2), dtype=torch.float32, device="cuda")
        views = [from_dlpack(x) for x in (*inputs, out)]
        program = cute.compile(launch_gpu, *views, stream)
        program(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), reference, rtol=1e-5, atol=1e-5)
        print("PASS GPU online attention", "original" if order[0] == 0 else "permuted")
    print("GPU scope: online FP32 forward and permutation; slack/mean/backward remain host checks")


if __name__ == "__main__":
    main()
    gpu_check()
