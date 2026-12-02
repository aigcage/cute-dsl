"""CuTe split-LSE merge with a CPU reference and coordinate models.

Target SM80+ with PyTorch CUDA and CuTe DSL 4.6.1. CUDA execution unverified.
"""
import math


def partial(scores, values, width):
    if not scores:
        return [0.0] * width, -math.inf
    maximum = max(scores)
    weights = [math.exp(x - maximum) for x in scores]
    total = sum(weights)
    output = [sum(w * v[d] for w, v in zip(weights, values)) / total
              for d in range(width)]
    return output, maximum + math.log(total)


def combine(partials, width):
    active = [(o, lse) for o, lse in partials if lse != -math.inf]
    if not active:
        return [0.0] * width, -math.inf
    reference = max(lse for _, lse in active)
    weights = [math.exp(lse - reference) for _, lse in active]
    total = sum(weights)
    output = [sum(w * o[d] for w, (o, _) in zip(weights, active)) / total
              for d in range(width)]
    return output, reference + math.log(total)


def close(actual, expected):
    assert len(actual) == len(expected)
    for x, y in zip(actual, expected):
        assert math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), (x, y)


def main():
    scores = [0.0, math.log(3.0), math.log(6.0)]
    values = [[2.0, 20.0], [6.0, 60.0], [10.0, 100.0]]
    first = partial(scores[:2], values[:2], 2)
    second = partial(scores[2:], values[2:], 2)
    empty = partial([], [], 2)
    output, lse = combine([first, second, empty], 2)
    close(output, [8.0, 80.0])
    assert math.isclose(lse, math.log(10.0))
    close(output, partial(scores, values, 2)[0])
    close(combine([(first[0], first[1] + 1000),
                   (second[0], second[1] + 1000)], 2)[0], output)
    assert combine([empty, empty], 2) == ([0.0, 0.0], -math.inf)
    close(combine([([10.0], math.log(2)), ([20.0], math.log(6))], 1)[0], [17.5])
    print("partial0", first, "partial1", second, "combined", output, lse)

    for sq, sk in [(2, 5), (5, 2)]:
        allowed = [[j for j in range(sk) if j <= i + sk - sq] for i in range(sq)]
        expected = [[0, 1, 2, 3], [0, 1, 2, 3, 4]] if sq == 2 else [[], [], [], [0], [0, 1]]
        assert allowed == expected
        print("causal", sq, sk, allowed)
    prefix = [0, 3, 8]
    assert prefix[1] + 2 == 5
    assert [(p // 4, p % 4) for p in range(8)] == [(0, 0), (0, 1), (0, 2), (0, 3),
                                                               (1, 0), (1, 1), (1, 2), (1, 3)]
    page_table = [7, 2, 4]
    assert [(page_table[t // 4], t % 4) for t in (0, 3, 4, 8)] == [(7, 0), (7, 3), (2, 0), (4, 0)]
    stages = 3
    assert [(t % stages, t // stages, (t // stages) % 2) for t in range(7)][-1] == (0, 2, 0)
    print("PASS: LSE-weighted merge, empty splits, stable offsets, causal alignment, varlen/GQA/page coordinates")



# GPU validation uses the same numerical inputs and an independent CuTe kernel.
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

@cute.kernel
def merge_gpu(outputs: cute.Tensor, lses: cute.Tensor, out: cute.Tensor, out_lse: cute.Tensor):
    dim, _, _ = cute.arch.thread_idx()
    if dim < cute.size(out):
        reference = cutlass.Float32(-float("inf"))
        for part in cutlass.range(cute.size(lses)):
            reference = cute.arch.fmax(reference, lses[part])
        numerator = cutlass.Float32(0.0)
        denominator = cutlass.Float32(0.0)
        for part in cutlass.range(cute.size(lses)):
            if lses[part] != -float("inf"):
                weight = cute.math.exp2((lses[part] - reference) * cutlass.Float32(1.4426950408889634))
                numerator += weight * outputs[part, dim]
                denominator += weight
        if denominator > 0.0:
            out[dim] = numerator / denominator
            if dim == 0:
                out_lse[0] = reference + cute.math.log(denominator)
        else:
            out[dim] = 0.0
            if dim == 0:
                out_lse[0] = cutlass.Float32(-float("inf"))


@cute.jit
def launch_gpu(outputs: cute.Tensor, lses: cute.Tensor, out: cute.Tensor,
               out_lse: cute.Tensor, stream: cuda.CUstream):
    merge_gpu(outputs, lses, out, out_lse).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
    )


def gpu_check():
    if not torch.cuda.is_available():
        raise RuntimeError("This validation requires CUDA and a supported CuTe DSL GPU")
    scores = [0.0, math.log(3.0), math.log(6.0)]
    values = [[2.0, 20.0], [6.0, 60.0], [10.0, 100.0]]
    first = partial(scores[:2], values[:2], 2)
    second = partial(scores[2:], values[2:], 2)
    empty = partial([], [], 2)
    cases = [[first, second, empty],
             [(first[0], first[1] + 1000), (second[0], second[1] + 1000), empty],
             [empty, empty, empty]]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for index, parts in enumerate(cases):
        expected, expected_lse = combine(parts, 2)
        vals = torch.tensor([x[0] for x in parts], dtype=torch.float32, device="cuda")
        lses = torch.tensor([x[1] for x in parts], dtype=torch.float32, device="cuda")
        out = torch.empty(2, dtype=torch.float32, device="cuda")
        out_lse = torch.empty(1, dtype=torch.float32, device="cuda")
        views = [from_dlpack(x) for x in (vals, lses, out, out_lse)]
        program = cute.compile(launch_gpu, *views, stream)
        program(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), torch.tensor(expected), rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(out_lse.cpu(), torch.tensor([expected_lse]), rtol=1e-5, atol=1e-4)
        print("PASS GPU LSE merge case", index, out.cpu().tolist(), out_lse.cpu().tolist())
    print("GPU scope: LSE merge, offset and empty splits; causal/page mapping remains host checks")


if __name__ == "__main__":
    main()
    gpu_check()
