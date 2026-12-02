"""One warp per query; scalar QK/PV expose online states. CUDA pending.

FP32 dense inputs; D=Dv=8; noncausal; positive Sk; 32-key chunks.
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.jit
def warp_sum(x):
    for shift in cutlass.range_constexpr(5):
        x += cute.arch.shuffle_sync_bfly(x, offset=1 << shift)
    return x


@cute.jit
def warp_max(x):
    for shift in cutlass.range_constexpr(5):
        x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=1 << shift))
    return x


@cute.kernel
def attention_kernel(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor,
                     output: cute.Tensor, lse: cute.Tensor):
    lane, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    maximum = cutlass.Float32(-float("inf"))
    denominator = cutlass.Float32(0)
    numerator = cute.make_rmem_tensor((8,), cutlass.Float32)
    numerator.fill(0)
    for block in cutlass.range(cute.ceil_div(k.shape[0], 32)):
        key = block * 32 + lane
        score = cutlass.Float32(-float("inf"))
        if key < k.shape[0]:
            score = cutlass.Float32(0)
            for d in cutlass.range_constexpr(8):
                score += q[row, d] * k[key, d]
            score *= cutlass.Float32(0.3535533905932738)
        new_maximum = cute.arch.fmax(maximum, warp_max(score))
        alpha = cutlass.Float32(0)
        if block > 0:
            alpha = cute.math.exp2((maximum - new_maximum) * 1.4426950408889634)
        weight = cute.math.exp2((score - new_maximum) * 1.4426950408889634)
        denominator = alpha * denominator + warp_sum(weight)
        for d in cutlass.range_constexpr(8):
            contribution = cutlass.Float32(0)
            if key < k.shape[0]:
                contribution = weight * v[key, d]
            numerator[d] = alpha * numerator[d] + warp_sum(contribution)
        maximum = new_maximum
    if lane == 0:
        for d in cutlass.range_constexpr(8):
            output[row, d] = numerator[d] / denominator
        lse[row] = maximum + cute.math.log(denominator)


@cute.jit
def launch(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor,
           output: cute.Tensor, lse: cute.Tensor, stream: cuda.CUstream):
    attention_kernel(q, k, v, output, lse).launch(
        grid=(q.shape[0], 1, 1), block=(32, 1, 1), stream=stream
    )


def main():
    torch.manual_seed(24)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for sq, sk in [(1, 1), (3, 32), (3, 33), (5, 67)]:
        q = torch.randn(sq, 8, device="cuda", dtype=torch.float32) * 0.25
        k = torch.randn(sk, 8, device="cuda", dtype=torch.float32) * 0.25
        v = torch.randn(sk, 8, device="cuda", dtype=torch.float32)
        output = torch.empty_like(q)
        lse = torch.empty(sq, device="cuda", dtype=torch.float32)
        views = [from_dlpack(t) for t in (q, k, v, output, lse)]
        compiled = cute.compile(launch, *views, stream)
        compiled(*views, stream)
        torch.cuda.synchronize()
        scores = q.double() @ k.double().T / (8 ** 0.5)
        ref = scores.softmax(dim=-1) @ v.double()
        torch.testing.assert_close(output.double(), ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(lse.double(), scores.logsumexp(-1), rtol=1e-4, atol=1e-5)
        print("PASS online attention", sq, sk)


if __name__ == "__main__":
    main()
