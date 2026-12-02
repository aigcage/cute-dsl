"""FA4 public entrypoint check; CUDA runtime validation is deferred to the reader."""
import torch
from flash_attn.cute import flash_attn_func


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Linux with CUDA and a supported NVIDIA GPU is required.")
    torch.manual_seed(7)
    print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
    print("torch", torch.__version__, "CUDA", torch.version.cuda)
    for dtype in (torch.float16, torch.bfloat16):
        for causal in (False, True):
            # equal-length dense MHA, no varlen, GQA, FP8, paging or custom modifications
            q, k, v = [torch.randn(1, 257, 2, 128, device="cuda", dtype=dtype)
                       .requires_grad_() for _ in range(3)]
            result = flash_attn_func(q, k, v, causal=causal)
            # The pinned interface returns (out, lse); tolerate output-only releases.
            out = result[0] if isinstance(result, tuple) else result
            qr, kr, vr = [x.detach().float().requires_grad_() for x in (q, k, v)]
            s = torch.einsum("bihd,bjhd->bhij", qr, kr) * (128**-0.5)
            if causal:
                mask = torch.ones(257, 257, device="cuda", dtype=torch.bool).triu(1)
                s = s.masked_fill(mask, -torch.inf)
            p = s.softmax(dim=-1)
            ref = torch.einsum("bhij,bjhd->bihd", p, vr)
            tol = 6e-3 if dtype == torch.float16 else 3e-2
            max_err = (out.float()-ref).abs().max().item()
            torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)
            dout = torch.randn_like(out)
            out.backward(dout)
            ref.backward(dout.float())
            for actual, expected in zip((q.grad, k.grad, v.grad), (qr.grad, kr.grad, vr.grad)):
                torch.testing.assert_close(actual.float(), expected, rtol=tol*2, atol=tol*2)
            torch.cuda.synchronize()
            print("PASS", dtype, "causal", causal, "forward max abs error", max_err)


if __name__ == "__main__":
    main()
