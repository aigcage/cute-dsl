"""Retile a scalar-load FP32 fragment for vec2 output; CUDA unverified."""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda


@cute.kernel
def retile_kernel(source: cute.Tensor, output: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    threads = cute.make_layout((8, 4), stride=(4, 1))
    values = cute.make_layout((1, 2), stride=(2, 1))

    scalar_atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=32
    )
    scalar_plan = cute.make_tiled_copy_tv(scalar_atom, threads, values)
    source_view = scalar_plan.get_slice(tid).partition_S(source)
    fragment = cute.make_fragment_like(source_view)
    cute.copy(scalar_atom, source_view, fragment)
    fragment.store(fragment.load() + cutlass.Float32(1.0))

    vec2_atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64
    )
    vec2_plan = cute.make_tiled_copy_tv(vec2_atom, threads, values)
    target_view = vec2_plan.get_slice(tid).partition_D(output)
    copy_view = vec2_plan.retile(fragment)
    print("[generation] fragment", fragment.shape, fragment.layout)
    print("[generation] copy view", copy_view.shape, copy_view.layout)
    print("[generation] target", target_view.shape, target_view.layout)
    cute.copy(vec2_atom, copy_view, target_view)


@cute.jit
def launch(source: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    retile_kernel(source, output).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    source = torch.arange(64, device="cuda", dtype=torch.float32).reshape(8, 8)
    output = torch.empty_like(source)
    source_view, output_view = [
        from_dlpack(t, assumed_align=16) for t in (source, output)
    ]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, source_view, output_view, stream)
    compiled(source_view, output_view, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source + 1.0, rtol=0, atol=0)
    print(output.cpu().tolist())
    print("PASS scalar load -> add -> retile -> vec2 store")


if __name__ == "__main__":
    main()
