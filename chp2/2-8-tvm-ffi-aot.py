"""Export a CuTe TVM FFI module or load it in a separate process."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def export_module(output_dir):
    from cuda.bindings.driver import CUstream
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def affine_kernel(source: cute.Tensor, output: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        index = block * 128 + thread
        if index < source.shape[0]:
            output[index] = source[index] * 2.0 + 1.0

    @cute.jit
    def launch(source: cute.Tensor, output: cute.Tensor, stream: CUstream):
        affine_kernel(source, output).launch(
            grid=(cute.ceil_div(source.shape[0], 128), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    length = cute.sym_int64()
    source = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (length,), stride_order=(0,),
    )
    output = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (length,), stride_order=(0,),
    )
    stream = cute.runtime.make_fake_stream()
    compiled = cute.compile(launch, source, output, stream, options="--enable-tvm-ffi")
    runtime_libraries = cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        object_file = Path(temporary_dir) / "affine_f32.o"
        shared_library = object_file.with_suffix(".so")
        compiled.export_to_c(str(object_file), function_name="affine_f32")
        subprocess.run(
            ["gcc", "-shared", "-o", str(shared_library), str(object_file), *runtime_libraries],
            check=True,
        )
        object_file.replace(output_dir / object_file.name)
        shared_library.replace(output_dir / shared_library.name)
    print(f"Exported {output_dir / 'affine_f32.so'}")


def run_module(output_dir):
    import torch
    import cutlass.cute as cute

    if not torch.cuda.is_available():
        raise RuntimeError("The run step needs a CUDA GPU and CUDA-enabled PyTorch.")
    shared_library = output_dir / "affine_f32.so"
    if not shared_library.is_file():
        raise FileNotFoundError(f"Run the export command first. Missing {shared_library}")
    module = cute.runtime.load_module(str(shared_library), enable_tvm_ffi=True)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for length in (129, 257):
            source = torch.arange(length, device="cuda", dtype=torch.float32)
            output = torch.full_like(source, float("nan"))
            module.affine_f32(source, output, stream)
            stream.synchronize()
            torch.testing.assert_close(output, source * 2.0 + 1.0, rtol=0, atol=0)
            print(f"PASS length={length}, last={output[-1].item():g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "run"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/tvm-ffi-aot"))
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("This example uses the Linux ELF shared library and CUDA runtime.")
    output_dir = args.output_dir.resolve()
    if args.action == "export":
        export_module(output_dir)
    else:
        run_module(output_dir)


if __name__ == "__main__":
    main()
