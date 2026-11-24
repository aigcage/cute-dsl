"""First device print. Requires a CUDA GPU; not GPU-validated locally."""
import torch
import cutlass.cute as cute
from cuda.bindings import driver as cuda


@cute.kernel
def hello_kernel():
    tx, _, _ = cute.arch.thread_idx()
    cute.printf("Hello, world! tx={}\n", tx)


@cute.jit
def launch_hello(stream: cuda.CUstream):
    print("[generation] building the kernel launch")
    hello_kernel().launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA environment is required.")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    print("[Python] start")
    compiled = cute.compile(launch_hello, stream)
    compiled(stream)
    torch.cuda.synchronize()
    print("[Python] done")


if __name__ == "__main__":
    main()
