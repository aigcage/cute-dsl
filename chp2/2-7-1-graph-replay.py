"""Compile, capture, replay minimal scalar add; CUDA execution unverified."""
from pathlib import Path
import importlib.util
import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

spec = importlib.util.spec_from_file_location(
    "course_scalar_add", Path(__file__).resolve().parents[1] / "chp1" / "1-4-6-vector-add.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Linux CUDA with matching CuTe DSL dependencies is required.")
    a = torch.randn(1003, device="cuda")
    b = torch.randn_like(a)
    c = torch.empty_like(a)
    views = [from_dlpack(x) for x in (a, b, c)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(module.launch_add, *views, stream)
    for _ in range(3):
        compiled(*views, stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(*views, capture_stream)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(c, a+b, rtol=0, atol=0)
    # Keep captured addresses; update values in the original allocations.
    a.fill_(2.0)
    b.fill_(3.0)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(c, torch.full_like(c, 5.0), rtol=0, atol=0)
    print("PASS graph replay and stable-address input update")

if __name__ == "__main__":
    main()
