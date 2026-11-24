"""Prepare a TMA copy once, then replay it with the same CUDA buffers."""

import argparse
import importlib.util
from pathlib import Path
import sys

import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack


TILE_SIZES = (32, 64, 128)

spec = importlib.util.spec_from_file_location(
    "tma_grid_copy_baseline", Path(__file__).with_name("6-6-6-tma-grid-copy.py")
)
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
spec.loader.exec_module(baseline)


class PreparedTmaGridCopy:
    def __init__(self, graph, compiled, source, output):
        self._graph = graph
        # The graph refers to the CUDA module and both buffers.
        self._compiled = compiled
        self._source = source
        self._output = output

    def __call__(self):
        self._graph.replay()
        return self._output


def prepare(source, output, tile_m=64, tile_n=64):
    """Capture once. Keep both buffers at their captured addresses and shapes."""
    if not source.is_cuda or output.device != source.device:
        raise ValueError("Use two tensors on the same CUDA device.")
    if (
        source.ndim != 2
        or source.shape != output.shape
        or source.dtype != torch.float32
        or output.dtype != torch.float32
    ):
        raise ValueError("Use equally shaped FP32 matrices.")
    m, n = source.shape
    if min(m, n) <= 0 or n % 4:
        raise ValueError("Use M > 0 and N > 0 with N divisible by 4.")
    if source.stride() != (n, 1) or output.stride() != (n, 1):
        raise ValueError("Both matrices must use row-major strides (N, 1).")
    if tile_m not in TILE_SIZES or tile_n not in TILE_SIZES:
        raise ValueError("Tile dimensions must be 32, 64 or 128.")
    source_ptr, output_ptr = source.data_ptr(), output.data_ptr()
    if source_ptr % 16 or output_ptr % 16:
        raise ValueError("Both addresses must be 16-byte aligned.")
    if abs(source_ptr - output_ptr) < source.numel() * source.element_size():
        raise ValueError("The input and output must not overlap.")

    with torch.cuda.device(source.device):
        if torch.cuda.get_device_capability()[0] < 9:
            raise RuntimeError("This example requires SM90+.")
        error, device = cuda.cuDeviceGet(source.get_device())
        if error != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(error)
        error, limit = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            device,
        )
        if error != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(error)

        launcher = baseline.TmaGridCopy(tile_m, tile_n, int(limit))
        views = [from_dlpack(tensor, assumed_align=16) for tensor in (source, output)]
        if m == 1:
            # Match the base example's 2-D Tensor Map for a singleton row.
            views = [
                view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
                for view in views
            ]

        caller = torch.cuda.current_stream()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(caller)
        stream = cuda.CUstream(capture_stream.cuda_stream)
        compiled = cute.compile(launcher, *views, stream)
        with torch.cuda.stream(capture_stream):
            compiled(*views, stream)
        caller.wait_stream(capture_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            compiled(*views, stream)
        return PreparedTmaGridCopy(graph, compiled, source, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=260)
    parser.add_argument("--n", type=int, default=388)
    parser.add_argument("--tile-m", type=int, choices=TILE_SIZES, default=64)
    parser.add_argument("--tile-n", type=int, choices=TILE_SIZES, default=64)
    parser.add_argument("--replays", type=int, default=2)
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA device with SM90+.")

    source = torch.randn((args.m, args.n), device="cuda", dtype=torch.float32)
    output = torch.empty_like(source)
    op = prepare(source, output, args.tile_m, args.tile_n)
    for _ in range(args.replays):
        source.add_(1)
        output.fill_(float("nan"))
        result = op()
        torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(result, source, rtol=0, atol=0)

    print(f"PASS replay shape={tuple(source.shape)} "
          f"tile={(args.tile_m, args.tile_n)} replays={args.replays}")


if __name__ == "__main__":
    main()
