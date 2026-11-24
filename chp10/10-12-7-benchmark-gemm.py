"""Same inputs, reference and CUDA-event timing for pinned tutorial GEMMs.

Requires a complete CUTLASS checkout at the tutorial commit and Blackwell.
"""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import time
import torch
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack

COMMIT = "e05f953a5b3d38adc240df2ff928e0421c2abba3"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_report(path, report):
    """Keep completed variants even if a later native launch terminates Python."""
    if path is not None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutlass-root", type=Path, required=True)
    parser.add_argument("--mnk", default="512,512,256")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--variant", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ab-stages", type=int, choices=(2, 3, 4))
    args = parser.parse_args()
    commit = subprocess.check_output(
        ["git", "-C", str(args.cutlass_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected CUTLASS {COMMIT}, got {commit}")
    m, n, k = map(int, args.mnk.split(","))
    if m % 256 or n % 256 or k % 64 or min(m, n, k) <= 0:
        raise ValueError("Use positive M%256=N%256=K%64=0")
    if args.iterations <= 0 or args.warmup < 0:
        raise ValueError("iterations must be positive; warmup must be nonnegative")
    if args.ab_stages is not None and args.variant != 0:
        raise ValueError("--ab-stages requires --variant 0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(27)
    results = []
    report = dict(status="incomplete", phase="prepare", active_variant=None,
                  gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  dsl=importlib.metadata.version("nvidia-cutlass-dsl"),
                  commit=commit, parameters=dict(mnk=[m, n, k], iterations=args.iterations,
                                                 warmup=args.warmup, variant=args.variant,
                                                 ab_stages=args.ab_stages), results=results)
    save_report(args.output, report)
    # Official wrappers launch on stream 0. Keep preparation, calls and events
    # on this same stream throughout the experiment.
    stream = torch.cuda.default_stream()
    if stream.cuda_stream != 0:
        raise RuntimeError("This harness expects CUDA default stream 0")
    with torch.cuda.stream(stream):
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.25
        b = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.25
        c = torch.empty(m, n, device="cuda", dtype=torch.float16)
        ref = a.float() @ b.float().T
        views = [from_dlpack(t, assumed_align=32) for t in (a, b, c)]
        folder = args.cutlass_root / "examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm"
        for version in ([args.variant] if args.variant is not None else range(4)):
            report.update(active_variant=version, phase="prepare_variant")
            save_report(args.output, report)
            module = load(folder / f"fp16_gemm_{version}.py", f"benchmark_gemm_{version}")
            if args.ab_stages is not None:
                module.ab_stages = args.ab_stages
            compile_args = list(views)
            if version == 3:
                cluster = module.cluster_shape_mnk
                # The fixed upstream host_function marks this as Constexpr:
                # specialize compilation, then omit it from the runtime ABI.
                compile_args.append(utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1]))
            report.update(phase="compile")
            save_report(args.output, report)
            before = time.perf_counter()
            compiled = cute.compile(module.host_function, *compile_args)
            compilation_s = time.perf_counter() - before
            report.update(phase="launch_and_check")
            save_report(args.output, report)
            # Each variant must populate every output, independently of earlier ones.
            c.fill_(float("nan"))
            compiled(*views)
            torch.cuda.synchronize()
            torch.testing.assert_close(c.float(), ref, rtol=1e-2, atol=1e-2)
            error = (c.float() - ref).abs().max().item()
            report.update(phase="timing")
            save_report(args.output, report)
            for _ in range(args.warmup):
                compiled(*views)
            measurements = []
            for _ in range(5):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(stream)
                for _ in range(args.iterations):
                    compiled(*views)
                end.record(stream)
                end.synchronize()
                measurements.append(start.elapsed_time(end) / args.iterations)
            milliseconds = statistics.median(measurements)
            row = dict(variant=version, ab_stages=module.ab_stages, mnk=[m, n, k], ms=milliseconds,
                       tflops=2 * m * n * k / (milliseconds * 1e9),
                       compilation_s=compilation_s, max_abs_error=error,
                       batch_ms_per_call=measurements)
            results.append(row)
            save_report(args.output, report)
            print(json.dumps(row))
    report.update(status="pass", phase="complete", active_variant=None)
    save_report(args.output, report)


if __name__ == "__main__":
    main()
