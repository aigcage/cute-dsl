r"""BF16 scalar column reads: plain64 / padded66 / SW128, SM80+.

Each 32-thread CTA loads the same logical 32x64 BF16 tile from GMEM, synchronizes,
then lane r repeatedly reads shared[r, iteration & 63]. Only the physical SMEM
mapping changes. All cases reserve 4224 bytes of SMEM per CTA. There is no TMA.

The column read is an explicitly side-effecting ld.volatile.shared.b16, with a
memory clobber, inside a runtime loop. Its address changes every iteration and
its BF16 value contributes to an FP32 checksum. This prevents the compiler from
replacing repeated reads with one loop-invariant load. Check emitted PTX/SASS on
the target GPU as well: measured time includes initialization, synchronization,
address arithmetic, BF16 conversion, and checksum accumulation. Time alone does
not prove a bank-conflict count. The scalar address model predicts 32 / 1 / 4
distinct words per busiest bank; it does not predict those timing ratios.

Examples (run timing without Nsight Compute):
  python 6-8-7-bf16-smem-benchmark.py --output run.json
  python 6-8-7-bf16-smem-benchmark.py --case padded66 --iterations 8192 --output pad.json
  ncu --kernel-name 'regex:bf16_column_read_kernel' --launch-count 1 \
      --section MemoryWorkloadAnalysis --section SourceCounters \
      -o plain64 --force-overwrite \
      python 6-8-7-bf16-smem-benchmark.py --case plain64 --profile-only --output ncu.json

CUDA compilation/execution must be verified on a real device. --help needs only
Python's standard library. Import, compilation, or execution failures produce a
JSON record and a nonzero exit code. Inline-PTX API follows the local CUTLASS
examples/python/CuTeDSL/dsl_tutorials/inline_ptx.py and Pointer.toint() in
python/CuTeDSL/cutlass/cute/core.py. PTX ld/cvt specification:
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import traceback


CASES = ("plain64", "padded66", "sw128")
SMEM_BYTES = 32 * 66 * 2


def make_program(case):
    # Globals are intentional: the DSL compiler resolves these names when it
    # compiles the nested class. Nothing CUDA-related is imported by --help.
    global cutlass, cute, utils, llvm, T, dsl_user_op, volatile_bf16_load, cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cuda.bindings import driver as cuda

    @dsl_user_op
    def volatile_bf16_load(address, *, loc=None, ip=None):
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [cutlass.Int32(address).ir_value(loc=loc, ip=ip)],
                "{ .reg .b16 value;\n"
                "  ld.volatile.shared.b16 value, [$1];\n"
                "  cvt.f32.bf16 $0, value; }",
                "=f,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    class ColumnRead:
        def __init__(self, variant):
            self.variant = CASES.index(variant)

        @cute.kernel
        def bf16_column_read_kernel(
            self, source: cute.Tensor, output: cute.Tensor,
            iterations: cutlass.Int32,
        ):
            lane, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            shared = utils.SmemAllocator().allocate_tensor(
                cutlass.BFloat16, cute.make_layout(32 * 66), byte_alignment=128
            )
            # Same coalesced GMEM reader and same logical input for every case.
            for step in range(64):
                element = lane + 32 * step
                row, column = element // 64, element % 64
                physical = element
                if cutlass.const_expr(self.variant == 1):
                    physical = row * 66 + column
                elif cutlass.const_expr(self.variant == 2):
                    # Swizzle<3,3,3> in BF16 ELEMENT units. This manually
                    # permutes offsets relative to shared's aligned base.
                    physical = element ^ ((element >> 3) & 0x38)
                shared[physical] = source[block, row, column]
            cute.arch.sync_threads()

            total = cutlass.Float32(0)
            # iterations is a runtime Int32, not a constexpr/unrolled loop.
            for iteration in range(iterations):
                column = iteration & 63
                physical = lane * 64 + column
                if cutlass.const_expr(self.variant == 1):
                    physical = lane * 66 + column
                elif cutlass.const_expr(self.variant == 2):
                    physical = physical ^ ((physical >> 3) & 0x38)
                address = (shared.iterator + physical).toint()
                total += volatile_bf16_load(address)
            output[block, lane] = total

        @cute.jit
        def __call__(
            self, source: cute.Tensor, output: cute.Tensor,
            iterations: cutlass.Int32, stream: cuda.CUstream,
        ):
            self.bf16_column_read_kernel(source, output, iterations).launch(
                grid=(source.shape[0], 1, 1), block=(32, 1, 1),
                smem=SMEM_BYTES, stream=stream,
            )

    return ColumnRead(case)


def save_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def run(args, record, output_path):
    record["phase"] = "import_runtime"
    save_record(output_path, record)
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from cuda.bindings import driver as cuda

    versions = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
    for package in ("nvidia-cutlass-dsl", "cuda-python", "cuda-bindings"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    record["software"] = versions
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this program on an SM80+ GPU.")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    record["gpu"] = {
        "name": props.name, "cuda_device_index": device,
        "compute_capability": list(capability),
        "sm_count": props.multi_processor_count,
        "total_memory_bytes": props.total_memory,
    }
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,uuid", "--format=csv"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        record["nvidia_smi"] = {"returncode": result.returncode,
                                "stdout": result.stdout, "stderr": result.stderr}
    if capability[0] < 8:
        raise RuntimeError("The inline BF16 conversion requires SM80+.")
    blocks = args.blocks or 4 * props.multi_processor_count
    record["workload"] = {
        "dtype": "BF16", "logical_tile": [32, 64],
        "source_shape": [blocks, 32, 64], "block": [32, 1, 1],
        "grid": [blocks, 1, 1], "smem_bytes_per_cta": SMEM_BYTES,
        "iterations": args.iterations, "samples": args.samples,
        "warmup": args.warmup, "profile_only": args.profile_only,
        "scalar_bf16_loads_per_launch": blocks * 32 * args.iterations,
        "timed_scope": "complete kernel: GMEM-to-SMEM, barrier, column loop, output",
    }
    record["phase"] = "initialize_input"
    save_record(output_path, record)
    # 1..127 are exactly representable in BF16. Row and CTA values differ.
    indices = torch.arange(blocks * 32 * 64, device="cuda", dtype=torch.int64)
    source = ((17 * indices % 127) + 1).to(torch.bfloat16).reshape(blocks, 32, 64)
    source_f32 = source.float()
    cycles, tail = divmod(args.iterations, 64)
    expected = cycles * source_f32.sum(dim=2)
    if tail:
        expected += source_f32[:, :, :tail].sum(dim=2)
    # Restrict iterations <= 65536, keeping all positive integer sums < 2^24.
    # Every intermediate FP32 sum and the final exact comparison are valid.
    expected_checksum = expected.double().sum().item()
    output = torch.empty((blocks, 32), device="cuda", dtype=torch.float32)
    source_view, output_view = [from_dlpack(t, assumed_align=16)
                                for t in (source, output)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    repeats = cutlass.Int32(args.iterations)
    selected = CASES if args.case == "all" else (args.case,)
    medians = {}
    for case in selected:
        result = {"case": case, "status": "running",
                  "scalar_column_model_words_per_busiest_bank":
                      {"plain64": 32, "padded66": 1, "sw128": 4}[case]}
        record["results"].append(result)
        record["phase"] = f"{case}:compile"
        save_record(output_path, record)
        program = cute.compile(make_program(case), source_view, output_view,
                               repeats, stream)
        record["phase"] = f"{case}:correctness"
        save_record(output_path, record)
        output.fill_(float("nan"))
        program(source_view, output_view, repeats, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        result.update(correctness="pass", checksum=output.double().sum().item(),
                      expected_checksum=expected_checksum)
        if not args.profile_only:
            record["phase"] = f"{case}:timing"
            save_record(output_path, record)
            for _ in range(args.warmup):
                program(source_view, output_view, repeats, stream)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            milliseconds = []
            for _ in range(args.samples):
                start.record()
                program(source_view, output_view, repeats, stream)
                end.record()
                end.synchronize()
                milliseconds.append(start.elapsed_time(end))
            # Also verify the last timed launch.
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            median = statistics.median(milliseconds)
            medians[case] = median
            result.update(samples_ms=milliseconds, median_ms=median,
                          min_ms=min(milliseconds), max_ms=max(milliseconds))
            print(f"{case:8s} PASS median={median:.6f} ms "
                  f"checksum={result['checksum']:.0f}")
        else:
            print(f"{case:8s} PASS profiling launch checksum={result['checksum']:.0f}")
        result["status"] = "pass"
        save_record(output_path, record)
    if "plain64" in medians:
        for result in record["results"]:
            result["speedup_vs_plain64"] = medians["plain64"] / result["median_ms"]
    record.update(status="pass", phase="complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("all",) + CASES, default="all")
    parser.add_argument("--blocks", type=int, default=0,
                        help="CTA count; 0 selects 4 x GPU SM count")
    parser.add_argument("--iterations", type=int, default=8192,
                        help="runtime scalar reads per lane, 1..65536")
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile-only", action="store_true",
                        help="compile then run one correctness launch per case; no timing")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="JSON result file")
    destination.add_argument("--output-dir", type=Path,
                             help="directory for a timestamped JSON result")
    args = parser.parse_args()
    if args.blocks < 0 or not 1 <= args.iterations <= 65536:
        parser.error("use blocks >= 0 and 1 <= iterations <= 65536")
    if args.samples < 1 or args.warmup < 0:
        parser.error("use samples >= 1 and warmup >= 0")
    timestamp = datetime.now(timezone.utc)
    output_path = args.output or (args.output_dir or Path("benchmark-results")) / (
        f"bf16-smem-{timestamp.strftime('%Y%m%dT%H%M%S.%fZ')}.json")
    output_path = output_path.expanduser().resolve()
    record = {
        "schema_version": 1, "status": "running", "phase": "start",
        "started_at_utc": timestamp.isoformat(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "argv": sys.argv, "cwd": str(Path.cwd()),
        "host": {"python": sys.version, "platform": platform.platform()},
        "arguments": {k: str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
        "interpretation": "32/1/4 is an address-model prediction, not a measured timing ratio",
        "results": [],
    }
    exit_code = 0
    try:
        run(args, record, output_path)
    except Exception as error:
        exit_code = 1
        record.update(status="failed", error_type=type(error).__name__,
                      error=str(error), traceback=traceback.format_exc())
        print(f"FAILED at {record['phase']}: {error}", file=sys.stderr)
    finally:
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_record(output_path, record)
        print(f"JSON record: {output_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
