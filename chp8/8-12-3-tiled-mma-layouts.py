#################################################################################################
#
# Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#################################################################################################

"""Compare five CTA and TiledMma mappings of the same FP16 GEMM.

The SMEM staging and TMEM readback follow the chapter's minimal tcgen05 program.
"""
import argparse

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack, make_fake_compact_tensor, make_fake_stream

ATOM = (128, 256, 16)
TILE = (256, 512, 16)
HALF_TILE = (128, 512, 16)
THREADS = 128
# Expected number of MMA instructions and completion notifications in each CTA.
EXPECTED_PTX = {
    "grid": (1, 1),
    "atom_layout": (1, 1),
    "whole_tile": (2, 1),
    "mixed": (2, 1),
    "permutation": (4, 2),
}


@cute.struct
class SharedStorage:
    completed: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_address: cutlass.Int32


@cute.jit
def select_partitions(tiled, a, b, c, bm, bn, strategy: cutlass.Constexpr):
    participant_id = 0
    if cutlass.const_expr(strategy == "grid"):
        a = cute.local_tile(a, (128, 16), (bm, 0))
        b = cute.local_tile(b, (256, 16), (bn, 0))
        c = cute.local_tile(c, (128, 256), (bm, bn))
    elif cutlass.const_expr(strategy == "whole_tile"):
        a = cute.local_tile(a, (128, 16), (bm, 0))
        c = cute.local_tile(c, (128, 512), (bm, 0))
    elif cutlass.const_expr(strategy in ("atom_layout", "mixed")):
        participant_id = tiled.thr_layout_vmnk((0, bm, bn, 0))

    participant = tiled.get_slice(participant_id)
    return (
        participant_id,
        participant.partition_A(a),
        participant.partition_B(b),
        participant.partition_C(c),
    )


@cute.jit
def check_partitions(tiled, grid: cutlass.Constexpr, strategy: cutlass.Constexpr):
    # Identity tensors return global coordinates instead of values from memory.
    a = cute.make_identity_tensor((TILE[0], TILE[2]))
    b = cute.make_identity_tensor((TILE[1], TILE[2]))
    c = cute.make_identity_tensor(TILE[:2])
    for bm in cutlass.range_constexpr(grid[0]):
        for bn in cutlass.range_constexpr(grid[1]):
            pid, ga, gb, gc = select_partitions(tiled, a, b, c, bm, bn, strategy)
            m_reps = cute.size(gc, mode=[1])
            n_reps = cute.size(gc, mode=[2])
            assert m_reps * grid[0] == 2 and n_reps * grid[1] == 2
            assert cute.size(ga, mode=[1]) == m_reps
            assert cute.size(gb, mode=[1]) == n_reps
            # M-fast compact participant IDs for the two spatial layouts.
            if cutlass.const_expr(strategy == "atom_layout"):
                assert pid == bm + 2 * bn
            elif cutlass.const_expr(strategy == "mixed"):
                assert pid == bm
            else:
                assert pid == 0

            if cutlass.const_expr(bm == 0 and bn == 0):
                print(strategy, "CTA (0,0):", ga.shape, gb.shape, gc.shape)
            for im in cutlass.range_constexpr(m_reps):
                for jn in cutlass.range_constexpr(n_reps):
                    m0 = (bm + im) * ATOM[0]
                    n0 = (bn + jn) * ATOM[1]
                    assert ga[((0, 0), im, 0)] == (m0, 0)
                    assert gb[((0, 0), jn, 0)] == (n0, 0)
                    assert gc[((0, 0), im, jn)] == (m0, n0)
                    assert ga[((127, 15), im, 0)] == (m0 + 127, 15)
                    assert gb[((255, 15), jn, 0)] == (n0 + 255, 15)
                    assert gc[((127, 255), im, jn)] == (m0 + 127, n0 + 255)


@cute.kernel
def layout_kernel(
    tiled: cute.TiledMma, native: cute.TiledMma,
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    layout_a: cute.ComposedLayout, layout_b: cute.ComposedLayout,
    strategy: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bm, bn, _ = cute.arch.block_idx()
    _, ga, gb, gc = select_partitions(tiled, a, b, c, bm, bn, strategy)
    m_reps = cute.size(gc, mode=[1])
    n_reps = cute.size(gc, mode=[2])

    smem = utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sa = smem.allocate_tensor(
        cutlass.Float16, layout_a.outer, byte_alignment=128, swizzle=layout_a.inner
    )
    sb = smem.allocate_tensor(
        cutlass.Float16, layout_b.outer, byte_alignment=128, swizzle=layout_b.inner
    )
    sa_values = sa[None, None, None, 0]
    ra = native.make_fragment_A(sa)
    rb = native.make_fragment_B(sb)

    tmem = utils.TmemAllocator(
        storage.tmem_address.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
    )
    tmem.allocate(ATOM[1] * n_reps)
    producer, consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=1,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, THREADS),
        barrier_storage=storage.completed.data_ptr(),
    ).make_participants()
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
    tmem.relinquish_alloc_permit()
    acc_shape = native.partition_shape_C((ATOM[0], ATOM[1] * n_reps))
    acc = native.make_fragment_C(acc_shape)
    acc = cute.make_tensor(tmem_ptr, acc.layout)

    # Match the four 64-column reads per N tile in the single-MMA program.
    epi = ((128, 64),)
    first_acc = cute.append_ones(acc[None, 0, 0], up_to_rank=3)
    first_acc_tiles = cute.zipped_divide(first_acc, epi)
    load_atom = cute.make_copy_atom(
        tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32
    )
    readback = tcgen05.make_tmem_copy(load_atom, first_acc_tiles[None, 0])
    thread_copy = readback.get_slice(tid)

    # Both M batches use the same B. Stage all of this CTA's N inputs once.
    for jn in cutlass.range_constexpr(n_reps):
        b_piece = gb[None, jn, 0]
        sb_piece = sb[None, jn, 0, 0]
        for v in cutlass.range_constexpr(cute.size(b_piece) // THREADS):
            i = tid + THREADS * v
            sb_piece[i] = b_piece[i]

    for im in cutlass.range_constexpr(m_reps):
        a_piece = ga[None, im, 0]
        for v in cutlass.range_constexpr(cute.size(a_piece) // THREADS):
            i = tid + THREADS * v
            sa_values[i] = a_piece[i]
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()

        if warp == 0:
            empty = producer.acquire_and_advance()
            # Order the new MMAs after consumers release the previous batch.
            nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
            tiled.set(tcgen05.Field.ACCUMULATE, False)
            # Preserve all N fragments so one call computes the entire batch.
            cute.gemm(tiled, acc, ra[None, None, None, 0], rb[None, None, None, 0], acc)
            empty.commit()

        full = consumer.wait_and_advance()
        # Order TMEM loads after the MMA completion signal.
        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)
        for jn in cutlass.range_constexpr(n_reps):
            acc_piece = cute.append_ones(acc[None, 0, jn], up_to_rank=3)
            out_piece = cute.append_ones(gc[None, im, jn], up_to_rank=3)
            source = thread_copy.partition_S(cute.zipped_divide(acc_piece, epi))
            target = thread_copy.partition_D(cute.zipped_divide(out_piece, epi))
            registers = cute.make_rmem_tensor(target[None, None, 0].shape, cutlass.Float32)
            for part in cutlass.range_constexpr(4):
                cute.copy(readback, source[None, None, part], registers)
                cute.autovec_copy(registers, target[None, None, part])
        cute.arch.fence_view_async_tmem_load()
        nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
        full.release()
        # Reuse TMEM only after all four warps have read this M batch.
        cute.arch.sync_threads()

    tmem.free(tmem_ptr)


@cute.jit
def launch(
    a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
    stream, strategy: cutlass.Constexpr,
):
    op = tcgen05.MmaF16BF16Op(
        cutlass.Float16, cutlass.Float32, ATOM, tcgen05.CtaGroup.ONE,
        tcgen05.OperandSource.SMEM, cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,
    )
    native = cute.make_tiled_mma(op)
    if cutlass.const_expr(strategy == "grid"):
        tiled = native
        grid, expected_tile, participant_count = (2, 2, 1), ATOM, 1
    elif cutlass.const_expr(strategy == "atom_layout"):
        tiled = cute.make_tiled_mma(op, atom_layout_mnk=(2, 2, 1))
        grid, expected_tile, participant_count = (2, 2, 1), TILE, 4
    elif cutlass.const_expr(strategy == "whole_tile"):
        tiled = cute.make_tiled_mma(op, permutation_mnk=HALF_TILE)
        grid, expected_tile, participant_count = (2, 1, 1), HALF_TILE, 1
    elif cutlass.const_expr(strategy == "mixed"):
        tiled = cute.make_tiled_mma(op, atom_layout_mnk=(2, 1, 1), permutation_mnk=TILE)
        grid, expected_tile, participant_count = (2, 1, 1), TILE, 2
    else:
        tiled = cute.make_tiled_mma(op, permutation_mnk=TILE)
        grid, expected_tile, participant_count = (1, 1, 1), TILE, 1

    tile_shape = (tiled.get_tile_size(0), tiled.get_tile_size(1), tiled.get_tile_size(2))
    assert tile_shape == expected_tile
    assert cute.size(tiled.thr_layout_vmnk) == participant_count
    check_partitions(tiled, grid, strategy)

    layout_a = sm100_utils.make_smem_layout_a(native, ATOM, cutlass.Float16, 1)
    batch_shape = (ATOM[0], TILE[1] // grid[1], ATOM[2])
    layout_b = sm100_utils.make_smem_layout_b(native, batch_shape, cutlass.Float16, 1)
    layout_kernel(tiled, native, a, b, c, layout_a, layout_b, strategy).launch(
        grid=grid, block=(THREADS, 1, 1), stream=stream,
    )


def compile_only():
    a = make_fake_compact_tensor(cutlass.Float16, (256, 16), stride_order=(1, 0), assumed_align=32)
    b = make_fake_compact_tensor(cutlass.Float16, (512, 16), stride_order=(1, 0), assumed_align=32)
    c = make_fake_compact_tensor(cutlass.Float32, (256, 512), stride_order=(1, 0), assumed_align=32)
    for strategy, (expected_mma, expected_batches) in EXPECTED_PTX.items():
        compiled = cute.compile(
            launch, a, b, c, make_fake_stream(), strategy,
            options="--gpu-arch sm_103a --keep-ptx --keep-cubin",
        )
        ptx = compiled.artifacts.PTX
        mma = ptx.count("tcgen05.mma.cta_group::1.kind::f16")
        commits = ptx.count("tcgen05.commit.cta_group::1")
        waits = ptx.count("tcgen05.wait::ld")
        assert (mma, commits, waits) == (expected_mma, expected_batches, expected_batches)
        before_commits = ptx.split("tcgen05.commit.cta_group::1")
        mma_per_batch = expected_mma // expected_batches
        assert all(
            part.count("tcgen05.mma.cta_group::1.kind::f16") == mma_per_batch
            for part in before_commits[:-1]
        )
        assert "tcgen05.mma.cta_group::1.kind::f16" not in before_commits[-1]
        assert compiled.artifacts.CUBIN.startswith(b"\x7fELF")
        print(f"COMPILED {strategy}: {mma} MMA, {commits} commits, {waits} load waits per CTA")


def run_on_gpu():
    import torch
    from cuda.bindings import driver as cuda

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        raise RuntimeError("This program requires a data-center Blackwell GPU (SM100 or SM103).")
    m = torch.arange(256, device="cuda")[:, None]
    n = torch.arange(512, device="cuda")[:, None]
    k = torch.arange(16, device="cuda")[None, :]
    a = ((m + 3 * k) % 7 - 3).half()
    b = ((2 * n + k) % 5 - 2).half()
    c = torch.empty((256, 512), device="cuda", dtype=torch.float32)
    reference = a.float() @ b.float().T
    views = [from_dlpack(t, assumed_align=32) for t in (a, b, c)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for strategy in EXPECTED_PTX:
        c.fill_(float("nan"))
        compiled = cute.compile(launch, *views, stream, strategy)
        compiled(*views, stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(c, reference, rtol=0, atol=0)
        print(f"PASS {strategy}: all 131072 outputs match the reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true", help="compile for SM103 without launching")
    args = parser.parse_args()
    if args.compile_only:
        compile_only()
    else:
        run_on_gpu()


if __name__ == "__main__":
    main()
