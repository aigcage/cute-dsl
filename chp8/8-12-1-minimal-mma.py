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

"""One m128n256k16 tcgen05 MMA with ordinary SMEM writes. CUDA pending.

The allocator and epilogue follow the pinned NVIDIA fp16_gemm_0 workflow.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cuda.bindings import driver as cuda

TILER = (128, 256, 16)


@cute.struct
class SharedStorage:
    completed: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_address: cutlass.Int32


@cute.kernel
def mma_kernel(mma: cute.TiledMma, a: cute.Tensor, b: cute.Tensor,
               c: cute.Tensor, la: cute.ComposedLayout, lb: cute.ComposedLayout):
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    allocator = utils.SmemAllocator()
    storage = allocator.allocate(SharedStorage)
    sa = allocator.allocate_tensor(cutlass.Float16, la.outer,
                                   byte_alignment=128, swizzle=la.inner)
    sb = allocator.allocate_tensor(cutlass.Float16, lb.outer,
                                   byte_alignment=128, swizzle=lb.inner)
    tmem = utils.TmemAllocator(
        storage.tmem_address.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=128),
    )
    tmem.allocate(512)
    producer, consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=1,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
        barrier_storage=storage.completed.data_ptr(),
    ).make_participants()
    participant = mma.get_slice(0)
    ga = participant.partition_A(a)
    gb = participant.partition_B(b)
    gc = participant.partition_C(c)
    sa_one = sa[None, None, None, 0]
    sb_one = sb[None, None, None, 0]
    # Scalar logical indices follow the identical MMA partition shape.
    for v in cutlass.range_constexpr(cute.size(ga) // 128):
        i = tid + 128 * v
        sa_one[i] = ga[i]
    for v in cutlass.range_constexpr(cute.size(gb) // 128):
        i = tid + 128 * v
        sb_one[i] = gb[i]
    cute.arch.fence_view_async_shared()
    cute.arch.sync_threads()
    ra = mma.make_fragment_A(sa)
    rb = mma.make_fragment_B(sb)
    acc_shape = mma.partition_shape_C(TILER[:2])
    acc = mma.make_fragment_C(acc_shape)
    print("[generation] ga", ga, "sa", sa, "descriptor A", ra)
    print("[generation] gc", gc, "accumulator", acc)
    tmem.wait_for_alloc()
    pointer = tmem.retrieve_ptr(cutlass.Float32)
    acc = cute.make_tensor(pointer, acc.layout)
    if warp == 0:
        empty = producer.acquire_and_advance()
        mma.set(tcgen05.Field.ACCUMULATE, False)
        cute.gemm(mma, acc, ra[None, None, 0, 0], rb[None, None, 0, 0], acc)
        empty.commit()
    tmem.relinquish_alloc_permit()
    full = consumer.wait_and_advance()
    epi = ((cute.size(acc, mode=[0, 0]), cute.size(acc, mode=[0, 1]) // 4),)
    acc_tiles = cute.zipped_divide(acc, epi)
    c_tiles = cute.zipped_divide(gc, epi)
    atom = cute.make_copy_atom(
        tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32
    )
    plan = tcgen05.make_tmem_copy(atom, acc_tiles[None, 0])
    thread_plan = plan.get_slice(tid)
    source = thread_plan.partition_S(acc_tiles)
    target = thread_plan.partition_D(c_tiles)
    local = cute.make_rmem_tensor(target[None, None, 0].shape, cutlass.Float32)
    for part in cutlass.range_constexpr(4):
        cute.copy(plan, source[None, None, part], local)
        cute.autovec_copy(local, target[None, None, part])
    full.release()
    pipeline.sync(barrier_id=1)
    tmem.free(pointer)


@cute.jit
def launch(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
    op = tcgen05.MmaF16BF16Op(
        cutlass.Float16, cutlass.Float32, TILER, tcgen05.CtaGroup.ONE,
        tcgen05.OperandSource.SMEM,
        tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
    )
    mma = cute.make_tiled_mma(op)
    la = sm100_utils.make_smem_layout_a(mma, TILER, cutlass.Float16, 1)
    lb = sm100_utils.make_smem_layout_b(mma, TILER, cutlass.Float16, 1)
    mma_kernel(mma, a, b, c, la, lb).launch(
        grid=(1, 1, 1), block=(128, 1, 1), stream=stream
    )


def main():
    a = torch.ones(128, 16, device="cuda", dtype=torch.float16)
    b = torch.full((256, 16), 2.0, device="cuda", dtype=torch.float16)
    c = torch.empty(128, 256, device="cuda", dtype=torch.float32)
    views = [from_dlpack(t, assumed_align=32) for t in (a, b, c)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(launch, *views, stream)
    compiled(*views, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(c, torch.full_like(c, 32.0), rtol=0, atol=0)
    print("PASS one MMA, all outputs are 32")


if __name__ == "__main__":
    main()
