"""Route placement for the per-token MoE: ``ScanCounts`` (long batches), and the L2 prefetch helper of the grouped
GEMMs.

``ScanCounts`` turns ``Partial[chunk, expert]`` route counts into exclusive offsets in place
and appends the expert totals at ``Partial[chunks, :]``. Each CTA scans 1024 chunks per step
for one expert or two adjacent experts. Pairing lets neighboring lanes share a memory
sector. Each lane scans twice as many chunks to keep the same number of steps.

Short batches have no placement kernel: ``SelectExperts`` ranks each route within its expert, and the ``Scatter``
(block_m 64) or the gate/up GEMM itself (block_m <= 32, ``GroupedGemm(place_tiles)``) turns the ranks into rows.
"""

import cutlass
import cutlass.cute as cute
import cutlass.memory
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm, nvvm

GMEM = cute.AddressSpace.gmem


def l2_prefetch(addr, size: int):
    """``cp.async.bulk.prefetch.L2.global [addr], size`` (NVVM op): ``size`` bytes (a multiple of 16) from global
    memory into L2. Goes through the SM's TMA unit (queued with its TMA loads) and holds the kernel's completion
    until done."""
    ptr = llvm.inttoptr(llvm.PointerType.get(1), Int64(addr).ir_value())
    nvvm.cp_async_bulk_prefetch(ptr, Int32(size).ir_value())


def _gtensor(ptr, n=1 << 30):
    return cute.make_tensor(
        cute.make_ptr(Int32, ptr.toint(), GMEM, assumed_align=4), cute.make_layout(n)
    )


@cute.jit
def _block_scan(
    v, lane, warp, wsum, nwarps: cutlass.Constexpr, cols: cutlass.Constexpr
):
    """Inclusive scan and total per expert. Lanes with the same lane % cols scan together."""
    col = lane % cols
    for d in cutlass.range_constexpr(5 if cols == 1 else 4):
        offset = cols << d
        u = cute.arch.shuffle_sync_up(v, offset=offset)
        v = v + Int32(cutlass.select_(lane >= offset, u, Int32(0)))
    if lane >= 32 - cols:
        wsum[warp * cols + col] = v
    cute.arch.barrier()
    before = Int32(0)
    total = Int32(0)
    for w in cutlass.range_constexpr(nwarps):
        x = wsum[w * cols + col]
        before = before + Int32(cutlass.select_(w < warp, x, Int32(0)))
        total = total + x
    return v + before, total


class ScanCounts:
    """Per-expert exclusive offsets of the per-chunk route counts."""

    cols = 1

    def __init__(self, num_experts, *, pair_experts=False):
        self.E, self.warps = num_experts, 8  # the long batches: no PDL
        if pair_experts and num_experts % 2 == 0:
            self.cols = 2

    @cute.jit
    def __call__(self, partial_ptr: cute.Pointer, chunks: Int32, stream):
        @cute.struct
        class Storage:
            wsum: cute.struct.MemRange[Int32, self.warps * self.cols]

        self.storage = Storage
        self.kernel(partial_ptr, chunks).launch(
            grid=[self.E // self.cols, 1, 1],
            block=[32 * self.warps, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, partial_ptr: cute.Pointer, chunks: Int32):
        E, NW, C = self.E, self.warps, self.cols
        STEP = 128 * NW
        ITEMS = 4 * C
        block, _, _ = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        expert = block * C + t % C
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = t % 32
        st = cutlass.memory.SmemAllocator().allocate(self.storage)
        wsum = st.wsum.get_tensor(cute.make_layout(NW * C))
        part = _gtensor(partial_ptr)
        running = Int32(0)
        start = Int32(0)
        while start < chunks:
            c0 = start + ITEMS * (t // C)
            p = []
            for j in cutlass.range_constexpr(ITEMS):
                v = Int32(0)
                if c0 + j < chunks:
                    v = part[(c0 + j) * E + expert]
                p.append(v)
            incl = [p[0]]
            for j in cutlass.range_constexpr(1, ITEMS):
                incl.append(incl[j - 1] + p[j])
            cute.arch.barrier()  # wsum of the previous step has been read
            scan, total = _block_scan(incl[-1], lane, warp, wsum, NW, C)
            before = running + scan - incl[-1]
            for j in cutlass.range_constexpr(ITEMS):
                if c0 + j < chunks:
                    part[(c0 + j) * E + expert] = before + incl[j] - p[j]
            running = running + total
            start = start + STEP
        if t < C:
            part[chunks * E + expert] = running


class OrderExperts:
    """Rank local experts by row count, breaking ties by expert index.

    A warp compares one count with all the others. The table fits in
    the scatter CTA, so each lane needs at most 32 comparisons.
    """

    def __init__(self, num_experts):
        self.E = num_experts

    @cute.jit
    def __call__(self, partial: cute.Pointer, order: cute.Pointer, row: Int32, stream):
        self.kernel(partial, order, row).launch(
            grid=[self.E, 1, 1], block=[32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, partial: cute.Pointer, order: cute.Pointer, row: Int32):
        lane, _, _ = cute.arch.thread_idx()
        e, _, _ = cute.arch.block_idx()
        E = self.E
        totals = _gtensor(partial)
        indices = _gtensor(order)
        count = totals[row * E + e]
        before = Int32(0)
        for j in cutlass.range_constexpr((E + 31) // 32):
            i = j * 32 + lane
            other = totals[row * E + cutlass.min(i, E - 1)]
            before += Int32((i < E) & ((other < count) | ((other == count) & (i < e))))
        rank = cute.arch.warp_redux_sync(before, "add")
        if lane == 0:
            indices[rank] = e
