"""Block-scaled MoE built from CuTeDSL kernels.

With ``mx=True, per_token_scale=False``, the input is linear MXFP8 and both
projections use MXFP4 weights. FC1 requantizes to MXFP8. Small batches can
use the direct path when both projections fit one wave. Up to the
DIRECT_INLINE_K limit the first projection reads FP8 rows, block scales
and routing weights directly. For wider inputs RouteInput stages them.
The grouped path gathers small tiles directly. Paired 64-row tiles and
long batches can gather FP8 by token with block scales staged for TMA.
Both paths can read a single split copy of the weights. Each grouped
projection can schedule its work on the weights' home domain.

In NVFP4 mode the input arrives quantized (FlashInfer's per-token NVFP4 activation format: packed E2M1 [M, H / 2], linear E4M3
block scales [M, H / 16], row scales [M]; or, ``CuteMoE(per_token_scale=False)``, its per-tensor format: the same
values and block scales with a unit global scale, no row scales). The kernel sequences:

- direct (M <= 4 at 512 <= I <= 768; M <= 4 of other shapes where ``direct_unit_stages`` finds room): input copy
  (``RouteInput``, only at H > 8192) -> gate/up GEMM per route (``DirectGemm``, SwiGLU; at H <= 8192 it reads the
  caller's rows and routing weights itself) -> down GEMM per route (weights loaded before its wait) quantizing the BF16
  rows in shared memory (512 <= I <= 768), or loading the NVFP4 rows the gate/up quantized with block scales only ->
  ``ReduceRoutes``;
- grouped, short batches (M * topk < 8192, and longer ones with fewer routes per expert than ``long_rpe``; PDL):
  ``SelectExperts`` (with route ranks; at block_m <= 32 it also lists each expert's routes, ``eroute``) ->
  [``Scatter``, block_m 64 only: copies the input rows to the routed rows] -> gate/up ``GroupedGemm`` (every CTA
  places the tiles itself from the expert counts, ``place_tiles``, and CTA 0 publishes them for the down GEMM; at
  block_m <= 32 it gathers the input rows by token; its epilogue quantizes the SwiGLU output to NVFP4 with block
  scales only, a unit second-level scale as FlashInfer prims_ts: no BF16 intermediate) -> down
  ``GroupedGemm`` (no activation row scales) -> ``ReduceRoutes`` (zeroes the expert route counts for the next call).
  Where the gate/up's tile table does not fit its shared memory (block_m 64 with 4 stages), the Scatter places the
  routes;
- grouped, long batches (M * topk >= 8192 with at least ``long_rpe`` routes per expert on average: 56 gated, 40 / 48
  non-gated; no PDL): ``SelectExperts``
  with per-chunk counts -> ``ScanCounts`` (up to M = 4096 SelectExperts places the chunks with atomics instead,
  ``atomic_offsets``) -> ``ScatterChunks`` with in-kernel placement (row-major scales; experts
  padded to 128 rows, 256 for CTA pairs except the w256 gate/up over the pair table, ``Rules.gate_up_pair_table``) -> gate/up ``GroupedGemm`` gathering its rows by token (block_m 128; its
  epilogue quantizes the activation's output to NVFP4 with block scales only): token-major, as CTA pairs where
  ``two_cta_gate_up``, or weight-major pairs over the live rows of a gated activation (``Rules.w256``) after
  ``BlockScales`` has written the activation block scales in the MMA's layout instead of ScatterChunks' copy -> down
  (weight-major, or token-major CTA pairs over ScatterChunks' pair tiles where ``down_pairs``; unfused also
  weight-major CTA pairs over each pair's live rows where ``Rules.w256``) -> reduce.

The schedule rules are in ``schedule`` (tuned on SM100); on sm_107a (Rubin) ``schedule_sm107``'s apply on top of
them (weight pairs in the short batches, MMAs of K 128 and other CTA-pair limits in the long batches, fewer direct-path
batches, the die schedule). The output bits are those of the other rules (only the fused finalize's order of adds
varies).

The intermediate is quantized per token (row scale amax / 2688) on the direct path at 512 <= I <= 768, with block
scales only (a unit second-level scale) everywhere else (``CuteMoE.mid_unit``).

``use_fused_finalize`` (FlashInfer's ``MoEFinalizeConfig`` option of that name): the down GEMM adds each route's output
times its routing weight into the token's output row and there is no ``ReduceRoutes`` (``CuteMoE.fused_finalize``).
On the direct path and the short batches with BF16 atomic adds (``DirectGemm(fused_out)``, weight-major
``GroupedGemm(fused_out)``; the output zeroed by ``RouteInput``, ``Scatter`` or gate/up); on the
long batches the down GEMM is token-major and adds each tile row with one bulk reduce (``GroupedGemm(token_major,
fused_out)``, as CTA pairs of 256 tokens x 256 weight rows where ``down_pairs``; the output zeroed by the gate/up's
load warp, ``GroupedGemm(zero_rows)``). The sum is then rounded to BF16 after every add, in a varying
order: the output is not deterministic and its error is larger, and grows with topk as expected of one more BF16
rounding per add (relative RMSE ~0.004 at topk 8, ~0.006 at 22, ~0.007 at 32, against ~0.0025 unfused at any topk;
FlashInfer's cute_dsl fused finalize gives the same numbers).

``CuteMoE(E, topk, H, I, max_tokens)`` allocates one workspace for every batch size up to ``max_tokens``; a call
with the quantized input ``q`` [m, H / 2] uint8, ``sf`` [m, H / 16] (E4M3 as uint8 or float8_e4m3fn), ``gs`` [m]
FP32, the weights (``weights.KernelWeights``) and the pre-routed ``topk_ids`` / ``topk_weights`` launches the
sequence of that M (its ``Plan``, built on the first call of the M) on the current stream and returns the BF16 output [m, H]. Kernels with the same static configuration are compiled once per process; the batch
sizes of a power-of-two bucket (``token_bucket``) share them.

The routing is the caller's (FlashInfer's precomputed routing). The first kernel waits before reading the caller's
ids and copying the routing weights. On the direct path subsequent GEMMs can read those ids before their PDL wait.
Ids outside this rank's experts contribute zero. Expert parallelism (``local_expert_offset`` / ``local_num_experts``)
only moves that range.

Per-tensor input (``per_token_scale=False``, FlashInfer's ``QuantConfig(per_token_scale=False)``): the same kernels
with ``unit_a_gs`` / ``row_scales=False``: no row scale is loaded, copied or multiplied, except by the short batches'
gate/up without Scatter (block_m <= 32) and the long batches' weight-major gate/up pairs (w256), which keep the
per-token kernel and read unit row scales (without their row-scale loads those epilogues were slower: 0.5-2% at
H = 2048, M = 8-32; the w256 gate/up about 5%). The outputs equal those of a per-token call whose row scales are
all 1. A calibrated activation scale is the caller's to fold into the gate/up's per-expert ``w1_gs``, as
FlashInfer's per-tensor backends fold it into their ``w1_alpha``.

Options matching FlashInfer's CuTe-DSL backend: ``activation=SiTU(...)``, ``enable_pdl=False``
(serialize kernels and disable schedules that rely on early weight prefetch).

Locality domains (sm_107a, and SM100 / SM103 where the driver reports two; ``locality``): ``weights.localize_weights``
adds copies of the weights in the split layout (w1d / w2d: each expert's first N / 2 rows in die 0's memory, the
second half in die 1's). Where ``schedule_die.DieRules`` says so (sm_107a: ``die_schedule``; SM100 / SM103: the long
batches only), the grouped GEMMs read the copies and run each half's tiles on its die's SMs (``GroupedGemm(die, wsplit)``, from
the probed ``locality.sm_table``): the short batches' weight-major GEMMs, claiming per die, and the long batches'
token-major and CTA-pair GEMMs, in static per-die lists (not the 1-CTA down after a CTA-pair gate/up, which skips
the padding's empty row blocks); the direct path reads the ordinary weights. The plans are kept per split copies
present. The output bits do not depend on any of this.
"""

import contextlib
import dataclasses
import enum
import functools
import math
import weakref
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, NamedTuple

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr

from .activation import ReLU2, SwiGLU, as_activation, is_gated
from .direct import DirectGemm, make_direct_descriptors
from .gemm import GroupedGemm, MaxnregPatchUnused
from .placement import OrderExperts, ScanCounts
from .quantize import RouteInput
from .reduce import CastAccum, ReduceRoutes, mx_reduce_shape, reduce_shape
from .router import SelectExperts
from .scatter import BlockScales, Scatter, ScatterChunks
from .schedule import (
    DIRECT_INLINE_K,
    DOWN_MMA_RPE,
    ROUTE_TOKENS,
    Rules,
    Schedule,
    Tiles,
    atomic_offsets,
    cdiv,
    claim_tiles,
    compact_direct_down,
    down_l2_tiles,
    gate_up_4th_stage,
    rotate_w256,
    DIRECT_CTA_BYTES,
    direct_mx_stages,
    mx_column_pairs,
    mx_gather_32,
    mx_gather_down,
    mx_gather_pairs,
    mx_long_pdl,
    mx_promote_weights,
    mx_reduce_fits_l2,
    mx_relu_pairs,
    mx_relu_tiles,
    mx_trim_down,
    mx_weight_pairs,
    mx_row_candidates,
    mx_fixed_rows,
    mx_wide_rows,
    select_schedule,
    sf_gather_mode,
    two_cta_down,
    weight_evict,
)
from .weights import (
    KernelWeights,
    check_weights,
    mx_weight_args,
    mx_weight_shape,
    view_weights,
)
from . import locality, schedule_die
from . import schedule_sm107 as rubin


def _require(ok, message, exc=ValueError):
    """Raise ``exc(message)`` unless ``ok``: argument checks that hold under ``python -O``."""
    if not ok:
        raise exc(message)


def _check_tensor(name, t, shape, dtypes):
    """A caller's tensor of ``shape`` and one of ``dtypes`` (ValueError / TypeError)."""
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: shape {tuple(t.shape)}, expected {tuple(shape)}")
    if t.dtype not in dtypes:
        raise TypeError(f"{name}: dtype {t.dtype}, expected one of {dtypes}")


# The compute capabilities (major * 10 + minor, as FlashInfer's ``XxxConfig.supported(arch)``) the kernels run on, all
# with tcgen05: datacenter Blackwell, sm_100a (B200 / GB200) and sm_103a (B300 / GB300), and Rubin, sm_107a. CuTeDSL
# compiles for the GPU it runs on; with the same schedule the GEMMs' PTX is the same for sm_100a and sm_107a (the
# block-scaled MMA with K 64 per instruction). The SM count and the shared memory per SM and per CTA come from the
# device (CuteMoE); the schedule rules were tuned on SM100 (B200: 148 SMs, 228 KB per SM, 227 KB per CTA), plus
# sm_107a's own (VR NVL72: 212 SMs, the same shared memory; schedule_sm107): weight pairs in the short batches,
# MMAs of K 128 (instruction descriptor bit 3, sm_107a only) and other CTA-pair limits in the long batches.
SUPPORTED_ARCHS = (100, 103, 107)


def supported(arch):
    """Whether the kernels run on compute capability ``arch`` (major * 10 + minor, e.g. 100)."""
    return arch in SUPPORTED_ARCHS


def check_support(experts, topk, hidden, inter):
    """Raise ValueError for a shape the kernels do not support: the hidden size H a multiple of 256 (the gate/up's K
    tile), the intermediate size I a multiple of 128 (the token-major gate/up's 256 rows; the down GEMM's K tile 128
    where 256 does not divide I), 1 <= topk <= min(E, 32) (SelectExperts ranks a token's routes in one warp), E <= 1024
    (ScatterChunks: a CTA's threads cover max(chunk, E))."""
    if (
        hidden <= 0
        or inter <= 0
        or hidden % 256
        or inter % 128
        or not 1 <= topk <= min(experts, 32)
        or experts > 1024
    ):
        raise ValueError(
            f"unsupported MoE shape: H={hidden} (positive multiple of 256), I={inter} (positive multiple of 128), "
            f"topk={topk} (1 <= topk <= min(E, 32)), E={experts} (E <= 1024)"
        )


def _value_key(v):
    """``v`` if it compares by value (numbers, strings, None, enums, types, frozen dataclasses, tuples or lists of
    these), else ``_NO_KEY``."""
    if v is None or isinstance(v, (bool, int, float, str, enum.Enum, type)):
        return v
    if isinstance(v, (tuple, list)):
        items = tuple(_value_key(x) for x in v)
        return _NO_KEY if _NO_KEY in items else (type(v).__name__,) + items
    if dataclasses.is_dataclass(v) and v.__dataclass_params__.frozen:
        return v
    return _NO_KEY


_NO_KEY = object()


def _config_key(op):
    """A kernel object's configuration for the compile cache: its class and every attribute its constructor set that
    compares by value, so that a compiled kernel is reused only for an identically configured object (two CuteMoE
    objects of different E or topk share no kernel built for the other)."""
    return (type(op).__name__,) + tuple(
        (k, kv)
        for k, v in sorted(vars(op).items())
        if (kv := _value_key(v)) is not _NO_KEY
    )


def _spec_key(specs):
    """The launch arguments' types for the compile cache: pointers' element types and alignments (``make_ptr``'s
    assumed_align, kept only privately by CuTeDSL's pointer), scalars' types."""
    return tuple(
        (s.dtype, s.align)
        if isinstance(s, _A)
        else "call"
        if isinstance(s, _V)
        else (s.dtype, getattr(s, "_assumed_align", None))
        if hasattr(s, "dtype")
        else type(s).__name__
        for s in specs
    )


_COMPILED = {}  # (device index, argument types, configuration) -> (op, compiled): a device's own module


def _compile(key, op, *args):
    if key not in _COMPILED:
        try:
            fn = cute.compile(op, *args)
        except (
            MaxnregPatchUnused
        ):  # gemm.py's register cap: the public launch bounds from now on
            fn = cute.compile(op, *args)
        _COMPILED[key] = (op, fn)
    return _COMPILED[key]


_PTRS: dict[
    tuple, object
] = {}  # (address, dtype, align) -> pointer argument (make_ptr): launch arguments by address, any object
_PTRS_MAX = 8192  # cleared when full (the arguments in use stay valid: a pointer is only its address and type)


def _ptr_at(addr, dtype, align=16):
    k = (addr, dtype, align)
    p = _PTRS.get(k)
    if p is None:
        if len(_PTRS) >= _PTRS_MAX:
            _PTRS.clear()
        p = _PTRS[k] = make_ptr(
            dtype, addr, cute.AddressSpace.gmem, assumed_align=align
        )
    return p


def _ptr(t, dtype, align=16):
    return _ptr_at(t.data_ptr(), dtype, align)


def _dense(t):
    """``t`` if contiguous at a 16-byte aligned address, else such a copy: FlashInfer's packs guarantee neither, the
    kernels assume both (16-byte loads; their pointer arguments are declared 16-byte aligned)."""
    return (
        t
        if t.is_contiguous() and t.data_ptr() % 16 == 0
        else t.clone(memory_format=torch.contiguous_format)
    )


I32, F32, BF16, U8 = cutlass.Int32, cutlass.Float32, cutlass.BFloat16, cutlass.Uint8
# the caller's topk_weights types (as FlashInfer's cute_dsl: FP32, BF16, FP16), converted to FP32 by the routing kernel
ROUTE_WEIGHT_TYPES = {
    torch.float32: F32,
    torch.bfloat16: BF16,
    torch.float16: cutlass.Float16,
}
FP4, FP8 = cutlass.Float4E2M1FN, cutlass.Float8E4M3FN


def token_bucket(m, max_tokens):
    """The batch size whose static sizes a batch of ``m`` tokens uses (the gate/up's tile table and eroute's stride,
    ``GroupedGemm(max_tiles=, tokens=)``): the next power of two, at most ``max_tokens``. Powers of two compile exactly
    as a batch of their own size; other M reuse their bucket's kernels."""
    return min(1 << (m - 1).bit_length(), max_tokens)


class _V:
    """A launch argument taken from the call: ``f(call) -> argument`` (``_Call``)."""

    __slots__ = ("f",)

    def __init__(self, f):
        self.f = f


class _A(_V):
    """A launch argument: the call's tensor ``name`` as a pointer (``_arg``); ``Plan.args`` updates it from the
    tensor's address alone."""

    __slots__ = ("name", "dtype", "align")

    def __init__(self, name, dtype, align):
        super().__init__(lambda c: _ptr(getattr(c, name), dtype, align))
        self.name, self.dtype, self.align = name, dtype, align


@functools.cache  # (immutable: one per name, type and alignment)
def _arg(name, dtype, align=16):
    """The call's tensor ``name`` as a pointer argument."""
    return _A(name, dtype, align)


# the call tensors whose addresses make a call's key (CuteMoE.__call__), in its order; _Call's "wts" is the plan's
_KEY_FIELDS = (
    "q",
    "sf",
    "gs",
    "win",
    "ids",
    "out",
    "w1",
    "w1_sf",
    "w1_gs",
    "w2",
    "w2_sf",
    "w2_gs",
    "w1d",
    "w1d_sf",
    "w2d",
    "w2d_sf",
)
_KEY_INDEX = {n: i for i, n in enumerate(_KEY_FIELDS)}


class _Call(NamedTuple):
    """The tensors of one call: the input (q, sf, gs), the caller's routing weights (win) and ids, the weights the
    kernels read (the routing kernel's copy of the caller's, skipped routes zeroed), the output and the six weight
    tensors. ``dummy``: placeholders for compiling."""

    q: Any
    sf: Any
    gs: Any
    win: Any
    ids: Any
    wts: Any
    out: Any
    w1: Any
    w1_sf: Any
    w1_gs: Any
    w2: Any
    w2_sf: Any
    w2_gs: Any
    w1d: Any = None
    w1d_sf: Any = None
    w2d: Any = None
    w2d_sf: Any = None
    dummy: bool = False


class WeightLayout(NamedTuple):
    """The call's weights against the split layout (``CuteMoE._weights``): w1 / w2 in it on their dies' memory (the die
    schedule's: themselves or their split copies w1d / w2d), and w1 / w2 themselves split ("split"; else a copy or
    none). Plans are per layout (``CuteMoE.plan``)."""

    w1_die: bool = False
    w2_die: bool = False
    w1_split: bool = False
    w2_split: bool = False


ORDINARY = WeightLayout()  # the ordinary weights (no split layout)


class _Build(NamedTuple):
    """Per-plan values the builders share (``CuteMoE._build``)."""

    m: int
    base: int  # expert parallelism: local expert = id - base
    wdt: object  # the caller's routing weights' type
    g: dict  # CuteMoE._geometry(m)
    stream: object
    local: WeightLayout = ORDINARY


class _Choices(NamedTuple):
    """The grouped paths' launch choices for a batch (``CuteMoE._grouped_choices``)."""

    pdl: bool  # the short batches' PDL chain
    ranked: bool  # short batches: SelectExperts ranks the routes (ecount)
    gu_claim: int  # claim_tiles of the gate/up and down GEMMs (0: round-robin)
    dn_claim: int
    place: int  # the gate/up places its tiles (GroupedGemm place_tiles): 0 no (the Scatter), 1 no Scatter, 2 early
    ns: bool  # no Scatter (place 1)
    sf_gather: int  # the gate/up's activation block scales (GroupedGemm x_sf_gather)
    count_active: bool = False  # publish nonempty experts for the down GEMM
    short_columns: bool = False  # two gate/up weight slots per CTA


class _GemmSpec(NamedTuple):
    """Tile geometry, kernel options and the weight argument for one projection."""

    tiles: Tiles
    kw: dict
    weights: str

    def build(self, n, k, bm, act):
        t = self.tiles
        return GroupedGemm(n, k, bm, t.block_n, t.block_k, t.stages, act, **self.kw)


class _Workspace:
    """Zeroed byte buffers by name, each as large as any batch size up to ``max_tokens`` needs (``CuteMoE._sizes``);
    plans of different M share them (one call at a time: the counts are left at zero for the next call)."""

    def __init__(self, sizes, device):
        self.bufs = {
            k: torch.zeros(v, dtype=torch.uint8, device=device)
            for k, v in sizes.items()
            if v
        }

    # the buffers whose counts a call's kernels leave at zero for the next call: SelectExperts' per-expert ranks
    # (ecount) and atomic totals (partial), the grouped GEMMs' tile and rank claims (claims)
    COUNTERS = ("ecount", "partial", "claims")

    def view(self, name, shape, dtype=torch.uint8):
        n = math.prod(shape) * dtype.itemsize
        b = self.bufs[name]
        assert n <= b.numel(), f"workspace {name}: {n} > {b.numel()} bytes ({shape})"
        return b[:n].view(dtype).view(shape)

    def zero_counters(self):
        """Zero the counters (``COUNTERS``) on the current stream: after a call whose kernels were queued only in part
        (a launch raised), the kernels that would have zeroed them never run."""
        for name in self.COUNTERS:
            if name in self.bufs:
                self.bufs[name].zero_()


class Plan:
    """The kernels of one batch size and routing weights' type (``CuteMoE.plan``). ``sched``: the schedule (tiles and
    stages of the last launch of each projection, including the weight-major alternative when both are queued);
    ``mid_unit``: the intermediate quantized with block scales only (else per token, the direct path at
    512 <= I <= 768); ``fused_finalize``."""

    def __init__(self, m, fused):
        self.m, self.fused_finalize = m, fused
        self.sched, self.mid_unit, self.rows = None, True, 0
        self.accum = None
        self.cast_queued = False
        self.output = _arg("out", BF16)
        self.wts = None  # the routing kernel's copy of the caller's weights
        self.launches = []  # (compiled, argument specs: constants and _V)
        self.descs = {}  # direct path: TMA descriptors per weight tensors
        self.desc_of = {}  # which -> (gemm, a_q, a_sf, weight names)
        self._key = self._args = (
            None  # the last call's addresses and every launch's arguments (args)
        )
        self._by_key = self._other = None

    def desc(self, c, which, dummy):
        """The direct GEMM's TMA descriptors (make_direct_descriptors) for the call's weights, built on first use (so a
        CUDA graph capture needs ``CuteMoE.warmup(weights=)`` or a call with the same weight tensors first)."""
        if c.dummy:
            return _ptr(dummy, cutlass.Int64, 64)
        gemm, a_q, a_sf, wn, sfn = self.desc_of[which]
        w, w_sf = getattr(c, wn), getattr(c, sfn)
        key = (which, w.data_ptr(), w_sf.data_ptr())
        if key not in self.descs:
            if (
                torch.cuda.is_current_stream_capturing()
            ):  # (the copy would be captured as a graph node)
                raise RuntimeError(
                    "CuteMoE: the direct path's TMA descriptors of these weights are copied to the "
                    "device on their first call, which a CUDA graph capture cannot do: call "
                    "CuteMoE.warmup(ms, weights=) or call with these weights before capturing"
                )
            self.descs[key] = make_direct_descriptors(gemm, a_q, a_sf, w, w_sf)
        return _ptr(self.descs[key], cutlass.Int64, 64)

    def args(self, key, make_call):
        """Every launch's arguments for a call whose tensors are at the addresses ``key`` (``_KEY_FIELDS``): built on
        the first call; afterwards only the arguments of the tensors that moved are replaced (pointers cached by
        address, ``_ptr_at``), and the direct path's descriptors (other ``_V``) looked up again."""
        if key == self._key:
            return self._args
        if self._args is None:
            c = make_call()
            self._args = [
                [s.f(c) if isinstance(s, _V) else s for s in specs]
                for _, specs in self.launches
            ]
            self._by_key = [
                [] for _ in _KEY_FIELDS
            ]  # key index -> (launch, position, dtype, align)
            self._other = []  # (launch, position, _V): recomputed from the call when anything moved
            for li, (_, specs) in enumerate(self.launches):
                for pos, s in enumerate(specs):
                    if isinstance(s, _A):
                        if (
                            s.name in _KEY_INDEX
                        ):  # else the plan's own buffer (wts): fixed
                            self._by_key[_KEY_INDEX[s.name]].append(
                                (li, pos, s.dtype, s.align)
                            )
                    elif isinstance(s, _V):
                        self._other.append((li, pos, s))
        else:
            # the call-dependent arguments first (a direct descriptor lookup can raise, e.g. under a capture): nothing
            # is replaced unless all of them succeed, so the arguments always match self._key
            c = make_call() if self._other else None
            other = [(li, pos, s.f(c)) for li, pos, s in self._other or ()]
            args = self._args
            for i, (a, b) in enumerate(zip(key, self._key, strict=False)):
                if a != b:
                    for li, pos, dt, al in self._by_key[i]:
                        args[li][pos] = _ptr_at(a, dt, al)
            for li, pos, v in other:
                args[li][pos] = v
        self._key = key
        return self._args


_SIZES = {}


_SHARED: "weakref.WeakValueDictionary[Any, CuteMoE]" = weakref.WeakValueDictionary()


def shared_moe(num_experts, topk, hidden_size, intermediate_size, **kwargs):
    """The ``CuteMoE`` of these arguments on their device, shared by every caller asking for the same ones (FlashInfer:
    the runners of all the layers of a shape) while any of them holds it: one workspace, which is sized for
    ``max_tokens`` (for the unfused finalize it holds the padded routed BF16 rows), instead of one per layer. Its calls
    must not overlap: one stream at a time, as the layers of a model run."""
    dev = torch.device(kwargs.get("device") or "cuda")
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    kwargs["device"] = dev
    key = (
        num_experts,
        topk,
        hidden_size,
        intermediate_size,
        repr(sorted(kwargs.items())),
    )
    moe = _SHARED.get(key)
    if moe is None:
        moe = CuteMoE(num_experts, topk, hidden_size, intermediate_size, **kwargs)
        _SHARED[key] = moe
    return moe


class CuteMoE:
    """CuTeDSL block-scaled MoE for every batch size up to ``max_tokens`` (see the module docstring).

    Args:
        num_experts, topk, hidden_size, intermediate_size: E, routes per token, H, I (``check_support``).
        max_tokens: The largest batch; the workspace is allocated once for it (FlashInfer's tune_max_num_tokens).
        use_fused_finalize: The fused finalize (module docstring; every batch size).
        activation: The gated activation (``activation.py``: SwiGLU(alpha, beta, limit), SwiGLUStep, GeGLU, GeGLUTanh,
            SiTU(gate_scale, linear_scale), or FlashInfer's objects of these names, as ``MoEConfig(activation=)``);
            None: the plain SwiGLU.
        enable_pdl: Launch with PDL (FlashInfer's ``ExecutionConfig(enable_pdl=)``; None: True). False: serialize
            launches and disable MX gather choices that rely on early weight prefetch.
        per_token_scale: The input's scales (FlashInfer's ``QuantConfig(per_token_scale=)``): True, per-token (a row
            scale per token, ``gs``); False, per-tensor (unit global scale, no row scales: ``gs`` is None).
        local_expert_offset, local_num_experts: Expert parallelism (FlashInfer's ``ExpertConfig`` fields): this rank
            holds experts [offset, offset + local) of ``num_experts``; the weights are those local experts, the
            ids global; routes to other ranks' experts are skipped, so the output is this rank's part of the sum (the
            communication between ranks is the caller's, as in FlashInfer).
        device: The CUDA device (default: the current one): the plans are compiled and the kernels launched there (on
            its current stream), whatever the current device; the call's tensors must be on it.

    Calls: ``moe(q, sf, gs, weights, topk_ids=, topk_weights=)``, see ``__call__``. The first call of a batch size and
    routing weights' type builds its ``Plan`` (compiling kernels not compiled yet in this process, and on the direct path the
    weights' TMA descriptors): ``warmup`` (or ``plan``, or a call) before capturing a CUDA graph. One call at a time per
    object (its workspace; the expert counts are left at zero for the next call), as one ``MoELayer`` per stream in
    FlashInfer; the weights come with each call, so one object can serve every layer of a shape.
    """

    def __init__(
        self,
        num_experts,
        topk,
        hidden_size,
        intermediate_size,
        max_tokens=8192,
        *,
        use_fused_finalize=False,
        activation=None,
        enable_pdl=None,
        per_token_scale=True,
        mx=False,
        local_expert_offset=0,
        local_num_experts=None,
        device=None,
    ):
        # E: this rank's experts (the weights, counts and buffers); E_total: all experts (the routes per expert that
        # select_schedule's rules use, the routing width)
        self.E_total = num_experts
        self.E = num_experts if local_num_experts is None else local_num_experts
        self.base = local_expert_offset
        _require(
            self.base >= 0 and self.E >= 1 and self.base + self.E <= num_experts,
            f"local experts [{self.base}, {self.base + self.E}) outside the {num_experts} experts",
        )
        self.topk, self.H, self.I = topk, hidden_size, intermediate_size
        self.activation = as_activation(activation)
        # gated: gate/up weights of 2I rows (gate and up interleaved per 8); non-gated (ReLU2): the I up rows
        self.gated = is_gated(self.activation)
        self.N1 = 2 * intermediate_size if self.gated else intermediate_size
        check_support(num_experts, topk, hidden_size, intermediate_size)
        _require(max_tokens >= 1, f"max_tokens={max_tokens}: at least 1")
        self.max_tokens = max_tokens
        self.fused_finalize = use_fused_finalize
        self.enable_pdl = enable_pdl is not False
        # per-tensor input: the kernels take no row scales (GroupedGemm / DirectGemm unit_a_gs, Scatter /
        # ScatterChunks / RouteInput row_scales=False). Except the gate/up without Scatter (block_m <= 32, route_rows)
        # and the w256 gate/up: there the per-token kernel reads unit row scales from ``_ones`` (_queue_gate_up)
        self.row_scales = bool(per_token_scale)
        self.mx = mx
        self.x_dtype = FP8 if mx else FP4
        self.sf_dtype = cutlass.Float8E8M0FNU if mx else FP8
        self.x_pack = 1 if mx else 2
        self.sf_vec = 32 if mx else 16
        self.mx_vector_scales = mx and hidden_size % (16 * self.sf_vec) == 0
        if mx:
            _require(not per_token_scale, "MXFP8 has no row scales")
            _require(
                isinstance(self.activation, ReLU2)
                or (isinstance(self.activation, SwiGLU) and self.activation.plain),
                "Firefly MX supports plain SwiGLU and ReLU2",
            )
        dev = torch.device("cuda") if device is None else torch.device(device)
        # an index-less "cuda" is the current device, so the weights' devices compare equal
        self.dev = (
            torch.device(dev.type, torch.cuda.current_device())
            if dev.index is None
            else dev
        )
        # (the object's device: its current stream fills the buffers below)
        with torch.cuda.device(self.dev):
            capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # the workspace and the constants below are filled by kernels, which a capture only records: they would hold
            # nothing until a replay (a plan built inside a capture writes nothing to the device, _tokens_arg)
            raise RuntimeError(
                "CuteMoE: construct it before a CUDA graph capture (through FlashInfer: call the layer once first)"
            )
        props = torch.cuda.get_device_properties(self.dev)
        if not supported(props.major * 10 + props.minor):
            raise ValueError(
                f"CuteMoE: {props.name} (compute capability {props.major}.{props.minor}); the kernels need "
                f"datacenter Blackwell or Rubin (tcgen05): {', '.join(f'SM{a}' for a in SUPPORTED_ARCHS)}"
            )
        # the SM count, shared memory per SM and the most a CTA can opt in to (B200: 148, 233472, 232448)
        self.sms, self.sm_bytes = (
            props.multi_processor_count,
            props.shared_memory_per_multiprocessor,
        )
        self.cta_smem = props.shared_memory_per_block_optin
        self.l2_bytes = getattr(props, "L2_cache_size", 0)
        # sm_107a: its own rules (weight pairs, K-128 MMAs, CTA-pair limits, ...), on top of SM100's; with two locality
        # domains (always on sm_107a) the die rules of the architecture for weights split on the dies' memory
        self.sm107 = (props.major, props.minor) == (10, 7)
        if self.sm107 and mx:
            self.reduce_words = (
                props.regs_per_multiprocessor // props.max_threads_per_multi_processor
            )
        # BF16 atomic rounding errors grow with the number of additions.
        # Limit local fan-in to twelve for BF16 sums. Narrow outputs have
        # less averaging and reach the error budget first.
        self.sum_f32 = (
            mx and self.sm107 and use_fused_finalize and min(self.E, topk) > 12
        )
        # One warp converts 256 values. Leave larger grids to the
        # regular copy once a single resident wave no longer covers it.
        self.cast_groups = (
            self.sms * (props.max_threads_per_multi_processor // 256) * 8
            if self.sum_f32 and self.enable_pdl
            else 0
        )
        self.ld = self.sm107 or locality.supported(self.dev)
        # MX uses its own row and column choices. The architecture's
        # NVFP4 rules can select formats incompatible with MX scales.
        self.rules = rubin.Rules() if self.sm107 and not mx else Rules()
        # MX reorders column groups after selecting the row plan, so
        # only the counter space depends on domain support at this point.
        self.die_rules = (
            schedule_die.DieRules(
                self.sm107, self.cta_smem, (props.major, props.minor) == (10, 3)
            )
            if self.ld and not mx
            else None
        )
        # the tile counters (Rules / DieRules.claim_words; _claims) and the TMA descriptor copies (_tmaps; long_pdl:
        # the PDL down GEMM's copies in a second half)
        self.claim_words = (
            schedule_die.DieRules.claim_words(self.sms)
            if self.ld
            else self.rules.claim_words(self.sms)
        )
        # Short MX projections can both promote weights before the PDL wait.
        extra = mx or self.rules.long_pdl(self.H)
        self.tmap_bytes = (4 if extra else 2) * self.sms * 512
        key = (
            num_experts,
            self.E,
            topk,
            hidden_size,
            intermediate_size,
            max_tokens,
            use_fused_finalize,
            self.sms,
            self.sm_bytes,
            self.cta_smem,
            self.gated,
            self.sm107,
            self.ld,
            self.mx,
            self.mx and self.enable_pdl,  # MX gather can replace the staged input.
        )
        if key not in _SIZES:
            sizes = {}
            for m in range(1, max_tokens + 1):
                for k, v in self._sizes(m).items():
                    sizes[k] = max(sizes.get(k, 0), v)
            _SIZES[key] = sizes
        self.ws = _Workspace(_SIZES[key], self.dev)
        self._dummy = torch.zeros(4, dtype=torch.int32, device=self.dev)
        self._mtab = torch.arange(
            max_tokens + 1, dtype=torch.int32, device=self.dev
        )  # M at index M (_tokens_arg)
        # per-tensor input: unit row scales for the gate/up without Scatter (a token's) and the w256 gate/up (a padded
        # routed row's: at most M * topk + E * 256 rows) (_queue_gate_up)
        self._ones = (
            None
            if self.row_scales or mx
            else torch.ones(
                max_tokens * topk + self.E * 256 if self.gated else max_tokens,
                dtype=torch.float32,
                device=self.dev,
            )
        )
        d = self._dummy
        self._dc = _Call(*(d,) * (len(_Call._fields) - 1), dummy=True)
        self._plans = {}
        self._wok = {}  # the weights checked (addresses and layouts) -> their split copies on the dies (_weights)

    # ------------------------------------------------------------------------------------------------------ geometry

    def _geometry(self, m, local=ORDINARY):
        """The schedule and the grouped paths' row geometry of a batch of ``m`` tokens, for weights of the split layout
        ``local`` (``WeightLayout``), with whether each GEMM's weights run by die where they are split on the dies'
        memory (``die_w1`` / ``die_w2``: ``DieRules.by_die``; the GEMMs also need the SM table, ``_die_table``). By die
        the long batches' gate/up pairs follow ``schedule_sm107.two_cta_gate_up(die=)`` and ``DieRules.gate_up_w256``;
        ``_sizes`` covers both layouts' geometries."""
        E, N1, H, T, rules, dr = (
            self.E,
            self.N1,
            self.H,
            self.topk,
            self.rules,
            self.die_rules,
        )
        direct_ok = rules.direct_ok()
        # the split layout's direct limits come with the die rules; without them (no two locality domains) the split
        # layout only remaps the tiles, under the ordinary limits
        if local.w1_split and dr is not None:
            direct_ok = dr.direct_ok(direct_ok)
        compact_down = not self.sm107 and compact_direct_down(
            m, N1, T, H, self.sms, self.sm_bytes
        )
        # (routes per expert: of all experts)
        s = select_schedule(
            m,
            N1,
            T,
            H,
            self.E_total,
            direct=self.gated and not self.mx,
            gated=self.gated,
            sms=self.sms,
            sm_smem=self.sm_bytes,
            direct_ok=direct_ok,
            compact_down=compact_down,
            bm32_rpe=rules.bm32_rpe(self.I),
        )
        if self.mx:
            if (self.gated or self.sm107) and m <= 4:
                capacity = self.sms, self.sm_bytes, self.cta_smem
                packed = self._mx_k64(direct=True)
                gu = direct_mx_stages(m * T, N1, H, *capacity, packed=packed)
                dn = direct_mx_stages(
                    m * T,
                    H,
                    self.I,
                    *capacity,
                    packed=packed,
                    down=True,
                    relu_l2=None if self.gated else self.l2_bytes,
                )
                if gu and dn:
                    return dict(
                        s=Schedule(
                            True,
                            1,
                            Tiles(128, 128, gu),
                            Tiles(128, 128, dn),
                            False,
                            True,
                        ),
                        routes=m * T,
                    )
            long = not s.launch_pdl
            bm = s.block_m
            if (
                not long
                and self.gated
                and bm == 64
                and mx_gather_32(m, T, self.E_total)
            ):
                bm = 32
            overlap = False
            if not self.gated:
                short, overlap = mx_relu_tiles(m, T, H, self.E_total, self.sm_bytes)
                if long and short:
                    long, bm = False, 64
            # Thin gathers benefit from a deeper pipeline beyond one
            # turn of 16 activation rows, 128 weight rows and two scale
            # atoms per K128 stage. Shorter ReLU tiles batch two boxes.
            bk = 128 if long or self.gated else 256
            if bm == 16 and not self.gated:
                stages = (self.cta_smem - 3072) // ((bm + 128) * 128 + 2 * 512)
                if min(H, self.I) > stages * 128:
                    bk = 128
            # Thin gathers can reuse the same boxes with smaller K tiles.
            thin = self.sm107 and bm == 16
            gu = Tiles(
                256 if long else 128, 128 if thin or (bm == 64 and overlap) else bk, 2
            )
            down = Tiles(128, bk if self.I % bk == 0 else 128, 2)
            s = Schedule(False, bm, gu, down, False, not long)
        g = dict(s=s, routes=m * T)
        if s.direct:
            g["compact_down"] = compact_down
            return g
        bm, long = s.block_m, not s.launch_pdl
        by_die = (m, T, E, self.E_total, N1, H, self.I, long, bm, self.fused_finalize)
        die_w1 = (
            local.w1_die
            and dr is not None
            and dr.by_die(*by_die, split=local.w1_split)
            and dr.gate_up(m, T, self.E_total, self.gated)
        )
        die_w2 = (
            local.w2_die and dr is not None and dr.by_die(*by_die, split=local.w2_split)
        )
        # long batches: the token-major gate/up as CTA pairs where two_cta_gate_up, the experts padded to 256 rows;
        # Non-gated projections with a partial N tile use a single CTA on NVFP4.
        wm_gu = wm_dn = check_density = False
        if self.mx and long:
            wm_gu, wm_dn, check_density = mx_weight_pairs(
                H,
                self.I,
                self.gated,
                self.fused_finalize,
                self.cta_smem,
                m * T,
                self.E_total,
            )
            # The device compares global route slots with local padded
            # rows. Only use that density estimate on a full expert set.
            if check_density and self.E_total != E:
                wm_gu = check_density = False
        elif self.mx and bm == 64:
            wm_gu = mx_gather_pairs(
                H,
                N1,
                E,
                self.sms,
                self.cta_smem,
                self.gated,
                dense=self.E_total == E
                and m * T > (bm // 2) * E
                and not weight_evict("GU", m),
                prefetch=self.enable_pdl
                and not self.fused_finalize
                and self.E_total == E,
            )
            wm_dn = wm_gu and (
                not self.gated
                or (
                    not self.fused_finalize
                    and self.E_total == E
                    and mx_gather_down(m, T, E, H, self.I, self.sms, self.cta_smem)
                )
            )
        two = (
            long
            and not wm_gu
            and (self.mx or self.gated or self.I % 256 == 0)
            and (
                mx_relu_pairs(m, T, N1, H, self.E_total, self.cta_smem)
                if self.mx and not self.gated
                else rules.two_cta_gate_up(m, T, H, N1, self.E_total, die_w1)
            )
        )
        w256 = down_w256 = False
        if long and not self.mx:
            w256, down_w256 = rules.w256(
                m,
                T,
                H,
                self.I,
                self.E_total,
                two=two,
                gated=self.gated,
                fused=self.fused_finalize,
                die_w1=die_w1,
                die_w2=die_w2,
                die_rules=dr,
            )
            two = two or w256
        # long batches: the down GEMM as token-major CTA pairs (Rules.down_pairs); by die after a 1-CTA gate/up not
        # where DieRules.long_down says so (then fused: 1-CTA token-major; unfused: weight-major, as CTA pairs where
        # two_cta_down)
        # Either orientation of the first pair can supply both row
        # blocks to the wide down projection. A narrow fused store
        # cannot consume the empty half of a token-major pair.
        mx_wide = long and wm_dn and (wm_gu or two) and mx_wide_rows(m, T, self.E_total)
        # ReLU already limits padding when pairing the first projection.
        # Share one weight load over both halves of its existing row pair.
        if (
            two
            and wm_dn
            and not self.gated
            and not self.fused_finalize
            and self.E_total == E
        ):
            mx_wide = True
        if two and not mx_wide and (self.gated or self.fused_finalize):
            wm_dn = False
        if self.sum_f32 and long:
            # Weight-major pairs add directly from registers. Staging
            # FP32 rows in shared memory would halve the pipeline depth.
            wm_dn = True
            mx_wide = mx_wide or two
        dpair = (
            long
            and not down_w256
            and not wm_dn
            and rules.down_pairs(m, T, H, self.I, self.E_total, self.fused_finalize)
            and not (die_w2 and not dr.long_down(H, two))
        )
        # w256 over the pair table (Rules.gate_up_pair_table): the rows padded to 128 as without the pairs (each pair
        # an expert's 128-row blocks two by two, ScatterChunks(pairs)), so that a down GEMM not over the pair table
        # itself keeps its plan (rows padded to 256 make it skip their empty halves in a static order); where the down
        # runs over the table, or is the w256 down (which takes the 256-row pairs as they are), the rows padded to 256
        # cost it nothing and the gate/up enumerates its pairs directly
        tbl = w256 and not dpair and not down_w256 and rules.gate_up_pair_table()
        # A table pair takes precedence over the independent down
        # projection's throughput rule. Resolve both here so FC1's
        # early trigger and FC2's launch use the same pair decision.
        if long and not self.fused_finalize and not (dpair or wm_dn or down_w256):
            wm_dn = two_cta_down(m, T, H, self.I, E, mx=self.mx)
        # Both projections consume the row table chosen by scatter.
        # A token-major gate/up uses one CTA per 128 rows, pairing the
        # CTAs only for separate reduction with a 256-row down tile.
        schedule_rows = (
            self.mx
            and long
            and wm_dn
            and not (two or dpair or check_density)
            and self.E_total == E
            and (wm_gu or not self.gated)
            and mx_row_candidates(
                m, T, E, H, self.I, self.sms, self.cta_smem, wm_gu, self.fused_finalize
            )
        )
        # Weight-major pairs split the input rows across CTAs. Allow
        # twice as many gathers when scale rows fill whole vectors
        # and the packed weight stride spans whole promotion units.
        passes = 32 if wm_gu and self.mx_vector_scales else 16
        gather_input = (
            (not self.mx or cdiv(N1, s.gate_up.block_n) <= passes) if long else wm_gu
        )
        # With seven full tiles per expert, even one extra tile per
        # expert cannot reduce the density below seven eighths.
        # Keep expert ordering without launching alternate grids.
        check_rows = schedule_rows and m * T < 7 * 128 * E
        order_experts = schedule_rows and wm_gu and gather_input and N1 % 512 == 0
        fixed_rows = (
            self.sm107
            and check_rows
            and order_experts
            and self.gated
            and not self.fused_finalize
            and mx_fixed_rows(H, self.cta_smem)
        )
        if fixed_rows:
            check_rows = mx_wide = False
        pad = 2 * bm if (two and not tbl) or mx_wide else bm
        rows = cdiv(m * T + E * (pad - 1), pad) * pad
        if check_rows and wm_gu:
            # At one block per expert the narrow bound can fall just
            # short of one pair per expert. Reserve the missing rows.
            rows = max(rows, 2 * bm * E)
        mb = token_bucket(m, self.max_tokens)
        g.update(
            bm=bm,
            long=long,
            gather_input=gather_input,
            two=two,
            w256=w256,
            tbl=tbl,
            # the rows padded to 256 (the gate/up pairs without their table): the down GEMM skips the empty halves
            # (the w256 down: pairs them as they are)
            two_rows=pad == 2 * bm,
            dpair=dpair,
            down_w256=down_w256,
            # the pair table (ScatterChunks(pairs)): the token-major down pairs', the gate/up's, the w256 down's over
            # rows padded to 128
            ptab=dpair or tbl or (down_w256 and pad == bm),
            wm_dn=wm_dn,
            wm_gu=wm_gu,
            check_density=check_density,
            check_rows=check_rows,
            # Group similar tails to limit how far the static CTA pairs
            # drift apart when processing two column groups per tile.
            order_experts=order_experts,
            fixed_rows=fixed_rows,
            mx_wide=mx_wide,
            die_w1=die_w1,
            die_w2=die_w2,
            pad=pad,
            rows=rows,
            tiles=rows // bm,
            chunks=cdiv(m, ROUTE_TOKENS),
            mb=mb,
            # the gate/up's tile table (place_tiles) holds the bucket's tiles
            tiles_cap=max(rows, cdiv(mb * T + E * (pad - 1), pad) * pad) // bm,
        )
        return g

    def _sizes(self, m):
        """Workspace bytes by buffer for a batch of ``m`` tokens (an upper bound of what ``_build`` views): for ordinary
        weights and, where the GPU has die rules, every ``WeightLayout`` of the two layers (``localize_weights`` keeps
        a layer ordinary where its split allocation falls back). ``_geometry(local)`` depends on the layout through the
        split gate/up's direct limits and, in long batches only, through whether each GEMM runs by die
        (``DieRules.by_die``, there whatever ``split``). So four layouts cover all sixteen: the ordinary and the split
        weights (on sm_107a the grouped path where the direct one would read the split layout, the die schedule's pair
        limits and long downs; on SM100 / SM103 the gate/up pairs by die, ``DieRules.gate_up_w256``, whose rows can pad
        to 256 where the ordinary weights' pad to 128 over their table, or the other way round), and either GEMM alone
        by die (a pair table where neither of those has one, or a larger one: the gate/up's pairs without the dies and
        a down by die)."""
        layouts = (ORDINARY,)
        if self.die_rules is not None:
            layouts += (
                WeightLayout(True, True, True, True),
                WeightLayout(True, False, True, False),
                WeightLayout(False, True, False, True),
            )
        sz = {}
        for local in layouts:
            for k, v in self._sizes_of(m, local).items():
                sz[k] = max(sz.get(k, 0), v)
        return sz

    def _sizes_of(self, m, local):
        g = self._geometry(m, local)
        E, N1, H, fused = self.E, self.N1, self.H, self.fused_finalize
        s, routes = g["s"], g["routes"]
        sz = dict(ids=routes * 4, wts=routes * 4)
        accum = 4 * m * H if self.sum_f32 else 0
        if s.direct:
            unit = not s.fuse_quantization
            sz.update(
                q=m * H // self.x_pack,
                sf=m * (H // (4 * self.sf_vec)) * 512,
                gs=0 if self.mx else m * 4,
                mid=routes * (self.I // self.x_pack if unit else N1),
                mid_sf=routes * (self.I // (4 * self.sf_vec)) * 512 if unit else 0,
                routed=accum if fused else (routes + 1) * H * 2,
                claims=16 if self.mx and self.sm107 else 0,
            )
            return sz
        rows, tiles, bm, long = g["rows"], g["tiles"], g["bm"], g["long"]
        if self.mx:
            sfm = 2 if bm <= 32 else 0
        else:
            sfm = 3 if long else sf_gather_mode(m, bm, H)
        k2 = self.I  # the intermediate's width (the down GEMM's K)
        sz.update(
            count=8 if self.mx and (bm == 16 or g["check_rows"]) else 4,
            experts=tiles * 4,
            limits=tiles * 4,
            tbase=tiles * 4,
            inverse=routes * 4,
            tmaps=self.tmap_bytes,
            claims=4 * self.claim_words,
            partial=(g["chunks"] + 1) * E * 4 if long else 0,
            eroute=E * g["mb"] * 4 if not long and bm <= 32 else 0,
            ecount=0 if long else E * 4,
            q=0
            if sfm == 2
            else rows * 4
            if g["gather_input"]
            else rows * H // self.x_pack,
            sf=0
            if sfm == 2
            else rows * H // self.sf_vec
            if sfm == 3
            else rows * 4
            if sfm == 1
            else tiles * (H // (4 * self.sf_vec)) * 512,
            gs=0 if self.mx else rows * 4,
            q2=rows * k2 // self.x_pack,
            sf2=tiles * (k2 // (4 * self.sf_vec)) * 512,
            routed=accum if fused else (rows + 1) * H * 2,
            rtok=rows * 4 if fused else 0,
            rwt=rows * 4 if fused else 0,
            # the down GEMM's pair tiles (count, then each pair's first block; at most tiles of them)
            pairs=(tiles + 1) * 4 if g["ptab"] else 0,
        )
        return sz

    # ---------------------------------------------------------------------------------------------------------- plans

    def plan(self, m, weights_dtype=torch.float32, local=ORDINARY):
        """The ``Plan`` of a batch of ``m`` tokens whose routing weights (topk_weights) are of ``weights_dtype`` (FP32,
        BF16 or FP16) for weights of the split layout ``local`` (``_weights``: w1 / w2 split on their dies' memory, w1 /
        w2 themselves split), built on first use."""
        _require(
            1 <= m <= self.max_tokens,
            f"M={m} outside 1..{self.max_tokens} (max_tokens)",
        )
        _require(
            weights_dtype in ROUTE_WEIGHT_TYPES,
            f"routing weights of {weights_dtype}",
            TypeError,
        )
        local = WeightLayout(*local)
        key = (m, weights_dtype, local)
        if key not in self._plans:
            # compiled, and its buffers made, on this object's device
            with torch.cuda.device(self.dev):
                self._plans[key] = self._build(
                    m, ROUTE_WEIGHT_TYPES[weights_dtype], local
                )
        return self._plans[key]

    def warmup(
        self,
        ms=None,
        *,
        weights_dtypes=(torch.float32,),
        weights=None,
    ):
        """Build the plans of the batch sizes ``ms`` (default: every M up to max_tokens) for the routing weights' types
        ``weights_dtypes`` before their first call, compiling the kernels this
        process has not compiled yet; with ``weights`` (``KernelWeights`` or a weight view), also the direct path's
        TMA descriptors of those weights. A first call does both otherwise, and a CUDA graph capture cannot: the
        descriptors are copied to the device. The plans are per split copies of the weights (``_weights``): without
        ``weights``, those of weights without them. Returns the number of kernels compiled."""
        ms = range(1, self.max_tokens + 1) if ms is None else ms
        c = None
        local = ORDINARY
        if weights is not None:
            w, _, local = self._weights(weights)
            d = self._dummy
            c = _Call(d, d, d, d, d, d, d, *w)
        n = len(_COMPILED)
        with torch.cuda.device(self.dev):
            for m in ms:
                for wd in weights_dtypes:
                    pl = self.plan(m, wd, local)
                    for which in pl.desc_of if c is not None else ():
                        pl.desc(c, which, self._dummy)
        return len(_COMPILED) - n

    def _add(self, pl, op, specs, stream):
        """Queue the kernel ``op`` with the argument ``specs`` (constants and ``_V``), compiled once per process per
        device and configuration (the device, the arguments' types and ``_config_key(op)``; its placeholder arguments
        built only then); returns the op compiled for it."""
        if not self.enable_pdl:  # the same kernel launched without PDL (gemm.use_pdl)
            op.no_pdl = True
        key = (self.dev.index, _spec_key(specs), _config_key(op))
        if key in _COMPILED:
            op, compiled = _COMPILED[key]
        else:
            args = [s.f(self._dc) if isinstance(s, _V) else s for s in specs]
            op, compiled = _compile(key, op, *args, stream)
        pl.launches.append((compiled, list(specs)))
        return op

    def _build(self, m, wdt=F32, local=ORDINARY):
        """The ``Plan`` of a batch of ``m`` tokens: the direct path (``_build_direct``) or the grouped paths
        (``_build_grouped``), its kernels compiled and queued in launch order, for weights with the split copies
        ``local``."""
        g = self._geometry(m, local)
        pl = Plan(m, self.fused_finalize)
        pl.sched = g["s"]
        if self.sum_f32:
            # The fused down projection never needs the routed BF16 rows.
            pl.accum = self.ws.view("routed", (m, self.H), torch.float32)
            pl.output = _ptr(pl.accum, F32)
        # the routing kernel's copy of the caller's weights (0 for skipped routes)
        pl.wts = self.ws.view("wts", (m, self.topk), torch.float32)
        # the caller's weights' type, read by the routing kernel (SelectExperts / RouteInput); expert parallelism:
        # local = id - base
        b = _Build(
            m,
            self.base,
            wdt,
            g,
            cuda.CUstream(torch.cuda.current_stream(self.dev).cuda_stream),
            local,
        )
        if g["s"].direct:
            self._build_direct(pl, b)
        else:
            self._build_grouped(pl, b)
        groups = m * (self.H // 256)
        if pl.accum is not None and groups <= self.cast_groups:
            pl.cast_queued = True
            self._add(
                pl,
                CastAccum(self.enable_pdl),
                [pl.output, _arg("out", BF16), I32(groups)],
                b.stream,
            )
        return pl

    def _build_direct(self, pl, b):
        """M <= 4 (``select_schedule``): [RouteInput ->] DirectGemm gate/up -> DirectGemm down [-> ReduceRoutes]."""
        E, N1, H, T = self.E, self.N1, self.H, self.topk
        m, base, wdt, stream = b.m, b.base, b.wdt, b.stream
        act, fused, ws, dummy = (
            self.activation,
            self.fused_finalize,
            self.ws,
            self._dummy,
        )
        s, routes = pl.sched, b.g["routes"]
        f32, bf16 = torch.float32, torch.bfloat16
        # fuse_quantization (512 <= I <= 768): the down GEMM quantizes the BF16 intermediate per token; else
        # (direct_unit_stages, select_schedule) the gate/up quantizes it with block scales only (DirectGemm unit_out,
        # the grouped paths' numbers) and the down loads it through the TMA
        unit = not s.fuse_quantization
        pl.mid_unit = unit
        q, sf, gs = (
            ws.view("q", (m, H // self.x_pack)),
            ws.view("sf", (m, H // (4 * self.sf_vec), 512)),
            dummy if self.mx else ws.view("gs", (m,), f32),
        )
        mid = (
            ws.view("mid", (routes, self.I // self.x_pack))
            if unit
            else ws.view("mid", (routes, N1 // 2), bf16)
        )
        mid_sf = (
            ws.view("mid_sf", (routes, self.I // (4 * self.sf_vec), 512))
            if unit
            else dummy
        )
        routed = (
            dummy if fused else ws.view("routed", (routes + 1, H), bf16)[1:]
        )  # row -1: zeros (skipped routes)
        # The gate/up CTA can read a whole row while streaming weights.
        # Up to this width each thread loads at most four activation
        # vectors and one scale word, including the wider MX operands.
        inline = H <= DIRECT_INLINE_K
        if not inline:
            # RouteInput waits before triggering gate/up, which can then
            # prefetch weights using the caller's ids before its own wait.
            op = RouteInput(
                H,
                num_experts=E,
                topk=T,
                fused=fused,
                base=base,
                win_dtype=wdt,
                row_scales=self.row_scales,
                mx=self.mx,
            )
            self._add(
                pl,
                op,
                [
                    _arg("q", U8),
                    _arg("sf", U8, 4),
                    _arg("gs", F32, 4),
                    _ptr(q, U8),
                    _ptr(sf, U8),
                    _ptr(gs, F32),
                    _arg("ids", I32),
                    _arg("wts", F32),
                    pl.output,
                    _arg("win", wdt),
                    I32(m),
                ],
                stream,
            )

        def row_scale_or_counter(op, offset, scales):
            # Below one gate/up block per SM the cost of claiming is
            # exposed without enough weight traffic to amortize it.
            if not self.sm107 or routes * (N1 // 128) < self.sms:
                return scales
            if not (op.mx_k64 and op.wsplit and routes * (op.n // 128) < 32768):
                return scales
            # Use gate/up transfer bytes as a lower bound on its full
            # prefetch footprint. Down can overlap the gate/up work.
            if (
                op.act
                and 2 * (op.kt * op.stage_bytes + DIRECT_CTA_BYTES) <= self.sm_bytes
            ):
                return scales
            # A two-stage down pipeline exposes the cost of claiming
            # before the first weight prefetch.
            if not op.act and op.stages <= 2:
                return scales
            if op.n % 256 or not op.unit_a_gs or op.x_quant:
                return scales
            table = locality.sm_table(self.dev)
            if table is None:
                return scales
            op.die_mask = tuple(table.mask)
            buf = ws.view("claims", (4,), torch.int32)
            return _ptr(buf[offset : offset + 1], I32, 4)

        # no L2 evict_first on the direct path (the grouped paths: weight_evict)
        gu = DirectGemm(
            N1,
            H,
            s.gate_up.block_k,
            s.gate_up.stages,
            True,
            T,
            trigger_late=True,
            input_weights_dtype=wdt if inline else None,
            zero_output=inline and fused,
            unit_out=unit,
            unit_a_gs=not self.row_scales,
            activation=act,
            num_experts=E,
            base=base,
            wsplit=b.local.w1_split,
            mx=self.mx,
            mx_k64=self._mx_k64(direct=True),
        )
        pl.desc_of["gu"] = (
            gu,
            None if inline else q,
            None if inline else sf,
            "w1",
            "w1_sf",
        )
        mid_t = U8 if unit else BF16
        self._add(
            pl,
            gu,
            [
                row_scale_or_counter(
                    gu, 2, _arg("gs", F32, 4) if inline else _ptr(gs, F32)
                ),
                _arg("w1_gs", F32),
                _arg("ids", I32),
                _ptr(mid, mid_t),
                _V(lambda c: pl.desc(c, "gu", dummy)),
                _ptr(mid_sf, U8) if unit else _ptr(gs, BF16),
                _arg("wts", F32) if inline else _ptr(dummy, F32),
                _arg("q", U8) if inline else None,
                _arg("sf", U8, 4) if inline else None,
                _arg("win", wdt) if inline else None,
                pl.output if inline and fused else None,
                I32(routes),
                I32(E),
            ],
            stream,
        )
        kd = self.I
        # (fused: the routes added into the output with their routing weights, rw_ptr)
        dn = DirectGemm(
            H,
            kd,
            s.down.block_k,
            s.down.stages if unit else kd // s.down.block_k,
            False,
            1,
            x_quant=not unit,
            compact_sf=not self.mx and b.g["compact_down"],
            unit_a_gs=unit,
            fused_out=T if fused else 0,
            sum_f32=self.sum_f32,
            num_experts=E,
            base=base,
            wsplit=b.local.w2_split,
            mx=self.mx,
            mx_k64=self._mx_k64(direct=True),
        )
        pl.desc_of["dn"] = (
            dn,
            mid if unit else None,
            mid_sf if unit else None,
            "w2",
            "w2_sf",
        )
        self._add(
            pl,
            dn,
            [
                row_scale_or_counter(dn, 3, _arg("w2_gs", F32)),
                _arg("w2_gs", F32),
                _arg("ids", I32),
                pl.output if fused else _ptr(routed, BF16),
                _V(lambda c: pl.desc(c, "dn", dummy)),
                _ptr(dummy, BF16) if unit else _ptr(mid, BF16),
                _arg("wts", F32) if fused else _ptr(dummy, F32),
                None,
                None,
                None,
                None,  # gate/up only: q, sf, route weights, output to clear
                I32(routes),
                I32(E),
            ],
            stream,
        )
        if fused:
            return
        # Only RouteInput publishes all routing weights before the down
        # projection triggers reduction. Inline weights need the PDL wait.
        red = ReduceRoutes(
            H,
            T,
            128,
            1,
            inverse=False,
            launch_pdl=s.launch_pdl,
            prefetch_weights=self.mx and not inline,
        )
        self._add(
            pl,
            red,
            [
                _ptr(routed, BF16),
                _arg("wts", F32),
                pl.output,
                _ptr(dummy, I32),
                _ptr(dummy, I32),
                I32(m),
            ],
            stream,
        )

    def _build_grouped(self, pl, b):
        """The short (PDL) and long batches: SelectExperts [-> ScanCounts] [-> Scatter / ScatterChunks] -> gate/up
        GEMM -> down GEMM [-> ReduceRoutes] (the module docstring): first every decision (the launch choices,
        ``_grouped_choices``; the GEMMs', ``_gate_up_spec`` / ``_down_spec``), then the workspace views
        (``_grouped_views``) and the kernels in launch order.

        The gate/up epilogue quantizes its SwiGLU output with a unit second-level scale (block scales only, as
        FlashInfer prims_ts; GroupedGemm act); the down GEMM then neither loads nor multiplies row scales (unit_a_gs)."""
        c = self._grouped_choices(b)
        v = self._grouped_views(pl, b, c)
        self._queue_routing(pl, b, c, v)
        if b.g["check_density"]:
            # Both orientations consume the same 128-row table. Queue
            # complementary launches so graph replay can change routing
            # without a host readback or a second scatter.
            dense = b._replace(g=dict(b.g, wm_gu=False))
            alt = self._gate_up_spec(dense, c)
            self._queue_gate_up(pl, b, c, v, alt)
        branches = (b,)
        if b.g["check_rows"]:
            # The grid that does not match the scatter's choice exits
            # before touching any outputs or clearing routing counters.
            branches = tuple(
                b._replace(
                    g=dict(
                        b.g, mx_wide=wide, two_rows=wide, two=wide and not b.g["wm_gu"]
                    )
                )
                for wide in (False, True)
            )
        up_branches = branches
        if b.g["check_rows"] and self.fused_finalize and not self.gated:
            # Each 128-row tile can use the same single-CTA up projection
            # for either padding. Only the down projection needs a choice.
            up_branches = (b._replace(g=dict(b.g, check_rows=False)),)
        for up in up_branches:
            self._queue_gate_up(pl, up, c, v, self._gate_up_spec(up, c))
        for down in branches:
            self._queue_down(pl, down, c, v, self._down_spec(down, c))

    def _grouped_choices(self, b):
        """The grouped paths' launch choices for a batch (``_Choices``): tile claiming, the gate/up's tile placement,
        the gate/up's activation block-scale source."""
        E, N1, H, T = self.E, self.N1, self.H, self.topk
        m, g = b.m, b.g
        s, routes, bm, long = g["s"], g["routes"], g["bm"], g["long"]
        pdl = s.launch_pdl
        # tiles from which the grouped GEMMs claim (claim_tiles), from an upper bound on the launch's row blocks. The
        # gate/up claims only while an expert's routes fit a token tile on average (routes < E * bm).
        sms = self.sms
        rb = routes // bm + min(routes, E)
        gu_claim = (
            claim_tiles(s.gate_up.block_n, H, sms, rb * cdiv(N1, s.gate_up.block_n))
            if pdl and s.gate_up.block_n == 128 and routes < self.E_total * bm
            else 0
        )
        if (
            not gu_claim
            and pdl
            and not long
            and not any(b.local)
            and self.rules.gate_up_claim(m, H)
        ):
            gu_claim = 1  # sm_107a: long tiles claimed from the first wave on (schedule_sm107.gate_up_claim)
        dn_claim = (
            claim_tiles(s.down.block_n, self.I, sms, rb * cdiv(H, s.down.block_n))
            if pdl
            else 0
        )
        if self.mx:
            if g["wm_gu"]:
                gu_claim = 0  # The two CTAs must visit the same tiles.
            if g["wm_dn"]:
                dn_claim = 0
            short_columns = (
                not long
                and g["wm_gu"]
                and g["gather_input"]
                and bm == 64
                and self.E_total == E
                and mx_column_pairs(N1, E, sms)
            )
            # The gather warps bring each token's exponent bytes with the data.
            ns = bm <= 32
            # Count active experts only when both projections have enough
            # work to claim even with fully packed tiles. Each expert can
            # receive at most one route from each token.
            count_active = (
                bm == 16
                and self.E_total == E
                and g["mb"] > bm
                and gu_claim > 0
                and dn_claim > 0
                and routes // bm * (N1 // 128) >= gu_claim
                and routes // bm * (H // 128) >= dn_claim
            )
            return _Choices(
                pdl,
                not long,
                gu_claim,
                dn_claim,
                int(ns),
                ns,
                2 if ns else 0,
                count_active,
                short_columns,
            )
        # short batches: SelectExperts ranks each route within its expert (atomics on ecount, zero on entry); the
        # Scatter (block_m 64) or the gate/up through eroute (block_m <= 32) turns ranks into rows; ReduceRoutes, or
        # the down GEMM with the fused finalize, zeroes ecount for the next call.
        ranked = not long
        # short batches: every gate/up CTA places the tiles itself from the expert counts (GroupedGemm place_tiles;
        # CTA 0 publishes the table for the down GEMM), instead of the Scatter. block_m <= 32: no Scatter
        # (SelectExperts lists each expert's routes in eroute; the gate/up gathers rows and block scales by token);
        # block_m 64: the Scatter still copies the rows but triggers right after its wait. Only where the CTA's table
        # fits next to the gate/up's stages without fewer CTAs per SM, else the Scatter places (block_m 64 with 4
        # stages fills the shared memory).
        # The table and eroute's stride are static: sized for the batch's token_bucket (tiles_cap tiles, stride mb).
        place = 0
        if ranked and pdl:
            gu0 = s.gate_up
            if gate_up_4th_stage(gu_claim, bm, gu0.block_k, H):
                gu0 = gu0._replace(stages=4)

            def gu_smem(**kw):
                return GroupedGemm(
                    N1,
                    H,
                    bm,
                    gu0.block_n,
                    gu0.block_k,
                    gu0.stages,
                    True,
                    launch_pdl=pdl,
                    activation=self.activation,
                    **({"unit_a_gs": not self.row_scales} | kw),
                ).smem_bytes()

            b0 = gu_smem(x_sf_gather=sf_gather_mode(m, bm, H))
            b1 = (
                gu_smem(
                    x_sf_gather=2,
                    x_gather=True,
                    route_rows=T,
                    place_tiles=1,
                    max_tiles=g["tiles_cap"],
                    tokens=g["mb"],
                    place_experts=E,
                    unit_a_gs=False,  # (the per-token kernel, _queue_gate_up)
                )
                if bm <= 32
                else gu_smem(
                    x_sf_gather=sf_gather_mode(m, bm, H),
                    place_tiles=2,
                    max_tiles=g["tiles_cap"],
                    place_experts=E,
                )
            )
            if b1 <= self.cta_smem and min(2, self.sm_bytes // b1) == min(
                2, self.sm_bytes // b0
            ):
                place = 1 if bm <= 32 else 2
        ns = place == 1  # no Scatter
        # gate/up activation block scales (sf_gather_mode): the scatter's row-major copy for the long batches' token-
        # major GEMM (its MMA's A scales, rearranged by the scale warps; w256: BlockScales' 128x4 blocks of the same
        # size) and for mode 3, packed per tile for mode 0; mode 1: each row's token
        sf_gather = 3 if long else 2 if ns else sf_gather_mode(m, bm, H)
        return _Choices(pdl, ranked, gu_claim, dn_claim, place, ns, sf_gather)

    def _grouped_views(self, pl, b, c):
        """The grouped paths' workspace views for a batch (``_Workspace.view``; the plan's rows in ``pl.rows``)."""
        E, H = self.E, self.H
        g, ws, dummy, fused = b.g, self.ws, self._dummy, self.fused_finalize
        rows, tiles, long = g["rows"], g["tiles"], g["long"]
        i32, f32, bf16 = torch.int32, torch.float32, torch.bfloat16
        pl.rows = rows
        k2 = self.I  # the intermediate's width (the down GEMM's K)
        v = SimpleNamespace(
            count=ws.view(
                "count", (2 if c.count_active or g["check_rows"] else 1,), i32
            ),
            experts=ws.view("experts", (tiles,), i32),
            limits=ws.view("limits", (tiles,), i32),
            inverse=ws.view("inverse", (g["routes"],), i32),
            # the tile counters (gate/up, down), each left at zero by its launch
            claims=ws.view("claims", (self.claim_words,), i32)
            if c.gu_claim or c.dn_claim or b.local.w1_die or b.local.w2_die
            else dummy,
            partial=ws.view("partial", ((g["chunks"] + 1) * E,), i32)
            if long
            else dummy,
            eroute=ws.view("eroute", (E * g["mb"],), i32) if c.ns else dummy,
            tbase=ws.view("tbase", (tiles,), i32) if c.place else dummy,
            pairs=ws.view("pairs", (tiles + 1,), i32) if g["ptab"] else dummy,
            ecount=ws.view("ecount", (E,), i32) if c.ranked else dummy,
            # The gather path keeps one Int32 token per padded
            # row. MX still stages its scales in the packed TMA layout.
            q=dummy
            if self.mx and c.ns
            else ws.view("q", (rows, 4))
            if g["gather_input"]
            else ws.view("q", (rows, H // self.x_pack)),
            sf=(
                ws.view("sf", (rows, H // self.sf_vec))
                if c.sf_gather == 3
                else ws.view("sf", (rows,), i32)
                if c.sf_gather == 1
                else dummy
                if c.sf_gather == 2
                else ws.view("sf", (tiles, H // (4 * self.sf_vec), 512))
            ),
            gs=dummy if self.mx else ws.view("gs", (rows,), f32),
            # Intermediate with block scales packed per tile, no row scales.
            q2=ws.view("q2", (rows, k2 // self.x_pack)),
            sf2=ws.view("sf2", (tiles, k2 // (4 * self.sf_vec), 512)),
            # row -1 (in front of the rows, never written): zeros, read by ReduceRoutes for skipped routes (inverse -1)
            routed=dummy if fused else ws.view("routed", (rows + 1, H), bf16)[1:],
            # fused finalize: each routed row's token and routing weight (Scatter(fused)), for the down GEMM's adds
            rtok=ws.view("rtok", (rows,), i32) if fused else dummy,
            rwt=ws.view("rwt", (rows,), f32) if fused else dummy,
        )
        v.counts = v.ecount if c.ranked else v.partial
        return v

    def _queue_routing(self, pl, b, c, v):
        """The routing kernel (the caller's ids), the long batches' ScanCounts and the scatter."""
        E, H, T = self.E, self.H, self.topk
        m, base, wdt, g, stream = b.m, b.base, b.wdt, b.g, b.stream
        bm, long, pad, mb, fused, pdl = (
            g["bm"],
            g["long"],
            g["pad"],
            g["mb"],
            self.fused_finalize,
            c.pdl,
        )
        rpc, warps = (ROUTE_TOKENS, 4) if long else (1, 1)
        # ids outside [0, E) are skipped (FlashInfer TRT-LLM's routing skips ids outside the rank's
        # experts): not counted or ranked, inverse -1 (ReduceRoutes reads the zero row in front of routed), their
        # weights copied as 0 (the caller's may be NaN); with the fused finalize and no Scatter, a token whose slot 0
        # is skipped has its output row zeroed here (the gate/up's gather warps zero the rows of slot-0 routes)
        zero = H if c.ns and fused else 0
        op = SelectExperts(
            E,
            T,
            rpc,
            warps,
            partial=long,
            launch_pdl=pdl,
            ranks=c.ranked,
            eroute=mb if c.ns else 0,
            zero_out=zero,
            base=base,
            win_dtype=wdt,
            atomic_offsets=atomic_offsets(m, long),
        )
        self._add(
            pl,
            op,
            [
                _arg("ids", I32),
                _arg("wts", F32),
                _ptr(v.count, I32),
                _ptr(v.counts, I32),
                _ptr(v.inverse, I32),
                _ptr(v.eroute, I32, 4),
                pl.output,
                _arg("win", wdt),
                I32(m),
            ],
            stream,
        )
        if long and not atomic_offsets(m, long):
            op = ScanCounts(E, pair_experts=self.mx)
            self._add(pl, op, [_ptr(v.partial, I32), I32(g["chunks"])], stream)
        table = v.pairs
        if g["order_experts"]:
            # Long indexed batches need neither the per-tile placement
            # buffer nor a pair table. Reuse the former for the order.
            assert self.E_total == E and g["tiles"] >= E
            assert not (c.place or c.ns or g["ptab"])
            table = self.ws.view("tbase", (E,), torch.int32)
            row = 0 if atomic_offsets(m, long) else g["chunks"]
            self._add(
                pl,
                OrderExperts(E),
                [_ptr(v.partial, I32), _ptr(table, I32, 4), I32(row)],
                stream,
            )
        # Each scattered scale word touches its own 32-byte sector.
        # With indexed input the coalesced pass also removes the row-copy
        # warps from scatter, so it pays off at half the local volume.
        min_scales = (2 if g["gather_input"] else 4) << 20
        block_scales = g["w256"] or (
            self.mx_vector_scales
            and long
            and m * T * E * (H // self.sf_vec) >= min_scales * self.E_total
        )
        # The intermediate is unused until FC1. Borrow its prefix for
        # row indices when neither gather nor fused output keeps them.
        rtok = v.rtok
        if block_scales and not fused and not g["gather_input"]:
            rtok = v.q2
        # scatter of the input rows
        if long:  # per chunk (ScatterChunks); max(chunk, E) threads per CTA
            ch = ROUTE_TOKENS * T  # a routing CTA's routes (128 at topk 8)
            op = ScatterChunks(
                H,
                T,
                num_experts=E,
                chunk=ch,
                pad_m=pad,
                # at least 32 routes per CTA (ranks by warp match: ScatterChunks.warp_rank; Cohere North-Mini-Code 1.0,
                # topk 8: 4 tokens instead of 2, 0.977-0.996x the time at M = 1024-16384) and 64 threads per expert
                tokens_per_cta=max(
                    min(ROUTE_TOKENS, 1 << (-(-32 // T) - 1).bit_length()),
                    2,
                    1 << (-(-max(ch, E) // 64) - 1).bit_length(),
                ),
                fused=fused,
                base=base,
                row_scales=self.row_scales,
                pairs=g["ptab"],
                mx_gather=self.mx and g["gather_input"],
                block_scales=block_scales,
                totals_first=atomic_offsets(m, long),
                check_rows=g["check_rows"],
                token_major_up=not g["wm_gu"],
                order_experts=g["order_experts"],
                mx=self.mx,
            )
        else:
            # about 128 CTAs (up to 8 tokens per CTA)
            op = Scatter(
                H,
                T,
                bm,
                tokens_per_cta=min(8, max(1, m // 128)),
                num_experts=E,
                rowtok=c.sf_gather == 1,
                sf_linear=c.sf_gather == 3,
                fused=fused,
                early=c.place == 2,
                mx=self.mx,
                mx_gather=g["gather_input"],
                base=base,
                row_scales=self.row_scales,
            )
        if not c.ns:
            # the scatter also takes the routing weights and stores the rows' tokens and weights (fused finalize; the
            # Scatter also zeroes the output rows there, ScatterChunks leaves that to the gate/up: zero_rows)
            self._add(
                pl,
                op,
                [
                    _arg("q", U8),
                    _arg("sf", U8, 4),
                    _arg("gs", F32, 4),
                    _ptr(v.inverse, I32),
                    _ptr(v.q, U8),
                    _ptr(v.sf, U8),
                    _ptr(v.gs, F32),
                    _arg("ids", I32),
                    _ptr(v.counts, I32),
                    _ptr(v.experts, I32),
                    _ptr(v.limits, I32),
                    _ptr(v.count, I32),
                    _arg("wts", F32, 4),
                    _ptr(rtok, I32, 4),
                    _ptr(v.rwt, F32, 4),
                    pl.output,
                ]
                + ([_ptr(table, I32, 4)] if long else [])
                + [I32(m)],
                stream,
            )
        if block_scales:
            self._add(
                pl,
                BlockScales(H, self.sf_vec),
                [
                    _arg("sf", U8, 16),
                    _ptr(v.q if g["gather_input"] else rtok, I32, 4),
                    _ptr(v.count, I32),
                    _ptr(v.sf, U8, 16),
                    I32(m),
                    I32(g["tiles"]),
                ],
                stream,
            )

    def _tokens_arg(self, m):
        """An Int32 [1] holding M, for the long batches' gate/up that zeroes the output's M rows (zero_rows): a slice of
        the table filled at construction, so that building a plan writes nothing to the device (inside a CUDA graph
        capture such a write would only happen at a replay, and a call before it would read 0)."""
        return self._mtab[m : m + 1]

    @staticmethod
    def _most_stages(n, k, bm, tiles, act, cap, **kw):
        """The most stages (2-16) of ``tiles`` (block_n, block_k) whose ``GroupedGemm(n, k, bm, ..., act, **kw)`` fits
        ``cap`` bytes of shared memory."""
        return max(
            st
            for st in range(2, 17)
            if GroupedGemm(
                n, k, bm, tiles.block_n, tiles.block_k, st, act, **kw
            ).smem_bytes()
            <= cap
        )

    def _claims(self, v, gemm, die, pairs):
        """A grouped GEMM's tile counters (``claims``, ``claim_words`` Int32): ``gemm`` "gu" / "dn" at 0 / 1; by die
        (GroupedGemm(die), ``DieRules.claim_words``) the 1-CTA GEMMs' blocks of 6 at 8 / 16 and the CTA pairs'
        (``pairs``) blocks of ``schedule_die.pair_claim_words`` (a rank slot per pair) from 32."""
        if not die:
            return v.claims[0:1] if gemm == "gu" else v.claims[1:2]
        if pairs:
            n = schedule_die.pair_claim_words(self.sms)
            return (
                v.claims[32 : 32 + n] if gemm == "gu" else v.claims[32 + n : 32 + 2 * n]
            )
        return v.claims[8:14] if gemm == "gu" else v.claims[16:22]

    def _gate_up_spec(self, b, c):
        """The gate/up GEMM's launch decisions (``_GemmSpec``): the schedule's tiles, 5 stages as CTA pairs, a 4th stage
        where it claims (gate_up_4th_stage); by die (``_die_table`` and the geometry's ``die_w1``) over the split
        layout, else ``wsplit`` over it (claiming from the first wave in short batches); on sm_107a's rules weight
        pairs (their K tile and the most stages that fit) or K 256 x 8 stages at block_m 16, and by die without weight
        pairs the most stages of ``DieRules.cta_smem`` or K 256 in the device's shared memory (``DieRules.gate_up_k256``).
        Long batches trigger the down GEMM's PDL launch at the start where ``_long_down_pdl``."""
        E, N1, H, T = self.E, self.N1, self.H, self.topk
        m, g, rules, dr = b.m, b.g, self.rules, self.die_rules
        bm, long, two, mb = g["bm"], g["long"], g["two"], g["mb"]
        fused, pdl, ns, place, sf_gather = (
            self.fused_finalize,
            c.pdl,
            c.ns,
            c.place,
            c.sf_gather,
        )
        gu = g["s"].gate_up
        if two and not self.mx:
            gu = gu._replace(
                stages=5
            )  # 2-CTA (half the weight rows per CTA): 5 stages fit
        if g["w256"]:
            # weight-major pairs: 128 weight rows per CTA at K 256, 5 stages
            gu = Tiles(128, 256, 5)
        if gate_up_4th_stage(c.gu_claim, bm, gu.block_k, H):
            # a 4th stage (it fits since the SwiGLU epilogue needs no scratch) where the launch claims its tiles and
            # the K loop has at least 8 stages of K 512 (gate_up_4th_stage)
            gu = gu._replace(stages=4)
        gu_ev = weight_evict("GU", m, H // 512 if gu.block_k == 512 else 0, long, bm)
        if g["tbl"]:
            gu_ev = False  # (the pair table's tiles: no next-row-block expert at hand)
        # per-tensor input: the gate/up loads no row scales (unit_a_gs), except without Scatter (route_rows) and as
        # w256: there the per-token kernel reads unit row scales (self._ones), the one compiled for per-token input.
        # Their epilogues without the row-scale loads were 0.5-2% slower (H = 2048, I = 512-768, M = 8-32), the w256
        # gate/up about 5% (DeepSeek V4.1 Flash at M = 16384)
        unit_gs = not self.row_scales and (self.mx or not ns) and not g["w256"]
        # long batches with the fused finalize: the gate/up's load warp zeroes the output (ScatterChunks' serial pass
        # did before: dsv3 M=16384 54 instead of 17 us), not its epilogue (where H is small the epilogue limits)
        zero_rows = long and fused
        gkw = dict(
            launch_pdl=pdl,
            evict_weights=gu_ev,
            claim_tiles=c.gu_claim,
            x_sf_gather=sf_gather,
            two_cta=two,
            x_gather=g["gather_input"] or ns,
            activation=self.activation,
            route_rows=T if ns else 0,
            place_tiles=place,
            max_tiles=g["tiles_cap"] if place else 0,
            tokens=mb if ns else 0,
            zero_out=(2 * H if self.sum_f32 else H) if ns and fused else 0,
            zero_rows=(2 * H if self.sum_f32 else H) if zero_rows else 0,
            place_experts=E if place else 0,
            token_major=long and not g["w256"],
            pair_table=g["tbl"],
            unit_a_gs=unit_gs,
            # SelectExperts' atomic totals, read by ScatterChunks: zero for the next call
            clear=E if atomic_offsets(m, long) else 0,
            k128=rules.k128(long),
            # sm_107a: the 1-CTA token-major gate/up's weights with the 128 B L2 promotion (not by die, below)
            w_l2_256=rules.gate_up_w_l2_256(H, long, two),
            worker_regs=rules.gate_up_worker_regs(long, self.gated),
            trigger_early=self._long_down_pdl(b),
        )
        if self.mx:
            gkw.update(
                mx=True,
                acc_stages=1 if long else 2,
                density_topk=T if g["check_density"] else 0,
                check_rows=g["check_rows"],
                count_active=c.count_active,
            )
            if g["wm_gu"]:
                gu = gu._replace(block_n=128, block_k=128)
                short_pair = c.short_columns
                long_pair = g["order_experts"] and not g["mx_wide"]
                gkw.update(
                    token_major=False,
                    two_cta=True,
                    launch_pdl=False,
                    # Scatter has published the row table. Down can load
                    # weights while gate/up produces the activations.
                    trigger_early=not fused and self._mx_short_down_pdl(b, c),
                    acc_stages=1 if g["mx_wide"] or long_pair else 2,
                    mx_wide=g["mx_wide"],
                    mx_pair_columns=short_pair or long_pair,
                    mx_overlap_columns=long_pair,
                    # Leave room for activation reuse across column
                    # groups, including wider groups on expanding tiles.
                    evict_weights=self.gated
                    and (short_pair or (N1 <= H and (not long or g["check_density"]))),
                )
            if long and not g["wm_gu"]:
                # A single CTA can use the native descriptor without a
                # per-CTA copy. Keep the larger L2 promotion for pairs.
                gkw["w_l2_256"] = two
            else:
                # Short SM107 grids stream faster without copying the
                # weight descriptor to request a larger promotion size.
                gkw["w_l2_256"] = (long or not self.sm107) and mx_promote_weights(
                    m, T, self.E_total, E, N1, H, self.sms
                )
            # On an indexed gate/up with separate reduction, retain
            # shared weights for adjacent blocks. Fixed weight-major
            # pairs use the down projection's quarter-tile slack.
            if (
                long
                and not fused
                and self.gated
                and self.E_total == E
                and g["gather_input"]
                and not gkw["evict_weights"]
                and (
                    (not g["wm_gu"] and not two)
                    or (
                        g["wm_gu"]
                        and not g["check_density"]
                        and 4 * m * T <= 3 * bm * E
                    )
                )
            ):
                gkw["evict_single"] = True
            skw, wname = self._mx_split_kw(b, 0, N1, gkw)
            gkw.update(skw)
            gu = self._mx_stages(N1, H, bm, gu, True, gkw)
            if gkw.get("mx_pair_columns"):
                # Keep two full pipeline turns even when packed weights
                # leave room for more stages in shared memory.
                turns = H // (2 * gu.block_k)
                _require(turns >= 2, "paired gather requires two full pipeline turns")
                gu = gu._replace(stages=min(gu.stages, turns))
            return _GemmSpec(gu, gkw, wname)
        # the split copy on its dies' memory: by die (short batches claiming per die; long batches in static per-die
        # lists)
        die = self._die_table(b, 0) is not None and g["die_w1"]
        skw, wname = self._split_kw(b, 0, die)
        gkw.update(skw)
        if die:
            # (by die the weights' 256 B promotion stays: their memory is the SM's die's)
            gkw.update(w_l2_256=True)
        elif skw and not long:
            gkw.update(
                claim_tiles=1
            )  # "split": the split layout without the die schedule
        if not long and rules.weight_pair_gate_up(
            m, N1, sf_gather, self.E, self.E_total, self.topk, self.sms, die
        ):
            # weight pairs (never by die): the K tile of weight_pair_gate_up_k (256 at H >= 2048 and block_m <= 32),
            # the most stages that fit the device's shared memory
            gkw["wpair"] = True
            gu = gu._replace(block_k=rules.weight_pair_gate_up_k(H, bm, gu.block_k))
            gu = gu._replace(
                stages=self._most_stages(N1, H, bm, gu, True, self.cta_smem, **gkw)
            )
        elif not long and rules.gate_up_k256(bm, die, self.gated):
            gu = gu._replace(block_k=256, stages=8)
        if not long and die and "wpair" not in gkw:
            # by die without weight pairs: the most stages that fit DieRules.cta_smem (DieRules.gate_up_stages), or
            # K 256 with the most stages of the device's shared memory (DieRules.gate_up_k256)
            refit = dr.gate_up_stages(m, H)
            cap = (
                dr.cta_smem(H, self.cta_smem, False, fused) if refit else self.cta_smem
            )
            if gu.block_k == 512 and dr.gate_up_k256(bm, cap, self.cta_smem, H):
                gu, cap, refit = gu._replace(block_k=256), self.cta_smem, True
            if refit:
                gu = gu._replace(
                    stages=self._most_stages(N1, H, bm, gu, True, cap, **gkw)
                )
        return _GemmSpec(gu, gkw, wname)

    def _queue_gate_up(self, pl, b, c, v, spec):
        """The gate/up GEMM of ``spec`` (``_gate_up_spec``)."""
        N1, H = self.N1, self.H
        m, g, stream = b.m, b.g, b.stream
        bm, long, tiles = g["bm"], g["long"], g["tiles"]
        fused, ns, place, sf_gather = self.fused_finalize, c.ns, c.place, c.sf_gather
        gu = spec.tiles
        op = spec.build(N1, H, bm, True)
        if self.mx and not long and g["gather_input"]:
            # Indexed Scatter publishes its row table at kernel completion.
            assert not op.launch_pdl, "paired gather must wait for Scatter"
        pl.sched = pl.sched._replace(gate_up=gu)
        ones_gs = not self.mx and not self.row_scales and (ns or g["w256"])
        zero_rows = long and fused
        self._grouped(
            pl,
            op,
            # the activation rows: the MoE input's (x_gather; no Scatter) or the scatter's copies; their
            # block scales: the input's (modes 1, 2) or the scatter's copy; row scales likewise
            _arg("q", self.x_dtype, 16)
            if g["gather_input"] or ns
            else _ptr(v.q, self.x_dtype, 32),
            _arg("sf", self.sf_dtype, 16)
            if sf_gather in (1, 2)
            else _ptr(v.sf, self.sf_dtype, 16),
            spec.weights,
            _ptr(self._ones, F32)
            if ones_gs
            else (_arg("gs", F32) if ns and not self.mx else _ptr(v.gs, F32)),
            _ptr(v.q2, U8),
            self._claims(v, "gu", op.die, op.two_cta),
            tiles * cdiv(N1, gu.block_n),
            stream,
            tok=v.eroute
            if ns
            else v.q
            if g["gather_input"]
            else v.sf
            if sf_gather == 1
            else None,
            osf=v.sf2,
            tb=self._tokens_arg(m)
            if zero_rows or g["check_density"]
            else v.tbase
            if place
            else None,
            count=v.pairs if g["tbl"] else None,
            inv=(
                _ptr(pl.accum, I32, 4)
                if self.sum_f32
                else _arg("out", I32, 4)
                if fused
                else _ptr(v.inverse, I32, 4)
            )
            if ns or zero_rows
            else None,
            clr=v.partial if atomic_offsets(m, long) else v.ecount if place else None,
        )

    def _mx_stages(self, n, k, bm, tiles, act, kw):
        """Keep two CTAs when K fits or overlapping their loads pays for
        a shallower pipeline. Gather needs a third warpgroup per CTA."""
        if kw.get("mx_k64"):
            tiles = tiles._replace(block_k=128)
        bk = tiles.block_k
        if bm <= 64 and not kw.get("x_gather"):
            half = GroupedGemm.fit_stages(
                n, k, bm, bk, act, capacity=self.sm_bytes // 2 - 1024, **kw
            )
            # At most a quarter tile of rows leaves little computation
            # to hide the latency of the packed weight stream.
            overlap = (bm <= 32 and kw.get("mx_k64")) or (
                act and not self.gated and bm == 64 and bk == 128
            )
            if half >= 2 and (overlap or half >= cdiv(k, bk)):
                return tiles._replace(stages=half)
        stages = self._most_stages(n, k, bm, tiles, act, self.cta_smem, **kw)
        return tiles._replace(stages=min(stages, 4 * cdiv(k, bk)))

    def _down_spec(self, b, c):
        """The down GEMM's launch decisions (``_GemmSpec``). Long batches where ``Rules.w256``: weight-major
        variable-N CTA pairs (``GroupedGemm(w256=True)``), by die or ``wsplit``. Long batches, fused or as CTA pairs
        (``dpair``): token-major (GroupedGemm.pick_tiles_token_major), by die (the geometry's ``die_w2``) 1-CTA at
        bn 256 with the stages of ``DieRules.long_down_smem``, on sm_107a's rules the pairs over two N tiles
        (wide_down_pairs: K 256, the most stages of sm_107a's shared memory). Else weight-major (GroupedGemm.pick_tiles; unfused long batches as CTA
        pairs where two_cta_down), by die or ``wsplit``; on sm_107a's rules weight pairs (weight_pair_down) and the
        shared memory of short_down_smem / ``DieRules.cta_smem`` / ``DieRules.long_down_smem``. For long batches,
        ``_long_down_pdl`` selects single CTAs and eligible MX weight-major pairs for PDL."""
        E, H, T, k2 = self.E, self.H, self.topk, self.I
        m, g, rules, dr = b.m, b.g, self.rules, self.die_rules
        bm, long, two_rows = g["bm"], g["long"], g["two_rows"]
        fused, ns = self.fused_finalize, c.ns
        dp, wm2 = g["dpair"], g["wm_dn"]
        pdl = c.pdl or self._long_down_pdl(b)
        if self.mx:
            eroute = ns and fused
            tm = long and (fused or dp) and not wm2
            dn = g["s"].down
            if dp:
                dn = dn._replace(block_n=256)
            kw = dict(
                mx=True,
                mx_wide=g["mx_wide"],
                check_rows=g["check_rows"],
                launch_pdl=pdl if long else self._mx_short_down_pdl(b, c),
                unit_a_gs=not fused,
                fused_out=fused,
                sum_f32=self.sum_f32,
                clear=E if fused and not long else 0,
                route_rows=T if eroute else 0,
                token_major=tm,
                two_cta=dp or wm2,
                pair_table=dp,
                skip_empty=two_rows and not dp and not g["mx_wide"],
                claim_tiles=c.dn_claim,
                count_active=c.count_active,
                evict_weights=not dp and not wm2 and weight_evict("DN", m),
                l2_tiles=down_l2_tiles(m, H, k2) if not (long or wm2) else 0,
                acc_stages=1 if dp or g["mx_wide"] else 2,
            )
            if (
                long
                and pdl
                and self.gated
                and not (fused or dp or wm2 or g["wm_gu"] or g["two"])
                and self.E_total == E
                and g["gather_input"]
                and mx_reduce_fits_l2(m, T, H, k2, self.l2_bytes)
            ):
                kw["evict_weights"] = True
            if not long:
                kw["w_l2_256"] = not self.sm107 and mx_promote_weights(
                    m, T, self.E_total, E, H, k2, self.sms
                )
            # Reuse one activation tile across two column pairs. The
            # short paired down already accounts for the setup cost.
            # The sorted narrow grid starts the next tile early.
            # At high density consecutive full tiles favor two
            # accumulators to overlap the larger writeback.
            if self._mx_down_columns(b):
                kw["acc_stages"] = 1
                kw["mx_pair_columns"] = True
                kw["mx_overlap_columns"] = g["check_rows"]
            elif (
                not long
                and self.gated
                and bm == 64
                and g["wm_gu"]
                and not (wm2 or fused or kw["l2_tiles"])
                and pdl
                and self.E_total == E
                and mx_gather_down(
                    m, T, E, H, k2, self.sms, self.cta_smem, paired=False
                )
            ):
                kw["wpair"] = True
                # Both projections share columns. Keep the load warp
                # ahead of the two accumulators without claiming tiles.
                if c.short_columns:
                    kw["claim_tiles"] = 0
            skw, wname = self._mx_split_kw(b, 1, H, kw)
            kw.update(skw)
            dn = self._mx_stages(H, k2, bm, dn, False, kw)
            if (
                bm == 16
                and dn.block_k == 128
                and self.E_total == E
                and mx_trim_down(m, T, E, H, k2, dn.stages, self.sms)
            ):
                kw["trim_x"] = True
            # If K fits in the 128-column pipeline, favor fewer activation
            # loads and wider bulk reductions over a second accumulator.
            if tm and not dp and k2 <= dn.stages * dn.block_k:
                kw["acc_stages"] = 1
                dn = self._mx_stages(H, k2, bm, dn._replace(block_n=256), False, kw)
            die = kw.get("die")
            if die is not None and not long and self.E_total != E:
                kw["exit_if_no_rows"] = True
            # Equal lists keep the domains near the same activation rows.
            # For packed split weights the shorter tail can offset remote
            # reads even with few pipeline turns. Otherwise, two row blocks
            # per weight load amortize remote reads one turn sooner.
            if (
                die is not None
                and die.counts[0] != die.counts[1]
                and long
                and wm2
                and (
                    (self.sm107 and b.local.w2_split and not fused)
                    or (
                        not g["wm_gu"]
                        and k2 >= (3 if g["mx_wide"] else 4) * dn.stages * dn.block_k
                    )
                )
            ):
                kw["even_domains"] = True
            return _GemmSpec(dn, kw, wname)
        # non-gated shapes with 256 not dividing I (e.g. Nemotron 3 Super): the down GEMM's K tiles of 512 / 256, the
        # last one past I filled with zeros by the TMA (GroupedGemm k_tail)
        ktk = {"k_tail": True} if not self.gated and k2 % 256 else {}
        # weight-major (unfused) long batches with at least DOWN_MMA_RPE routes per expert: K tiles of 256 with a K
        # tail (less zero fill past I: Nemotron 3 Super from M=2979) or as CTA pairs with I >= 4096 a multiple of 256
        # (a gated I % 256 == 128 has no K tail: its K tiles stay 128)
        k256 = (
            long
            and m * T >= DOWN_MMA_RPE * E
            and (bool(ktk) or (wm2 and k2 >= 4096 and k2 % 256 == 0))
        )
        if g["down_w256"]:
            # Long batches, unfused (Rules.w256): weight-major variable-N CTA pairs, K 256 x 5 stages and one
            # accumulator (256 TMEM columns), over the pair table where the rows are padded to 128 (else the 256-row
            # pairs as they are); by die over the split copy (static per-die pair lists), else wsplit where w2 itself
            # is split
            die = self._die_table(b, 1) is not None and g["die_w2"]
            skw, wname = self._split_kw(b, 1, die)
            kw = dict(
                two_cta=True,
                w256=True,
                x_gather=True,
                x_sf_gather=3,
                pair_table=not two_rows,
                unit_a_gs=True,
                acc_stages=1,
                k128=rules.k128(long),
                **skw,
            )
            return _GemmSpec(Tiles(128, 256, 5), kw, wname)
        if long and (fused or g["dpair"]):
            # Long batches, fused: token-major (128 tokens x bn weight rows per tile, one CTA per SM, tiles from
            # GroupedGemm.pick_tiles_token_major), each tile row added into its token's output row with one bulk
            # reduce; as CTA pairs over ScatterChunks' pair tiles where down_pairs (else skipping the empty halves of
            # the gate/up pairs' padding). Unfused (down_pairs only): the same CTA pairs, each tile row stored into its
            # routed row with one bulk copy.
            pk = (
                dict(two_cta=True, pair_table=True) if dp else dict(skip_empty=two_rows)
            )
            # by die over the split copy (not skip_empty); 1-CTA by die: bn DieRules.long_down_bn (sm_107a 256, else
            # the default) and the stages of DieRules.long_down_smem
            die = (
                (dp or not two_rows)
                and self._die_table(b, 1) is not None
                and g["die_w2"]
            )
            die1 = bool(die) and not dp
            dbn, dk, dst, acc = GroupedGemm.pick_tiles_token_major(
                H,
                k2,
                cta_smem=dr.long_down_smem() if die1 else self.cta_smem,
                bn=dr.long_down_bn if die1 else None,
                **pk,
                **ktk,
            )
            skw, wname = self._split_kw(b, 1, die)
            pk = dict(pk, k128=rules.k128(long), **skw)
            # sm_107a: two N tiles per pair tile, K 256 and the stages of 327 KB (wide_down_pairs)
            wide = dp and rules.wide_down_pairs(
                H, k2, dbn, bool(ktk), split=bool(skw), fused=fused
            )
            tm = dict(token_major=True, fused_out=fused, unit_a_gs=not fused)
            if wide:
                pk = dict(pk, wide=True)
                dk, acc = 256, 1
                dst = self._most_stages(
                    H,
                    k2,
                    bm,
                    Tiles(dbn, dk, 0),
                    False,
                    rules.max_cta_smem,
                    acc_stages=1,
                    **tm,
                    **pk,
                )
            # (pairs: the evict-first policy follows row blocks, not pair tiles)
            ev = weight_evict("DN", m) and fused and not dp
            kw = dict(
                evict_weights=ev, acc_stages=acc, launch_pdl=pdl, **tm, **pk, **ktk
            )
            return _GemmSpec(Tiles(dbn, dk, dst), kw, wname)
        fkw = (
            dict(fused_out=True, clear=E, unit_a_gs=False)
            if fused
            else dict(unit_a_gs=True)
        )
        if wm2:
            fkw = dict(fkw, two_cta=True)
        fkw = dict(fkw, k128=rules.k128(long))
        # the split copy on its dies' memory: by die (not skip_empty; claiming per die, except the CTA pairs: static
        # per-die lists)
        die = not two_rows and self._die_table(b, 1) is not None and g["die_w2"]
        skw, wname = self._split_kw(b, 1, die)
        fkw = dict(fkw, **skw)
        claim = c.dn_claim
        if skw and not die and not wm2 and not two_rows:
            # "split" without the die schedule: claiming from the first wave; not as CTA pairs, nor after the gate/up
            # pairs (skip_empty: the static order skips the padding's empty row blocks)
            claim = 1
        wpair = not long and rules.weight_pair_down(m, k2, die)
        # the stages' shared memory: short batches short_down_smem, by die DieRules.cta_smem; long batches by die 1-CTA
        # DieRules.long_down_smem, else the device's
        if die:
            cap = (
                (dr.long_down_smem() if not wm2 else self.cta_smem)
                if long
                else dr.cta_smem(H, self.cta_smem, True, fused)
            )
        else:
            cap = (
                self.cta_smem
                if long
                else rules.short_down_smem(m, H, k2, bm, wpair, self.cta_smem)
            )
        dk, dst, acc = GroupedGemm.pick_tiles(
            H,
            k2,
            bm,
            False,
            tile_stages=long,
            sm_smem=self.sm_bytes,
            cta_smem=cap,
            claim_tiles=claim,
            skip_empty=two_rows,
            launch_pdl=pdl,
            k256=k256,
            **fkw,
            **ktk,
        )
        if wpair:
            # weight pairs: K tiles of weight_pair_down_k, the most stages that fit, two accumulators; no L2 prefetch
            fkw = dict(fkw, wpair=True)
            dk, acc = rules.weight_pair_down_k(bm, k2, fused), 2
            dst = GroupedGemm.fit_stages(
                H,
                k2,
                bm,
                dk,
                False,
                capacity=cap,
                acc_stages=acc,
                claim_tiles=claim,
                skip_empty=two_rows,
                launch_pdl=pdl,
                **fkw,
                **ktk,
            )
        # the fused down GEMM without Scatter takes each row's token and routing weight through eroute
        eroute = ns and fused
        kw = dict(
            launch_pdl=pdl,
            l2_tiles=down_l2_tiles(m, H, k2) if pdl and not wpair and not long else 0,
            evict_weights=weight_evict("DN", m),
            claim_tiles=claim,
            skip_empty=two_rows,
            acc_stages=acc,
            route_rows=T if eroute else 0,
            **fkw,
            **ktk,
        )
        return _GemmSpec(Tiles(128, dk, dst), kw, wname)

    def _queue_down(self, pl, b, c, v, spec):
        """The down GEMM and, without the fused finalize, ReduceRoutes.

        The down GEMM's K tile, stages and accumulators follow from its shared memory (GroupedGemm.pick_tiles): two
        CTAs per SM where half the shared memory holds a whole tile's K loop, else one CTA with as many stages as fit
        (K 512 first), and two accumulators where the TMEM allows. Long batches' two-CTA launches keep just a tile's K
        loop in stages (short batches fill half the shared memory). Its activation row scales are all 1 (not read)
        except with the per-token intermediate. With the fused finalize (GroupedGemm fused_out) it takes the rows'
        routing weights as row scales, the rows' tokens and the output, and zeroes the expert counts (no ReduceRoutes);
        the same shared memory as without."""
        E, H, T, k2 = self.E, self.H, self.topk, self.I
        m, g, stream = b.m, b.g, b.stream
        bm, tiles, fused, pdl = g["bm"], g["tiles"], self.fused_finalize, c.pdl
        dn = spec.tiles
        pl.sched = pl.sched._replace(down=dn)
        op = spec.build(H, k2, bm, False)

        # Only token-major pairs index a table of paired rows. Weight-major
        # pairs can also read the pair count but keep the ordinary grid bound.
        paired_rows = op.token_major and op.two_cta
        grid_rows = 2 * cdiv(tiles + E, 2) if paired_rows else tiles
        columns = dn.block_n * (2 if op.token_major and op.wide else 1)
        # Without Scatter, read routing weights via the original route.
        if op.route_rows:
            weights, tok, base = _arg("wts", F32), v.eroute, v.tbase
        else:
            weights = _ptr(v.rwt if fused else self._dummy, F32)
            tok = v.rtok if fused else None
            base = v.pairs[1:] if paired_rows else None
        self._grouped(
            pl,
            op,
            _ptr(v.q2, self.x_dtype, 32),
            _ptr(v.sf2, self.sf_dtype, 16),
            spec.weights,
            weights,
            pl.output if fused else _ptr(v.routed, BF16),
            self._claims(v, "dn", op.die, op.two_cta),
            grid_rows * cdiv(H, columns),
            stream,
            tok=tok,
            count=v.pairs if op.pair_table else None,
            clr=v.ecount if fused and not op.token_major else None,
            tb=base,
        )
        # With complementary grids, reduce once after the second one.
        if fused or (g["check_rows"] and not g["mx_wide"]):
            return
        rblock, rwarps, rvec = reduce_shape(m, H)
        if (
            self.mx
            and g["long"]
            and rvec == 8
            and H % 512 == 0
            and v.routed.data_ptr() % 32 == 0
        ):
            if self.sm107:
                rblock, rwarps, rvec = mx_reduce_shape(T, H, self.reduce_words)
            elif 4 < T <= 8:
                rblock, rwarps, rvec = 512, 1, 16
        # (a skipped route has inverse -1, the zero row in front of routed, and weight 0)
        clear = E if c.ranked else 0
        red = ReduceRoutes(
            H, T, rblock, rwarps, inverse=True, launch_pdl=pdl, vec=rvec, clear=clear
        )
        self._add(
            pl,
            red,
            [
                _ptr(v.routed, BF16, 32 if rvec == 16 else 16),
                _arg("wts", F32),
                pl.output,
                _ptr(v.inverse, I32),
                _ptr(v.ecount, I32),
                I32(m),
            ],
            stream,
        )

    def _tmaps(self, op):
        """Give overlapping projections separate per-CTA TMA descriptors.
        Each projection can use two CTAs per SM, including before its PDL wait."""
        n = 2 * self.sms * 512
        t = self.ws.view("tmaps", (self.tmap_bytes,))
        second = op.launch_pdl and not op.act and (op.mx or op.token_major)
        return _ptr(t[n:] if second else t[:n], U8, 128)

    def _mx_down_columns(self, b):
        """Share the down input over two weight slots on each CTA of a pair."""
        g = b.g
        return (
            self.gated
            and not self.fused_finalize
            and g["wm_gu"]
            and g["wm_dn"]
            and not (g["two_rows"] or g["check_density"])
            and self.E_total == self.E
            and self.H % 512 == 0
            and (
                not g["long"]
                or 4 * b.m * self.topk <= 3 * g["bm"] * self.E
                or ((g["check_rows"] or g["fixed_rows"]) and g["order_experts"])
            )
        )

    def _mx_short_down_pdl(self, b, c):
        """Overlap a paired down grid only when both projections share columns."""
        return c.pdl and (
            not b.g["wm_dn"]
            or (self.enable_pdl and c.short_columns and self._mx_down_columns(b))
        )

    def _long_down_pdl(self, b):
        """Overlap the gate/up tail with independent down weight loads.

        ScatterChunks has already published the row table. Only use a
        single gate/up grid followed by a fixed-row projection without
        skipped tiles. The paired path consumes one column pair per tile.
        """
        g = b.g
        if (
            not g["long"]
            or g["two_rows"]
            or g["down_w256"]
            or g["dpair"]
            or g["wm_gu"]
            or g["check_rows"]
            or g["check_density"]
        ):
            return False
        if g["wm_dn"] and not (self.mx and self.gated):
            return False
        if self.mx:
            return mx_long_pdl(
                self.I, self.fused_finalize, self.cta_smem, paired=g["wm_dn"]
            )
        return self.rules.long_pdl(self.H)

    def _mx_k64(self, *, direct=False, long=False, die=False):
        # Short grouped grids without affinity run faster with TMA unpack.
        return self.mx and self.sm107 and (direct or long or die)

    def _mx_split_kw(self, b, which, n, kw):
        """Order whole column groups by domain without changing the row plan."""
        die = False
        long = b.g["long"]
        if (
            b.local[which]
            and self.l2_bytes
            and not kw.get("skip_empty")
            and n % 512 == 0
        ):
            k = self.I if which else self.H
            split = b.local.w2_split if which else b.local.w1_split
            if self.sm107 and split:
                # A token visits each expert at most once. Estimate the
                # number of distinct local experts hit by the batch.
                active = self.E * (1 - (1 - self.topk / self.E_total) ** b.m)
            else:
                routes = b.m * self.topk * self.E // self.E_total
                active = min(routes, self.E)
            weight_bytes = active * (n * k // 2)
            budget = schedule_die.mx_die_min_bytes(
                self.l2_bytes, not which, long, not split, self.sm107
            )
            die = weight_bytes >= budget and self._die_table(b, which) is not None
        skw, name = self._split_kw(b, which, die)
        return dict(skw, mx_k64=self._mx_k64(long=long, die=die)), name

    def _split_kw(self, b, which, die):
        """A grouped GEMM's arguments over the split layout (``which``: 0 the gate/up's w1, 1 the down's w2): by die
        (``die``) the SM table (``_die_table``) and ``wsplit``, else ``wsplit`` where the weights themselves are split
        (none over the ordinary weights); with the weights' argument, by die over the split copies w1d / w2d."""
        name = ("w1", "w2")[which]
        split = (b.local.w1_split, b.local.w2_split)[which]
        if die:
            return dict(
                die=self._die_table(b, which), wsplit=self.E
            ), name if split else name + "d"
        return (dict(wsplit=self.E) if split else {}), name

    def _die_table(self, b, which):
        """The SM table (``locality.sm_table``) where the batch's w1 (``which`` 0) / w2 (1) is in the split layout on
        its dies' memory (itself or a copy), else None."""
        if not (b.local[which] and self.ld):
            return None
        return locality.sm_table(self.dev)

    def _grouped(
        self,
        pl,
        op,
        a,
        sfa,
        w,
        a_gs,
        out,
        claims,
        blocks,
        stream,
        tok=None,
        osf=None,
        clr=None,
        tb=None,
        inv=None,
        count=None,
    ):
        """Compile and queue a grouped GEMM. ``a``, ``sfa``, ``a_gs``, ``out``, ``inv``: pointer arguments (or the
        call's, ``_arg``); ``w``: "w1" or "w2", the call's weights (or their split copies "w1d", "w2d"). ``osf``: with act, the output's block scales;
        ``tok``, ``clr``: the rows' tokens (route_rows: eroute; x_gather / x_sf_gather 1: the scatter's row tokens)
        and the counts to zero; ``count``: the Int32 tile count the GEMM reads (default: the rows in use)."""
        d, ws, i32 = self._dummy, self.ws, torch.int32
        # (tmaps: per-CTA TMA descriptor copies of the grouped GEMMs, GroupedGemm l2_256: up to 2 CTAs per SM)
        specs = [
            a,
            sfa,
            _arg(w, FP4, 32),
            _arg(w + "_sf", self.sf_dtype),
            a_gs,
            _arg(w[:2] + "_gs", F32),
            _ptr(ws.view("experts", (1,), i32), I32),
            _ptr(ws.view("count", (1,), i32) if count is None else count, I32),
            _ptr(ws.view("limits", (1,), i32), I32),
            out,
            _ptr(d if osf is None else osf, U8),
            self._tmaps(op),
            _ptr(claims, I32, 4),
            _ptr(d if tok is None else tok, I32, 4),
            _ptr(d if clr is None else clr, I32, 4),
            _ptr(d if tb is None else tb, I32, 4),
            _ptr(d, I32, 4) if inv is None else inv,
            I32(pl.rows),
            I32(self.E),
            I32(1),
        ]

        # the grid: CTAs resident at once, at most 2 per SM by shared memory (at least 1: sm_107a's CTAs by die can use
        # more than the device attributes report, DieRules.cta_smem)
        def grid_size(smem):
            per_sm = max(1, self.sm_bytes // smem)
            return min(blocks, self.sms * min(per_sm, 2))

        # The rotation depends on the launch grid and belongs to the compile key.
        rows = rotate_w256(pl.m, self.topk, self.E_total) if op.w256 else 0
        w256_grid = grid_size(op.smem_bytes()) if rows else None
        if w256_grid is not None:
            op.set_w256_grid(w256_grid, rows)
        op = self._add(pl, op, specs, stream)
        grid = grid_size(op.storage.size_in_bytes())
        assert w256_grid is None or grid == w256_grid, "w256: unexpected compiled grid"
        assert not op.two_cta or grid % 2 == 0, "two_cta: whole CTA pairs"
        # The high half of the MX arrival counter is read as signed.
        assert not (self.mx and op.die) or grid < 32768
        # CTA pairs by die: each pair's rank slot within its claims block (claims[8 + pair])
        assert not (op.two_cta and getattr(op, "die", False)) or (
            8 + grid // 2 <= schedule_die.pair_claim_words(self.sms)
        ), "the CTA pairs' rank slots"
        pl.launches[-1][1][-1] = I32(grid)
        return grid

    # ----------------------------------------------------------------------------------------------------------- call

    def _check_mx_weights(self, w):
        """Check both layouts. Sliced values have one more axis than scales."""
        for name, n, k in (("w1", self.N1, self.H), ("w2", self.H, self.I)):
            split = getattr(w, name + "_sf").ndim == 4
            for key in (name, name + "d"):
                if getattr(w, key) is None:
                    continue
                copy = key != name
                _require(not (copy and split), f"{key} requires ordinary {name}")
                parts = (2,) if split or copy else ()
                _require(
                    not parts or n % 512 == 0,
                    f"{key} needs whole 256-row tiles per domain",
                )
                rows = n // 2 if parts else n
                for field, shape in (
                    (key, mx_weight_shape(self.E, rows, k)),
                    (key + "_sf", (self.E, rows, k // 32)),
                ):
                    t = getattr(w, field)
                    _check_tensor(field, t, parts + shape, (torch.uint8,))
                    _require(
                        t.device == self.dev
                        and t.is_contiguous()
                        and t.data_ptr() % 32 == 0,
                        f"{field} must be contiguous, 32-byte aligned and on {self.dev}",
                    )

    def _weights(self, weights):
        """A call's ``KernelWeights`` (also from a weight view) and their addresses; checked (``weights.check_weights``)
        the first time these tensors come (address, type, shape and strides: a view of the same storage with another
        layout is checked again): once per prepared weight set, not per call."""
        if self.mx:
            _require(isinstance(weights, Mapping), "Expected Firefly MXFP4 weight view")
            q1, sf1, q2, sf2, *copies = mx_weight_args(weights, self.gated)
            weights = KernelWeights(q1, sf1, self._dummy, q2, sf2, self._dummy, *copies)
        elif isinstance(weights, Mapping):  # weights.prepare_view / weight_view
            if weights.get("gated", self.gated) != self.gated:
                raise ValueError(
                    f"a {'gated' if weights['gated'] else 'non-gated'} weight view for {self.activation!r}"
                )
            weights = view_weights(weights)
        waddr = tuple([0 if t is None else t.data_ptr() for t in weights])
        wkey = (
            waddr,
            tuple(
                [
                    None if t is None else (t.device, t.dtype, t.shape, t.stride())
                    for t in weights
                ]
            ),
        )
        local = self._wok.get(wkey)
        if local is None:
            if self.mx:
                self._check_mx_weights(weights)
                if len(self._wok) >= _PTRS_MAX:
                    self._wok.clear()
            else:
                check_weights(weights, self.E, self.H, self.I, self.gated, self.dev)
            # w1 / w2 split themselves ("split") or with a split copy w1d / w2d ("copy"); the split tensors' halves on
            # their dies' memory (a copy elsewhere keeps the layout, not the placement: no die schedule then)
            s1, s2 = (
                (weights.w1_sf.ndim == 4, weights.w2_sf.ndim == 4)
                if self.mx
                else (weights.w1.ndim == 4, weights.w2.ndim == 4)
            )
            homed = tuple(
                t is not None
                and t_sf is not None
                and locality.is_split(t)
                and locality.is_split(t_sf)
                for t, t_sf in (
                    (weights.w1, weights.w1_sf)
                    if s1
                    else (weights.w1d, weights.w1d_sf),
                    (weights.w2, weights.w2_sf)
                    if s2
                    else (weights.w2d, weights.w2d_sf),
                )
            )
            local = self._wok[wkey] = WeightLayout(*homed, s1, s2)
        return weights, waddr, local

    def __call__(
        self,
        q,
        sf,
        gs,
        weights,
        *,
        topk_ids=None,
        topk_weights=None,
        out=None,
    ):
        """Launch the kernels on the current stream of the object's device (whatever the current device) and return the
        BF16 output [m, H] (``out`` if given, else a new tensor; contiguous, 16-byte aligned). The input, routing and
        output tensors on that device (ValueError otherwise, before any launch); the kernels read them
        contiguous at 16-byte aligned addresses, others are copied first (FlashInfer's packs guarantee neither):

        - MX input (``mx=True``): q [m, H] E4M3, sf [m, H / 32] linear UE8M0 bytes
          (uint8 or float8_e4m3fn storage), gs None. Use the view from
          ``weights.prepare_mxfp4_view`` and disable per-token scales.
        - the NVFP4 input of m <= max_tokens tokens (m = 0: no launch, an empty output): q [m, H / 2] uint8 (two E2M1
          values per byte, the even element in the low nibble), sf [m, H / 16] E4M3 block scales (linear layout; uint8
          or float8_e4m3fn), gs [m] FP32 row scales (x ~ e2m1 * sf * gs); per-tensor input (``per_token_scale=False``):
          gs None (x ~ e2m1 * sf);
        - ``weights``: ``weights.KernelWeights`` (``weights.prepare_weights``) or our FlashInfer weight view
          (``weights.prepare_view`` / ``weight_view``), prepared once: a call passes their addresses, nothing is
          converted. Checked (``weights.check_weights``, ValueError) on the first call with each set of addresses;
          never copied;
        - the routing: ``topk_ids`` [m, topk] int32 expert ids and ``topk_weights`` [m, topk] FP32, BF16 or
          FP16 (FlashInfer's PackedPrecomputed pack fields; used as given, no normalization; BF16 / FP16 converted to
          FP32 exactly, a separate ``Plan``). A route whose id is outside
          [0, E) is skipped, as FlashInfer's TRT-LLM routing skips ids outside the rank's experts (e.g. -1 for CUDA
          graph padding): its routing weight is ignored; a token without valid routes gets a zero row.
          A token's ids must name distinct experts, as a top-k selection does (not checked: repeated ids cause no
          out-of-bounds access, but their result is unspecified)."""
        m = q.shape[0]
        H, T = self.H, self.topk
        # every tensor the kernels touch on this object's device, checked before anything is launched (a kernel would
        # read host memory or another GPU's through the addresses; the weights: check_weights in _weights)
        for name, t in (
            ("q", q),
            ("sf", sf),
            ("gs", gs),
            ("topk_ids", topk_ids),
            ("topk_weights", topk_weights),
            ("out", out),
        ):
            if t is not None and t.device != self.dev:
                raise ValueError(
                    f"{name}: on {t.device}, expected {self.dev} (the CuteMoE's device)"
                )
        _check_tensor(
            "q",
            q,
            (m, H // self.x_pack),
            (torch.float8_e4m3fn if self.mx else torch.uint8,),
        )
        _check_tensor(
            "sf", sf, (m, H // self.sf_vec), (torch.uint8, torch.float8_e4m3fn)
        )
        if self.row_scales:
            _require(
                gs is not None, "gs: the per-token row scales (per_token_scale=True)"
            )
            _check_tensor("gs", gs, (m,), (torch.float32,))
            gs = _dense(gs)
        else:
            _require(
                gs is None, "gs: None for per-tensor input (per_token_scale=False)"
            )
            gs = self._dummy  # (a placeholder argument: no kernel reads it)
        q, sf = _dense(q), _dense(sf)
        _require(
            topk_ids is not None and topk_weights is not None,
            "topk_ids and topk_weights",
        )
        _check_tensor("topk_ids", topk_ids, (m, T), (torch.int32,))
        _check_tensor("topk_weights", topk_weights, (m, T), tuple(ROUTE_WEIGHT_TYPES))
        ids, win = _dense(topk_ids), _dense(topk_weights)
        weights, waddr, local = self._weights(weights)
        if (
            m == 0
        ):  # no tokens (e.g. an expert-parallel rank without routes): nothing to launch
            return (
                torch.empty((0, H), dtype=torch.bfloat16, device=q.device)
                if out is None
                else out
            )
        pl = self.plan(m, win.dtype, local)
        if out is None:
            out = torch.empty((m, H), dtype=torch.bfloat16, device=q.device)
        else:
            _check_tensor("out", out, (m, H), (torch.bfloat16,))
            _require(
                out.is_contiguous() and out.data_ptr() % 16 == 0,
                "out: contiguous and 16-byte aligned",
            )
        key = (
            q.data_ptr(),
            sf.data_ptr(),
            gs.data_ptr(),
            win.data_ptr(),
            ids.data_ptr(),
            out.data_ptr(),
        ) + waddr  # in _KEY_FIELDS' order
        # this object's device and its current stream, whatever the current device
        with torch.cuda.device(self.dev):
            args = pl.args(
                key, lambda: _Call(q, sf, gs, win, ids, pl.wts, out, *weights)
            )
            stream = cuda.CUstream(torch.cuda.current_stream(self.dev).cuda_stream)
            try:
                for (compiled, _), a in zip(pl.launches, args, strict=False):
                    compiled(*a, stream)
                if pl.accum is not None and not pl.cast_queued:
                    out.copy_(pl.accum)
            except BaseException:
                # a launch raised after earlier ones were queued: the counts those leave for later kernels of the
                # call (e.g. SelectExperts' atomic totals, which the gate/up zeroes) are zeroed after them, so that
                # the next call starts from zero
                with contextlib.suppress(Exception):
                    self.ws.zero_counters()
                raise
        return out
