# Firefly routed MoE (experimental)

This backend is experimental and may change or be removed without
compatibility guarantees. Listing `FireflyNvfp4Config()` or
`FireflyMxfp8Mxfp4Config()` among the
`MoEConfig` backend candidates (`flashinfer.fused_moe`) is the explicit
opt-in and emits FlashInfer's experimental backend warning once. Firefly is
never part of the default candidate list: a `MoELayer` that does not list it
never selects it. Once listed, it takes part in `MoELayer`'s selection like
any listed backend: with other eligible candidates whose weight views are
prepared, the layer times each one (CUDA graph replays) and keeps the fastest
per input shape, which can be Firefly; the autotuner has a single tactic to
choose for it. Tracking issue: flashinfer-ai/flashinfer#9994.

## MXFP8 activations and MXFP4 weights

Select `FireflyMxfp8Mxfp4Config()` explicitly on SM100, SM103 or SM107. Use
`QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)`.

| Property | MX contract |
| --- | --- |
| Activation pack | E4M3 `[M, H]` and linear UE8M0 `[M, H/32]` in `uint8` or raw `float8_e4m3fn` bytes |
| Weights | Register the result of `prepare_weights` under `"firefly_mxfp8_mxfp4"`. The inputs are canonical BF16 experts with gated W1 in up, gate order. The view holds E2M1 values and one UE8M0 scale per 32 values. |
| Activations | Plain `SwiGLU()` or `ReLU2()`. The intermediate is rounded to BF16 and quantized to MXFP8 before the down projection. |
| Routing and output | Both precomputed routing modes, local expert subsets, PDL, the same shape rules and both BF16 finalize modes as NVFP4 |
| Unsupported | Per-token scales, swizzled input scales, checkpoint views, fused shared experts, in-kernel routing and unfinalized output |

Use `prepare_activations` for CUDA BF16 input.

On SM107a the direct kernels use packed K64 MMAs. Both gated activations
and ReLU2 can take this path for up to four tokens when each projection
fits in one estimated wave of CTAs. With at most one CTA per SM, the
first projection can use the full per-block shared memory budget. The
second keeps space for concurrent prefetch unless K spans more than two
full pipelines. With more down CTAs than SMs, ReLU2 checks whether
reading both weights and scales for each route would exceed L2 in
total. If so, it prefers grouping when the down reduction spans at
least two full pipelines, the first projection uses at most one CTA
per SM, or routing requires a separate input copy.

Grouped kernels use K64 for long batches and for projections scheduled
on their home domain, and K32 otherwise. Short grouped projections keep the original weight
descriptor without requesting 256 B L2 promotion. Packed grids with
at most 32 rows per tile and no indexed gather can trade pipeline depth
for two resident CTAs per SM. Changing the batch size or weight placement
can change the low bits of the result, even with a separate reduction.

The fused down projection adds contributions in an unspecified order.
On SM107a, when both top-k and the local expert count exceed 12, it
accumulates in FP32 to limit rounding error. This needs four bytes per
output element in the workspace and a final conversion to BF16. It does
not materialize the individual route outputs.

Each projection shares a packed weight layout across batch sizes.
For K > 1408 the values occupy `[E, K/128, N, 64]` bytes, with the same
K slice of consecutive output rows adjacent. Shorter rows occupy
`[E, N, K/2]` bytes. The scale layout is unchanged. Repack previously
prepared long rows with `prepare_weights` before use. The backend checks
the expected shape and rejects incompatible views.

For devices with two locality domains, pass `localize="split"` or
`localize=True` to `prepare_weights` to place the first and second halves
of the output rows on separate domains. Each eligible projection keeps
a single copy. The domain index precedes the expert index and each
domain stores N/2 rows in every K slice. The corresponding 128-row
scale blocks follow the same partition. With `localize="copy"`, the
ordinary tensors are also retained for launches without domain affinity.
The default is `False` (ordinary placement). A projection stays ordinary
if either half lacks whole 256-row tiles, the total weight size cannot
reach the scheduling threshold at any batch size, or placement fails.

Each grouped projection decides independently whether to schedule rows
of weights on their home domain. Ranking the CTAs takes time, so small
weight sets and short batches can keep the ordinary order. On SM107a
with one split copy, each projection estimates the number of distinct
local experts visited by the batch. It ranks the CTAs when the estimated
weight traffic reaches one domain's share of L2. With a
single copy those launches still address the split layout. The single-CTA
weight-major first projection interleaves the two halves to balance
the first wave. Direct launches skip ranking and alternate the halves
when reading a single split copy. With both copies, launches without
affinity use ordinary weights.

On SM107a a gated weight-major pair with independent reduction can
keep 128-row tiles and share columns across the whole batch. This
avoids the wider alternative when the first projection spans at most
five pipeline turns and both projections can keep the expert ordering.

The token-major first projection divides its static grid equally between
domains, as do overlapping column pairs that share activation tiles.
This balances the lengths of the two lists even when the SM counts
differ. After a token-major first projection, a sufficiently deep
weight-major down projection also divides the grid evenly to keep
both domains near the same activation rows. When a column pair
straddles the boundary, successive row blocks alternate which domain
takes it.

Prepare localized weights outside CUDA graph capture. Retain the view
for the lifetime of every graph that uses it. In-place updates must
update every tensor in the view, including both copies of the values
and scales when present. The next localized allocation releases dropped
storage on the device. Call `flashinfer.locality_domain.release_deferred`
outside capture to reclaim it explicitly.

On 16-row tiles, if both projections can claim work even for tightly
packed routes over a full expert set, the gate/up projection publishes
the active expert count with the tile table. At 1.5 or more tiles per
active expert, round-robin scheduling keeps nearby tiles of an expert
together for weight reuse. The gate/up projection keeps claiming when
its gather warps also clear the output for fused reduction. Each graph
replay makes the decision from that replay's routes.

Paired 64-row gate/up tiles gather FP8 from the input. Each CTA
loads 32 rows and shares them with its partner.
Scatter writes the packed scales and one 32-bit token
index per padded route. It runs without PDL before the paired launch.
On the full expert set, non-expanding gated projections can use paired
gathers with a shorter K loop when the mean load exceeds half a
tile and copied rows would compete with weights in L2. With PDL
and independent reduction, a projection with one more turn of work
per SM can use this shorter loop across the 64-row path. When PDL
is disabled these extra pairs revert to staging the input, so the
workspace size cache distinguishes the two settings. The work
estimate counts at most two 256-column tiles toward the minimum
number of pipeline turns per SM. With a long enough intermediate
dimension, ReLU2 can pair both projections.
Single-CTA 64-row gate/up tiles use `padded_rows * H` bytes for copied
FP8 rows.

With PDL and independent reduction, a paired 64-row gate/up waits for
scatter to finish, then lets a single-CTA down projection prefetch
weights. A paired down projection can also prefetch when both projections
share columns across two weight slots per CTA. Each rank loads alternating
128-column blocks and their scales. The down projection waits for gate/up
to finish before reading intermediate activations or their scales.

With all experts local, a paired 64-row gather shares its
activation across 512 gate/up columns when the projection consists
of full 512-column groups and has at least 24 waves of CTA pairs
at one row block per expert. Each writeback warpgroup handles one
weight slot across all rows. Both accumulator stages remain available.
Only gated projections prefer early eviction of the weights on
the last row block of each expert.

With fused reduction the gated 64-row path keeps a single CTA for
the down projection. With independent reduction and all experts local,
a paired gated gather can also share the down input across 512
output columns.
This requires an output width divisible by 512, an average load above
three quarters of a row block, at least two turns of the 128-row
pair pipeline along K and enough column groups for 24 waves of CTA
pairs at one row block per expert. When the down projection uses
a single CTA instead, it can share the same activation tile across
256 output columns and keep both accumulators. This path requires
a schedule that permits launch overlap, full column groups, the same
minimum K and wave count, and no extra L2 prefetch. When both
projections use two slots, the down projection assigns tiles
round-robin to avoid waiting for tile claims in the load loop. Disabling
PDL serializes the launches even when this tile layout is retained.

Long batches use the same packed scales and choose between indices
and copied rows to limit repeated gathers. A weight-major pair splits
the live rows. When scale rows fill whole 16-byte vectors, these pairs
can gather over more column tiles before switching to copies.
With independent reduction and all experts local, an indexed, single-CTA
gated projection can prefer early eviction of weights used by just one
row block. Indexed gated pairs with a fixed 128-row schedule use
the same preference with independent reduction when all experts are local
and the mean load fits in three quarters of a row block.
Neighboring blocks of the same expert keep normal L2 priority.
For an indexed single-CTA token-major gate/up feeding a single-CTA
weight-major down projection with PDL and separate reduction, keep
the last-use eviction preference for down weights beyond the usual
token cutoff if the estimated working set fits in L2. Count the valid
MXFP8 intermediate rows with their scales, the BF16 route outputs and
the final BF16 result. This estimate favors retaining the outputs
until reduction without assuming they will all stay resident.
When the local scale volume
is large enough and each scale row contains whole 16-byte groups, a
separate pass uses the routed token indices to pack scales with
contiguous stores. For indexed input the scatter then needs only one
CTA per routing chunk. Each route thread publishes the row index,
token and optional weight directly. For copied input rows the scale pass
uses the fused output indices or temporarily holds the indices in the
intermediate buffer before FC1. Independent reduction also reserves
BF16 routed rows. The workspace
holds each buffer's maximum size over all batches up to
`tune_max_num_tokens`. Choose that ceiling to fit the intended workload.

Long batches can share a block of 128 routed rows across a pair of CTAs.
The pair splits the live rows evenly after rounding their count up to
a multiple of 16. Each CTA computes 128 weight rows. When padding is
low, both projections can reuse the weights across two consecutive
blocks with one wider accumulator. This uses the existing 256-row
padding in the scatter kernel. A token-major first projection with
this padding also allows a wide weight-major down projection. Both
tile widths support gathered and staged activations, both finalize
modes and the same weight view. When both weight-major projections
choose the width on device, the workspace holds at least one pair
per expert on average. Within that bound it can use the wide grid
when at least half the blocks pair. Above it, at least two thirds
must pair to offset the narrow grid's reuse across columns. The
padding budget and workspace limit still apply.

For these paired gated projections, an indexed gate/up with whole
groups of 512 columns also enables expert ordering. At seven or more
128-row tiles per expert on average the plan keeps this ordering but
uses a fixed 128-row grid for each projection. The scatter places
experts in order of increasing token count. This groups similar tails
so that the static CTA pairs stay closer together in the weight stream.
When scatter writes only indices, it also balances the last two
128-row tiles of each expert by moving groups of 16 rows to the
last tile. This preserves the MMA count and the padded size. Each
tile has its own live limit, including the gap in the preceding tile.

The 128-row gate/up tile reuses its activations across two column
groups. With on-device row selection, separate reduction and whole
groups of 512 columns, the down projection does the same. The fixed
high-density down grid keeps two accumulators for 256 columns to
overlap writes of full tiles. With 512 columns, the first group
alternates between two accumulator slices so it can begin the next
tile while the epilogue
reads the previous one. The second group waits for release, then
catches up using the same resident input stages. The 256-row tile
still reuses weights across both row blocks. With separate reduction,
the weight-major down projection writes each 128-row block in groups
of 16. It skips empty groups and checks individual rows only in the
last partial group.

ReLU2 already bounds the extra padding when pairing the first
projection. With independent reduction and all experts local, its
weight-major down pairs can consume both 128-row halves together,
including for a partial final projection tile. Below the static pairing
threshold, both finalize modes can use the scatter's row counts to pair
rows for the weight-major down projection. The extra half-tiles must
fit the workspace and add at most one block per 32 blocks of 128 rows.
With separate reduction the token-major ReLU2 up projection pairs its
CTAs as well. With fused reduction it uses one CTA per 128 rows with
either padding. This path requires enough work to cover the extra
down launch.

With PDL enabled, a gated, single-CTA token-major gate/up projection
can overlap its last tiles with weight loads for a weight-major down
pair. This requires independent reduction, a fixed grid of 128-row
tiles and a down K dimension that fits in two turns of the load
pipeline. Both CTAs can preload weights and their scales from the
scatter tile list. They wait for gate/up before reading its outputs.

On gated batches with enough padding, a weight-major pair can pay for
its scale exchange even with a shorter K loop. In that range the graph
queues both the token-major single CTA and the weight-major pair. Both
read the same token count and padded row count before touching the
workspace. The pair runs below 75% occupancy of the padded rows,
or below 87.5% when there is at least one 128-row tile per expert on
average. At the threshold and above, only the single CTA runs. This lets a
graph replay change routing without transferring counts to the host.
With a local subset of experts the padded count covers only that subset.
In this range the graph queues just the token-major launch to avoid
comparing a global route count with local padding.

## NVFP4 activations and weights

Firefly runs the routed experts of a MoE layer on datacenter Blackwell and
Rubin (tested on B200/SM100, GB300/SM103 and VR NVL72/SM107) from per-token or per-tensor NVFP4
activations and NVFP4 weights, with CuTe DSL kernels that choose their schedule from the
batch size (from 1 token to `tune_max_num_tokens`). On SM107 the schedule has its own
rules: two 128-row weight blocks per tile in the short batches' GEMMs except by die (at up to 32 tokens
per tile from H = 2048 the gate/up with K tiles of 256 and the down with its stages in the
327 KB of shared memory a CTA can use on SM107, as the down from M = 2 before its weight
pairs), MMAs of K 128, the 1-CTA gate/up's weights without the 256 B L2 promotion,
token-major down pairs over 512 weight rows per pair tile (the activation box read once
for two N tiles through the MMA's A collector, in SM107's 576 TMEM columns:
0.92-1.02x the time in short bursts, 0.96-1.01x at the power limit,
`schedule_sm107.wide_down_pairs`) and other CTA-pair limits in the long batches', and
fewer batches on the direct path (`moe.py`).

### NVFP4 contract

| | |
| --- | --- |
| Weights x activations | NVFP4 x NVFP4, per-token (`QuantConfig(per_token_scale=True)`) or per-tensor (`per_token_scale=False` or `None`) activation scales |
| Activation pack | `uint8 [M, H/2]` E2M1 values (even element in the low nibble), linear `float8_e4m3fn [M, H/16]` block scales; per-token: `float32 [M]` per-token scales, x ~ e2m1 * block scale * per-token scale; per-tensor: a unit global scale, x ~ e2m1 * block scale (a calibrated activation scale is folded into the view's per-expert `w1_gs`, as other backends fold it into `w1_alpha`) |
| Routing | pre-routed (`PackedPrecomputed` or `UnpackedPrecomputed`): `int32 [M, top_k]` ids, `float32` / `bfloat16` / `float16 [M, top_k]` weights used as given; ids outside this rank's experts (negative ones included) are skipped; each token's ids must name distinct experts, as a top-k selection does (not checked, which would take a device-to-host sync per call: repeated ids cause no out-of-bounds access, but their result is unspecified) |
| Activations | `SwiGLU(alpha, beta, limit)`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU` (no `clamp_limit`), `ReLU2` |
| Finalize | `do_finalize=True`; `use_fused_finalize=False` sums the top_k rows in a fixed FP32 order (deterministic), `True` adds them into the output from the down GEMM (BF16 atomics / bulk reductions, not deterministic; one BF16 rounding per add, so the error grows with top_k: relative RMSE about 0.004 at top_k 8 and 0.007 at 32, as FlashInfer's `cute_dsl` fused finalize, against about 0.0025 unfused) |
| Expert parallelism | `local_expert_offset` / `local_num_experts` (the output is this rank's partial sum) |
| PDL | `ExecutionConfig(enable_pdl=)` (default on) |
| Shapes | H % 256 == 0, I % 128 == 0, 1 <= top_k <= min(E, 32), E <= 1024 |
| Output | BF16 `[M, H]` |
| Not supported | NVFP4 4over6, fused shared experts, `do_finalize=False`, in-kernel routing (`FromLogits`) |

The intermediate (the activation's output, rounded to BF16) is quantized to
NVFP4 with E4M3 block scales only (the second-level scale is 1), except on the
per-token direct path: M <= 4 with a gated activation, I = 512 or 768 and
H >= 512 (512 <= I <= 768 and I % 256 == 0), which uses a per-token scale as
well. Every other shape and batch size (e.g. M = 2 at H = 1024, I = 640) uses
block scales only.

The weight view is Firefly's own (gate/up rows interleaved per 8, block
scales swizzled 128x4, one FP32 global scale per expert from its amax): build
it with `FireflyNvfp4Config.prepare_weights` from the canonical BF16 experts
and register it under `"firefly_nvfp4"`.

On SM107 with two locality domains (the two dies, each with its own memory),
`prepare_weights(localize=...)` stores each expert's first half of rows
(gate/up: the gate and up rows of the first I / 2 outputs; down: the first
H / 2 output columns) in die 0's memory and the second half in die 1's, as
`[2, E, N / 2, ...]` tensors in one virtual address range
(`weights.localize_weights`; N a multiple of 512, else that GEMM keeps the
ordinary layout): `"split"` (or `True`) as their only copy, `"copy"` next to
the ordinary weights. Where `schedule_die.die_schedule` holds, the grouped
GEMMs read that layout and run each half's tiles on the SMs of the die that holds
it (the die of each SM is probed once per device, `locality.sm_table`), with
the same output bits: on short batches whose expected weight bytes reach
200-300 MB the weight-major GEMMs, 0.76-0.90x the time of the ordinary weights
on the larger test shapes; on long batches the token-major GEMMs and the CTA
pairs (H >= 4096, else up to 256 routes per expert), 0.82-0.94x at M =
2048-4096 and 0.95-0.98x at the power limit at M = 16384 on the larger shapes.
The short batches' GEMMs by die take one 128-row weight block per tile, not
the weight pairs of the ordinary weights (`schedule_sm107.weight_pair_gate_up`,
`weight_pair_down`: 0.92-1.01x the time of the pairs at M = 1-2048, geometric
mean 0.98), and at H >= 4096 size their stages for the 327 KB
of shared memory a CTA can use on SM107 (`schedule_die.die_cta_smem`; with
the fused finalize only the gate/up, from H 5120): up to 0.94x the time. So
do the long batches' 1-CTA down GEMMs by die (`schedule_die.die_long_down_smem`;
fused at bn 256), and at H >= 4096 after a 1-CTA gate/up the down runs 1-CTA
rather than as CTA pairs (`die_long_down`): 0.95-0.985x at M = 1024-8192.
With `"copy"` every other kernel reads the ordinary weights, so no batch size
is slower; the cost is twice the weight memory. With `"split"` (one copy) the
other kernels read the split layout, each tile from one die's memory, half the
CTAs from the other die's: so the short batches always run by die
(`die_schedule(split)`), the unit direct path keeps only about one wave of CTAs
(`schedule_die.split_direct`, else the grouped path; the per-token direct
path of 512 <= I <= 768 has no such limit: with split weights, H >= 3840 at
I = 768, it stays direct through M = 4 whatever its CTA count), and experts
under 4 MiB keep the ordinary layout (`split_layout`; theirs would be 2-19%
slower at M = 4-32). On the test set's six shapes with experts of at least 4 MiB, `"split"`
is 0.894-0.896x the time of the ordinary weights (geometric mean over M = 1-16384;
per-token and per-tensor, both finalize settings), at most 1.021x. Elsewhere
`localize` is ignored; the default is `False`.

On SM100 / SM103 GPUs whose driver reports two locality domains (GB200 and
GB300 do; reading them needs cuda-bindings 13.4 or later) `localize` takes the
same layouts. There a die's own memory answers sooner but streams no faster, so
only the long batches of experts of at least 4 MiB run by die
(`schedule_die.long_by_die`: the token-major GEMMs, the CTA pairs and the
weight-major down, with the tiles of the ordinary weights; the gate/up of a
non-gated activation from 128 routes per expert reads the split layout
off-die). The traffic between the dies' L2 caches then
nearly vanishes and at the power limit the SM clock runs higher (8-27% at the
same power). With `"split"`, on the test set's six shapes with experts of at
least 4 MiB at M = 2048-16384, the time against the ordinary weights
(per-token and per-tensor, both finalize settings):

| GPU | short bursts | at the power limit |
|---|---|---|
| GB300 | 0.94-0.995x (Qwen3.8-2.4T at M = 16384 unfused 1.01-1.025x) | 0.93-0.999x |
| GB200 | 0.90-1.00x | 0.90-1.00x |

The short batches and the direct path read the split layout off-die (the
direct path's CTAs alternate between the two halves): 0.99-1.01x at
M = 8-1024, at M <= 4 up to 1.025x (Nemotron 3 Ultra at M = 1; Qwen3.8-2.4T
at M = 4 1.01x); `"copy"` leaves them on the ordinary weights, for twice the
weight memory.

So on SM100 / SM103 `localize` pays where the long batches carry the time:
experts of at least 4 MiB (`DIE_LARGE_EXPERT`; smaller ones keep the ordinary
layout and gain nothing), batches long enough for the long-batch path
(`schedule.select_schedule`: M x topk >= 8192 and enough routes per expert;
M >= 2048 on the test shapes), and most where the GPU runs at its power
limit (sustained large batches, as in prefill; geometric mean 0.955-0.97x
over the cells that reach the power limit, M >= 2048 and a few at 1024;
over all M = 1-16384 in short bursts 0.993-0.997x). A workload that is
mostly M <= 4 (decode) gains nothing and pays up to 2.5% with `"split"`;
`"copy"` avoids that if the memory is there.

A requested layout is not guaranteed on SM107 either: where the SM-to-die
probe fails (`locality.sm_table` returns None) the view keeps the ordinary
layout, and a projection (gate/up or down) whose split tensors cannot be
allocated in the dies' memory, or do not read back there
(`locality.split_empty`), keeps its ordinary tensors. A 4-D `view["w1"]` /
`view["w2"]` (`"split"`) or a `"w1d"` / `"w2d"` key (`"copy"`) shows what was
placed. The split tensors are driver memory: once they are freed it stays
mapped until the next weight preparation or localization on that device
(which releases it before quantizing), or a call of
`flashinfer.locality_domain.release_deferred(device)` (no argument: every
device) outside any CUDA graph capture on the device (the
release synchronizes the device, which would break a capture on any of its
streams, so it does not happen at garbage collection).

## Usage

```python
from flashinfer.fused_moe import (
    BackendOptions, ExecutionConfig, ExpertConfig, FireflyNvfp4Config,
    MoEActivationPack, MoEConfig, MoELayer, MoEWeightPack, QuantConfig,
    QuantFormat, RoutingConfig, SwiGLU,
)

config = MoEConfig(
    routing=RoutingConfig(num_experts=E, top_k=K),
    quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4,
                      per_token_scale=True),
    experts=ExpertConfig(intermediate_size=I),
    activation=SwiGLU(),
    execution=ExecutionConfig(tune_max_num_tokens=max_tokens),
    backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
)
weights = MoEWeightPack()
weights.prepare_for("firefly_nvfp4", FireflyNvfp4Config.prepare_weights(
    w1_bf16, w2_bf16, num_local_experts=E, hidden_size=H,
    intermediate_size=I, activation=SwiGLU()))
layer = MoELayer(config)
out = layer(MoEActivationPack(hidden_states_q=q, hidden_states_scale=sf,
                              topk_ids=ids, topk_weights=w,
                              per_token_scale=gs), weights)
```

Per-tensor activations: `per_token_scale=False` in the `QuantConfig` and no
`per_token_scale` in the pack; the kernels then load no row scales (except the
gate/up of small batches without a scatter, which reads a constant vector of
ones: it is faster that way). The output equals a per-token call with every
per-token scale 1.

One runner serves every batch size up to `tune_max_num_tokens` with one
workspace and every layer of the same shape (the weights come with each
call). The first call of a batch size compiles its kernels. Before capturing
a CUDA graph, call (or let `MoELayer` prepare) each batch size with each
routing-weight dtype the capture uses (FP32, BF16 or FP16 weights take
separate kernels); for M <= 4 (the direct GEMMs) use the same weight tensors as
the capture, since their TMA descriptors are built per weight tensor on first
use, which a capture cannot do (a missing one raises `RuntimeError`). The
layer's first call (which allocates and zeroes its workspace) must also come
before any capture, or it raises `RuntimeError`.

## Package layout

| Module | Content |
| --- | --- |
| `moe.py` | `CuteMoE`: plans, workspace and launch sequence |
| `schedule.py` | the schedule rules (tuned on SM100): path and tiles per batch size (`select_schedule`), CTA pairs, L2 hints, tile claiming |
| `schedule_sm107.py` | SM107's own rules on top of them: weight pairs, K-128 MMAs, CTA-pair limits |
| `schedule_die.py` | the die schedule over weights split on the dies' memory (`DieRules`: SM107's and SM100 / SM103's decisions) |
| `router.py` | `SelectExperts`: reads the routing, counts and ranks the routes per expert |
| `placement.py` | `ScanCounts` (long batches), L2 prefetch |
| `scatter.py` | `Scatter`, `ScatterChunks`: row placement and copies; `BlockScales`: the activation block scales in the MMA's layout for the weight-major gate/up pairs |
| `gemm.py` | `GroupedGemm`: the persistent, warp-specialized grouped GEMM (gate/up with the activation and NVFP4 quantization in the epilogue, as CTA pairs in long batches, token-major or weight-major over each pair's live rows; down, optionally with the fused finalize, unfused also as weight-major pairs over live rows) |
| `direct.py` | `DirectGemm`: the M <= 4 path |
| `quantize.py` | `RouteInput`: the direct path's input copy and route weights where the gate/up cannot read the caller's row itself (H > 8192) |
| `reduce.py` | `ReduceRoutes`: the unfused finalize |
| `activation.py` | the activations, accepting FlashInfer's `ActivationConfig` objects |
| `weights.py` | weight quantization and the weight view (`localize_weights`: split copies on two-domain GPUs) |
| `locality.py` | locality domains (SM107; SM100 / SM103 where the driver reports two): the weights' split layout and the SM table, over `flashinfer.locality_domain` (the split allocation, its placement check, the SM-to-die probe) |
| `HANDWRITTEN_PTX.md` | where the kernels use inline PTX and why |

`gemm.py` sets `.maxnreg` on the grouped GEMM through CuTe DSL's private
`CuTeDSL._generate_kernel_attrs` (checked on CuTe DSL 4.8.0 and 4.8.1);
without that method, or if CuTe DSL stops calling it, the grouped GEMM is
launched with the public launch bounds instead (`gemm.launch_regs`).
