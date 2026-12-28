"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Firefly MXFP8 activation and MXFP4 weight tests.
"""

import pytest
import torch

import flashinfer
from flashinfer.fused_moe import ReLU2, SwiGLU
from flashinfer.utils import get_compute_capability

pytest.importorskip("cutlass")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)),
    reason="Firefly MX needs SM100, SM103 or SM107",
)


def _quant8(x):
    """Independent block-32 reference. The activation is rounded before amax."""
    blocks = x.bfloat16().float().unflatten(-1, (-1, 32))
    scaled = blocks.abs().amax(-1) * (1.0 / 448.0)
    mantissa, exp = torch.frexp(scaled)
    code = (exp + 127 - (mantissa == 0.5).int()).clamp(0, 254)
    code = torch.where(scaled == 0, 0, code)
    inverse = torch.where(code == 0, 0.0, torch.exp2(127.0 - code.float()))
    q = (blocks * inverse.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.flatten(-2), code.byte()


def _unswizzle(sf):
    e, rows, cols = sf.shape
    return (
        sf.view(e, rows // 128, cols // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(e, rows, cols)
    )


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("h,inter", [(512, 384), (1536, 1408), (1280, 1536)])
def test_mx_weight_view(gated, h, inter):
    from flashinfer.experimental.firefly.weights import prepare_mxfp4_view

    e = 17
    gen = torch.Generator(device="cuda").manual_seed(81)
    w1, w2 = [
        torch.randn(e, rows, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        for rows, k in (((2 if gated else 1) * inter, h), (h, inter))
    ]
    kwargs = dict(
        num_local_experts=e,
        hidden_size=h,
        intermediate_size=inter,
        activation=SwiGLU() if gated else ReLU2(),
    )
    unaligned = torch.empty(w1.numel() + 1, device=w1.device, dtype=w1.dtype)
    view = prepare_mxfp4_view(unaligned[1:].view_as(w1).copy_(w1), w2, **kwargs)
    assert set(view) == {"w1", "w2", "w1_sf", "w2_sf", "gated"}
    assert view["gated"] == gated
    for key, source in (("w1", w1), ("w2", w2)):
        q, sf = flashinfer.mxfp4_quantize(
            source.flatten(0, 1), sfLayout=flashinfer.SfLayout.layout_linear
        )
        values = view[key]
        rows, k = source.shape[1:]
        if k >= 1536:
            assert values.shape == (e, k // 128, rows, 64)
            values = values.transpose(1, 2).reshape(e, rows, k // 2)
        else:
            assert values.shape == (e, rows, k // 2)
        for actual, expected in (
            (values, q),
            (_unswizzle(view[key + "_sf"]), sf),
        ):
            if gated and key == "w1":
                # Map canonical up and gate indices independently of the packer.
                row = torch.arange(inter, device="cuda")
                gate = 16 * (row // 8) + row % 8
                actual = actual[:, torch.cat((gate + 8, gate))]
            assert actual.dtype == torch.uint8
            assert torch.equal(actual, expected.view(torch.uint8).reshape_as(actual))
    with pytest.raises(TypeError, match="BF16"):
        prepare_mxfp4_view(w1.byte(), w2, **kwargs)


@pytest.mark.parametrize("h,inter", [(2048, 1536), (3072, 1024)])
def test_mx_split_weights(monkeypatch, h, inter):
    """The row axis splits after slicing and interleaving, including the final chunk."""
    from flashinfer.experimental.firefly import locality, schedule_die
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.experimental.firefly.weights import prepare_mxfp4_view

    e = 17
    gen = torch.Generator(device="cuda").manual_seed(29)
    w1, w2 = [
        torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        for n, k in ((2 * inter, h), (h, inter))
    ]

    def pack(mode):
        return prepare_mxfp4_view(
            w1,
            w2,
            num_local_experts=e,
            hidden_size=h,
            intermediate_size=inter,
            localize=mode,
        )

    with pytest.raises(ValueError, match="localize"):
        pack("other")
    ordinary = pack(False)
    layer = CuteMoE(e, 4, h, inter, max_tokens=32, mx=True, per_token_scale=False)
    monkeypatch.setattr(locality, "supported", lambda device: True)
    monkeypatch.setattr(locality, "sm_table", lambda device: None)
    assert all(
        torch.equal(ordinary[k], v) for k, v in pack(True).items() if k != "gated"
    )

    # Emulate successful allocation without requiring two physical domains.
    # A split layout in ordinary memory must not select the domain schedule.
    monkeypatch.setattr(locality, "sm_table", lambda device: object())
    monkeypatch.setattr(locality, "pointer_domain", lambda ptr: -1)

    def allocate(a, b, device):
        return torch.empty(a + b, dtype=torch.uint8, device=device)

    monkeypatch.setattr(locality, "split_empty", allocate)

    monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 1 << 30)
    assert not any(layer._weights(pack(True))[2])
    assert "w1d" not in pack("copy")
    monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 1)
    split, copy = pack(True), pack("copy")
    assert tuple(layer._weights(split)[2]) == (False, False, True, True)
    assert not any(layer._weights(copy)[2])
    for name in ("w1", "w2"):
        for suffix in ("", "_sf"):
            key = name + suffix
            expected = torch.stack(ordinary[key].chunk(2, dim=-2))
            assert torch.equal(split[key], expected)
            assert torch.equal(copy[name + "d" + suffix], expected)
            assert torch.equal(copy[key], ordinary[key])
    with pytest.raises(ValueError, match="w1d"):
        layer._weights(dict(copy, w1d_sf=None))
    with pytest.raises(ValueError, match="w1"):
        layer._weights(dict(split, w1_sf=ordinary["w1_sf"]))
    with pytest.raises(ValueError, match="w2d"):
        layer._weights(dict(copy, w2=split["w2"], w2_sf=split["w2_sf"]))

    # A failed scale allocation must roll back the pair, not the other projection.
    def partial(a, b, device):
        if a == e * inter * h // 32:
            return None
        return allocate(a, b, device)

    monkeypatch.setattr(locality, "split_empty", partial)
    mixed = pack("split")
    assert tuple(layer._weights(mixed)[2]) == (False, False, False, True)
    for suffix in ("", "_sf"):
        assert torch.equal(mixed["w1" + suffix], ordinary["w1" + suffix])
        assert torch.equal(mixed["w2" + suffix], split["w2" + suffix])


def test_mx_input_views():
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config

    prepare = FireflyMxfp8Mxfp4Config.prepare_activations
    buf = torch.randn(7 * 256 + 1, device="cuda", dtype=torch.bfloat16)
    for x in (buf[1:].view(7, 256), buf[:-1].view(256, 7).t()):
        q, sf = prepare(x)
        expected, scales = _quant8(x)
        assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(sf.view(torch.uint8), scales)
    q, sf = prepare(buf[:0].view(0, 256))
    assert q.shape == (0, 256) and sf.shape == (0, 8)
    assert q.dtype == sf.dtype == torch.float8_e4m3fn
    with pytest.raises(ValueError, match="256"):
        prepare(buf[:128].view(1, 128))


def test_mx_block_quantization():
    # Every finite nonnegative BF16 amax, including subnormal inputs.
    amax = torch.arange(0x7F80, device="cuda", dtype=torch.int16).view(torch.bfloat16)
    factors = torch.linspace(-1, 1, 32, device="cuda")
    x = (amax.float()[:, None] * factors).bfloat16()
    q, sf = _quant8(x)
    actual, scales = flashinfer.mxfp8_quantize(
        x, is_sf_swizzled_layout=False, backend="cuda"
    )
    assert torch.equal(sf.flatten(), scales.view(torch.uint8).flatten())
    assert torch.equal(q.view(torch.uint8), actual.view(torch.uint8))


def _dequant(q, sf, fp4=False):
    if fp4:
        codes = q.view(torch.uint8)
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
        lut = torch.cat((levels, -levels))
        q = lut[torch.stack((codes & 15, codes >> 4), -1).long().flatten(-2)]
    scale = torch.exp2(sf.view(torch.uint8).reshape(*q.shape[:-1], -1).float() - 127)
    return (q.float().unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2)


def _ref_weights(w):
    q, sf = flashinfer.mxfp4_quantize(
        w.flatten(0, 1), sfLayout=flashinfer.SfLayout.layout_linear
    )
    return _dequant(q, sf, True).reshape_as(w)


def _reference(pack, w1, w2, gated, offset):
    x = _dequant(pack.hidden_states_q, pack.hidden_states_scale)
    result = torch.zeros_like(x)
    for e in range(w1.size(0)):
        rows, slots = torch.where(pack.topk_ids == e + offset)
        if not rows.numel():
            continue
        pre = x[rows] @ w1[e].T
        if gated:
            up, gate = pre.chunk(2, 1)
            mid = torch.nn.functional.silu(gate) * up
        else:
            mid = pre.relu().square()
        value = _dequant(*_quant8(mid)) @ w2[e].T
        result[rows] += value * pack.topk_weights[rows, slots, None].float()
    return result


@pytest.mark.parametrize("m,bm", [(113, 16), (223, 32)])
def test_mx_tile_table(m, bm):
    """Check tile indices, row limits and route offsets across empty experts."""
    from flashinfer.experimental.firefly.moe import CuteMoE

    e, topk, h, inter = 67, 4, 512, 384
    layer = CuteMoE(e, topk, h, inter, max_tokens=m, per_token_scale=False, mx=True)
    geometry = layer._geometry(m)
    assert geometry["bm"] == bm
    stride = geometry["mb"]
    weights = _repeated_weights(e, h, inter, True)
    q = torch.ones(m, h, device="cuda").to(torch.float8_e4m3fn)
    sf = torch.full((m, h // 32), 127, dtype=torch.uint8, device="cuda")
    ids = torch.full((m, topk), e, device="cuda", dtype=torch.int32)
    # The first two experts share a scan lane. The final expert occupies
    # two tiles in the last lane with any routes.
    ids[: bm - 1, 0] = 1
    ids[bm - 1 : 2 * bm - 1, 0] = 32
    ids[2 * bm - 1 : 3 * bm, 0] = e - 1
    ids[3 * bm, 0] = 2
    out = layer(
        q,
        sf,
        None,
        weights,
        topk_ids=ids,
        topk_weights=torch.ones(m, topk, device="cuda"),
    )
    assert torch.all(out[: 3 * bm + 1] == 32)
    assert torch.all(out[3 * bm + 1 :] == 0)

    def table(name, n=5):
        return layer.ws.view(name, (n,), torch.int32).tolist()

    assert table("count", 1) == [5 * bm]
    assert table("experts") == [1, 2, 32, e - 1, e - 1]
    assert table("limits") == [bm - 1, bm + 1, 3 * bm, 4 * bm + 1, 4 * bm + 1]
    last = (e - 1) * stride
    assert table("tbase") == [stride, 2 * stride, 32 * stride, last, last + bm]


@pytest.mark.parametrize("experts", [3, 6])
def test_mx_scan_counts(experts):
    """Check independent expert prefixes, including a partial final scan step."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32

    from flashinfer.experimental.firefly.moe import _ptr
    from flashinfer.experimental.firefly.placement import ScanCounts

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    gen = torch.Generator(device="cuda").manual_seed(53)
    counts = torch.randint(
        0, 129, (2051, experts), device="cuda", dtype=torch.int32, generator=gen
    )
    counts[:, 1] = 0
    partial = torch.empty_like(counts)
    ptr = _ptr(partial, Int32)
    scan = cute.compile(ScanCounts(experts, pair_experts=True), ptr, Int32(1), stream)
    for chunks in (257, 1024, 1025, 2049):
        partial.copy_(counts)
        scan(ptr, Int32(chunks), stream)
        expected = counts.clone()
        expected[0].zero_()
        expected[1 : chunks + 1] = counts[:chunks].cumsum(0, dtype=torch.int32)
        assert torch.equal(partial, expected)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize(
    "h,inter,localize", [(512, 384, False), (1536, 1664, False), (2048, 2048, True)]
)
def test_mx_routes_and_replay(gated, fused, pdl, h, inter, localize, monkeypatch):
    _check_routes_and_replay(gated, fused, pdl, h, inter, localize, monkeypatch, 8, 4)


@pytest.mark.parametrize(
    "topk,local,fused,fp32",
    [
        (12, 32, True, False),
        (13, 32, True, True),
        (16, 12, True, False),
        (16, 32, False, False),
    ],
)
def test_mx_fused_accumulation_limit(topk, local, fused, fp32):
    from flashinfer.experimental.firefly.moe import CuteMoE

    if get_compute_capability(torch.device("cuda")) != (10, 7):
        pytest.skip("FP32 fused accumulation needs SM107")
    layer = CuteMoE(
        32,
        topk,
        2048,
        2048,
        max_tokens=4096,
        local_num_experts=local,
        activation=SwiGLU(),
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    assert layer.sum_f32 == fp32
    if fp32:
        g = layer._geometry(4096)
        assert g["long"] and g["wm_dn"]
        assert not g["two"] or g["mx_wide"]
        props = torch.cuda.get_device_properties(layer.dev)
        capacity = props.multi_processor_count * props.max_threads_per_multi_processor
        limit = capacity * 8 // layer.H
        assert layer.plan(limit).cast_queued
        assert not layer.plan(limit + 1).cast_queued


@pytest.mark.parametrize(
    "gated,pdl,topk", [(True, True, 15), (True, True, 24), (False, False, 31)]
)
def test_mx_fused_accumulation(gated, pdl, topk, monkeypatch):
    """Replay high fan-in launches with valid, empty and partially local routes."""
    if get_compute_capability(torch.device("cuda")) != (10, 7):
        pytest.skip("FP32 fused accumulation needs SM107")
    _check_routes_and_replay(gated, True, pdl, 512, 512, True, monkeypatch, 48, topk)


def _check_routes_and_replay(
    gated, fused, pdl, h, inter, localize, monkeypatch, experts, topk
):
    import flashinfer.fused_moe as F
    from flashinfer.experimental.firefly import schedule_die

    if localize:
        # Exercise placement and scheduling with small test weights.
        monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 1)

    gen = torch.Generator(device="cuda").manual_seed(24)
    local, offset = (experts, 0) if gated else (experts // 2, experts // 4)
    act = SwiGLU() if gated else ReLU2()
    cfg = F.FireflyMxfp8Mxfp4Config()
    quant = F.QuantConfig(weight=F.QuantFormat.MXFP4, activation=F.QuantFormat.MXFP8)
    ms = (1, 2, 3, 4, 9, 29, 64, 2049, 4097)
    layer = F.MoELayer(
        F.MoEConfig(
            routing=F.RoutingConfig(num_experts=experts, top_k=topk),
            quant=quant,
            experts=F.ExpertConfig(
                intermediate_size=inter,
                local_expert_offset=offset,
                local_num_experts=local,
            ),
            activation=act,
            backend=F.BackendOptions(candidates=(cfg,)),
            finalize=F.MoEFinalizeConfig(use_fused_finalize=fused),
            execution=F.ExecutionConfig(tune_max_num_tokens=max(ms), enable_pdl=pdl),
        )
    )

    def rand(*dims):
        return torch.randn(*dims, device="cuda", generator=gen)

    w1 = (rand(local, inter * (1 + gated), h) * 0.02).bfloat16()
    w2 = (rand(local, h, inter) * 0.02).bfloat16()
    weights = F.MoEWeightPack()
    weights.prepare_for(
        "firefly_mxfp8_mxfp4",
        cfg.prepare_weights(
            w1,
            w2,
            quant=quant,
            localize=localize,
            num_local_experts=local,
            hidden_size=h,
            intermediate_size=inter,
            activation=act,
        ),
    )
    w1, w2 = _ref_weights(w1), _ref_weights(w2)
    mode = (
        F.RoutingInputMode.UnpackedPrecomputed
        if pdl
        else F.RoutingInputMode.PackedPrecomputed
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in ms:
            q, sf = cfg.prepare_activations(rand(m, h).bfloat16(), quant=quant)
            ids = rand(m, experts).topk(topk).indices.int()
            score_dtype = torch.float16 if fused else torch.float32
            scores = rand(m, topk).sigmoid().to(torch.bfloat16 if pdl else score_dtype)
            if not pdl:
                sf = sf.view(torch.uint8)
            pack = F.MoEActivationPack(q, sf, ids, scores, routing_input_mode=mode)

            def check(out):
                ref = _reference(pack, w1, w2, gated, offset)
                assert torch.isfinite(out).all()
                assert torch.equal(
                    out[ref.eq(0).all(-1)], ref[ref.eq(0).all(-1)].bfloat16()
                )
                err = (out.float() - ref).norm() / ref.norm().clamp_min(1e-8)
                limit = 0.003 if min(topk, local) > 12 else 0.0065 if fused else 0.005
                assert err < limit, (m, err.item())

            check(layer(pack, weights))
            assert layer.winner_backend == "firefly_mxfp8_mxfp4"
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = layer(pack, weights)
            if not fused and m <= 4:
                # Inline gate/up writes the route weights. Replaying with
                # only new weights must not expose the previous values.
                graph.replay()
                scores.mul_(0.5)
                graph.replay()
                check(output)
            for step in range(3):
                x, s = cfg.prepare_activations(rand(m, h).bfloat16())
                q.copy_(x)
                sf.view(torch.uint8).copy_(s.view(torch.uint8))
                ids.copy_(rand(m, experts).topk(topk).indices.int())
                scores.copy_(rand(m, topk).sigmoid())
                ids[0].fill_(-1)
                scores[0].fill_(float("nan"))
                # Replay a nonempty shard again after skipping every route.
                if step == 1:
                    ids.fill_(experts)
                graph.replay()
                check(output)
                if not fused:
                    previous = output.clone()
                    graph.replay()
                    assert torch.equal(previous, output)
    torch.cuda.current_stream().wait_stream(stream)


def test_mx_contract():
    import flashinfer.fused_moe as F
    from flashinfer.fused_moe.runners import FireflyMxfp8Mxfp4Runner

    backend = F.FireflyMxfp8Mxfp4Config()
    assert backend.supported(100) and backend.supported(103)
    assert backend.supported(107) and not backend.supported(120)
    quant = F.QuantConfig(weight=F.QuantFormat.MXFP4, activation=F.QuantFormat.MXFP8)
    cfg = F.MoEConfig(
        routing=F.RoutingConfig(num_experts=4, top_k=2),
        quant=quant,
        experts=F.ExpertConfig(intermediate_size=256),
        backend=F.BackendOptions(candidates=(backend,)),
    )
    x = torch.zeros(2, 256, device="cuda", dtype=torch.bfloat16)
    q, sf = backend.prepare_activations(x, quant=quant)
    for invalid in (
        F.QuantConfig(weight=F.QuantFormat.NVFP4, activation=F.QuantFormat.NVFP4),
        F.QuantConfig(*quant.pair, swizzled_scale_factors=True),
        F.QuantConfig(*quant.pair, per_token_scale=True),
        F.QuantConfig(*quant.pair, output=F.QuantFormat.FP16),
    ):
        with pytest.raises(ValueError, match="Firefly MX"):
            backend.prepare_activations(x, quant=invalid)
    ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device="cuda")
    scores = torch.ones(2, 2, device="cuda")
    pack = F.MoEWeightPack()
    key = "firefly_mxfp8_mxfp4"
    pack.prepare_for(key, {"gated": True})
    runner = FireflyMxfp8Mxfp4Runner(cfg, x.device)
    runner.check_support()
    runner.build()
    for data, scale in (
        (q[:, :0], sf[:, :0]),
        (q.view(torch.uint8), sf),
        (q, sf[:, :-1]),
        (q, sf.view(torch.float8_e8m0fnu)),
    ):
        with pytest.raises(ValueError, match="MXFP8"):
            runner.pack_inputs(F.MoEActivationPack(data, scale, ids, scores), pack)
    with pytest.raises(ValueError, match="weight view"):
        runner.pack_inputs(F.MoEActivationPack(q, sf, ids, scores), pack)


@pytest.mark.parametrize(
    "h,inter,topk,localize",
    [(768, 640, 10, False), (1536, 1664, 3, False), (2048, 2048, 3, "copy")],
)
def test_mx_replay_weight_descriptors(h, inter, topk, localize, monkeypatch):
    """Alternate direct and grouped graphs with distinct and reused weight addresses."""
    import flashinfer.fused_moe as F
    from flashinfer.experimental.firefly import schedule_die
    from flashinfer.experimental.firefly.moe import shared_moe
    from flashinfer.fused_moe.runners import FireflyMxfp8Mxfp4Runner

    e = 24
    backend = F.FireflyMxfp8Mxfp4Config()
    cfg = F.MoEConfig(
        routing=F.RoutingConfig(num_experts=e, top_k=topk),
        quant=F.QuantConfig(weight=F.QuantFormat.MXFP4, activation=F.QuantFormat.MXFP8),
        experts=F.ExpertConfig(intermediate_size=inter),
        activation=F.SwiGLU(),
        backend=F.BackendOptions(candidates=(backend,)),
        execution=F.ExecutionConfig(tune_max_num_tokens=129, enable_pdl=True),
        finalize=F.MoEFinalizeConfig(use_fused_finalize=False),
    )
    runner = FireflyMxfp8Mxfp4Runner(cfg, torch.device("cuda"))
    runner.check_support()
    runner.build()
    if localize:
        # Exercise placement and scheduling with small test weights.
        monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 1)

    gen = torch.Generator(device="cuda").manual_seed(75)

    def rand(*dims):
        return torch.randn(*dims, device="cuda", generator=gen)

    views, refs, packs = [], [], []
    for _ in range(2):
        w1 = (rand(e, 2 * inter, h) * 0.02).bfloat16()
        w2 = (rand(e, h, inter) * 0.02).bfloat16()
        view = backend.prepare_weights(
            w1,
            w2,
            num_local_experts=e,
            localize=localize,
            hidden_size=h,
            intermediate_size=inter,
        )
        weights = F.MoEWeightPack()
        weights.prepare_for(runner.backend_key, view)
        views.append(view)
        refs.append((_ref_weights(w1), _ref_weights(w2)))
        packs.append(weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    with torch.cuda.stream(stream):
        for m, idx in ((3, 0), (129, 0), (3, 1)):
            q, sf = backend.prepare_activations(rand(m, h).bfloat16())
            ids = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(m, 1)
            pack = F.MoEActivationPack(q, sf, ids, rand(m, topk).sigmoid())
            inputs = runner.pack_inputs(pack, packs[idx])
            runner.forward(inputs, do_preparation=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = runner.forward(inputs)
            graphs.append((graph, pack, out, idx))

        def check():
            for graph, pack, out, idx in reversed(graphs):
                graph.replay()
                ref = _reference(pack, *refs[idx], True, 0)
                assert (out.float() - ref).norm() < 0.005 * ref.norm()

        check()
        # Direct and grouped calls can read different copies.
        for name in views[0].keys() - {"gated"}:
            views[0][name].copy_(views[1][name])
        refs[0] = refs[1]
        check()
        options = dict(max_tokens=129, per_token_scale=False)
        nv = shared_moe(e, topk, h, inter, mx=False, **options)
        mx = shared_moe(e, topk, h, inter, mx=True, **options)
        assert nv is not mx
        # An address hit must not mask a different layout or type.
        mx._weights(views[0])
        w = views[0]["w1"]
        if w.ndim == 4:
            assert mx._geometry(3)["s"].direct
            for key, shape in (
                ("w1", (e, 2 * inter, h // 2)),
                ("w2", (e, h, inter // 2)),
            ):
                with pytest.raises(ValueError, match=key):
                    mx._weights(dict(views[0], **{key: views[0][key].view(shape)}))
        for bad in (
            w.transpose(1, 2),
            w.view(torch.int8),
            w.as_strided(w.shape, (0,) * (w.ndim - 1) + (1,)),
        ):
            with pytest.raises((ValueError, TypeError), match="w1"):
                mx._weights(dict(views[0], w1=bad))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("h,inter", [(1536, 256), (1024, 640)])
def test_mx_relu_tile_transitions(h, inter):
    """Exercise partially filled experts, paired projections and a short FC2."""
    import flashinfer.fused_moe as F

    experts, topk = 192, 8
    backend = F.FireflyMxfp8Mxfp4Config()
    activation = F.ReLU2()
    gen = torch.Generator(device="cuda").manual_seed(61)

    def rand(*dims):
        return torch.randn(*dims, device="cuda", generator=gen)

    sizes = (1056, 1248, 1344, 4609)
    layer = F.MoELayer(
        F.MoEConfig(
            routing=F.RoutingConfig(num_experts=experts, top_k=topk),
            quant=F.QuantConfig(
                weight=F.QuantFormat.MXFP4, activation=F.QuantFormat.MXFP8
            ),
            experts=F.ExpertConfig(intermediate_size=inter),
            activation=activation,
            backend=F.BackendOptions(candidates=(backend,)),
            finalize=F.MoEFinalizeConfig(use_fused_finalize=True),
            execution=F.ExecutionConfig(tune_max_num_tokens=max(sizes)),
        )
    )
    w1 = (rand(experts, inter, h) * 0.02).bfloat16()
    w2 = (rand(experts, h, inter) * 0.02).bfloat16()
    weights = F.MoEWeightPack()
    weights.prepare_for(
        "firefly_mxfp8_mxfp4",
        backend.prepare_weights(
            w1,
            w2,
            num_local_experts=experts,
            hidden_size=h,
            intermediate_size=inter,
            activation=activation,
        ),
    )
    w1, w2 = _ref_weights(w1), _ref_weights(w2)
    for m in sizes:
        q, sf = backend.prepare_activations(rand(m, h).bfloat16())
        ids = rand(m, experts).topk(topk).indices.int()
        scores = rand(m, topk).sigmoid()
        pack = F.MoEActivationPack(q, sf, ids, scores)
        for concentrated in (False, True):
            if concentrated:
                ids.copy_(torch.arange(topk, device="cuda", dtype=torch.int32))
            out = layer(pack, weights)
            ref = _reference(pack, w1, w2, False, 0)
            assert (out.float() - ref).norm() < 0.0065 * ref.norm()


@pytest.mark.parametrize(
    "e,h,inter,fused",
    [
        (2, 4096, 1152, True),
        (2, 4096, 1152, False),
        (2, 4096, 640, False),
        (2, 5120, 2048, True),
        (2, 5120, 2048, False),
        (2, 6144, 2304, False),
        (2, 5376, 2304, True),  # A partial scale vector keeps staged rows.
        (2, 5120, 4224, False),  # More than 32 passes over the input.
        (48, 5120, 2048, False),
        (48, 6144, 2304, True),
    ],
)
def test_mx_paired_projections(e, h, inter, fused):
    """Single nonzero products make each intermediate block exactly predictable."""
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.experimental.firefly.schedule import two_cta_down
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config

    backend = FireflyMxfp8Mxfp4Config()
    layer = CuteMoE(
        e,
        1,
        h,
        inter,
        max_tokens=8192,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    cols = torch.arange(h, device="cuda")
    channel = torch.arange(inter, device="cuda")
    factor = torch.exp2(((channel // 32) % 7 - 3).float())
    factor = torch.stack((factor, -factor))
    w1 = torch.zeros(2, 2 * inter, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(2, h, inter, device="cuda", dtype=torch.bfloat16)
    w1[:, :inter, 32] = factor
    w1[:, inter:, 0] = 1
    w2[:, cols, cols % inter] = 1
    view = backend.prepare_weights(
        w1, w2, num_local_experts=2, hidden_size=h, intermediate_size=inter
    )
    if e > 2:
        for key in ("w1", "w1_sf", "w2", "w2_sf"):
            v = view[key]
            view[key] = v.repeat(e // 2, *([1] * (v.ndim - 1)))
    for m in (2, 29, 8192) if inter == 1152 and not fused else (8192,):
        g = layer._geometry(m)
        direct = g["s"].direct
        if g.get("wm_gu"):
            assert g["wm_dn"] and g["mx_wide"] == (e > 2)
            assert g["pad"] == (256 if g["mx_wide"] else 128)
            assert g["gather_input"] == (h % 512 == 0 and inter <= 4096)
        elif m == 8192:
            assert h == 4096 and g["two"]
            assert g["gather_input"]
            if inter == 1152:
                assert g["dpair"]
            else:
                assert not g["dpair"] and two_cta_down(m, 1, h, inter, e)
        elif m == 2:
            assert direct
        else:
            assert not direct and not g["long"]
        row = torch.arange(m, device="cuda")
        # A 49-row tail leaves the second writeback group idle. Its
        # complement crosses the boundary between writeback groups.
        # The wide case also has an entirely empty second block.
        cut = 305 if g.get("wm_gu") else 257
        ids = (row >= (cut if m == 8192 else m // 2)).int()
        x = torch.zeros(m, h, device="cuda", dtype=torch.bfloat16)
        x[:, 0] = 32
        x[:, 32] = 1.0 + (row % 8) / 8.0
        q, sf = backend.prepare_activations(x)
        skey = "mid_sf" if direct else "sf2"
        layer.ws.bufs[skey].fill_(255)
        output = layer(
            q,
            sf,
            None,
            view,
            topk_ids=ids[:, None],
            topk_weights=torch.ones(m, 1, device="cuda"),
        )
        # SiLU(32) rounds to 32. Vary the peak across adjacent half-atoms.
        mid = 32 * x[:, 32:33].float() * factor[ids.long()]
        expected, scale = _quant8(mid)
        assert torch.equal(output, mid[:, cols % inter].bfloat16())
        if fused:
            continue
        rows = m if direct else g["rows"]
        bm = 1 if direct else g["bm"]
        order = row if direct else layer.ws.view("inverse", (m,), torch.int32).long()
        values = layer.ws.view("mid" if direct else "q2", (rows, inter))
        raw = layer.ws.view(skey, (rows // bm, 128, inter // 32))
        actual = _unswizzle(raw)
        assert torch.equal(values[order], expected.view(torch.uint8))
        assert torch.equal(actual[order // bm, order % bm], scale)
        assert (actual != 255).sum() == m * (inter // 32)


@pytest.mark.parametrize(
    "h,inter", [(512, 384), (1536, 1536), (8448, 512), (512, 6144), (3072, 6144)]
)
def test_mx_relu_direct(h, inter):
    """Check natural row order and all four scale bytes of each direct tile."""
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.experimental.firefly.weights import prepare_mxfp4_view

    if get_compute_capability(torch.device("cuda")) != (10, 7):
        pytest.skip("Direct ReLU2 needs SM107")
    layer = CuteMoE(
        2,
        1,
        h,
        inter,
        max_tokens=2,
        activation=ReLU2(),
        use_fused_finalize=False,
        per_token_scale=False,
        mx=True,
    )
    sched = layer._geometry(2)["s"]
    assert sched.direct
    # Each grid fits a single CTA per SM. Exercise both deep pipelines
    # and the shorter down pipeline that shares space with gate/up.
    block = (layer.cta_smem - 2048) // (11 * 1024)
    shared = (layer.sm_bytes // 2 - 2048) // (11 * 1024)
    assert sched.gate_up.stages == min(h // 128, block)
    limit = block if inter // 128 > 2 * block else shared
    assert sched.down.stages == min(inter // 128, limit)
    cols = torch.arange(h, device="cuda")
    row = torch.arange(inter, device="cuda")
    value = torch.exp2(((row // 32) % 7 - 3).float())
    value = torch.where(row % 2 == 0, value, -value)
    factor = torch.stack((value, -value))
    w1 = torch.zeros(2, inter, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(2, h, inter, device="cuda", dtype=torch.bfloat16)
    # Round-robin the nonzero column across K tiles, including refills.
    src = (row * 128 + row // (h // 128)) % h
    dst = (cols * 128 + cols // (inter // 128)) % inter
    w1[:, row, src] = factor.bfloat16()
    w2[:, cols, dst] = 1
    view = prepare_mxfp4_view(
        w1,
        w2,
        num_local_experts=2,
        hidden_size=h,
        intermediate_size=inter,
        activation=ReLU2(),
    )
    raw = layer.ws.view("mid_sf", (2, 128, inter // 32))
    raw.fill_(255)
    out = layer(
        torch.ones(2, h, device="cuda").to(torch.float8_e4m3fn),
        torch.full((2, h // 32), 127, device="cuda", dtype=torch.uint8),
        None,
        view,
        topk_ids=torch.arange(2, device="cuda", dtype=torch.int32)[:, None],
        topk_weights=torch.ones(2, 1, device="cuda"),
    )
    mid = factor.relu().square()
    expected, scale = _quant8(mid)
    assert torch.equal(out, mid[:, dst].bfloat16())
    assert torch.equal(layer.ws.view("mid", (2, inter)), expected.view(torch.uint8))
    assert torch.equal(_unswizzle(raw)[:, 0], scale)
    assert (raw != 255).sum() == 2 * (inter // 32)


def test_mx_nvfp4_direct_replay():
    """Capture both formats back to back with the same shape and routing."""
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config, FireflyNvfp4Config

    e, h, inter = 8, 1024, 512
    gen = torch.Generator(device="cuda").manual_seed(47)
    w1, w2 = [
        (torch.randn(e, n, k, device="cuda", generator=gen) * 0.02).bfloat16()
        for n, k in ((2 * inter, h), (h, inter))
    ]
    layers = []
    for mx, config in ((True, FireflyMxfp8Mxfp4Config), (False, FireflyNvfp4Config)):
        layer = CuteMoE(
            e, 1, h, inter, max_tokens=4, enable_pdl=True, mx=mx, per_token_scale=False
        )
        view = config.prepare_weights(
            w1, w2, num_local_experts=e, hidden_size=h, intermediate_size=inter
        )
        layers.append((layer, view))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captures = []
    with torch.cuda.stream(stream):
        for m in (3, 4):
            ids = torch.arange(m, device="cuda", dtype=torch.int32)[:, None]
            route = dict(topk_ids=ids, topk_weights=torch.ones(m, 1, device="cuda"))
            x = torch.randn(m, h, device="cuda", generator=gen).bfloat16()
            inputs = (
                FireflyMxfp8Mxfp4Config.prepare_activations(x),
                (
                    torch.full((m, h // 2), 0x22, device="cuda", dtype=torch.uint8),
                    torch.ones((m, h // 16), device="cuda").to(torch.float8_e4m3fn),
                ),
            )
            calls = []
            for (layer, view), (q, sf) in zip(layers, inputs, strict=True):
                assert layer._geometry(m)["s"].direct
                args = (q, sf, None, view)
                layer(*args, **route)
                calls.append((layer, args))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                ys = [op(*args, **route) for op, args in calls]
            captures.append((graph, route, calls, ys))
        for graph, route, calls, ys in reversed(captures):
            route["topk_ids"].add_(1)
            graph.replay()
            for (op, args), y in zip(calls, ys, strict=True):
                assert torch.equal(y, op(*args, **route))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "e,h,inter,fused",
    [
        (96, 4096, 2048, False),
        (96, 4096, 2048, True),
        (48, 4096, 2304, True),
        (48, 4096, 2304, False),
        # Both short projections copy their weight descriptors during PDL.
        (48, 4096, 4096, True),
        (48, 4096, 4096, False),
        (128, 1536, 512, True),
        (128, 1536, 512, False),
        (48, 5120, 2048, True),
        (48, 6144, 2304, False),
    ],
)
def test_mx_projection_replay(e, h, inter, fused):
    """Reuse one workspace for gathered and staged rows under PDL."""
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config

    backend = FireflyMxfp8Mxfp4Config()
    batches = [(e * 24, 32), (e * 30, 64), (8192, 128)]
    if e == 96:
        # The same buffers serve one row block and then two per CTA pair.
        batches.append((16384, 128))
    layer = CuteMoE(
        e,
        1,
        h,
        inter,
        max_tokens=batches[-1][0],
        enable_pdl=True,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    # Alternate experts flip the sign of the up projection. Replicate
    # the two packed experts to keep the BF16 source allocation small.
    w1 = torch.zeros(2, 2 * inter, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(2, h, inter, device="cuda", dtype=torch.bfloat16)
    w1[0, :inter, 32] = 1
    w1[1, :inter, 32] = -1
    w1[:, inter:, 0] = 1
    w2[:, :, 0] = 1
    view = backend.prepare_weights(
        w1, w2, num_local_experts=2, hidden_size=h, intermediate_size=inter
    )
    for key in ("w1", "w1_sf", "w2", "w2_sf"):
        v = view[key]
        view[key] = v.repeat(e // 2 + 1, *([1] * (v.ndim - 1)))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captures = []
    with torch.cuda.stream(stream):
        for m, bm in batches:
            geometry = layer._geometry(m)
            assert geometry["bm"] == bm
            assert geometry["gather_input"] == (bm == 128)
            if bm == 128 and h >= 5120:
                assert geometry["wm_gu"] and geometry["wm_dn"]
            if bm == 128 and e == 96 and m == 8192:
                assert geometry["wm_gu"] and geometry["wm_dn"]
                assert not geometry["mx_wide"] and geometry["pad"] == 128
                assert geometry["check_density"]
            elif bm == 128 and h == 4096:
                assert geometry["two"] == (inter == 2048)
                assert geometry["wm_gu"] == (inter > 2048)
                assert geometry["mx_wide"] and geometry["wm_dn"]
                assert not geometry["dpair"]
            if bm == 128 and inter == 512:
                assert not geometry["two"] and not geometry["dpair"]
            x = torch.zeros(m, h, device="cuda", dtype=torch.bfloat16)
            x[:, 0] = 32
            x[:, 32] = 1
            q, sf = backend.prepare_activations(x)
            ids = (torch.arange(m, device="cuda", dtype=torch.int32) % e)[:, None]
            route = dict(topk_ids=ids, topk_weights=torch.ones(m, 1, device="cuda"))
            # A one-expert shift changes both addresses and signs.
            shift = int(bm == 64)
            weights = {
                key: value if key == "gated" else value[shift : shift + e]
                for key, value in view.items()
            }
            layer(q, sf, None, weights, **route)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = layer(q, sf, None, weights, **route)
            captures.append((graph, x, q, sf, route, y, shift))
        for value in (1.0, 1.5):
            for graph, x, q, sf, route, y, shift in reversed(captures):
                ids = route["topk_ids"]
                if e == 96 and ids.shape[0] == 8192 and value == 1.5:
                    # Move from partially filled rows to full tiles in the
                    # same capture. Both launches must agree on the owner.
                    ids.remainder_(16)
                ids.bitwise_xor_(1)
                x[:, 32] = value
                new_q, new_sf = backend.prepare_activations(x)
                q.copy_(new_q)
                sf.copy_(new_sf)
                graph.replay()
                sign = 1 - 2 * ((ids + shift) % 2)
                expected = (sign * (32 * value)).bfloat16()
                assert torch.equal(y, expected.expand_as(y))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize(
    "gated,h,inter,fused,wide",
    [
        (True, 2048, 512, False, False),
        (True, 2048, 640, False, False),
        (False, 2048, 768, False, False),
        (True, 2048, 896, False, False),
        (True, 5120, 2048, True, True),
        (True, 5120, 2048, False, True),
        (True, 5120, 2176, False, False),
        (True, 5376, 2176, False, False),
        (True, 5120, 2560, False, True),
        (False, 2048, 2688, True, True),
    ],
)
def test_mx_down_pair_routes(gated, h, inter, fused, wide):
    """Exercise the independent down pair and exact multi-route wide stores."""
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config

    e = 128 if h >= 5120 and not wide else 64
    topk, m = 8, 1536 if wide else 1024
    act = SwiGLU() if gated else ReLU2()
    layer = CuteMoE(
        e,
        topk,
        h,
        inter,
        max_tokens=m,
        activation=act,
        enable_pdl=True,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    g = layer._geometry(m)
    assert g["wm_dn"] and not g["dpair"] and g["mx_wide"] == wide
    if not wide:
        assert not g["two"] and g["wm_gu"] == (e == 128)
        if g["wm_gu"]:
            from flashinfer.experimental.firefly.moe import _Build, F32

            b = _Build(m, layer.base, F32, g, None)
            spec = layer._down_spec(b, layer._grouped_choices(b))
            assert spec.kw.get("mx_pair_columns", False) == (h % 512 == 0)

    # Each expert contributes one exact product per column. Vary signs
    # across both CTA ranks and expert IDs. All partial sums fit in BF16.
    cfg = FireflyMxfp8Mxfp4Config()
    cols = torch.arange(h, device="cuda")
    # Different patterns in all four 128-column tiles of a pair.
    signs = 1 - 2 * ((cols >> ((cols // 128) % 4)) % 2)
    w1 = torch.zeros(2, (1 + gated) * inter, h, device="cuda", dtype=torch.bfloat16)
    w1[:, :inter, 32] = 1
    if gated:
        w1[:, inter:, 0] = 1
    w2 = torch.zeros(2, h, inter, device="cuda", dtype=torch.bfloat16)
    w2[0, :, -1] = signs
    w2[1, :, -1] = -signs
    view = cfg.prepare_weights(
        w1,
        w2,
        num_local_experts=2,
        hidden_size=h,
        intermediate_size=inter,
        activation=act,
    )
    for key in ("w1", "w1_sf", "w2", "w2_sf"):
        v = view[key]
        view[key] = v.repeat(e // 2, *([1] * (v.ndim - 1)))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        row = torch.arange(m, device="cuda", dtype=torch.int32)
        slot = torch.arange(topk, device="cuda", dtype=torch.int32)
        ids = (row[:, None] + slot) % e
        weights = torch.full((m, topk), 1 / 16, device="cuda")
        weights[:, 0] = 9 / 16
        x = torch.zeros(m, h, device="cuda", dtype=torch.bfloat16)
        x[:, 0] = 32
        x[:, 32] = 1
        q, sf = cfg.prepare_activations(x)
        route = dict(topk_ids=ids, topk_weights=weights)
        layer(q, sf, None, view, **route)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = layer(q, sf, None, view, **route)
        for shift in (0, 1):
            # Concentrating half the routes leaves empty second blocks.
            if shift:
                ids[: m // 2] = slot
                ids.add_(1).remainder_(e)
                weights[:, 0], weights[:, 1] = 1 / 16, 9 / 16
            # Switching between 1 and 3 changes both E4M3 and UE8M0 bytes.
            value = 1 + 2 * ((row + shift) % 2)
            x[:, 32] = value
            new_q, new_sf = cfg.prepare_activations(x)
            assert not torch.equal(q.view(torch.uint8), new_q.view(torch.uint8))
            assert not torch.equal(sf.view(torch.uint8), new_sf.view(torch.uint8))
            q.copy_(new_q)
            sf.copy_(new_sf)
            graph.replay()
            mid = 32 * value if gated else value.square()
            combined = ((1 - 2 * (ids % 2)) * weights).sum(1) * mid
            assert torch.equal(y, (combined[:, None] * signs).bfloat16())
        if not wide and g["wm_gu"]:
            # Cross the live MMA boundaries and leave the other routes
            # invalid. Each token has at most one exact contribution.
            ids.fill_(-1)
            weights.fill_(float("nan"))
            expected = torch.zeros_like(mid)
            start = 0
            for expert, count in enumerate((1, 15, 17, 63, 65, 127)):
                rows = slice(start, start + count)
                ids[rows, 0] = expert
                weights[rows, 0] = 1
                expected[rows] = (1 - 2 * (expert % 2)) * mid[rows]
                start += count
            graph.replay()
            assert torch.equal(y, (expected[:, None] * signs).bfloat16())
            ids.fill_(e)
            y.fill_(float("nan"))
            graph.replay()
            assert torch.equal(y, torch.zeros_like(y))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("fused", [False, True])
def test_mx_relu_paired_tail(fused):
    """Check both weight halves and the final 128-column projection."""
    from flashinfer.experimental.firefly import moe
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config, ReLU2

    e, h, inter = 40, 1024, 2432
    m = e * 240
    backend = FireflyMxfp8Mxfp4Config()
    act = ReLU2()
    layer = moe.CuteMoE(
        e,
        1,
        h,
        inter,
        max_tokens=m,
        activation=act,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    row = torch.arange(m, device="cuda")
    ids = (row % e).int()
    ids[: e * 128 : e] = e - 1
    cols = torch.arange(h, device="cuda")
    channel = torch.arange(inter, device="cuda")
    expert = torch.arange(e, device="cuda")
    factor = torch.exp2(((channel // 32 + expert[:, None]) % 5 - 2).float())
    # Distinguish both halves of each packed block as well as adjacent scales.
    factor *= torch.exp2(-(channel % 5).float())
    w1 = torch.zeros(e, inter, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(e, h, inter, device="cuda", dtype=torch.bfloat16)
    w1[:, :, 0] = factor
    # Include the last four MX blocks in the final output for both reductions.
    w2[:, cols, inter - h + cols] = 1
    view = backend.prepare_weights(
        w1,
        w2,
        num_local_experts=e,
        hidden_size=h,
        intermediate_size=inter,
        activation=act,
    )
    x = torch.zeros(m, h, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = torch.exp2(((row // e) % 3 - 1).float())
    q, sf = backend.prepare_activations(x)
    for size in (e * 40, e * 208, m):
        g = layer._geometry(size)
        assert g["two"] == (size >= e * 208)
        if size == e * 208 or (size == m and not fused):
            assert g["mx_wide"] and g["wm_dn"] and not g["dpair"]
        if size == m and fused:
            assert not g["mx_wide"] and g["dpair"]
        layer.ws.bufs["q2"].fill_(0x7F)
        layer.ws.bufs["sf2"].fill_(255)
        output = layer(
            q[:size],
            sf[:size],
            None,
            view,
            topk_ids=ids[:size, None],
            topk_weights=torch.ones(size, 1, device="cuda"),
        )
        if g["two"]:
            plan = layer.plan(size, local=layer._weights(view)[2])
            ops = {id(fn): op for op, fn in moe._COMPILED.values()}
            built = [ops[id(fn)] for fn, _ in plan.launches]
            (up,) = [op for op in built if isinstance(op, moe.GroupedGemm) and op.act]
            assert up.token_major and up.two_cta and up.n_tail
            assert up.mx_k64 == layer.sm107
        mid = (x[:size, :1].float() * factor[ids[:size].long()]).square()
        assert torch.equal(output, mid[:, -h:].bfloat16())
        values = layer.ws.view("q2", (g["rows"], inter))
        raw = layer.ws.view("sf2", (g["rows"] // g["bm"], 128, inter // 32))
        # A store past the last valid group can clobber the next padded row.
        assert (values != 0x7F).sum() == size * inter
        assert (raw != 255).sum() == size * (inter // 32)
        if not fused:
            expected, scale = _quant8(mid)
            order = layer.ws.view("inverse", (size,), torch.int32).long()
            actual = _unswizzle(raw)
            assert torch.equal(values[order], expected.view(torch.uint8))
            assert torch.equal(actual[order // g["bm"], order % g["bm"]], scale)


@pytest.mark.parametrize(
    "h,inter,fused",
    [
        (8704, 512, False),  # One partial round of scale groups.
        (3584, 2304, True),  # Token-major tiles stage the input rows.
        (3584, 2304, False),
        (4096, 2304, True),  # Pairs gather from the same input.
        (4096, 2304, False),
        (4352, 512, False),  # No full vector at the end of a scale row.
    ],
)
def test_mx_routed_input_scales(h, inter, fused):
    """Replay with new scales and routes, including skipped and padded rows."""
    from flashinfer.experimental.firefly.scatter import BlockScales

    m = (4 << 20) // (4 * (h // 32)) + 1
    ops = _check_routed_scales(8, m, h, inter, fused, pdl=True, paired=False)
    assert sum(isinstance(op, BlockScales) for op in ops) == int(h % 512 == 0)


@pytest.mark.parametrize("m", [8191, 8192])
def test_mx_indexed_scale_boundary(m):
    """An indexed route contributes 64 scale bytes at this hidden size."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm
    from flashinfer.experimental.firefly.scatter import BlockScales

    ops = _check_routed_scales(8, m, 2048, 512, False, pdl=True, paired=False)
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.evict_single and not down.evict_single
    assert sum(isinstance(op, BlockScales) for op in ops) == int(m == 8192)


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("inter,overlap", [(512, True), (2048, True), (2176, False)])
def test_mx_down_pair_pdl(pdl, inter, overlap):
    """Replay fixed-row pairs with a short, full or partial prefetch window."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm, use_pdl

    ops = _check_routed_scales(
        128, 4609, 2048, inter, False, pdl, paired=False, local=64
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.token_major and not up.two_cta and down.wm2
    assert not up.evict_single
    assert up.trigger_early == down.launch_pdl == overlap
    assert use_pdl(down) == (pdl and overlap)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("local", [64, 128])
def test_mx_relu_pair_padding(fused, local):
    """Replay with skipped routes and empty second halves of row pairs."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    ops = _check_routed_scales(
        128, 4544, 2048, 2432, fused, True, False, gated=False, local=local
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.token_major and up.two_cta
    assert (down.row_blocks == 2) == (not fused and local == 128)


@pytest.mark.parametrize(
    "e,m,h,inter,fused,wide,wpair",
    [
        (None, None, 4096, 2048, False, False, False),
        (None, None, 5120, 2048, False, True, False),
        (320, 1280, 4096, 512, False, False, False),
        (320, 1280, 4096, 2048, False, False, True),
        (320, 1920, 4096, 2048, False, False, True),
        (320, 1921, 4096, 2048, False, True, False),
        (320, 1921, 4096, 2048, True, False, False),
        (320, 1921, 4096, 1920, False, False, False),
        (320, 1921, 4352, 2048, False, False, True),
        (320, 2239, 4608, 2304, False, True, False),
    ],
)
def test_mx_short_pair_columns(e, m, h, inter, fused, wide, wpair):
    """Check column sharing across wave, row, K and alignment boundaries."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    if e is None:
        # At five experts per four SMs the down grid crosses 24
        # waves between eight and ten column groups per expert.
        sms = torch.cuda.get_device_properties("cuda").multi_processor_count
        e = (5 * sms + 3) // 4
        m = 6 * e + 1
    ops = _check_routed_scales(
        e, m, h, inter, fused, True, paired=True, topk=8, pair_columns=wide
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.wm2 and down.mx_pair_columns == wide
    assert down.wpair == wpair
    if wpair:
        assert down.acc_stages == 2 and down.wslots == 2 and down.D == 8
        if up.mx_pair_columns:
            assert not down.dynamic
    assert down.launch_pdl == (not wide or up.mx_pair_columns)
    assert up.trigger_early == (not fused and down.launch_pdl)


@pytest.mark.parametrize("wide", [False, True])
def test_mx_short_pair_columns_no_pdl(wide):
    from flashinfer.experimental.firefly.gemm import GroupedGemm, use_pdl

    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    e = (3 * sms + 1) // 2
    ops = _check_routed_scales(
        e,
        6 * e + wide,
        4096,
        2048,
        False,
        False,
        paired=True,
        topk=8,
        pair_columns=wide,
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.mx_pair_columns and down.mx_pair_columns == wide
    assert not use_pdl(down) and not down.dynamic
    if wide:
        assert not up.trigger_early and not down.launch_pdl
    else:
        assert down.wpair


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("m", [2304, 4095])
def test_mx_down_cache(m, pdl):
    """Include the intermediate scales and the result in the L2 budget."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm
    from flashinfer.experimental.firefly.schedule import mx_reduce_fits_l2

    ops = _check_routed_scales(256, m, 2048, 512, False, pdl, paired=False, topk=8)
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.token_major and not up.two_cta and not down.wm2
    budget = m * (8 * (4096 + 512 + 16) + 4096)
    assert mx_reduce_fits_l2(m, 8, 2048, 512, budget)
    assert not mx_reduce_fits_l2(m, 8, 2048, 512, budget - 1)
    l2 = getattr(torch.cuda.get_device_properties("cuda"), "L2_cache_size", 0)
    assert down.evict_weights == (budget <= l2)


def test_mx_gate_column_budget():
    """Use whole column groups and count work in CTA pairs."""
    from flashinfer.experimental.firefly.schedule import mx_column_pairs

    assert not mx_column_pairs(4096, 227, 152)
    assert mx_column_pairs(4096, 228, 152)
    assert not mx_column_pairs(4352, 256, 152)


@pytest.mark.parametrize(
    "e,local,inter,fused,pdl,share",
    [
        (192, None, 2048, False, True, False),
        (320, None, 1920, False, True, False),
        (320, None, 2048, False, False, True),
        (320, None, 2304, False, True, True),
        (320, None, 2304, True, False, True),
        (320, None, 2048, True, True, True),
        (640, 320, 2048, False, True, False),
    ],
)
def test_mx_gate_columns(e, local, inter, fused, pdl, share):
    """Replay the indexed gate/up with full and partial expert sets."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    ops = _check_routed_scales(
        e, 4 * e, 4096, inter, fused, pdl, paired=True, topk=8, local=local
    )
    up, _ = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.mx_pair_columns == share
    assert up.wslots == 1 + share and up.acc_stages == 2
    if share:
        assert up.evict_weights and up.split_columns and up.D == 8
        assert up.cta_bm * up.wslots == up.bm


@pytest.mark.parametrize(
    "e,m,h,inter,fused,pdl,local,evict",
    [
        (256, 1792, 5120, 2048, True, False, None, False),
        (256, 2048, 5376, 2048, False, True, None, True),
        (256, 3072, 4096, 2304, False, False, None, True),
        (256, 3073, 4096, 2304, False, False, None, False),
        (256, 2048, 5120, 2176, False, True, None, True),
        (192, 1536, 5120, 2048, False, True, None, True),
        (512, 4096, 5120, 2048, False, True, 256, False),
    ],
)
def test_mx_pair_weight_eviction(e, m, h, inter, fused, pdl, local, evict):
    """Keep weights shared by adjacent blocks on fixed indexed pairs."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    ops = _check_routed_scales(
        e, m, h, inter, fused, pdl, paired=False, topk=8, local=local
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.wm2 and up.bm == 128 and not up.check_rows
    assert up.evict_single == evict and not down.evict_single
    assert not up.mx_pair_columns and up.acc_stages == 2


def test_mx_reduce_budget():
    """Exercise both live-word boundaries and a partial tile at each budget."""
    from flashinfer.experimental.firefly.reduce import mx_reduce_shape

    for budget, wide, narrow in [(32, 3, 5), (64, 6, 10)]:
        assert mx_reduce_shape(wide, 2048, budget) == (1024, 2, 16)
        assert mx_reduce_shape(wide, 1536, budget) == (512, 2, 8)
        assert mx_reduce_shape(wide + 1, 2048, budget) == (512, 2, 8)
        assert mx_reduce_shape(narrow, 2048, budget) == (512, 2, 8)
        assert mx_reduce_shape(narrow + 1, 2048, budget) == (512, 1, 16)


@pytest.mark.parametrize(
    "topk,h,m,vec",
    [
        (4, 2048, 4609, 8),
        (5, 2048, 4609, 16),
        (6, 2048, 4609, 16),
        (6, 1536, 4609, 16),
        (6, 1280, 4609, 8),
        (7, 2048, 4609, 16),
        (8, 2048, 4609, 16),
        (10, 2048, 4609, 8),
        (11, 2048, 4609, 8),
        (6, 1536, 16384, 16),
    ],
)
def test_mx_reduce_width(topk, h, m, vec):
    """Replay with skipped routes and an output aligned to 16 bytes only."""
    from flashinfer.experimental.firefly.reduce import ReduceRoutes, mx_reduce_shape

    buf = torch.empty(m * h + 8, device="cuda", dtype=torch.bfloat16)
    out = buf[8:].view(m, h)
    assert out.data_ptr() % 32 == 16
    ops = _check_routed_scales(
        128, m, h, 512, False, True, False, local=64, topk=topk, out=out
    )
    (red,) = [op for op in ops if isinstance(op, ReduceRoutes)]
    if get_compute_capability(out.device) == (10, 7) and h % 512 == 0:
        props = torch.cuda.get_device_properties(out.device)
        words = props.regs_per_multiprocessor // props.max_threads_per_multi_processor
        expected = mx_reduce_shape(topk, h, words)
    else:
        block = 512 if h % 512 == 0 else 256
        expected = block, block // (vec * 32), vec
    assert (red.block, red.num_warps, red.vec) == expected


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("local", [64, 128])
@pytest.mark.parametrize("m", [2304, 3584, 4096, 4097])
def test_mx_density_replay(fused, local, m):
    """Only a full expert set can compare route slots with padded rows."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    ops = _check_routed_scales(
        128, m, 4096, 2048, fused, pdl=True, paired=False, local=local
    )
    gu = [op for op in ops if isinstance(op, GroupedGemm) and op.act]
    expected = [(True, 4), (False, 4)] if local == 128 and m <= 4096 else [(True, 0)]
    assert [(op.token_major, op.density_topk) for op in gu] == expected
    assert gu[0].evict_single == (local == 128 and not fused)
    assert not any(op.evict_single for op in gu[1:])


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("gated", [False, True])
def test_mx_paired_gather(fused, pdl, gated):
    """Replay paired gathers across both halves of a 64-row tile."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm, use_pdl

    e, h, inter = (320, 4096, 1152) if gated else (576, 2048, 4096)
    ops = _check_routed_scales(
        e, 8 * e + 1, h, inter, fused, pdl, paired=True, gated=gated
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert not up.launch_pdl
    assert up.trigger_early == (gated and not fused)
    assert use_pdl(down) == (pdl and gated)
    if not gated:
        assert up.mx_pair_columns and not up.evict_weights
        assert up.cta_bm * up.wslots == up.bm


@pytest.mark.parametrize("e,h,inter", [(192, 6144, 4096), (576, 2048, 4352)])
def test_mx_gate_column_relu_fallback(e, h, inter):
    """Keep one weight slot with too few groups or a partial group."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    ops = _check_routed_scales(
        e, 8 * e, h, inter, False, True, paired=True, gated=False
    )
    up, _ = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.wm2 and up.wslots == 1 and not up.evict_weights


def test_mx_gather_work_budget():
    """A single column tile needs more expert work than two tiles do."""
    from flashinfer.experimental.firefly.schedule import mx_gather_pairs

    def paired(experts, n):
        return mx_gather_pairs(2048, n, experts, 144, 224 * 1024, True, dense=True)

    assert not paired(192, 256)
    assert paired(192, 512)
    assert paired(384, 256)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("pdl", [False, True])
def test_mx_dense_paired_gather(fused, pdl):
    """Check both sides of the half-tile boundary and replay the gathered path."""
    from flashinfer.experimental.firefly.moe import CuteMoE

    e, topk, h, inter = 384, 8, 2048, 512
    m = 32 * e // topk
    layer = CuteMoE(
        e,
        topk,
        h,
        inter,
        max_tokens=m + 1,
        activation=SwiGLU(),
        enable_pdl=pdl,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    prefetch = pdl and not fused
    assert layer._geometry(m)["wm_gu"] == prefetch
    if prefetch:
        _check_routed_scales(e, m, h, inter, fused, pdl, paired=True, topk=topk)
    _check_routed_scales(e, m + 1, h, inter, fused, pdl, paired=True, topk=topk)


@pytest.mark.parametrize("first", [True, False])
def test_mx_gather_workspace_pdl(first):
    """Switching off prefetch can bring back the full staged input."""
    from flashinfer.experimental.firefly.moe import CuteMoE

    e, topk, h, inter = 384, 8, 2048, 512
    m = 32 * e // topk
    for pdl in (first, not first):
        layer = CuteMoE(
            e,
            topk,
            h,
            inter,
            max_tokens=m + int(first),
            activation=SwiGLU(),
            enable_pdl=pdl,
            use_fused_finalize=False,
            per_token_scale=False,
            mx=True,
        )
        for key, size in layer._sizes(m).items():
            if size:
                assert layer.ws.bufs[key].numel() >= size


def test_mx_gather_prefetch_budget():
    """Keep dense and long-loop pairs while allowing enough work for prefetch."""
    from flashinfer.experimental.firefly.schedule import mx_gather_pairs

    def paired(e, h, n, dense=False, prefetch=True):
        return mx_gather_pairs(
            h, n, e, 144, 224 * 1024, True, dense=dense, prefetch=prefetch
        )

    assert not paired(224, 2048, 512)
    assert paired(225, 2048, 512)
    assert not paired(225, 2048, 256)
    assert not paired(225, 2048, 512, prefetch=False)
    assert paired(180, 2048, 512, dense=True)
    assert paired(144, 5120, 256)
    assert not paired(512, 1792, 512)
    assert not paired(512, 2048, 2304)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("inter", [1536, 6144])
def test_mx_active_replay(fused, inter):
    """Replay one graph across the claiming threshold and empty expert sets."""
    from flashinfer.experimental.firefly import moe
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    e, topk, h, m = 384, 8, 3584, 320
    layer = moe.CuteMoE(
        e,
        topk,
        h,
        inter,
        max_tokens=m,
        activation=SwiGLU(),
        enable_pdl=True,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
    )
    weights = _repeated_weights(e, h, inter, True)
    q = torch.ones(m, h, device="cuda").to(torch.float8_e4m3fn)
    sf = torch.full((m, h // 32), 127, dtype=torch.uint8, device="cuda")
    row = torch.arange(m, device="cuda")[:, None]
    ids = torch.arange(m * topk, device="cuda", dtype=torch.int32).view(m, topk) % e
    route = dict(topk_ids=ids, topk_weights=torch.ones(m, topk, device="cuda"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(q, sf, None, weights, **route)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(q, sf, None, weights, **route)
        # One or two tiles per expert. Stride the slots by M to
        # distribute each expert's routes over distinct tokens.
        for single, double in ((41, 40), (40, 40), (0, 0), (40, 41), (80, 0)):
            counts = [16] * single + [20] * double
            flat = torch.full((topk * m,), e, device="cuda", dtype=torch.int32)
            if counts:
                flat[: sum(counts)] = torch.arange(
                    len(counts), device="cuda"
                ).repeat_interleave(torch.tensor(counts, device="cuda"))
            ids.copy_(flat.view(topk, m).T)
            sf[:, 0] = (row[:, 0] + single) % 4 + 125
            graph.replay()
            valid = (ids < e).sum(dim=1)
            expected = 32 * torch.exp2(sf[:, 0].float() - 127) * valid
            assert torch.equal(out, expected.bfloat16()[:, None].expand_as(out))
            published = layer.ws.view("count", (2,), torch.int32)
            assert published.tolist() == [16 * (single + 2 * double), len(counts)]
            assert not layer.ws.bufs["claims"].any()
    torch.cuda.current_stream().wait_stream(stream)
    ops = {id(fn): op for op, fn in moe._COMPILED.values()}
    built = [ops[id(fn)] for fn, _ in layer.plan(m).launches]
    gemms = [op for op in built if isinstance(op, GroupedGemm)]
    assert [op.check_active for op in gemms] == [not fused, True]
    assert [op.trim_x for op in gemms] == [False, inter == 6144]


def _repeated_weights(e, h, inter, gated, columns=None):
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config

    # All experts return the same product. Replicate the packed
    # weights to avoid quantizing duplicate experts.
    w1 = torch.zeros(1, (1 + gated) * inter, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(1, h, inter, device="cuda", dtype=torch.bfloat16)
    w1[:, :inter, 0] = 1
    if gated:
        w1[:, inter:, 32] = 32
    w2[:, :, 0] = 1 if columns is None else columns
    weights = FireflyMxfp8Mxfp4Config.prepare_weights(
        w1,
        w2,
        num_local_experts=1,
        hidden_size=h,
        intermediate_size=inter,
        activation=SwiGLU() if gated else ReLU2(),
    )
    for key in ("w1", "w1_sf", "w2", "w2_sf"):
        v = weights[key]
        weights[key] = v.repeat(e, *([1] * (v.ndim - 1)))
    return weights


@pytest.mark.parametrize(
    "gated,fused,h,inter,tokens_per_expert",
    [
        (True, False, 5120, 2048, 32),
        (True, True, 5120, 2048, 32),
        (True, False, 5120, 2048, 35),
        (True, True, 5120, 2048, 35),
        (True, True, 4096, 2304, 32),
        (True, False, 4096, 2304, 64),
        (True, False, 5120, 2048, 48),
        (True, True, 5120, 2048, 48),
        (True, False, 5120, 2048, 64),
        (True, False, 5376, 2048, 64),
        (True, True, 5376, 2048, 32),
        (True, False, 5120, 2432, 32),
        (True, False, 5120, 4352, 32),
        (True, True, 5120, 2432, 32),
        (True, True, 5120, 4352, 32),
        (False, False, 1280, 2048, 40),
        (False, False, 1280, 2432, 40),
        (False, True, 1280, 3200, 40),
        (False, True, 1280, 3328, 40),
    ],
)
def test_mx_row_width_replay(gated, fused, h, inter, tokens_per_expert):
    """Keep output, inverse and scale rows aligned as the grid width changes."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    if gated and not fused and h % 512 == 0:
        h = _variable_row_width(h)
    e = 320 if gated else 576
    m = tokens_per_expert * e
    ops = _check_routed_scales(
        e, m, h, inter, fused, pdl=True, paired=False, gated=gated, check_rows=True
    )
    gemms = [op for op in ops if isinstance(op, GroupedGemm)]
    if fused and not gated:
        assert [op.check_rows for op in gemms] == [False, True, True]
        assert [op.pair_rows for op in gemms] == [128, 128, 256]
        assert [op.token_major for op in gemms] == [True, False, False]
        assert [op.two_cta for op in gemms] == [False, True, True]
        assert [op.zero_rows for op in gemms] == [h, 0, 0]
    else:
        assert all(op.check_rows for op in gemms)
        assert [op.pair_rows for op in gemms] == [128, 256, 128, 256]
        assert [op.token_major for op in gemms] == [not gated, not gated, False, False]
        assert [op.two_cta for op in gemms] == [gated, True, True, True]
    if gated:
        share = inter % 256 == 0 and inter <= 4096
        assert [op.mx_pair_columns for op in gemms[:2]] == [share, False]
        assert gemms[0].acc_stages == (1 if share else 2)
        if share:
            assert 0 < gemms[0].lead_k < gemms[0].stages
        else:
            assert gemms[0].lead_k == 0
        down = share and not fused and h % 512 == 0
        assert [op.mx_pair_columns for op in gemms[2:]] == [down, False]
        assert [op.lead_k for op in gemms[1:]] == [0, int(down), 0]
    assert all(not op.launch_pdl and not op.trigger_early for op in gemms)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("h", [5120, 5376])
@pytest.mark.parametrize("pdl", [False, True])
def test_mx_fixed_row_order(h, pdl, fused):
    """Keep tail placement on a single grid at seven tiles per expert."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm
    from flashinfer.experimental.firefly.placement import OrderExperts

    e, topk = 60, 4
    m = 7 * 128 * e // topk
    ops = _check_routed_scales(
        e, m, h, 2048, fused, pdl, paired=False, topk=topk, fixed_order=True
    )
    assert sum(isinstance(op, OrderExperts) for op in ops) == 1
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert not (up.check_rows or down.check_rows)
    assert up.mx_pair_columns and up.lead_k == 4
    assert not down.mx_pair_columns and down.acc_stages == 2
    assert up.row_blocks == down.row_blocks == 1


@pytest.fixture
def split_domains(monkeypatch):
    from flashinfer.experimental.firefly import locality

    # All CTAs start on the first domain. Excess ranks use the second.
    table = locality.SmTable((0,) * 8, (1, 3))
    monkeypatch.setattr(locality, "supported", lambda device: True)
    monkeypatch.setattr(locality, "sm_table", lambda device: table)
    monkeypatch.setattr(locality, "is_split", lambda tensor: True)


def _variable_row_width(h):
    """Keep both complementary grids and preserve the parity of column pairs."""
    from flashinfer.experimental.firefly.schedule import mx_fixed_rows

    if get_compute_capability(torch.device("cuda")) == (10, 7):
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        capacity = props.shared_memory_per_block_optin
        while mx_fixed_rows(h, capacity):
            h += 1024
    return h


@pytest.mark.parametrize("h", [4096, 5120])
def test_mx_fixed_column_pairs(h):
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    if get_compute_capability(torch.device("cuda")) != (10, 7):
        pytest.skip("Fixed column pairs need SM107")
    e = 320
    ops = _check_routed_scales(
        e, 40 * e, h, 2304, False, True, paired=False, fixed_order=True
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.mx_pair_columns and down.mx_pair_columns
    assert up.pair_rows == down.pair_rows == 128
    assert not up.check_rows and not down.check_rows


def test_mx_split_budget():
    from flashinfer.experimental.firefly.schedule_die import mx_die_min_bytes

    l2 = 128 << 20
    for up in (False, True):
        for long in (False, True):
            assert mx_die_min_bytes(l2, up, long, False, True) == l2 // 2
            assert mx_die_min_bytes(l2, up, long, True, True) == mx_die_min_bytes(
                l2, up, long, True
            )


def test_mx_direct_stages():
    from flashinfer.experimental.firefly.schedule import direct_mx_stages

    def depth(
        blocks, tiles, *, packed=True, down=False, limit=227, relu_l2=None, sms=16
    ):
        return direct_mx_stages(
            1,
            blocks * 128,
            tiles * 128,
            sms,
            228 * 1024,
            limit * 1024,
            packed=packed,
            down=down,
            relu_l2=relu_l2,
        )

    # A packed stage is 11 KiB. Two KiB per CTA cover the remaining storage.
    assert depth(16, 48) == 20
    assert depth(17, 48) == 10
    assert depth(16, 48, limit=211) == 19
    assert depth(16, 40, down=True) == 10
    assert depth(16, 41, down=True) == 20
    assert depth(17, 41, down=True) == 10
    assert depth(16, 48, packed=False) == 5
    assert depth(8 * 16, 2) == 2
    assert depth(8 * 16 + 1, 2) == 0

    # The direct ReLU2 traffic includes both projections and their scales.
    footprint = 2 * (24 * 128) * (48 * 128) // 32 * 17
    assert depth(24, 48, down=True, relu_l2=footprint) == 10
    assert depth(24, 48, down=True, relu_l2=footprint - 1) == 0
    assert depth(16, 48, down=True, relu_l2=1) == 20
    assert depth(24, 40, down=True, relu_l2=1) == 0
    assert depth(24, 39, down=True, relu_l2=1) == 10
    assert depth(32, 17, down=True, relu_l2=1) == 10
    assert depth(32, 16, down=True, relu_l2=1) == 0

    # Both grids need multiple CTAs per SM. Only the wider input
    # needs a separate routing step, regardless of reduction depth.
    assert depth(64, 34, down=True, relu_l2=1, sms=33) == 10
    assert depth(66, 34, down=True, relu_l2=1, sms=33) == 0


@pytest.mark.parametrize(
    "h,inter,topk,direct_two", [(3072, 3072, 4, True), (4096, 6144, 2, False)]
)
def test_mx_relu_direct_geometry(h, inter, topk, direct_two):
    from flashinfer.experimental.firefly.moe import CuteMoE

    layer = CuteMoE(
        32,
        topk,
        h,
        inter,
        max_tokens=2,
        activation=ReLU2(),
        per_token_scale=False,
        mx=True,
    )
    # Exercise only the host planner. Both up grids grow from one to
    # two CTAs per SM. Both down grids then exceed the SM count and
    # both weight sets exceed L2, but only one reduction spans 40 tiles.
    layer.sms = 96
    layer.sm_bytes = 228 << 10
    layer.cta_smem = 227 << 10
    layer.l2_bytes = 64 << 20
    assert layer._geometry(1)["s"].direct == layer.sm107
    assert layer._geometry(2)["s"].direct == (layer.sm107 and direct_two)


def test_mx_packed_target(monkeypatch):
    from cutlass import base_dsl
    from flashinfer.experimental.firefly.gemm import CuTeDSL, mx_formats

    dsl = CuTeDSL._get_dsl()
    monkeypatch.setattr(dsl, "get_arch_enum", lambda: base_dsl.Arch.sm_100a)
    with pytest.raises(ValueError, match="sm_107a"):
        mx_formats(k64=True)


def test_mx_packed_contract():
    from flashinfer.experimental.firefly.direct import DirectGemm
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    with pytest.raises(ValueError, match="Packed MX"):
        DirectGemm(128, 512, 256, 2, False, 1, mx_k64=True)
    with pytest.raises(ValueError, match="Direct ReLU2"):
        DirectGemm(128, 512, 256, 2, True, 1, activation=ReLU2())
    with pytest.raises(ValueError, match="Packed MX"):
        GroupedGemm(128, 512, 16, 128, 128, 2, False, mx_k64=True)
    with pytest.raises(ValueError, match="Packed MX"):
        GroupedGemm(128, 512, 16, 128, 256, 2, False, mx=True, mx_k64=True)
    with pytest.raises(ValueError, match="FP32 accumulation"):
        DirectGemm(128, 512, 256, 2, False, 1, fused_out=True, sum_f32=True)
    with pytest.raises(ValueError, match="FP32 accumulation"):
        GroupedGemm(
            128,
            512,
            128,
            128,
            128,
            2,
            False,
            mx=True,
            fused_out=True,
            token_major=True,
            sum_f32=True,
        )


@pytest.mark.parametrize("pdl", [True, False])
@pytest.mark.parametrize("mask", [0, 0xFFFFFFFF])
def test_mx_split_direct_replay(split_domains, monkeypatch, pdl, mask):
    """Let either domain claim all tiles and reuse the counters across replays."""
    from flashinfer.experimental.firefly import locality, moe
    from flashinfer.experimental.firefly.direct import DirectGemm

    if get_compute_capability(torch.device("cuda")) != (10, 7):
        pytest.skip("Direct MX claims need SM107")
    table = locality.SmTable((mask,) * 8, (1, 3))
    monkeypatch.setattr(locality, "sm_table", lambda device: table)
    e, topk, m, h, inter = 32, 16, 2, 2048, 512
    layer = moe.CuteMoE(
        e,
        topk,
        h,
        inter,
        max_tokens=m,
        activation=SwiGLU(),
        enable_pdl=pdl,
        use_fused_finalize=True,
        per_token_scale=False,
        mx=True,
    )
    # Give each output tile a distinct, exactly representable factor.
    powers = torch.exp2(torch.arange(h // 256, device="cuda").float())
    columns = torch.cat((powers, -powers)).repeat_interleave(128)
    weights = _repeated_weights(e, h, inter, True, columns)
    for name in ("w1", "w1_sf", "w2", "w2_sf"):
        weights[name] = torch.stack(weights[name].chunk(2, dim=-2))
    q = torch.ones(m, h, device="cuda").to(torch.float8_e4m3fn)
    sf = torch.full((m, h // 32), 127, dtype=torch.uint8, device="cuda")
    ids = torch.arange(m * topk, device="cuda", dtype=torch.int32).view(m, topk)
    route = dict(topk_ids=ids, topk_weights=torch.ones(m, topk, device="cuda"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(q, sf, None, weights, **route)
        plan = layer.plan(m, local=layer._weights(weights)[2])
        ops = {id(fn): op for op, fn in moe._COMPILED.values()}
        built = [ops[id(fn)] for fn, _ in plan.launches]
        assert [op.die_mask for op in built if isinstance(op, DirectGemm)] == [
            table.mask,
            table.mask,
        ]
        assert plan.cast_queued == pdl
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(q, sf, None, weights, **route)
        base = ids.clone()
        for shift, n in enumerate((topk, 0, 3, topk)):
            # Vary the product so stale intermediate rows cannot pass.
            sf[0, 0], sf[1, 0] = 127 + shift, 126 - shift
            ids.copy_(base)
            ids[0, n:] = -1
            ids[1, :n] = -1
            layer.ws.bufs["mid"].zero_()
            out.fill_(float("nan"))
            graph.replay()
            counts = (ids >= 0).sum(dim=1, keepdim=True)
            scale = torch.exp2(sf[:, :1].float() - 127)
            assert torch.equal(out, (32 * scale * counts * columns).bfloat16())
            assert not layer.ws.bufs["claims"].any()
    torch.cuda.current_stream().wait_stream(stream)


def test_mx_split_paired_gather(split_domains, monkeypatch):
    """Keep two complete pipeline turns when paired weights use less storage."""
    from flashinfer.experimental.firefly import schedule_die
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 0)
    e = 576
    ops = _check_routed_scales(
        e, 8 * e + 1, 2048, 4096, False, True, paired=True, gated=False, split=True
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    packed = get_compute_capability(torch.device("cuda")) == (10, 7)
    assert up.die and down.die and up.mx_pair_columns
    assert up.mx_k64 == down.mx_k64 == packed
    assert up.kt >= 2 * up.stages
    assert up.w_bytes == up.cta_bn * up.wslots * (64 if packed else 128)


@pytest.mark.parametrize("inter", [2048, 3072, 4096])
def test_mx_split_wide_down(split_domains, monkeypatch, inter):
    """Check pair quotas for two row blocks on an uneven domain map."""
    from flashinfer.experimental.firefly import schedule_die
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 0)
    ops = _check_routed_scales(
        128, 4544, 2048, inter, False, True, False, gated=False, split=True
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.two_cta and up.token_major and up.even_domains
    assert down.die and down.wm2 and down.row_blocks == 2
    sm107 = get_compute_capability(torch.device("cuda")) == (10, 7)
    assert down.even_domains == (sm107 or down.kt >= 3 * down.stages)


def test_mx_split_token_up(split_domains, monkeypatch):
    """Exercise six column tiles per domain and a single-CTA gather."""
    from flashinfer.experimental.firefly import schedule_die
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 0)
    ops = _check_routed_scales(
        128, 4096, 2048, 1536, False, True, paired=False, split=True
    )
    up = next(op for op in ops if isinstance(op, GroupedGemm))
    assert up.token_major and not up.two_cta and up.even_domains
    assert up.x_gather and up.regs_worker == 48 and up.nt == 12


@pytest.mark.parametrize("inter, equal", [(3584, False), (4096, False), (4096, True)])
@pytest.mark.parametrize("m", [4096, 6144])
def test_mx_split_single_row_down(split_domains, monkeypatch, inter, equal, m):
    """Keep both lists aligned for a deep down projection after a token-major grid."""
    from flashinfer.experimental.firefly import locality, schedule_die
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    if equal:
        table = locality.SmTable((0,) * 8, (2, 2))
        monkeypatch.setattr(locality, "sm_table", lambda device: table)
    monkeypatch.setattr(schedule_die, "mx_die_min_bytes", lambda *args: 0)
    ops = _check_routed_scales(
        64, m, 2048, inter, False, True, paired=False, split=True
    )
    up, down = [op for op in ops if isinstance(op, GroupedGemm)]
    assert up.token_major and up.die
    assert down.wm2 and down.row_blocks == 1
    assert down.die
    sm107 = get_compute_capability(torch.device("cuda")) == (10, 7)
    assert down.even_domains == (not equal and (sm107 or down.kt >= 4 * down.stages))


def test_mx_split_column_replay(split_domains):
    """Cross the column boundary and exercise both static lists even on a single domain."""
    from flashinfer.experimental.firefly.gemm import GroupedGemm

    ops = _check_routed_scales(
        320,
        10240,
        _variable_row_width(4608),
        2304,
        False,
        pdl=True,
        paired=False,
        check_rows=True,
        pair_columns=True,
        split=True,
    )
    pairs = [op for op in ops if isinstance(op, GroupedGemm) and op.mx_pair_columns]
    assert {op.act for op in pairs} == {True, False}
    assert all(op.die and op.tnt % 2 for op in pairs)


def _check_routed_scales(
    e,
    m,
    h,
    inter,
    fused,
    pdl,
    paired,
    gated=True,
    local=None,
    check_rows=False,
    topk=4,
    out=None,
    pair_columns=False,
    fixed_order=False,
    split=False,
):
    from flashinfer.experimental.firefly import moe

    act = SwiGLU() if gated else ReLU2()
    layer = moe.CuteMoE(
        e,
        topk,
        h,
        inter,
        max_tokens=m,
        activation=act,
        enable_pdl=pdl,
        use_fused_finalize=fused,
        per_token_scale=False,
        mx=True,
        local_num_experts=local,
    )
    e = layer.E
    g = layer._geometry(m)
    if paired:
        assert g["bm"] == 64 and g["wm_gu"] and g["gather_input"]
        assert g["wm_dn"] == (not gated or pair_columns)
        assert layer._sizes(m)["q"] == 4 * g["rows"]
    else:
        assert g["long"]
        passes = 32 if g["wm_gu"] and layer.mx_vector_scales else 16
        assert g["gather_input"] == (passes * 256 >= layer.N1)
    columns = None
    if pair_columns:
        # Each CTA rank and slot has a distinct E2M1 code and exponent.
        columns = torch.tensor([1, -3, 6, -8], device="cuda")
        columns = columns.repeat_interleave(128).repeat(h // 512)
    weights = _repeated_weights(e, h, inter, gated, columns)
    if split:
        for name in ("w1", "w1_sf", "w2", "w2_sf"):
            weights[name] = torch.stack(weights[name].chunk(2, dim=-2))
    q = torch.ones(m, h, device="cuda").to(torch.float8_e4m3fn)
    sf = torch.full((m, h // 32), 127, dtype=torch.uint8, device="cuda")
    row = torch.arange(m, device="cuda")[:, None]
    slot = torch.arange(topk, device="cuda")
    ids = ((row + slot) % e).int()
    route = dict(topk_ids=ids, topk_weights=torch.ones(m, topk, device="cuda"))
    if out is not None:
        route["out"] = out
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(q, sf, None, weights, **route)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(q, sf, None, weights, **route)
        sizes = [31, 32, 33, 63, 64, 65]
        if fixed_order:
            assert g["order_experts"]
            assert not g["check_rows"] and g["pad"] == 128
            below = layer._geometry(m - 1)
            assert below["order_experts"]
            assert below["check_rows"] != below["fixed_rows"]
        inspect_rows = check_rows or fixed_order
        if inspect_rows:
            sizes += [1, 15, 16, 17, 127, 128, 129, 160, 161, 192, 193, 224, 225]
            sizes += [255, 256, 257, 288, 308, 383, 384, 385, 513]
        counts = torch.tensor(sizes, device="cuda")
        tails = torch.arange(len(counts), device="cuda").repeat_interleave(counts)
        shifts = (-1, 0, 1, 2, 3, 4, -1) if inspect_rows else (0, 1, 2, 3)
        if check_rows and gated and m * topk == 192 * e:
            shifts += (-2, -3, -2, -1)
        for shift in shifts:
            ids.copy_((row * shift + slot) % e)
            if shift in (-2, -3):
                # Route the suffix to the first quarter of the experts.
                # 64/576 rows give one unmatched block in two.
                # 32/672 rows give exactly one in three.
                ids.copy_((row + slot) % e)
                ids[m // (3 if shift == -2 else 6) :].remainder_(e // 4)
            elif shift == -1 and m * topk == 128 * e:
                # Move one route for three eighths of the experts.
                # The receivers each spill into their second block.
                ids[: 3 * e // 8, 0].add_(e // 2).remainder_(e)
            elif shift == -1:
                # Near two blocks per expert there is no padding
                # budget left for an empty half. Keep the full pairs.
                if m * topk < 256 * (e - 1):
                    ids[(ids == 0) & (row < m // 2)] = e
            else:
                ids[:, -1] = e
            if shift == 1 and check_rows:
                # Keep the narrow replay below one full block per expert.
                ids[128 * e // topk :] = e
            if shift >= 2:
                ids.fill_(e)
                if shift == 2:
                    ids[: len(tails), 0] = tails
                elif shift == 4:
                    # One tile of rows leaves some CTA pairs idle.
                    ids[:16, 0] = 0
            col = torch.arange(h // 32, device="cuda")
            sf.copy_(124 + (row + col + shift) % 7)
            sf[:, 1] = 127
            q.fill_(-1 if shift == 1 else 1)
            q[:, 32] = 1
            # The index buffer can contain stale values in padding.
            layer.ws.bufs["q" if g["gather_input"] else "q2"].fill_(0x7F)
            layer.ws.bufs["sf"].fill_(255)
            check_pad = not fused and g["order_experts"] and h % 512 == 0
            if check_pad:
                # Include holes left by redistributing the last two tiles.
                dest = layer.ws.view("routed", (g["rows"] + 1, h), torch.bfloat16)[1:]
                dest.fill_(-1024)
            graph.replay()
            if check_rows and shift in (-1, 1):
                count = layer.ws.view("count", (2,), torch.int32)
                assert count[1].item() == int(shift == -1)
                assert count[0].item() == (256 if shift == -1 else 128) * e
            if shift in (-2, -3):
                count = layer.ws.view("count", (2,), torch.int32)
                assert count[1].item() == int(shift == -3)
                assert count[0].item() == (384 if shift == -3 else 256) * e
            valid = ids < e
            if inspect_rows and g["order_experts"]:
                # Check the device order after replay, including tied
                # counts, empty experts and changing row widths.
                totals = torch.bincount(ids[valid].long(), minlength=e)
                order = layer.ws.view("tbase", (e,), torch.int32)
                assert torch.equal(order, totals.argsort(stable=True))
                count = layer.ws.view("count", (2 if check_rows else 1,), torch.int32)
                width = 256 if check_rows and count[1].item() else 128
                blocks = ((totals[order] + width - 1) // width) * (width // 128)
                owners = order.repeat_interleave(blocks)
                table = layer.ws.view("experts", (g["tiles"],), torch.int32)
                assert count[0].item() == owners.numel() * 128
                assert torch.equal(table[: owners.numel()], owners)
                if shift == 2:
                    # Exercise all gap sizes as well as the per-route
                    # copy path, which keeps routes contiguous.
                    assert width == 128
                    padded = blocks * 128
                    ends = padded.cumsum(0)
                    slack = padded - totals[order]
                    gaps = (slack // 32) * 16
                    gaps[blocks < 2] = 0
                    if h % 512:
                        gaps.zero_()
                    else:
                        assert set(gaps.tolist()) == {0, 16, 32, 48}
                    limits = (ends - slack + gaps).repeat_interleave(blocks)
                    n = owners.numel()
                    actual = layer.ws.view("limits", (g["tiles"],), torch.int32)
                    penultimate = (ends[gaps > 0] // 128) - 2
                    limits[penultimate] = ends[gaps > 0] - 128 - gaps[gaps > 0]
                    assert torch.equal(actual[:n], limits)
            value = torch.exp2(sf[:, :1].float() - 127) * q[:, :1].float()
            expected = 32 * value if gated else value.relu().square()
            expected *= valid.sum(dim=1, keepdim=True)
            if columns is not None:
                expected = expected * columns
            assert torch.equal(out, expected.bfloat16().expand_as(out))
            inv = layer.ws.view("inverse", (m, topk), torch.int32)
            assert (inv[~valid] == -1).all()
            routed = inv[valid].long()
            if not paired and g["wm_gu"]:
                # The limit can extend to the end of the expert. Check
                # the rows the selected grid actually issues, including
                # any gap between its last two tiles.
                count = layer.ws.view(
                    "count", (2 if g["check_rows"] else 1,), torch.int32
                )
                wide = count[1].item() if g["check_rows"] else g["mx_wide"]
                width = 256 if wide else 128
                rows = count[0].item()
                assert 0 <= rows <= g["rows"] and rows % width == 0
                starts = torch.arange(0, rows, width, device="cuda")
                ends = layer.ws.view("limits", (g["tiles"],), torch.int32)
                live = (ends[starts // 128] - starts).clamp_max(width)
                assert (live > 0).all()
                assert torch.equal(torch.bincount(routed // width), live)
                experts = layer.ws.view("experts", (g["tiles"],), torch.int32)
                assert torch.equal(experts[routed // 128], ids[valid])
            if check_pad:
                padding = torch.ones(g["rows"], device="cuda", dtype=torch.bool)
                padding[routed] = False
                assert (dest[padding] == -1024).all()
            tokens = row.expand_as(ids)[valid]
            if inspect_rows and g["order_experts"]:
                assert torch.equal(owners[routed // 128], ids[valid])
                assert routed.unique().numel() == routed.numel()
                if shift == 2:
                    assert (routed < limits[routed // 128]).all()
            if g["gather_input"]:
                indices = layer.ws.view("q", (g["rows"],), torch.int32)
                assert torch.equal(indices[routed], tokens.int())
            raw = layer.ws.view("sf", (g["tiles"], 128, h // 32))
            scales = _unswizzle(raw)[:, : g["bm"]].flatten(0, 1)
            assert torch.equal(scales[routed], sf[tokens])
    torch.cuda.current_stream().wait_stream(stream)
    plan = layer.plan(m, local=layer._weights(weights)[2])
    ops = {id(compiled): op for op, compiled in moe._COMPILED.values()}
    launches = [ops[id(compiled)] for compiled, _ in plan.launches]
    if layer.sm107 and not g["long"]:
        assert all(
            not op.w_l2_256 for op in launches if isinstance(op, moe.GroupedGemm)
        )
    if not g["long"] and g["gather_input"]:
        scatter = next(op for op in launches if isinstance(op, moe.Scatter))
        up = next(op for op in launches if isinstance(op, moe.GroupedGemm))
        assert scatter.mx_gather and not scatter.launch_pdl and not up.launch_pdl
    return launches
