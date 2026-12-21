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
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)),
    reason="Firefly MX needs SM100 or SM103",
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
def test_mx_weight_view(gated):
    from flashinfer.experimental.firefly.weights import prepare_mxfp4_view

    e, h, inter = 17, 512, 384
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
        for actual, expected in (
            (view[key], q),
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


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("pdl", [False, True])
def test_mx_routes_and_replay(gated, fused, pdl):
    import flashinfer.fused_moe as F

    gen = torch.Generator(device="cuda").manual_seed(24)
    h, inter, experts, topk = 512, 384, 8, 4
    local, offset = (experts, 0) if gated else (4, 2)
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
                assert err < (0.0065 if fused else 0.005), (m, err.item())

            check(layer(pack, weights))
            assert layer.winner_backend == "firefly_mxfp8_mxfp4"
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = layer(pack, weights)
            for step in range(3):
                x, s = cfg.prepare_activations(rand(m, h).bfloat16())
                q.copy_(x)
                sf.view(torch.uint8).copy_(s.view(torch.uint8))
                ids.copy_(rand(m, experts).topk(topk).indices.int())
                scores.copy_(rand(m, topk).sigmoid())
                ids[0].fill_(-1)
                scores[0].fill_(float("nan"))
                if step == 2:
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
    assert not backend.supported(107)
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


def test_mx_replay_weight_descriptors():
    """Alternate direct and grouped graphs with distinct and reused weight addresses."""
    import flashinfer.fused_moe as F
    from flashinfer.experimental.firefly.moe import shared_moe
    from flashinfer.fused_moe.runners import FireflyMxfp8Mxfp4Runner

    h, inter, e, topk = 768, 640, 24, 10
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
        for name in ("w1", "w1_sf", "w2", "w2_sf"):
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
        for bad in (
            w.transpose(1, 2),
            w.view(torch.int8),
            w.as_strided(w.shape, (0, 0, 1)),
        ):
            with pytest.raises((ValueError, TypeError), match="w1"):
                mx._weights(dict(views[0], w1=bad))
    torch.cuda.current_stream().wait_stream(stream)


def test_mx_relu_tile_transitions():
    """Exercise partially filled experts, paired projections and a short FC2."""
    import flashinfer.fused_moe as F

    h, inter, experts, topk = 1536, 256, 192, 8
    backend = F.FireflyMxfp8Mxfp4Config()
    activation = F.ReLU2()
    gen = torch.Generator(device="cuda").manual_seed(61)

    def rand(*dims):
        return torch.randn(*dims, device="cuda", generator=gen)

    sizes = (1056, 1344, 4609)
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


@pytest.mark.parametrize("inter,fused", [(1152, True), (1152, False), (640, False)])
def test_mx_paired_projections(inter, fused):
    """Single nonzero products make each intermediate block exactly predictable."""
    from flashinfer.experimental.firefly.moe import CuteMoE
    from flashinfer.experimental.firefly.schedule import two_cta_down
    from flashinfer.fused_moe import FireflyMxfp8Mxfp4Config

    e, h = 2, 4096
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
    w1 = torch.zeros(e, 2 * inter, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(e, h, inter, device="cuda", dtype=torch.bfloat16)
    w1[:, :inter, 32] = factor
    w1[:, inter:, 0] = 1
    w2[:, cols, cols % inter] = 1
    view = backend.prepare_weights(
        w1, w2, num_local_experts=e, hidden_size=h, intermediate_size=inter
    )
    for m in (2, 29, 8192) if inter == 1152 and not fused else (8192,):
        g = layer._geometry(m)
        direct = g["s"].direct
        if m == 8192:
            assert g["two"]
            if inter == 1152:
                assert g["dpair"]
            else:
                assert not g["dpair"] and two_cta_down(m, 1, h, inter, e)
        elif m == 2:
            assert direct
        else:
            assert not direct and not g["long"]
        row = torch.arange(m, device="cuda")
        ids = (row >= (257 if m == 8192 else m // 2)).int()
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
