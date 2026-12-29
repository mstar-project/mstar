"""Qwen3-Omni's encoders declare their attention as ragged resources and run
natively against them.

CPU, tiny random weights. A stand-in resource attends within the segments the
node's step declared (what the planned kernel does), and transformers'
``Qwen3OmniMoe{Audio,Vision}Encoder`` on SDPA are the oracle: the same
windows, frames and deepstack outputs, with no flash_attn anywhere.
"""
from __future__ import annotations

import math
import sys
import weakref
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")

from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (  # noqa: E402
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (  # noqa: E402
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeVisionEncoder,
)

from mstar.engine.accelerator_graph_runner import PiecewiseAcceleratorGraphRunner  # noqa: E402
from mstar.engine.precision import apply_precision  # noqa: E402
from mstar.engine.resources import RaggedAttentionSpec  # noqa: E402
from mstar.engine.resources.base import EngineResourceInfo, build_resource  # noqa: E402
from mstar.engine.resources.step import ADMIT_OK, StepContext  # noqa: E402
from mstar.engine.state import Array, Attend, Block, KVEntry, Read  # noqa: E402
from mstar.engine.state.adapters import (  # noqa: E402
    StateSetup,
    _resolve,
    build_handle,
    node_resources,
    state_steps,
)
from mstar.model.components.aut_encoder import AuTEncoder, AuTEncoderConfig  # noqa: E402
from mstar.model.components.aut_submodule import AuTEncoderSubmodule  # noqa: E402
from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP  # noqa: E402
from mstar.model.loader import iterators, load_hf_weights  # noqa: E402
from mstar.model.multimodal import BytePatchNormalizer, normalize_byte_patches  # noqa: E402
from mstar.model.qwen3_omni.components.vision import Qwen3OmniVisionTower  # noqa: E402
from mstar.model.qwen3_omni.config import (  # noqa: E402
    AUDIO_ATTN,
    AUDIO_TOKENS,
    VISION_ATTN,
    VISION_TOKENS,
    Qwen3OmniModelConfig,
    VisionEncoderConfig,
)
from mstar.model.qwen3_omni.qwen3_omni_model import VISION_GRID, Qwen3OmniModel  # noqa: E402
from mstar.model.qwen3_omni.submodules import AudioEncoderSubmodule, VisionEncoderSubmodule  # noqa: E402
from mstar.model.utils import check_loaded  # noqa: E402

CPU = torch.device("cpu")
AUDIO = dict(
    d_model=64, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=128,
    num_mel_bins=16, n_window=50, n_window_infer=200, conv_chunksize=3,
    downsample_hidden_size=8, output_dim=48, max_source_positions=1500,
)
VISION = dict(
    depth=3, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4,
    temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=24,
    num_position_embeddings=16, deepstack_visual_indexes=[0, 2],
)


class StandInRagged:
    """The ragged resource as a node sees it: the step's segments in, and
    ``run`` attending within each of them, as the planned kernel does."""

    max_segments_per_request = 64
    max_segments_per_step = 64
    lean_capture = False

    def __init__(self):
        self.spans: list[int] = []
        self.calls = 0

    def plan(self, step):
        self.spans = [s.span for s in step.segments]

    def run(self, q, k, v, label=None):
        self.calls += 1
        assert sum(self.spans) == q.shape[0], "the forward's rows are not the planned segments"
        out, start = torch.empty_like(q), 0
        for n in self.spans:
            o = F.scaled_dot_product_attention(*(t[start:start + n].transpose(0, 1) for t in (q, k, v)))
            out[start:start + n] = o.transpose(0, 1)
            start += n
        return out


def _bind(sub, name, read, ragged, heads, head_dim, layers) -> None:
    """``sub`` on a real handle over ``ragged``, as the engine binds a node on the contract."""
    array = Array(name, nodes={"encoder"}, layers=frozenset(range(layers)), max_len=0,
                  entry=KVEntry(heads=heads, head_dim=head_dim),
                  reads={read: Read(mask=Block(), op=Attend(q_heads=heads))})
    sub.bind_node_state({name: build_handle(array, {read: ragged}, _resolve([array], StateSetup()))})


@contextmanager
def _opened(sub, step, rows):
    """``step``'s handles open around a forward, as the engine opens them."""
    expanded = state_steps(step, sub.state_handles)
    expanded.set_ctx(StepContext(request_ids=list(rows), graph_walk="encode", slot=0, capture=False))
    expanded.begin_calls()
    yield
    expanded.check_calls()
    expanded.end_calls()


def _engine_inputs(rids):
    # no capture runners and no lease: the eager path
    return SimpleNamespace(request_ids=list(rids), piecewise_runners={}, piecewise_leases={}, step=object())


def _fwd(rid="r", grid=None):
    return SimpleNamespace(request_id=rid, step_metadata={} if grid is None else {VISION_GRID: grid})


@pytest.fixture(scope="module")
def audio_pair():
    torch.manual_seed(0)
    hf = Qwen3OmniMoeAudioEncoder._from_config(
        Qwen3OmniMoeAudioEncoderConfig(**AUDIO), attn_implementation="sdpa",
    ).eval()
    encoder = AuTEncoder(AuTEncoderConfig.from_hf(AUDIO), array=AUDIO_TOKENS)
    encoder.load_weights(list(hf.state_dict().items()))
    sub = AudioEncoderSubmodule(encoder.eval(), Qwen3OmniModelConfig(audio_encoder=encoder.config))
    ragged = StandInRagged()
    config = encoder.config
    _bind(sub, AUDIO_TOKENS, AUDIO_ATTN, ragged, config.encoder_attention_heads, config.head_dim, config.encoder_layers)
    return hf, sub, ragged


@pytest.fixture(scope="module")
def vision_pair():
    torch.manual_seed(0)
    hf = Qwen3OmniMoeVisionEncoder._from_config(
        Qwen3OmniMoeVisionEncoderConfig(**VISION), attn_implementation="sdpa",
    ).eval()
    with torch.no_grad():
        for p in hf.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    config = VisionEncoderConfig.from_dict(VISION)
    tower = Qwen3OmniVisionTower(config, attn_key=VISION_ATTN, array=VISION_TOKENS)
    check_loaded(tower, load_hf_weights(tower, hf.state_dict().items()), "tower")
    sub = VisionEncoderSubmodule(tower.eval(), Qwen3OmniModelConfig(vision=config))
    ragged = StandInRagged()
    _bind(sub, VISION_TOKENS, VISION_ATTN, ragged, config.num_heads, config.head_dim, config.depth)
    return hf, sub, ragged


def test_each_vision_block_is_a_compile_region_the_engine_finds(monkeypatch):
    """The vision node compiles each block on its own (`compile_regions`), not its whole forward, and the
    engine resolves every path it names to that block."""
    from mstar.testing_utils.engine import make_engine, make_mgmt

    config = VisionEncoderConfig.from_dict(VISION)
    tower = Qwen3OmniVisionTower(config, attn_key=VISION_ATTN, array=VISION_TOKENS)
    sub = VisionEncoderSubmodule(tower, Qwen3OmniModelConfig(vision=config))
    regions = sub.compile_regions()
    assert list(regions) == [f"model.blocks.{i}" for i in range(VISION["depth"])]
    # no examples: a block needs a planned attention step, so it compiles in the capture warm-up
    assert all(examples == [] for examples in regions.values())
    assert sub.disable_torch_compile

    forwards = [block.forward for block in tower.blocks]
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: compiled.append(fn) or fn)
    engine = make_engine(
        _device_capability=SimpleNamespace(is_available=True), _submodules={"vision_encoder": make_mgmt(sub)},
    )
    engine._compile_regions()
    assert compiled == forwards


def test_encoders_declare_ragged_attention():
    """Each encoder node gets one ragged resource with its tower's heads, and
    the Thinker and Talker keep their paged attention."""
    model = object.__new__(Qwen3OmniModel)
    model.config = Qwen3OmniModelConfig(
        audio_encoder=AuTEncoderConfig.from_hf(AUDIO), vision=VisionEncoderConfig.from_dict(VISION),
    )
    specs = {s.resource_key: s for s in node_resources(model)}

    audio, vision = specs[AUDIO_ATTN], specs[VISION_ATTN]
    assert isinstance(audio, RaggedAttentionSpec) and isinstance(vision, RaggedAttentionSpec)
    assert audio.nodes == {"audio_encoder"} and vision.nodes == {"vision_encoder"}
    assert (audio.config.num_qo_heads, audio.config.num_kv_heads, audio.config.head_dim) == (4, 4, 16)
    assert (vision.config.num_qo_heads, vision.config.num_kv_heads, vision.config.head_dim) == (4, 4, 8)
    # a capture replay can always be handed the windows of what fits its largest bucket
    window = AuTEncoderConfig.from_hf(AUDIO).window_tokens
    biggest = AuTEncoderSubmodule.ENCODE_TOKEN_BUCKETS[-1]
    assert audio.config.max_segments_per_request * window >= biggest
    others = {k for k, s in specs.items() if s.nodes & {"audio_encoder", "vision_encoder"}}
    assert others == {AUDIO_ATTN, VISION_ATTN}


def test_ragged_spec_builds_its_backend_without_flash_attn(monkeypatch):
    """The declaration resolves to the platform's ragged backend (FlashInfer by
    default); the backend module is stubbed, so nothing here needs a GPU."""
    built = {}

    class FakeManager:
        def __init__(self, device, dtype, config, key):
            built.update(device=device, dtype=dtype, config=config)

    fake = SimpleNamespace(FlashInferRaggedManager=FakeManager)
    monkeypatch.setitem(sys.modules, "mstar.engine.resources.attn.ragged.flashinfer", fake)
    model = object.__new__(Qwen3OmniModel)
    model.config = Qwen3OmniModelConfig(vision=VisionEncoderConfig.from_dict(VISION))
    spec = next(s for s in node_resources(model) if s.resource_key == VISION_ATTN)

    res = build_resource(spec, EngineResourceInfo(device=torch.device("cpu"), compute_dtype=torch.bfloat16))

    assert isinstance(res, FakeManager)
    assert built["dtype"] == torch.bfloat16 and built["config"].head_dim == 8
    assert "flash_attn" not in sys.modules


def test_audio_windows_match_hf(audio_pair):
    """Three clips packed in one forward, every window a declared segment:
    each clip's embeddings match HF's encoder on that clip alone."""
    hf, sub, ragged = audio_pair
    # under one window, about one, and several (a window is 200 frames here)
    feats = [torch.randn(AUDIO["num_mel_bins"], n) for n in (150, 230, 905)]
    rows = [sub.prepare_inputs("prefill_audio", _fwd(), {"audio_features": [f]}) for f in feats]
    step = sub.declare_step("prefill_audio", ["a", "b", "c"], rows)
    window = sub.encoder.config
    assert set(step.state) == {AUDIO_TOKENS}
    assert [(s.request_id, s.span) for s in step.segments] == [
        (rid, w) for rid, r in zip("abc", rows, strict=True) for w in window.window_lengths(r.input_seq_len)
    ]
    ragged.plan(step)
    ragged.calls = 0
    with torch.no_grad(), _opened(sub, step, "abc"):
        out = sub.forward_batched("prefill_audio", _engine_inputs("abc"), **sub.preprocess("prefill_audio", None, rows))
        for rid, f in zip("abc", feats, strict=True):
            want = hf(f, feature_lens=torch.tensor([f.shape[1]])).last_hidden_state
            got = out[rid]["audio_embeds"][0]
            assert got.shape == want.shape
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    assert ragged.calls == AUDIO["encoder_layers"]


class RegionRunner:
    """The captured block loop as a replay hands it back: the region's
    outputs, run on the step's buffers, as `PiecewiseOutput` views."""

    def __init__(self, sub):
        self.sub = sub
        self.calls = []

    def run(self, static_inputs, **kwargs):
        self.calls.append(kwargs)
        out = self.sub._capture_block_loop(SimpleNamespace(static_inputs=static_inputs))
        return SimpleNamespace(get_view=out.__getitem__)


@pytest.mark.parametrize("replayed", [False, True], ids=["eager", "replayed"])
@pytest.mark.parametrize(
    "grid", [[1, 4, 6], [3, 4, 4]], ids=["image", "video"],
)
def test_vision_frames_and_deepstack_match_hf(vision_pair, grid, replayed):
    """One segment per frame, and the merged embeddings and every deepstack
    feature match HF's encoder, with the block loop run eagerly or read off
    the captured region's outputs."""
    hf, sub, ragged = vision_pair
    t, h, w = grid
    patch_numel = 3 * VISION["temporal_patch_size"] * VISION["patch_size"] ** 2
    pixels = torch.randn(t * h * w, patch_numel)
    row = sub.prepare_inputs("prefill_vision", _fwd(grid=grid), {"pixel_values": [pixels]})
    assert row.input_seq_len == pixels.shape[0] and row.tensor_inputs["pixel_values"] is pixels
    step = sub.declare_step("prefill_vision", ["v"], [row])
    assert [s.span for s in step.segments] == [h * w] * t
    assert set(step.state) == {VISION_TOKENS}
    ragged.plan(step)
    with torch.no_grad(), _opened(sub, step, "v"):
        engine_inputs, runner = _engine_inputs("v"), RegionRunner(sub)
        engine_inputs.piecewise_runners = {VISION_BLOCK_LOOP: runner}
        if replayed:
            engine_inputs.piecewise_leases = {VISION_BLOCK_LOOP: object()}
        out = sub.forward("prefill_vision", engine_inputs, **sub.preprocess("prefill_vision", None, [row]))
        want = hf(pixels, grid_thw=torch.tensor([grid]))
    # one replay of the request's frames when leased, none otherwise
    assert [(c["request_ids"], c["seq_lens"]) for c in runner.calls] == (
        [(["v"], [s.span for s in step.segments])] if replayed else []
    )
    torch.testing.assert_close(out["vision_embeds"][0], want.pooler_output, atol=1e-4, rtol=1e-4)
    assert len(out["deepstack"]) == len(VISION["deepstack_visual_indexes"])
    for got, ref in zip(out["deepstack"], want.deepstack_features, strict=True):
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("lengths", "passes"), [
    ([16] * 5, [[16, 16], [16, 16], [16]]),
    ([24, 16, 8], [[24, 16], [8]]),
    ([16, 90, 16], [[16], [90], [16]]),
    ([40], [[40]]),
], ids=["video", "images", "one too large", "one that fills it"])
def test_a_step_is_cut_between_segments(vision_pair, monkeypatch, lengths, passes):
    _, sub, _ = vision_pair
    leased, planned_whole = _engine_inputs("v"), _engine_inputs("v")
    leased.piecewise_leases = {VISION_BLOCK_LOOP: object()}
    assert sub._passes(leased, {"main": lengths}) == [{"main": lengths}], "a tower with no limit runs a step whole"
    monkeypatch.setattr(sub, "max_pass_patches", 40)
    assert sub._passes(leased, {"main": lengths}) == [{"main": spans} for spans in passes]
    assert sub._passes(planned_whole, {"main": lengths}) == [{"main": lengths}]


def test_a_step_encoded_in_passes_matches_hf(vision_pair, monkeypatch):
    """Each pass plans its own frames through the region, which has no graph here, and an image and a video of another
    frame size each get their own embeddings and deepstack features. The node's own step declares nothing."""
    hf, sub, ragged = vision_pair
    monkeypatch.setattr(sub, "max_pass_patches", 40)
    planned = []
    step_runner = SimpleNamespace(
        admit=lambda step: ADMIT_OK, commit=lambda step: None,
        plan=lambda step: (ragged.plan(step), planned.append(ragged.spans)),
    )
    region = PiecewiseAcceleratorGraphRunner(
        label="r", config=sub.get_piecewise_accelerator_graph_configs(CPU, torch.float32)[VISION_BLOCK_LOOP],
        resources={VISION_ATTN: ragged}, step_runner=step_runner, device=CPU, autocast_dtype=None,
        num_slots=1, state_handles=sub.state_handles,
    )
    grids = [[1, 4, 6], [5, 4, 4]]
    patch_numel = 3 * VISION["temporal_patch_size"] * VISION["patch_size"] ** 2
    pixels = [torch.randn(math.prod(grid), patch_numel) for grid in grids]
    rows = [
        sub.prepare_inputs("prefill_vision", _fwd(grid=grid), {"pixel_values": [p]})
        for grid, p in zip(grids, pixels, strict=True)
    ]
    engine_inputs = _engine_inputs("ab")
    engine_inputs.piecewise_runners = {VISION_BLOCK_LOOP: region}
    engine_inputs.piecewise_leases = leases = {VISION_BLOCK_LOOP: region.lease_slot(1, 24 + 80)}
    assert sub.declare_step("prefill_vision", ["a", "b"], rows, piecewise_leases=leases) is None
    with torch.no_grad():
        out = sub.forward_batched("prefill_vision", engine_inputs, **sub.preprocess("prefill_vision", None, rows))
        assert planned == [[24, 16], [16, 16], [16, 16]]
        for rid, grid, p in zip("ab", grids, pixels, strict=True):
            want = hf(p, grid_thw=torch.tensor([grid]))
            torch.testing.assert_close(out[rid]["vision_embeds"][0], want.pooler_output, atol=1e-4, rtol=1e-4)
            for got, ref in zip(out[rid]["deepstack"], want.deepstack_features, strict=True):
                torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_an_image_sent_as_bytes_encodes_as_its_processors_pixels(vision_pair, monkeypatch):
    """The API server sends an image's patches as bytes, and the encoder normalizes them. A video's come normalized."""
    _, sub, ragged = vision_pair
    processor = transformers.Qwen2VLImageProcessor(
        patch_size=VISION["patch_size"], temporal_patch_size=VISION["temporal_patch_size"], merge_size=2,
        image_mean=[0.5] * 3, image_std=[0.5] * 3, size={"shortest_edge": 64, "longest_edge": 4096},
    )
    image = torch.randint(0, 256, (24, 40, 3), dtype=torch.uint8).numpy()
    args = {"images": [image], "return_tensors": "pt", "input_data_format": "channels_last"}
    pixels = processor(**args)["pixel_values"]
    sent = processor(**args, do_rescale=False, do_normalize=False)
    normalizer = BytePatchNormalizer.from_processor(processor)
    assert sent["pixel_values"].dtype == torch.uint8
    assert torch.equal(normalize_byte_patches(sent["pixel_values"], normalizer), pixels)

    monkeypatch.setattr(sub, "_pixel_normalizer", normalizer)
    embeds = []
    for patches in (sent["pixel_values"], pixels):
        row = sub.prepare_inputs("prefill_vision", _fwd(grid=sent["image_grid_thw"][0].tolist()),
                                 {"pixel_values": [patches]})
        step = sub.declare_step("prefill_vision", ["r"], [row])
        ragged.plan(step)
        with torch.no_grad(), _opened(sub, step, "r"):
            packed = sub.preprocess("prefill_vision", None, [row])
            embeds.append(sub.forward("prefill_vision", _engine_inputs("r"), **packed)["vision_embeds"][0])
    assert torch.equal(*embeds)


def test_an_image_encodes_the_same_beside_a_video(vision_pair, monkeypatch):
    """Requests share an encoder step. Joined with a video's patches, an image's bytes would become floats that
    nothing normalizes."""
    _, sub, ragged = vision_pair
    columns = 3 * VISION["temporal_patch_size"] * VISION["patch_size"] ** 2
    monkeypatch.setattr(sub, "_pixel_normalizer", BytePatchNormalizer(
        torch.full((columns,), 127.5), torch.full((columns,), 127.5),
    ))
    rows = [
        sub.prepare_inputs("prefill_vision", _fwd(grid=grid), {"pixel_values": [patches]})
        for grid, patches in (
            ([1, 4, 6], torch.randint(0, 256, (24, columns), dtype=torch.uint8)),
            ([3, 4, 4], torch.randn(48, columns, dtype=torch.bfloat16)),
        )
    ]

    def encode(rids, inputs):
        step = sub.declare_step("prefill_vision", list(rids), inputs)
        ragged.plan(step)
        with torch.no_grad(), _opened(sub, step, rids):
            packed = sub.preprocess("prefill_vision", None, inputs)
            return sub.forward_batched("prefill_vision", _engine_inputs(rids), **packed)

    together = encode("ab", rows)
    for rid, row in zip("ab", rows, strict=True):
        alone = encode(rid, [row])[rid]
        for got, want in zip(
            [*together[rid]["vision_embeds"], *together[rid]["deepstack"]],
            [*alone["vision_embeds"], *alone["deepstack"]], strict=True,
        ):
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_the_served_encoder_runs_in_passes_of_the_largest_image(vision_pair, monkeypatch):
    _, sub, _ = vision_pair
    model = object.__new__(Qwen3OmniModel)
    model.config, model.local_dir = Qwen3OmniModelConfig(vision=sub.config), ""
    model._processor = SimpleNamespace(
        image_processor=SimpleNamespace(
            size={"longest_edge": 4096 * 4096}, patch_size=16, temporal_patch_size=2, rescale_factor=1 / 255,
            image_mean=[0.5] * 3, image_std=[0.5] * 3,
        ),
    )
    monkeypatch.setattr(iterators, "iter_safetensors_shards", lambda *args, prefix, **kwargs: (
        (prefix + name, value) for name, value in sub.model.state_dict().items()
    ))
    served = model._create_vision_encoder_submodule("cpu", model.get_node_precision("vision_encoder"))
    assert served.max_pass_patches == 65536
    assert served._pixel_normalizer.mean.unique().tolist() == [127.5], "an image's bytes would go in as they are"
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(256 * 256))
    served = model._create_vision_encoder_submodule("cpu", model.get_node_precision("vision_encoder"))
    assert served.max_pass_patches == served.BLOCK_LOOP_PATCH_BUCKETS[-1], "a pass would leave its graph half empty"


def test_a_pass_lets_go_of_its_outputs_before_the_next_one_runs(vision_pair, monkeypatch):
    """Kept until the end, the passes' outputs would sit in memory beside the step's, 850 MB more on a 90 s clip."""
    _, sub, _ = vision_pair
    monkeypatch.setattr(sub, "max_pass_patches", 16)
    engine_inputs = _engine_inputs("v")
    engine_inputs.piecewise_leases = {VISION_BLOCK_LOOP: object()}
    earlier = []

    def encode(engine_inputs, segment_lengths, tensors):
        assert not any(ref() is not None for ref in earlier), "an earlier pass's output is still held"
        merged = tensors["pixel_values"][::4].clone()
        earlier.append(weakref.ref(merged))
        return {"vision_embeds": [merged]}

    monkeypatch.setattr(sub, "_encode_pass", encode)
    pixels = torch.arange(48.0).unsqueeze(1)
    out = sub.forward_batched("prefill_vision", engine_inputs, {"main": [16, 16, 16]}, (48,), pixel_values=pixels)
    assert len(earlier) == 3 and torch.equal(out["v"]["vision_embeds"][0], pixels[::4])


def test_passes_refuse_a_tensor_that_is_not_a_row_a_patch(vision_pair, monkeypatch):
    _, sub, _ = vision_pair
    monkeypatch.setattr(sub, "max_pass_patches", 16)
    engine_inputs = _engine_inputs("v")
    engine_inputs.piecewise_leases = {VISION_BLOCK_LOOP: object()}
    with pytest.raises(AssertionError, match="passes over 32 patches can't cut"):
        sub.forward_batched("prefill_vision", engine_inputs, {"main": [16, 16]}, pixel_values=torch.zeros(8, 4))


def test_a_tower_of_two_layouts_refuses_passes(vision_pair, monkeypatch):
    _, sub, _ = vision_pair
    monkeypatch.setattr(type(sub), "SEGMENT_LABELS", ("windows", "frames"))
    with pytest.raises(ValueError, match="can't be cut into whole segments of each"):
        type(sub)(sub.model, SimpleNamespace(vision=sub.config), max_pass_patches=16)


def test_a_vision_row_refuses_pixels_its_grid_does_not_count(vision_pair):
    _, sub, _ = vision_pair
    patch_numel = 3 * VISION["temporal_patch_size"] * VISION["patch_size"] ** 2
    assert sub.grids(_fwd(grid=[1, 4, 6])) == [(1, 4, 6)]
    with pytest.raises(AssertionError, match="patches of pixels"):
        sub.prepare_inputs("prefill_vision", _fwd(grid=[1, 4, 6]), {"pixel_values": [torch.randn(20, patch_numel)]})


@pytest.mark.parametrize("replayed", [False, True], ids=["eager", "replayed"])
def test_two_requests_in_one_vision_step_each_get_their_rows(vision_pair, replayed):
    """Packed in one step, each request gets its own slice of the embeddings
    and of every deepstack feature, the block loop run eagerly or replayed
    once for both."""
    hf, sub, ragged = vision_pair
    assert sub.max_batch_size("prefill_vision") > 1
    patch_numel = 3 * VISION["temporal_patch_size"] * VISION["patch_size"] ** 2
    grids = [[1, 4, 6], [3, 4, 4]]
    pixels = [torch.randn(math.prod(g), patch_numel) for g in grids]
    rows = [
        sub.prepare_inputs("prefill_vision", _fwd(grid=g), {"pixel_values": [p]})
        for p, g in zip(pixels, grids, strict=True)
    ]
    step = sub.declare_step("prefill_vision", ["a", "b"], rows)
    ragged.plan(step)
    with torch.no_grad(), _opened(sub, step, "ab"):
        packed = sub.preprocess("prefill_vision", None, rows)
        engine_inputs, runner = _engine_inputs("ab"), RegionRunner(sub)
        engine_inputs.piecewise_runners = {VISION_BLOCK_LOOP: runner}
        if replayed:
            engine_inputs.piecewise_leases = {VISION_BLOCK_LOOP: object()}
        out = sub.forward_batched("prefill_vision", engine_inputs, **packed)
        assert [c["request_ids"] for c in runner.calls] == ([["a", "b"]] if replayed else [])
        for rid, p, g in zip("ab", pixels, grids, strict=True):
            want = hf(p, grid_thw=torch.tensor([g]))
            torch.testing.assert_close(out[rid]["vision_embeds"][0], want.pooler_output, atol=1e-4, rtol=1e-4)
            for got, ref in zip(out[rid]["deepstack"], want.deepstack_features, strict=True):
                torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_vision_requests_share_a_step_up_to_what_one_replay_takes(vision_pair):
    """The scheduler's patches and frames of a step are a replay's, and a request's are what it runs."""
    _, sub, ragged = vision_pair
    patches, frames = sub.step_capacity("prefill_vision")
    assert patches == sub.BLOCK_LOOP_PATCH_BUCKETS[-1] and frames == ragged.max_segments_per_step
    assert sub.step_load("prefill_vision", _fwd(grid=[2, 4, 6])) == (48, 2)
    row = SimpleNamespace(input_seq_len=patches // 2, resource_step_info={"main": (patches // 2,)})
    assert sub._fits_capture([row] * 2) and not sub._fits_capture([row] * 3)


def test_vision_capture_refuses_more_frames_than_a_replay_plans(vision_pair):
    """A request with more frames than the resource's per-step ceiling
    takes no lease, so its block loop runs eagerly."""
    _, sub, ragged = vision_pair
    rows = [
        SimpleNamespace(input_seq_len=4 * n, resource_step_info={"main": (4,) * n})
        for n in (1, ragged.max_segments_per_step + 1)
    ]
    assert sub._fits_capture(rows[:1])
    assert not sub._fits_capture(rows[1:])


def test_rotary_table_stays_fp32_under_the_node_precision():
    config = VisionEncoderConfig.from_dict(VISION)
    tower = Qwen3OmniVisionTower(config, attn_key=VISION_ATTN, array=VISION_TOKENS)
    want = tower.rotary_pos_emb.inv_freq.clone()
    sub = VisionEncoderSubmodule(tower, Qwen3OmniModelConfig(vision=config))
    apply_precision(sub, object.__new__(Qwen3OmniModel).get_node_precision("vision_encoder"))
    assert tower.patch_embed.proj.weight.dtype == torch.bfloat16
    assert tower.rotary_pos_emb.inv_freq.dtype == torch.float32
    assert torch.equal(tower.rotary_pos_emb.inv_freq, want)


def test_tower_parameters_are_the_checkpoints():
    """Names line up with ``thinker.visual.*``, so the checkpoint loads by name."""
    hf = Qwen3OmniMoeVisionEncoder._from_config(Qwen3OmniMoeVisionEncoderConfig(**VISION), attn_implementation="sdpa")
    tower = Qwen3OmniVisionTower(VisionEncoderConfig.from_dict(VISION), attn_key=VISION_ATTN, array=VISION_TOKENS)
    assert dict(tower.named_parameters()).keys() == dict(hf.named_parameters()).keys()
