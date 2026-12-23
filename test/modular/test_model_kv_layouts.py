"""Each model lays out every label it declares, and caps each growth loop where its stop check ends it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.engine import ForwardPassInfoWrapper
from mstar.engine.resources import SamplingReqConfig
from mstar.engine.resources.kv.manager import SpanCursor
from mstar.engine.state import Layout
from mstar.model.base import LabelLayout, Span
from mstar.model.submodule_base import InputMetadata

NOT_EOS = 42


def _stops_after(check_stop, loop: str, walk: str, max_iters: int, outputs: dict, **info) -> int:
    resource_configs = info.pop("resource_configs", {"sampler": SamplingReqConfig(ignore_eos=True)})
    for k in range(max_iters):
        request_info = ForwardPassInfoWrapper(
            info=CurrentForwardPassInfo(
                request_id="r", graph_walk=walk, fwd_index=0, random_seed=0,
                resource_configs=resource_configs, **info,
            ),
            metadata=InputMetadata(dynamic_loop_iter_counts={loop: k}),
        )
        if loop in check_stop("r", request_info, outputs):
            return k + 1
    return max_iters


def _bagel():
    from test_multimodal_ordering import _StubTokenizer

    from mstar.model.bagel.bagel_model import BagelModel

    model = object.__new__(BagelModel)
    model.config = SimpleNamespace(
        think_mode=False, cfg_text_scale=4.0, cfg_img_scale=1.0, cfg_interval=[0.4, 1.0],
        cfg_renorm_type="global", cfg_renorm_min=0.0, vit_config=SimpleNamespace(patch_size=14),
        vit_max_num_patch_per_side=70, latent_downsample=16, max_latent_size=64,
        temperature=0.0, top_k=-1, top_p=1.0, repetition_penalty=1.0, ignore_eos=False, vocab_size=1000,
        hidden_size=64,
    )
    model.tokenizer = _StubTokenizer()
    model.boi_token_id = _StubTokenizer.SPECIALS["<|vision_start|>"]
    model.eoi_token_id = _StubTokenizer.SPECIALS["<|vision_end|>"]
    model._has_cfg_parallel = model._has_llm_disaggregation = False
    model.sampling_defaults = {"temperature": 0.0, "top_k": 0, "top_p": 1.0}
    return model


_BAGEL_RUNS = {
    "text chat": (["text"], ["text"], {}, "Hello there"),
    "understanding an image": (["image", "text"], ["text"], {}, "What is this?"),
    "understanding, text first": (["text", "image"], ["text"], {}, "What is this?"),
    "text to image": (["text"], ["image"], {}, "A cat on a mat"),
    "text to image, think": (["text"], ["image"], {"think_mode": True}, "A cat on a mat"),
    "text to image without guidance": (["text"], ["image"], {"cfg_text_scale": 1.0}, "A cat on a mat"),
    "an edit": (["image", "text"], ["image"], {}, "Make it night"),
    "understanding without text": (["image"], ["text"], {}, None),
    "an edit without text": (["image"], ["image"], {}, None),
    "an edit without guidance": (["image", "text"], ["image"], {"cfg_text_scale": 1.0, "cfg_img_scale": 1.0}, "Night"),
}


def _pointer(tensor: torch.Tensor):
    from mstar.graph.base import TensorPointerInfo

    return TensorPointerInfo(
        dims=list(tensor.shape), dtype=tensor.dtype, nbytes=0, address=0, stride=[], uuid=id(tensor),
        source_session_id="", source_entity="",
    )


def _bagel_request(model, prompt, input_modalities, output_modalities, kwargs):
    from test_bagel_guidance_sink import _model

    from mstar.conductor.request_info import DEFAULT_PARTITION
    from mstar.engine.state.adapters import kv_layouts
    from mstar.model.bagel.submodules import (
        DENOISE_WALKS,
        IMAGE_SENTINELS,
        VAEEncoderSubmodule,
        vit_patches,
        vit_preprocess,
    )

    cfg = model.config
    images = [torch.rand(3, 480, 640) for modality in input_modalities if modality == "image"]
    out = model.process_prompt(prompt, input_modalities, output_modalities, tensors={"image_inputs": images}, **kwargs)
    tensors = out.new_input_tensors
    signals = {name: [_pointer(t) for t in by_name] for name, by_name in tensors.items()}
    # what the data worker folds into model_kwargs from process_prompt
    stamped = {key: value for key, value in out.metadata.items() if key not in ("state_layout", "keyed_spans")}
    request_kwargs = {**kwargs, **stamped}
    plan = model.walk_plan(DEFAULT_PARTITION, input_modalities, output_modalities, signals, request_kwargs)
    config = model.get_request_resource_configs(input_modalities, output_modalities, request_kwargs)["kv"]
    cap = model.get_loop_caps(max_output_tokens=6)["decode_loop"]
    # as the data worker converts them
    layouts = kv_layouts(_model().declare_state(), out.metadata["state_layout"], out.metadata.get("keyed_spans", {}))
    config.apply_conductor_config(
        kv_layout={label: layout.row() for label, layout in layouts["kv"].items()},
        loop_caps={"decode_loop": cap},
    )
    vae = VAEEncoderSubmodule(
        SimpleNamespace(posterior_noise=lambda *args, **kw: None), None, None, None, latent_patch_size=1,
        latent_channel=16, latent_downsample=cfg.latent_downsample, max_latent_size=cfg.max_latent_size,
    )
    params = plan[0].step_metadata
    preprocess = params["image_preprocess"]
    latents = (params["height"] // cfg.latent_downsample) * (params["width"] // cfg.latent_downsample)
    walks = []
    for step in plan:
        if step.walk == "decode":
            walks += [(step.walk, 1)] * cap
            continue
        if step.walk in DENOISE_WALKS:
            # the first denoise phase; what follows it reuses the same rows
            walks += [(step.walk, latents + IMAGE_SENTINELS)] * 3
            break
        (tensor,) = tensors[next(iter(step.bind.values()))]
        if step.walk == "prefill_text":
            walks.append((step.walk, tensor.numel()))
        elif step.walk == "prefill_vit":
            patches = vit_patches(
                *tensor.shape[-2:], vit_preprocess(preprocess), cfg.vit_config.patch_size,
                cfg.vit_max_num_patch_per_side,
            )
            walks.append((step.walk, patches + IMAGE_SENTINELS))
        else:
            info = SimpleNamespace(step_metadata={"image_preprocess": preprocess}, random_seed=0)
            encoded = vae.prepare_inputs(step.walk, info, {"image_inputs": [tensor]})
            walks.append((step.walk, encoded.kwargs["h"] * encoded.kwargs["w"] + IMAGE_SENTINELS))
    return config, params["requires_cfg"], walks


class _BagelPool:

    def __init__(self, configs: dict):
        from test_bagel_guidance_sink import _llm

        from mstar.engine.resources import PagedKVConfig, StepRunner
        from mstar.engine.resources.kv.manager import KVManager

        self.kv = KVManager(
            cfg=PagedKVConfig(
                num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=32768, max_num_pages=4096, page_size=16,
            ),
            name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.runner = StepRunner({"kv": self.kv}, node_resources={"LLM": ["kv"]})
        for rid, config in configs.items():
            self.runner.ingest_request(rid, {"kv": config})
        self.llm = _llm()

    def step(self, walk: str, rows: dict, guided: dict) -> None:
        from test_bagel_guidance_sink import _kv_step

        from mstar.engine.resources import StepContext
        from mstar.engine.resources.step import SubmoduleStep
        from mstar.model.submodule_base import ARNodeInputs

        inputs = []
        for rid, count in rows.items():
            inputs.append(ARNodeInputs(input_seq_len=count, resource_step_info=guided[rid]))
            if walk not in {"prefill_text", "decode"}:
                positions = torch.zeros(count, dtype=torch.int32)
                inputs[-1].custom_pos_ids = dict.fromkeys(("main", "cfg_text", "cfg_img"), positions)
        kv_step = _kv_step(self.llm, walk, list(rows), inputs, per_request_info={})
        submodule_step = SubmoduleStep(
            steps={"kv": kv_step}, segments=list(kv_step.segments), combined_labels=kv_step.combined_labels,
        )
        submodule_step.set_ctx(StepContext(request_ids=tuple(rows), graph_walk=walk, slot=0, capture=False))
        assert self.runner.admit(submodule_step).outcome.ok
        self.runner.plan(submodule_step)
        self.runner.commit(submodule_step)

    def held(self, rid) -> dict:
        return {label: (stream.peak, stream.footprint) for label, stream in self.kv._streams[rid].items()}


@pytest.fixture
def _bagel_checks(monkeypatch):
    from mstar.engine.resources.kv import manager as manager_mod

    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)
    monkeypatch.setattr(
        manager_mod, "KVTransferManager", lambda *a, **kw: SimpleNamespace(remove_request=lambda rid: None),
    )
    model = _bagel()
    model.config.num_timesteps, model.config.timestep_shift = 3, 3.0
    return model


@pytest.mark.parametrize(
    ("input_modalities", "output_modalities", "kwargs", "prompt"), _BAGEL_RUNS.values(), ids=_BAGEL_RUNS,
)
def test_bagel_peaks_at_its_footprint_on_every_label(
    input_modalities, output_modalities, kwargs, prompt, _bagel_checks,
):
    config, guided, walks = _bagel_request(_bagel_checks, prompt, input_modalities, output_modalities, kwargs)
    pool = _BagelPool({1: config})

    for walk, rows in walks:
        pool.step(walk, {1: rows}, {1: guided})

    held = pool.held(1)
    assert all(peak == footprint for peak, footprint in held.values()), f"(peak, footprint) by label: {held}"


_BAGEL_STEPS = {
    **{name: _BAGEL_RUNS[name] for name in ("understanding an image", "text to image, think", "an edit")},
    "understanding two adjacent images": (["image", "image", "text"], ["text"], {}, "What is this?"),
}


@pytest.mark.parametrize(
    ("input_modalities", "output_modalities", "kwargs", "prompt"), _BAGEL_STEPS.values(), ids=_BAGEL_STEPS,
)
def test_bagel_runs_a_walk_for_each_span_of_its_layout(
    input_modalities, output_modalities, kwargs, prompt, _bagel_checks,
):
    config, _, walks = _bagel_request(_bagel_checks, prompt, input_modalities, output_modalities, kwargs)
    spans = config.kv_layout["main"].spans
    cursor = SpanCursor(spans)

    for walk, rows in walks[:len(spans)]:
        assert [span.length for span in cursor.next_step(walk)] == [rows], (
            "the lookup of a walk would sum other slots than the walk writes, and drop the layout"
        )
        cursor.done += 1


@pytest.mark.parametrize("max_tokens", [1, 2, 64])
@pytest.mark.parametrize("model_name", ["canary", "canary_qwen", "fish_s2_pro"])
def test_canary_decode_cap_leaves_the_prefills_token_in_the_budget(model_name, max_tokens):
    """The prefill emits the first of max_output_tokens, so the decode loop's
    cap (which alone ends it, ``TokenStop``) is one fewer; a one-token budget
    ends at the prefill."""
    if model_name == "fish_s2_pro":
        from test_fish_s2_pro_model import tiny_ar, tiny_model

        caps = tiny_model().get_loop_caps(max_output_tokens=max_tokens)
        assert caps[tiny_ar().token_stop.loop] == max(1, max_tokens - 1)
        return
    if model_name == "canary":
        from mstar.model.canary.canary_model import CanaryModel

        model = object.__new__(CanaryModel)
        model.config = SimpleNamespace(max_position_embeddings=1024)
    else:
        from mstar.model.canary_qwen.canary_qwen_model import CanaryQwenModel

        model = object.__new__(CanaryQwenModel)
    assert model.get_loop_caps(max_output_tokens=max_tokens)["decode_loop"] == max(1, max_tokens - 1)


def _first_token_at_prefill(model_name):
    """(model, decode loop) for a model whose prefill samples the reply's first token."""
    if model_name == "whisper":
        return _whisper(), "decode_loop"
    from mstar.model.higgs_audio.higgs_audio_model import HiggsAudioModel
    from mstar.model.orpheus.orpheus_model import OrpheusModel
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel
    from mstar.model.qwen3_omni.qwen3_omni_model import Qwen3OmniModel

    cls, loop = {
        "higgs_audio": (HiggsAudioModel, "decode_loop"),
        "orpheus": (OrpheusModel, "decode_loop"),
        "qwen3_5": (Qwen3_5DenseModel, "decode_loop"),
        "qwen3_omni": (Qwen3OmniModel, "thinker_decode_loop"),
    }[model_name]
    return _bare(cls), loop


def _bare(cls):
    """``cls`` built without its config. A model on the state contract finds whether its LLM verifies drafts in its
    state declaration (`MultimodalDecoderModel.verify_draft_tokens`), which needs the config: this one doesn't."""
    from mstar.model.multimodal_decoder import MultimodalDecoderModel

    model = object.__new__(cls)
    if isinstance(model, MultimodalDecoderModel):
        model.verify_draft_tokens = 0
    return model


@pytest.mark.parametrize("max_tokens", [2, 3, 64])
@pytest.mark.parametrize("model_name", ["higgs_audio", "orpheus", "qwen3_5", "qwen3_omni", "whisper"])
def test_the_prefills_token_and_the_decode_cap_add_up_to_max_output_tokens(model_name, max_tokens):
    """The decode loop's cap alone ends it (``TokenStop``), one token a step,
    after the prefill's."""
    model, loop = _first_token_at_prefill(model_name)

    assert 1 + model.get_loop_caps(max_output_tokens=max_tokens)[loop] == max_tokens


@pytest.mark.parametrize("variant", ["chatterbox", "turbo"])
def test_a_reference_clip_is_laid_out_at_the_tokens_the_tokenizer_makes_of_it(variant):
    from mstar.model.chatterbox.components.audio_frontend import resample, trim_reference
    from mstar.model.chatterbox.components.s3_tokenizer import S3Tokenizer
    from mstar.model.chatterbox.config import S3_SR, ChatterboxConfig
    from mstar.model.chatterbox.submodules import reference_tokens

    config = ChatterboxConfig.from_variant(variant)
    tokenizer = S3Tokenizer(config.s3_tokenizer).eval()
    for samples in (14_400, 144_001, 720_000):
        wav16 = trim_reference(resample(torch.rand(samples), config.sample_rate, S3_SR), S3_SR, config.enc_cond_seconds)
        _, lens = tokenizer([wav16], max_len=config.t3.speech_cond_prompt_len)

        assert int(lens[0]) == reference_tokens(samples, config), f"a {samples}-sample clip is laid out wrong"


@pytest.mark.parametrize(("cfg_weight", "clip", "labels"), [
    (0.0, False, {"main"}), (0.5, False, {"main", "uncond"}), (0.5, True, {"main", "uncond"}),
])
def test_chatterbox_opens_the_labels_its_guidance_lays_out(cfg_weight, clip, labels):
    from test_chatterbox_model import _make_model, _tone

    from mstar.conductor.conductor import Conductor
    from mstar.engine.state.adapters import kv_layouts

    model = _make_model()
    tensors = {"audio_inputs": [_tone(2.0)]} if clip else None
    output = model.process_prompt("hello", ["text", "audio"] if clip else ["text"], ["audio"],
                                  tensors=tensors, cfg_weight=cfg_weight)
    layout = kv_layouts(model.declare_state(), output.metadata["state_layout"], {})

    conductor = SimpleNamespace(
        model=model, _declarations=model.declare_state, _node_resources=list,
        _kv_labels={key: tuple(labels) for key, labels in model.kv_labels().items()},
    )
    configs = Conductor._get_resource_configs(conductor, [], [], {"cfg_weight": cfg_weight, "kv_layout": layout})
    assert configs["t3_kv"].opened_labels() == labels, "an unguided request would open a stream it never lays out"


class _Cosmos3Tokenizer:

    eos_token_id = 1

    def apply_chat_template(self, conversations, **kwargs):
        return {"input_ids": [ord(c) for c in conversations[-1]["content"]]}

    def convert_tokens_to_ids(self, token):
        return 2


_COSMOS3_COMMITS = {
    "text to image": ("a fox in the snow", ["image"], {}),
    "text to image without guidance": ("a fox in the snow", ["image"], {"guidance_scale": 1.0}),
    "text to video": ("a fox in the snow", ["video"], {"num_frames": 33}),
    "kv windows": ("a fox in the snow", ["video"], {"window_mode": "kv", "num_frames": 121}),
    "kv windows without context": ("a fox", ["video"], {"window_mode": "kv", "num_frames": 121, "context_frames": 0}),
}
_COSMOS3_LOOPS = {
    **_COSMOS3_COMMITS,
    "chained windows": ("a fox in the snow", ["video"], {"window_mode": "chained", "num_frames": 121}),
    "three steps": ("a fox in the snow", ["image"], {"num_inference_steps": 3}),
    "one step": ("a fox in the snow", ["video"], {"num_frames": 33, "num_inference_steps": 1}),
}


def _cosmos3_prefilled(tmp_path, prompt, outputs, kwargs):
    """A Cosmos3 request through ``process_prompt`` and its plan, and the DiT's settings for its first denoise step."""
    from test_cosmos3_edge_model import _model

    from mstar.model.cosmos3.submodules import Cosmos3DiTSubmodule

    model = _model(tmp_path, enable_windowed_video=True)
    model.tokenizer = _Cosmos3Tokenizer()
    dit = Cosmos3DiTSubmodule(None, model.config, scheduler=None)
    dit.get_device = lambda: torch.device("cpu")
    dit._new_scheduler = lambda steps, *args, **kw: SimpleNamespace(timesteps=torch.arange(steps))

    output = model.process_prompt(prompt, ["text"], outputs, tensors={}, **kwargs)
    plan = model.walk_plan("default", ["text"], outputs, {"text_inputs": []}, {**kwargs, **output.metadata})
    settings = dit._settings(dict(plan[1].step_metadata), 0, {}, torch.device("cpu"))
    return model, settings, output, plan


@pytest.mark.parametrize(("prompt", "outputs", "kwargs"), _COSMOS3_LOOPS.values(), ids=_COSMOS3_LOOPS)
def test_cosmos3_caps_its_denoise_loop_at_the_iterations_its_dit_runs(tmp_path, prompt, outputs, kwargs):
    """The cap alone ends the denoise loop: one iteration per scheduler step,
    every window's for a windowed request, plus a commit per kv window."""
    from mstar.model.cosmos3.submodules import DENOISE_LOOP_FOR_WALK, IMAGE_GEN_LOOP

    model, st, output, plan = _cosmos3_prefilled(tmp_path, prompt, outputs, kwargs)

    windowed = "ar_schedule" in st
    iters = st["ar_schedule"].num_windows * st["ar_iters_per_window"] if windowed else len(st["scheduler"].timesteps)
    loop = DENOISE_LOOP_FOR_WALK.get(plan[1].walk, IMAGE_GEN_LOOP)
    assert model.get_loop_caps(**kwargs, **output.metadata)[loop] == iters


@pytest.mark.parametrize(("prompt", "outputs", "kwargs"), _COSMOS3_COMMITS.values(), ids=_COSMOS3_COMMITS)
def test_cosmos3_lays_out_what_its_dit_commits(tmp_path, prompt, outputs, kwargs):
    from mstar.engine.state.adapters import kv_layouts
    from mstar.model.cosmos3.submodules import COND_LABEL, UNCOND_LABEL

    model, st, output, plan = _cosmos3_prefilled(tmp_path, prompt, outputs, kwargs)
    walk = plan[0].walk

    layout = kv_layouts(model.declare_state(), output.metadata["state_layout"], {})["kv"]
    for label, static in ((COND_LABEL, st["cond"]), (UNCOND_LABEL, st["uncond"])):
        laid_out = layout[label]
        if static is None:
            assert not laid_out.spans and not laid_out.scratch, f"{label} is laid out for a branch the DiT doesn't run"
            continue
        assert (laid_out.spans[0].walk, laid_out.spans[0].length) == (walk, static["und_len"]), label
        if st.get("ar_schedule") is None:
            step = static["num_vision_tokens"] + static.get("num_action_tokens", 0) + (st.get("num_sound") or 0)
            assert laid_out.scratch == step, f"{label}'s scratch isn't one denoise step"
            continue
        schedule, per_unit = st["ar_schedule"], st["ar_tokens_per_unit"]
        commits = [(plan.commit_end - plan.commit_start) * per_unit for plan in schedule.windows()]
        assert [span.length for span in laid_out.spans[1:]] == commits, f"{label}'s windows aren't the commits"
        assert [span.scratch for span in laid_out.spans[1:]] == [plan.units * per_unit for plan in schedule.windows()]
        assert laid_out.scratch == 0, f"{label}'s denoise is counted on top of its last window"
        # a schedule that keeps every window keeps every entry the array holds
        horizon = schedule.retention(per_unit, static["und_len"])
        whole = (model.config.max_position_embeddings, 0)
        kept = (horizon.context_budget, horizon.protected_prefix) if horizon else whole
        retention = laid_out.retention
        assert (retention.context_budget, retention.protected_prefix) == kept, (
            f"{label} keeps another window than its schedule's context behind its prompt, cut on whole pages")


@pytest.mark.parametrize("clone", [False, True])
def test_fish_lays_out_the_rows_its_prefill_builds(clone):
    from test_fish_s2_pro_model import tiny_ar, tiny_model

    from mstar.model.fish_s2_pro.config import AR_KV, PROMPT_LAYOUT_KEY

    model = tiny_model()
    tensors = {"audio_inputs": [torch.zeros(20 * model.config.codec.hop_length + 1)]} if clone else None

    output = model.process_prompt("hi", ["text", "audio"] if clone else ["text"], ["audio"], tensors, ref_text="r")

    layout = output.metadata["state_layout"]
    [span] = layout[AR_KV]["main"].spans
    assert span.walk == ("ar_prefill_clone" if clone else "ar_prefill")
    prefix_len, frames = output.metadata[PROMPT_LAYOUT_KEY]
    prefill = tiny_ar()._build_prefill(
        torch.zeros_like(output.new_input_tensors["prompt_ids"][0]), prefix_len, frames,
        torch.zeros(frames, 4, dtype=torch.long) if frames else None,
    )
    assert span.length == prefill.shape[0], "the layout and the prefill disagree on its rows"


def _higgs():
    from mstar.model.higgs_audio.config import HiggsAudioModelConfig
    from mstar.model.higgs_audio.higgs_audio_model import HiggsAudioModel, audio_encoder
    from mstar.model.multimodal_decoder import MediaIntake

    model = object.__new__(HiggsAudioModel)
    model.config = HiggsAudioModelConfig()
    model.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(c) for c in text])
    model.feature_extractor = lambda chunks, **kwargs: {
        "input_features": torch.zeros(len(chunks), 128, 3000),
        "attention_mask": torch.stack([torch.arange(3000) < len(chunk) // 160 for chunk in chunks]),
    }
    pad = model.config.audio_in_token_idx
    model.media = (MediaIntake("audio", audio_encoder(), pad, model._audio_intake),)
    return model


@pytest.mark.parametrize("thinking", [False, True])
def test_higgs_lays_out_its_prompt_as_one_audio_row(thinking):
    """The reference's prompt as one row, each piece tokenized on its own:
    the instruction, the clip's pads where its embeddings go (one per row the
    encoder keeps of each 4 s chunk), and the turn close. The layout's spans
    are that row, on a walk of the graph: the text around the clip as ids and
    the clip as rows, written in one step."""
    from mstar.engine.state.adapters import kv_layouts
    from mstar.model.keys import KV_CACHE
    from mstar.model.multimodal import MEDIA_LAYOUT

    model = _higgs()
    cfg = model.config
    pad = cfg.audio_in_token_idx
    # two whole chunks of 50 rows and a 1.5 s one of 19
    clip = torch.zeros(int(9.5 * cfg.sampling_rate))

    out = model.process_prompt(
        "say it", ["text", "audio"], ["text"], {"audio_inputs": [clip]}, enable_thinking=thinking,
    )

    enc = model.tokenizer.encode
    before = enc("<|im_start|>user\n") + enc("say it") + enc("<|audio_bos|>")
    after = enc("<|audio_eos|>") + enc("<|im_end|>\n<|im_start|>assistant\n")
    if not thinking:
        after += enc("<think>\n\n</think>\n\n")
    [ids] = out.new_input_tensors["text_inputs"]
    assert ids.tolist() == before + [pad] * 119 + after
    layout = out.metadata[MEDIA_LAYOUT]
    assert (layout["offset"], layout["tokens"], layout["output"]) == ([len(before)], [119], ["audio_embeds"])
    # each chunk's mel frames, which the encoder reads on the host
    assert layout["grid"] == [[400, 400, 150]]
    kv_layout = kv_layouts(
        model.declare_state(), out.metadata["state_layout"], out.metadata.get("keyed_spans", {}),
    )[KV_CACHE]["main"]
    assert [(span.kind, span.walk, span.length, span.opens_step) for span in kv_layout.spans] == [
        ("ids", "prefill_audio", len(before), True), ("rows", "prefill_audio", 119, False),
        ("ids", "prefill_audio", len(after), False),
    ], "the layout would say another step writes the text after the audio than the one that runs"
    assert kv_layout.keyed_count() == 0, "a step that mixes text and audio would be keyed"
    span = kv_layout.spans[0]
    assert span.walk in model.get_graph_walk_graphs()
    # the layout's walk is the one the request runs
    signals = {k: list(v) for k, v in out.new_input_tensors.items()}
    assert model.walk_plan("main", ["text", "audio"], ["text"], signals, out.metadata)[0].walk == span.walk
    # every prompt carries the clip: no text walk, mixed step or prefix keys
    assert "prefill_text" not in model.get_graph_walk_graphs() and model.get_combined_graph_walks() == {}
    assert model.kv_labels()[KV_CACHE]["main"].keys is None


def _text_only_qwen3_5(tmp_path, monkeypatch):
    """A checkpoint with no ``vision_config``, whose tokenizer still has the pad tokens."""
    from mstar.model.qwen3_5 import qwen3_5_model

    (tmp_path / "config.json").write_text("{}")
    pads = {"<|image_pad|>": 5, "<|video_pad|>": 6}
    tokenizer = SimpleNamespace(eos_token_id=None, unk_token_id=0, convert_tokens_to_ids=lambda t: pads.get(t, 0))
    monkeypatch.setattr(qwen3_5_model.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(qwen3_5_model.Qwen3_5Config, "from_hf", lambda _: SimpleNamespace(max_position_embeddings=64))
    return qwen3_5_model.Qwen3_5DenseModel(str(tmp_path))


def test_a_text_only_qwen3_5_takes_no_media(tmp_path, monkeypatch):
    model = _text_only_qwen3_5(tmp_path, monkeypatch)

    assert not model.media and not model.encoders, "a media walk needs a vision_encoder node, which startup refuses"


def test_a_text_only_qwen3_5_lays_out_a_text_prompt(tmp_path, monkeypatch):
    from mstar.model.keys import KV_CACHE

    model = _text_only_qwen3_5(tmp_path, monkeypatch)

    layout = model.kv_layout({"offset": [], "tokens": [], "output": [], "grid": []}, 7)

    assert layout[KV_CACHE]["main"] == LabelLayout(
        spans=(Span("ids", "prefill_text", 7, 7, "text_inputs"),), growth=(("decode_loop", 1),),
    ), "a text-only checkpoint lays out a text prompt as a vision checkpoint does"


def _omni_submodule():
    return SimpleNamespace(config=SimpleNamespace(im_end_token_id=0, talker=SimpleNamespace(codec_eos_token_id=0)))


@pytest.mark.parametrize("talker_max_tokens", [2, 3, 64])
def test_qwen3_omni_talker_cap_alone_gives_the_frame_budget(talker_max_tokens):
    """talker_last_prefill streams the first frame and each decode iteration
    one more. The loop's cap ends decode, and the stop check looks only for
    codec_eos."""
    from mstar.model.qwen3_omni.qwen3_omni_model import Qwen3OmniModel
    from mstar.model.qwen3_omni.submodules import TalkerSubmodule

    cap = Qwen3OmniModel.get_loop_caps(object.__new__(Qwen3OmniModel), talker_max_output_tokens=talker_max_tokens)

    assert 1 + cap["talker_decode_loop"] == talker_max_tokens
    assert _stops_after(
        lambda *args: TalkerSubmodule.check_stop(_omni_submodule(), *args), "talker_decode_loop", "talker_decode",
        2048, {"layer0_codes": [torch.tensor([NOT_EOS])]}, max_tokens=2048,
        step_metadata={"talker_max_tokens": talker_max_tokens},
    ) == 2048, "the stop check ended decode on a frame that is not codec_eos"


def test_qwen3_omni_talker_last_prefill_stops_no_loop():
    """The last prefill's frame comes before talker_decode_loop exists, so a
    stop there would name a loop its walk doesn't have."""
    from mstar.model.qwen3_omni.submodules import TalkerSubmodule

    info = ForwardPassInfoWrapper(
        info=CurrentForwardPassInfo(
            request_id="r", graph_walk="talker_last_prefill", fwd_index=0, random_seed=0,
            max_tokens=2048, step_metadata={"talker_max_tokens": 2},
        ),
        metadata=InputMetadata(),
    )

    assert not TalkerSubmodule.check_stop(_omni_submodule(), "r", info, {"layer0_codes": [torch.tensor([NOT_EOS])]})


def _tiny_qwen3_tts_talker():
    from test_qwen3_tts_model import _code_predictor, _tiny_model_config

    from mstar.model.qwen3_tts.components.talker import Qwen3TTSTalkerModel
    from mstar.model.qwen3_tts.submodules import TalkerSubmodule

    config = _tiny_model_config()
    return TalkerSubmodule(Qwen3TTSTalkerModel(config), _code_predictor(config), config)


LONG_TEXT = "one two three four five six seven eight nine ten eleven twelve"
_QWEN3_TTS_SHAPES = {
    "custom voice": ("custom_voice", "hello big world", {"language": "English"}),
    "custom voice, streamed": ("custom_voice", "hello big world", {"non_streaming_mode": False}),
    "voice design": ("voice_design", "hello big world", {"instruct": "a calm low voice"}),
    "x-vector clone": ("base", "hello big world", {"x_vector_only_mode": True}),
    "in-context clone, text past the clip": ("base", LONG_TEXT, {"ref_text": "the reference says"}),
    "in-context clone, text short of the clip": ("base", "hi", {"ref_text": "ok"}),
    "in-context clone, not streamed": ("base", "hello big world", {"ref_text": "ok", "non_streaming_mode": True}),
}


@pytest.mark.parametrize(("variant", "text", "kwargs"), _QWEN3_TTS_SHAPES.values(), ids=_QWEN3_TTS_SHAPES)
def test_qwen3_tts_lays_out_the_rows_its_prefill_builds(variant, text, kwargs):
    from test_qwen3_tts_model import _variant_model

    from mstar.model.qwen3_tts.config import LANGUAGE_ID_KEY, PROMPT_LAYOUT_KEY, SPEAKER_ID_KEY, TALKER_KV

    model = _variant_model(variant)
    clone = variant == "base"
    tensors = {"audio_inputs": [torch.zeros(24000 + 1)]} if clone else None

    output = model.process_prompt(
        text, ["audio", "text"] if clone else ["text"], ["audio"], tensors=tensors, **kwargs,
    )

    layout, metadata = output.metadata["state_layout"], output.metadata
    [span] = layout[TALKER_KV]["main"].spans
    assert span.walk == ("talker_prefill_clone" if clone else "talker_prefill")
    frames = metadata[PROMPT_LAYOUT_KEY][4]
    prefill, _ = _tiny_qwen3_tts_talker()._build_prefill(
        torch.zeros_like(output.new_input_tensors["text_inputs"][0]), metadata[PROMPT_LAYOUT_KEY],
        speaker_id=40 if metadata[SPEAKER_ID_KEY] >= 0 else -1,
        language_id=41 if metadata[LANGUAGE_ID_KEY] >= 0 else -1,
        speaker_embed=torch.randn(16) if clone else None,
        ref_codes=torch.randint(0, 32, (frames, 4)) if frames else None,
    )
    assert span.length == prefill.shape[0], "the layout and the prefill disagree on its rows"


def _vjepa2(predictor_kind: str = "ac", extrinsics: bool = False):
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    model = VJepa2Model("unused", skip_weight_loading=True, predictor_kind=predictor_kind)
    if extrinsics:
        model.config.ac_predictor.use_extrinsics = True
    return model


@pytest.mark.parametrize("kind", ["masked", "ac"])
def test_vjepa2_s_plan_is_the_routed_walk_and_needs_the_video(kind):
    from mstar.graph.base import TensorPointerInfo
    from mstar.model.vjepa2.vjepa2_model import VJepa2Model

    m = _vjepa2(kind)
    frames = {"video_frames": [TensorPointerInfo(
        dims=[1], dtype="float32", nbytes=0, address=0, stride=[], uuid=0, source_session_id="", source_entity="",
    )]}
    [step] = m.walk_plan("default", ["video"], ["video"], frames, {"rollout_horizon": 4})
    assert step.walk == VJepa2Model.PREFILL_VIDEO_ROLLOUT
    [step] = m.walk_plan("default", ["video"], ["video"], frames, {})
    assert step.walk == VJepa2Model.PREFILL_VIDEO and step.step_metadata == {"video_shape": (1,)} and not step.bind
    # every walk starts at the encoder: without frames the request could never finish
    with pytest.raises(ValueError, match="video_frames"):
        m.walk_plan("default", ["video"], ["video"], {}, {})


@pytest.mark.parametrize("horizon", [2, 5, 16])
def test_vjepa2_s_cap_alone_ends_the_rollout_at_its_horizon(horizon):
    """No stop check ends the rollout, so its cap is every frame a request gets
    (past the loop's max_iters the conductor refuses it). Each iteration reads the
    next action, so a trajectory shorter than the cap is refused before the loop
    could read past it."""
    model = _vjepa2()
    cap = model.get_loop_caps(rollout_horizon=horizon)[model.ROLLOUT_LOOP_NAME]
    assert cap == horizon
    trajectory = torch.zeros(cap, 7)
    model.process_prompt(None, [], ["video"], {}, rollout_horizon=horizon, actions=trajectory, states=trajectory)
    with pytest.raises(ValueError, match="trajectory length"):
        short = trajectory[:-1]
        model.process_prompt(None, [], ["video"], {}, rollout_horizon=horizon, actions=short, states=short)


@pytest.mark.parametrize("extrinsics", [False, True])
def test_vjepa2_lays_out_a_frame_per_rollout_iteration(extrinsics):
    from mstar.model.vjepa2.config import KV_CACHE
    from mstar.model.vjepa2.submodules import VJepa2ACRolloutPredictorSubmodule

    model = _vjepa2(extrinsics=extrinsics)
    kwargs = {"actions": [[0.1] * 7] * 5, "states": [[0.2] * 7] * 5}
    if extrinsics:
        kwargs["extrinsics"] = [[0.3] * 6] * 5

    rollout = model.process_prompt(None, ["video"], ["video"], rollout_horizon=5, **kwargs).metadata["state_layout"]
    once = model.process_prompt(None, ["video"], ["video"], **kwargs).metadata["state_layout"]

    step = VJepa2ACRolloutPredictorSubmodule(None, model.config).prepare_inputs(
        "prefill_video_rollout", SimpleNamespace(dynamic_loop_iter_counts={"rollout_loop": 0}), {
            "encoder_hidden": [torch.zeros(1, model.config.grid_size ** 2, model.config.hidden_size)],
            **{name: [torch.tensor(value)] for name, value in kwargs.items()},
        },
    )
    assert rollout[KV_CACHE]["main"].growth == (("rollout_loop", step.input_seq_len),)
    assert once[KV_CACHE]["main"] == Layout(), "a walk that never runs the rollout is laid out"
    assert _vjepa2("masked").process_prompt(None, ["video"], ["video"]).metadata["state_layout"] == {}



def _token_decoder(name: str):
    """A token decoder model (one whose LLM node is a ``TokenStepNode``) whose
    ``get_loop_caps`` reads nothing but its config."""
    if name == "whisper":
        return _whisper()
    if name == "bagel":
        return _bagel()
    if name == "canary":
        from mstar.model.canary.canary_model import CanaryModel

        model = object.__new__(CanaryModel)
        model.config = SimpleNamespace(max_position_embeddings=1024)
        return model
    if name == "glm52":
        from mstar.model.glm52.glm52_model import Glm52Model

        return Glm52Model(model_path_hf="", tokenizer_mode="byte")
    if name == "cosmos3":
        from mstar.model.cosmos3.cosmos3_model import Cosmos3Model

        return object.__new__(Cosmos3Model)
    if name == "qwen3_asr":
        from mstar.model.qwen3_asr.config import Qwen3ASRModelConfig
        from mstar.model.qwen3_asr.qwen3_asr_model import Qwen3ASRModel

        model = object.__new__(Qwen3ASRModel)
        model.config = Qwen3ASRModelConfig()
        return model
    from mstar.model.canary_qwen.canary_qwen_model import CanaryQwenModel
    from mstar.model.command_a_plus.command_a_plus_model import CommandAPlusModel
    from mstar.model.higgs_audio.higgs_audio_model import HiggsAudioModel
    from mstar.model.orpheus.orpheus_model import OrpheusModel
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel

    classes = {"canary_qwen": CanaryQwenModel, "command_a_plus": CommandAPlusModel, "higgs": HiggsAudioModel,
               "orpheus": OrpheusModel, "qwen3_5": Qwen3_5DenseModel}
    return _bare(classes[name])


@pytest.mark.parametrize(
    "name",
    [
        "bagel", "canary", "canary_qwen", "command_a_plus", "cosmos3", "glm52", "higgs", "orpheus", "qwen3_5",
        "qwen3_asr", "whisper",
    ],
)
@pytest.mark.parametrize("max_tokens", [2, 64])
def test_a_token_decoder_replies_with_max_tokens_tokens(name, max_tokens):
    """The prefill samples the first token and the decode loop's cap runs the
    rest: the stop check counts no budget of its own, so the cap alone must
    leave max_tokens tokens (a budget of 1 ends at the prefill)."""
    assert 1 + _token_decoder(name).get_loop_caps(max_output_tokens=max_tokens)["decode_loop"] == max_tokens


def _whisper():
    from mstar.model.components.audio_features import LogMelSpectrogram
    from mstar.model.whisper.config import WhisperModelConfig
    from mstar.model.whisper.whisper_model import WhisperModel

    model = object.__new__(WhisperModel)
    model.config = WhisperModelConfig(lang_to_id={"<|en|>": 50259}, task_to_id={"transcribe": 50360})
    model.sampling_defaults = {}
    model.log_mel = LogMelSpectrogram(
        num_mel_bins=model.config.num_mel_bins, sampling_rate=model.config.sampling_rate,
        n_fft=model.config.n_fft, hop_length=model.config.hop_length, chunk_length=model.config.chunk_length,
    )
    return model


@pytest.mark.parametrize("language", ["en", None], ids=["forced", "detected"])
@pytest.mark.parametrize("seconds", [1.0, 29.0, 45.0])
def test_whisper_lays_out_the_forced_prompt_and_the_encoders_whole_window(seconds, language):
    from mstar.model.whisper.config import (
        CONTEXT_LABEL,
        CROSS_KV_CACHE,
        DETECT_LANGUAGE_WALK,
        KV_CACHE,
        PREFILL_PROMPT_WALK,
        PREFILL_WALK,
    )

    model = _whisper()
    clip = torch.zeros(int(seconds * 16000))
    kwargs = {} if language is None else {"language": language}

    output = model.process_prompt(None, ["audio"], ["text"], tensors={"audio_inputs": [clip]}, **kwargs)

    layout, tensors = output.metadata["state_layout"], output.new_input_tensors
    prompt = len(tensors["text_inputs"][0])
    spans = [(span.walk, span.length) for span in layout[KV_CACHE]["main"].spans]
    if language is None:
        # detection commits the prompt up to <|sot|>; the prompt walk, the detected token and the tail
        assert spans == [(DETECT_LANGUAGE_WALK, prompt), (PREFILL_PROMPT_WALK, 1 + len(tensors["prompt_tail"][0]))]
    else:
        assert spans == [(PREFILL_WALK, prompt)]
    # the encoder pads every clip to its 30 s window, so the context is always this many rows
    rows = [span.length for span in layout[CROSS_KV_CACHE][CONTEXT_LABEL].spans]
    assert rows == [model.config.max_source_positions]
