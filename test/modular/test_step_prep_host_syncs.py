"""Denoise step prep reads no tensor on the host (Cosmos3, Wan 2.2, OmniVoice),
and AR decode prep copies no pageable host data to the device (Higgs Audio).

A loop-carried step counter (``step_index``) is the previous step's device output,
so an ``.item()`` on it in ``prepare_inputs`` waits for that step to finish and
stalls the speculative preparation of the next one. These loops read the step from
the engine's per-batch loop counter instead, as the DiT scaffold does, and Cosmos3
keeps its timesteps as a host list.

Each test walks a short schedule and checks, per step:

* no host read of any tensor (``item`` / ``tolist`` / ``int()`` / ...) happens
  while preparing with the loop counter set, as the engine sets it;
* for OmniVoice, the prepared inputs are the same without the loop counter, as
  callers that pass none (tests, harnesses) prepare them. Cosmos3 and Wan 2.2
  carry no step edge, so a missing counter is an error there.

No weights. The whole Wan 2.2 and Cosmos3 steps also run under CUDA's sync-debug
mode, which needs a GPU; everything else is CPU only.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from diffusers import UniPCMultistepScheduler
from torch import nn
from torch.overrides import TorchFunctionMode

from mstar.model.components.diffusion.unipc import SOLVER_STATE
from mstar.model.cosmos3 import constants as C
from mstar.model.cosmos3.config import Cosmos3Config
from mstar.model.cosmos3.constants import PROMPT_LENGTHS
from mstar.model.cosmos3.submodules import (
    ACTION_GEN_LOOP,
    ACTION_VIDEO_GEN_LOOP,
    IMAGE_GEN_LOOP,
    SESSION_TAIL,
    VIDEO_GEN_AR_LOOP,
    VIDEO_SOUND_GEN_LOOP,
    WINDOW_COND,
    Cosmos3DiTSubmodule,
)
from mstar.model.cosmos3.tests.stubs import bind_progress
from mstar.model.omnivoice.config import OmniVoiceConfig
from mstar.model.omnivoice.submodules import UNMASK_LOOP_NAME, OmniVoiceBackboneSubmodule
from mstar.model.submodule_base import NodeInputs
from mstar.model.wan22.config import Wan22Config
from mstar.model.wan22.submodules import DENOISE_LOOP_NAME, Wan22DitSubmodule

_T = torch.Tensor
_HOST_READS = {_T.item, _T.tolist, _T.cpu, _T.numpy, _T.__int__, _T.__float__, _T.__bool__, _T.__index__}


class _HostReads(TorchFunctionMode):
    """Records every host read of a tensor's values made inside the block."""

    def __init__(self):
        super().__init__()
        self.reads: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in _HOST_READS:
            self.reads.append(func.__name__)
        return func(*args, **(kwargs or {}))


def _fwd(rid, walk, step_metadata=None, loop=None, k=None):
    """A forward-pass info as the engine hands it to prepare_inputs: with the
    loop counter (``loop``/``k``), or without one (a direct caller)."""
    return SimpleNamespace(
        request_id=rid, rid_handle=rid, random_seed=7, graph_walk=walk,
        step_metadata=step_metadata or {},
        dynamic_loop_iter_counts={loop: k} if loop is not None else {},
    )


def _assert_same(got: NodeInputs | None, want: NodeInputs | None):
    if want is None:
        assert got is None
        return
    assert got is not None
    assert got.tensor_inputs.keys() == want.tensor_inputs.keys()
    for key, value in want.tensor_inputs.items():
        assert got.tensor_inputs[key].dtype == value.dtype, key
        assert torch.equal(got.tensor_inputs[key], value), key
    assert got.input_seq_len == want.input_seq_len
    assert got.resource_step_info == want.resource_step_info
    assert got.kwargs.keys() == want.kwargs.keys()
    for key, value in want.kwargs.items():
        assert _same(got.kwargs[key], value), key


def _same(a, b) -> bool:
    """Equal, comparing tensors (and dataclasses holding them, such as
    OmniVoice's ``CanvasItem``) by value."""
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if dataclasses.is_dataclass(a):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    return a == b


def _check_schedule(prepare, walk_fwd, edge_inputs, loop, steps):
    """Prepare steps 1..steps-1 with and without the loop counter; the counter
    path reads nothing and matches the edge path."""
    for k in range(1, steps):
        with _HostReads() as counter_path:
            got = prepare(walk_fwd(loop, k), edge_inputs(k))
        assert counter_path.reads == [], f"step {k}: host reads {counter_path.reads}"
        _assert_same(got, prepare(walk_fwd(None, None), edge_inputs(k)))


# ---------------------------------------------------------------- Wan 2.2

def _wan22_loop_inputs(shape, k):
    return {
        "text_embeds_pos": [torch.zeros(1, 8, 16)],
        "text_embeds_neg": [torch.zeros(1, 8, 16)],
        "latents": [torch.full(shape, float(k))],
        "unipc_model_outputs": [torch.zeros((2, *shape))],
        "unipc_last_sample": [torch.zeros(shape)],
    }


_WAN22_META = {"num_inference_steps": 3, "guidance_scale": 5.0, "height": 32, "width": 32, "num_frames": 5}


def _wan22_sub(transformer=None, **config) -> Wan22DitSubmodule:
    sub = Wan22DitSubmodule(transformer=transformer, config=Wan22Config(**config))
    sub.get_device = lambda: torch.device("cpu")
    return sub


def test_wan22_step_prep_reads_no_tensor():
    sub = _wan22_sub()
    shape = (1, 4, 2, 2, 2)
    steps = _WAN22_META["num_inference_steps"]

    def prepare(k):
        info = _fwd("r", "video_gen", _WAN22_META, DENOISE_LOOP_NAME, k)
        return sub.prepare_inputs("video_gen", info, _wan22_loop_inputs(shape, k))

    for k in range(1, steps):
        with _HostReads() as host:
            got = prepare(k)
        assert host.reads == [], f"step {k}: host reads {host.reads}"
        assert got.tensor_inputs.keys() == {*_wan22_loop_inputs(shape, k), "timestep"}
        assert torch.equal(got.tensor_inputs["latents"], torch.full(shape, float(k)))


def test_wan22_step_prep_fails_without_the_loop_counter():
    sub = _wan22_sub()
    info = _fwd("r", "video_gen", _WAN22_META)
    with pytest.raises(KeyError, match=DENOISE_LOOP_NAME):
        sub.prepare_inputs("video_gen", info, _wan22_loop_inputs((1, 4, 2, 2, 2), 1))


class _WanStubTransformer(nn.Module):
    """The Wan DiT's call signature and output on device ops alone, so the only
    host syncs a step can take are the submodule's and the solver's."""

    dtype = torch.bfloat16

    def forward(self, hidden_states, timestep, encoder_hidden_states):
        return hidden_states * (timestep[:, None, :, None, None] * 1e-3 + encoder_hidden_states.mean())


def _wan22_steps(sub, walk, steps, latents, image_latent):
    """A whole schedule as the engine drives it, prepare through forward, the step
    from the loop counter and the solver state over the loop-back edges."""
    device = latents.device
    sub.get_device = lambda: device
    ring, last = torch.zeros((2, *latents.shape), device=device), torch.zeros_like(latents)
    inputs = {
        "text_embeds_pos": [torch.full((1, 8, 16), 1.0, device=device, dtype=torch.bfloat16)],
        "text_embeds_neg": [torch.full((1, 8, 16), 0.5, device=device, dtype=torch.bfloat16)],
    }
    if image_latent is not None:
        inputs["image_latent"] = [image_latent]
    meta = {**_WAN22_META, "num_inference_steps": steps, "num_frames": 9}
    for k in range(steps):
        info = _fwd("r", walk, meta, DENOISE_LOOP_NAME, k)
        carried = {"latents": [latents], "unipc_model_outputs": [ring], "unipc_last_sample": [last]}
        if k == 0:
            # the seeds are the caller's here, so a device sample is in play from step 0
            sub.initial_loop_back = lambda *a, l=latents, r=ring, s=last: {
                "latents": l, "unipc_model_outputs": r, "unipc_last_sample": s,
            }
        prepared = sub.prepare_inputs(walk, info, {**inputs, **carried})
        engine_inputs = SimpleNamespace(request_ids=["r"], per_request_info={"r": info})
        out = sub.forward(walk, engine_inputs=engine_inputs, **sub.preprocess(walk, engine_inputs, [prepared]))
        latents, ring, last = out["latents"][0], out["unipc_model_outputs"][0], out["unipc_last_sample"][0]
    return latents


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the host sync is a CUDA stream sync")
@pytest.mark.parametrize("walk", ["video_gen", "video_gen_i2v"])
def test_wan22_forward_takes_no_host_sync(walk):
    """A step that waits on the GPU keeps the worker from queueing it behind the one
    still running. Sync-debug mode raises on one: a host read of a device tensor, a
    blocking copy from pageable memory, or ``linalg.solve``'s check of its info.
    Four steps cover the predictor alone, both corrector orders and the last step."""
    sub = _wan22_sub(_WanStubTransformer(), in_channels=4, compile_dit=False)
    gen = torch.Generator().manual_seed(0)
    shape = (1, 4, 3, 2, 2)
    latents = torch.randn(shape, generator=gen)
    image_latent = torch.randn(shape, generator=gen) if walk == sub._I2V_WALK else None
    want = _wan22_steps(sub, walk, 4, latents, image_latent)

    latents = latents.cuda()
    image_latent = None if image_latent is None else image_latent.cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = _wan22_steps(sub, walk, 4, latents, image_latent)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    # the tables staged without a sync are the host's: the run lands where the host's does
    assert torch.allclose(got.cpu(), want, atol=1e-2), (got.cpu() - want).abs().max()


# ---------------------------------------------------------------- OmniVoice

def _omnivoice():
    cfg = OmniVoiceConfig()
    sub = OmniVoiceBackboneSubmodule(backbone=None, config=cfg)
    sub.get_device = lambda: torch.device("cpu")
    return sub, cfg


def _omnivoice_meta(steps, target_len=6):
    return {
        "target_len": target_len, "num_step": steps, "t_shift": 0.1, "guidance_scale": 2.0, "class_temperature": 0.0,
        "layer_penalty_factor": 5.0, "position_temperature": 5.0,
    }


def _omnivoice_inputs(cfg, k, target_len=6, clone=False):
    c = cfg.num_audio_codebook
    gen = torch.Generator().manual_seed(k)
    tokens = torch.randint(0, cfg.audio_mask_id + 1, (c, target_len), generator=gen)
    inputs = {
        "prefix_ids": [torch.arange(c * 5).view(c, 5)],
        "prefix_audio_mask": [torch.zeros(5, dtype=torch.bool)],
        "audio_tokens": [tokens],
        "step_index": [torch.tensor([k], dtype=torch.int64)],
    }
    if clone:
        inputs["ref_audio_tokens"] = [torch.arange(c * 3).view(c, 3)]
    return inputs


@pytest.mark.parametrize("clone", [False, True])
def test_omnivoice_step_prep_reads_no_tensor(clone):
    sub, cfg = _omnivoice()
    steps = 4

    def fwd(loop, k):
        return _fwd("r", "speech_gen", _omnivoice_meta(steps), loop, k)

    def prepare(fwd_info, inp):
        return sub.prepare_inputs("speech_gen", fwd_info, inp)

    _check_schedule(prepare, fwd, lambda k: _omnivoice_inputs(cfg, k, clone=clone), UNMASK_LOOP_NAME, steps)


def test_omnivoice_first_step_prep_reads_no_tensor():
    # iteration 0 builds the all-MASK canvas on the device from the target
    # length process_prompt settled, carried as step metadata, so nothing is
    # read on the host
    from mstar.model.omnivoice.omnivoice_model import OmniVoiceModel

    sub, cfg = _omnivoice()
    model = OmniVoiceModel.__new__(OmniVoiceModel)
    model.config = cfg
    from test_ingest_unpersist import plan_step

    signals = {"prefix_ids": [None]}
    plan = model.walk_plan("default", ["text"], ["audio"], signals, {"target_len": 6})
    first = plan_step(model, plan, 0, signals)
    assert {edge.name for edge in first.inputs} == {"prefix_ids", "prefix_audio_mask", "audio_tokens", "step_index"}
    inputs = _omnivoice_inputs(cfg, 0)
    del inputs["audio_tokens"], inputs["step_index"]
    with _HostReads() as reads:
        ni = sub.prepare_inputs("speech_gen", _fwd("r", "speech_gen", first.step_metadata), inputs)
    assert reads.reads == [], reads.reads
    assert ni.tensor_inputs["audio_tokens"].shape == (cfg.num_audio_codebook, 6)
    assert (ni.tensor_inputs["audio_tokens"] == cfg.audio_mask_id).all()
    assert ni.input_seq_len == 5 + 2 * 6


def test_omnivoice_unmask_step_reads_no_tensor():
    """The unmask step's forward takes the iteration prepare_inputs read off
    the loop counter: same canvas as reading the step edge, and no host read."""
    from mstar.model.omnivoice.components.unmask import build_reveal_schedule

    sub, cfg = _omnivoice()
    steps, target_len = 4, 6
    meta = _omnivoice_meta(steps)
    # memoized per request shape; its one tolist() is of a CPU ramp it builds, not a sync
    build_reveal_schedule(
        target_len=target_len, num_codebook=cfg.num_audio_codebook, num_step=steps, t_shift=meta["t_shift"],
    )
    for k in range(steps):
        inputs = _omnivoice_inputs(cfg, k, target_len)
        inputs["audio_tokens"] = [torch.full((cfg.num_audio_codebook, target_len), cfg.audio_mask_id)]
        logits = torch.randn(1, cfg.num_audio_codebook, 2 * target_len, cfg.audio_vocab_size,
                             generator=torch.Generator().manual_seed(100 + k))
        sub._logits = lambda _inputs, _canvas, logits=logits: logits
        results = {}
        for name, info in (
            ("counter", _fwd("r", "speech_gen", _omnivoice_meta(steps), UNMASK_LOOP_NAME, k)),
            ("edge", _fwd("r", "speech_gen", _omnivoice_meta(steps))),
        ):
            node_inputs = sub.prepare_inputs("speech_gen", info, inputs)
            engine_inputs = SimpleNamespace(request_ids=["r"], per_request_info={"r": info})
            with _HostReads() as reads:
                pre = sub.preprocess("speech_gen", engine_inputs, [node_inputs])
                outputs = sub.forward_batched("speech_gen", engine_inputs, **pre)["r"]
            results[name] = outputs
            assert reads.reads == [], f"step {k} ({name}): host reads {reads.reads}"
        assert torch.equal(results["counter"]["audio_tokens"][0], results["edge"]["audio_tokens"][0])
        assert torch.equal(results["counter"]["step_index"][0], results["edge"]["step_index"][0])


# ---------------------------------------------------------------- Cosmos3

def _cosmos3(monkeypatch=None, capture=False):
    if capture:
        monkeypatch.setenv("COSMOS3_GEN_CAPTURE_RES", "64x64")
        monkeypatch.setenv("COSMOS3_GEN_CAPTURE_VIDEO", "64x64x9")
        monkeypatch.setenv("COSMOS3_DISABLE_PREFILL_ACCELERATOR_GRAPH", "1")
        monkeypatch.delenv("COSMOS3_DISABLE_ACCELERATOR_GRAPH", raising=False)
    from mstar.model.cosmos3.tests.test_rotary_table import stand_in_rotary

    config = Cosmos3Config(compile_denoise=False)
    transformer = SimpleNamespace(
        proj_in=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32)),
        comm_group=SimpleNamespace(world_size=1),
        _rotary=stand_in_rotary(config),
        action_dim=4,
    )
    sub = Cosmos3DiTSubmodule(
        transformer=transformer, config=config, scheduler=UniPCMultistepScheduler(),
    )
    sub.get_device = lambda: torch.device("cpu")
    bind_progress(sub, "r", "r0", "r1")
    if capture:
        configs = sub.get_accelerator_graph_configs("cpu")
        assert {config.capture_graph_walk for config in configs} == {
            C.IMAGE_GEN_WALK, C.VIDEO_GEN_WALK,
        }
    return sub


# a 64x64 request with one latent frame (4 tokens), as its walk plan's step metadata gives it
_COSMOS3_MD = {"height": 64, "width": 64, "num_inference_steps": 8, "flow_shift": 3.0, PROMPT_LENGTHS: (7, 9)}
# a policy request over three latent frames, the first its clean observation
_POLICY = {"action_mode": "policy", "action_chunk_size": 8, "raw_action_dim": 2, "num_frames": 9}

# walk, its loop, the latent edges it carries, and the step metadata it reads beyond _COSMOS3_MD
_COSMOS3_WALKS = [
    (C.IMAGE_GEN_WALK, IMAGE_GEN_LOOP, ("latents",), {"guidance_interval": (400.0, 1000.0)}),
    (C.VIDEO_GEN_WALK, "video_gen_loop", ("latents",), {"guidance_interval": None}),
    (C.VIDEO_SOUND_GEN_WALK, VIDEO_SOUND_GEN_LOOP, ("latents", "sound_latents"), {"generate_sound": True}),
    (C.ACTION_GEN_WALK, ACTION_GEN_LOOP, ("latents", "action_latents"), _POLICY),
    (C.ACTION_VIDEO_GEN_WALK, ACTION_VIDEO_GEN_LOOP, ("latents", "action_latents"),
     {**_POLICY, "action_mode": "forward_dynamics"}),
]


@pytest.mark.parametrize("walk,loop,edges,extra", _COSMOS3_WALKS)
@pytest.mark.parametrize("cfg", [True, False])
def test_cosmos3_step_prep_reads_no_tensor(walk, loop, edges, extra, cfg):
    """Every step rebuilds the request's settings from its step metadata, so that build reads nothing either once the
    first step has filled the memo."""
    sub = _cosmos3()
    steps = 8
    ch = sub.config.latent_channel
    md = {**_COSMOS3_MD, **extra, "guidance_scale": 6.0 if cfg else 1.0}
    st = sub._settings(md, 0, {}, torch.device("cpu"))
    # the interval splits the default schedule, so cfg_active changes mid-loop
    if walk == C.IMAGE_GEN_WALK and cfg:
        t = st["scheduler"].timesteps
        assert (t < 400).any() and (t >= 400).any()

    def inputs(k):
        out = {name: [torch.full((1, ch, 1, 4, 4), float(k))] for name in edges}
        out.update({name: [torch.zeros(1)] for name in SOLVER_STATE})
        return out

    for k in range(1, steps):
        with _HostReads() as host:
            got = sub.prepare_inputs(walk, _fwd("r", walk, md, loop, k), inputs(k))
        assert host.reads == [], f"step {k}: host reads {host.reads}"
        assert got.tensor_inputs.keys() >= {*edges, *SOLVER_STATE}
        assert torch.equal(got.tensor_inputs["latents"], inputs(k)["latents"][0])
    with pytest.raises(KeyError, match=loop):
        sub.prepare_inputs(walk, _fwd("r", walk, md), inputs(1))


def test_cosmos3_windowed_captured_step_prep_reads_no_tensor(monkeypatch):
    """A chained windowed request on a captured shape: the global loop counter
    maps to the within-window step and the staged graph inputs match. A window's
    first step draws its noise and keeps the generator's state, which is on the
    host, for the next window: that read alone."""
    sub = _cosmos3(monkeypatch, capture=True)
    ch = sub.config.latent_channel
    md = {
        **_COSMOS3_MD, "num_inference_steps": 3, "guidance_scale": 6.0, "window_mode": "chained",
        "total_latent_units": 7, "window_latent_units": 3, "overlap_latent_units": 1,
    }
    window = (1, ch, 3, 4, 4)
    inputs = {
        "latents": [torch.zeros(window)], WINDOW_COND: [torch.zeros(window)], SESSION_TAIL: [torch.zeros(0)],
        **{name: [torch.zeros(1)] for name in SOLVER_STATE},
    }

    def prepare(k):
        return sub.prepare_inputs(C.VIDEO_GEN_AR_WALK, _fwd("r", C.VIDEO_GEN_AR_WALK, md, VIDEO_GEN_AR_LOOP, k), inputs)

    for k in range(9):  # the memo is filled on each window's first use
        prepare(k)
    for k in range(1, 9):
        with _HostReads() as host:
            got = prepare(k)
        assert host.reads == ([] if k % 3 else ["numpy"]), f"step {k}: host reads {host.reads}"
        assert got is not None
    ni = prepare(4)
    assert ni.resource_step_info.capture_key == (window, "cfg")
    st = ni.kwargs["settings"]
    assert torch.equal(ni.tensor_inputs["vision_timesteps"],
                       st["scheduler"].timesteps[1].to(torch.float32).expand(12))


class _CosmosStubTransformer:
    """The generation tower's steps on device ops alone, so the only host syncs a
    step can take are the submodule's and the solver's."""

    proj_in = SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
    action_dim = 4

    def __init__(self, config):
        from mstar.model.cosmos3.tests.test_rotary_table import stand_in_rotary

        self._rotary = stand_in_rotary(config)

    @staticmethod
    def _branches(latents, vision_timesteps, band):
        cond = latents * (vision_timesteps.float().mean() * 1e-3)
        return (cond, cond * 0.5) if band is None else ((cond, band * 0.1), (cond * 0.5, band * 0.05))

    def denoise_step_batched_cfg(self, latents, ts, *args, sound_latents=None, action_latents=None, **kwargs):
        return self._branches(latents, ts, sound_latents if sound_latents is not None else action_latents)

    def denoise_step_row(self, static, latents, vision_timesteps, *args, **kwargs):
        return {"latents": latents, "vision_timesteps": vision_timesteps, **kwargs}

    def denoise_step_batched(self, reqs):
        return [self._branches(r["latents"], r["vision_timesteps"], r.get("sound_latents")) for r in reqs]

    def denoise_step_action_batched(self, reqs, with_cfg):
        return [self._branches(r["latents"], r["vision_timesteps"], r["action_latents"]) for r in reqs]


_EDGE_SCHEDULER = {
    "num_train_timesteps": 1000, "solver_order": 2, "prediction_type": "flow_prediction", "predict_x0": True,
    "solver_type": "bh2", "lower_order_final": True, "use_flow_sigmas": True, "use_karras_sigmas": True,
    "flow_shift": 1.0, "final_sigmas_type": "zero", "timestep_spacing": "linspace", "sigma_min": 0.147,
    "sigma_max": 200.0,
}

_COSMOS3_STEP_WALKS = [
    (C.VIDEO_GEN_WALK, "video_gen_loop", None, {}),
    (C.VIDEO_SOUND_GEN_WALK, VIDEO_SOUND_GEN_LOOP, "sound_latents", {"generate_sound": True}),
    (C.ACTION_GEN_WALK, ACTION_GEN_LOOP, "action_latents", _POLICY),
]


def _cosmos3_stepper(walk, loop, band, extra, rows, steps, device, wrap=lambda sampler: sampler):
    """A generator of whole engine passes over a fresh DiT, prepare through forward,
    yielding ``(k, {rid: edges})`` after each. ``wrap`` wraps each request's own
    sampler, which the memo would otherwise share between requests of one schedule."""
    sub = _cosmos3()
    sub._scheduler_template = UniPCMultistepScheduler.from_config(_EDGE_SCHEDULER)
    sub.transformer = _CosmosStubTransformer(sub.config)
    sub.get_device = lambda: device
    rids = [f"r{i}" for i in range(rows)]
    samplers = {}
    settings = sub._settings

    def own_sampler(md, step_index, inputs, device):
        st = settings(md, step_index, inputs, device)
        if md["row"] not in samplers:
            samplers[md["row"]] = wrap(st["scheduler"])
        st["scheduler"] = samplers[md["row"]]
        return st

    sub._settings = own_sampler
    md = {**_COSMOS3_MD, **extra, "num_inference_steps": steps, "flow_shift": 12.0, "guidance_scale": 6.0}
    fwds = {rid: _fwd(rid, walk, {**md, "row": rid}, loop, 0) for rid in rids}
    for rid in rids:
        fwds[rid].random_seed = int(rid[1:]) + 7
    carried = {rid: {} for rid in rids}
    edges = ("latents", *((band,) if band else ()), *SOLVER_STATE)
    for k in range(steps):
        prepared = []
        for rid in rids:
            fwds[rid].dynamic_loop_iter_counts[loop] = k
            prepared.append(sub.prepare_inputs(walk, fwds[rid], carried[rid]))
        engine_inputs = SimpleNamespace(
            request_ids=rids, per_request_info=fwds, per_request_states=None, resources={},
            step=None, captured=False,
        )
        stacked = sub.preprocess(walk, engine_inputs, prepared)
        out = sub.forward_batched(walk, engine_inputs, **stacked) if rows > 1 else {
            rids[0]: sub.forward(walk, engine_inputs, **stacked)
        }
        carried = {rid: {name: out[rid][name] for name in edges} for rid in rids}
        yield k, carried


class _Lockstep:
    """A request's sampler, with diffusers' stateful scheduler taking every step
    beside it from the same inputs. All the reference remembers has to come back
    over the loop-back edges for the two to agree."""

    def __init__(self, sampler, steps):
        self.sampler = sampler
        self.reference = UniPCMultistepScheduler.from_config(_EDGE_SCHEDULER, flow_shift=12.0)
        self.reference.set_timesteps(steps, device="cpu")
        self.steps = 0

    def __getattr__(self, name):
        return getattr(self.sampler, name)

    def step(self, model_output, sample, step_index, solver, noise=None):
        got = self.sampler.step(model_output, sample, step_index, solver, noise)
        want = self.reference.step(model_output, self.reference.timesteps[step_index], sample, return_dict=False)[0]
        assert torch.equal(got[0], want), f"step {step_index}"
        self.steps += 1
        return got


@pytest.mark.parametrize("rows", [1, 2], ids=["single", "batched"])
@pytest.mark.parametrize("walk,loop,band,extra", _COSMOS3_STEP_WALKS, ids=["video", "sound", "action"])
def test_cosmos3_step_is_the_reference_scheduler(walk, loop, band, extra, rows):
    """Every path's whole schedule, one row or a batch, in lockstep with diffusers."""
    samplers = []

    def lockstep(sampler):
        samplers.append(_Lockstep(sampler, 6))
        return samplers[-1]

    for _ in _cosmos3_stepper(walk, loop, band, extra, rows, 6, torch.device("cpu"), wrap=lockstep):
        pass
    assert [sampler.steps for sampler in samplers] == [6] * rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the host sync is a CUDA stream sync")
@pytest.mark.parametrize("rows", [1, 2], ids=["single", "batched"])
@pytest.mark.parametrize("walk,loop,band,extra", _COSMOS3_STEP_WALKS, ids=["video", "sound", "action"])
def test_cosmos3_step_takes_no_host_sync(walk, loop, band, extra, rows):
    """A schedule of the eager denoise step as the engine drives it, under sync-debug
    mode from the step after the seeds. Four steps cover the predictor alone, both
    corrector orders and the last step; sound and action step the packed state."""
    device = torch.device("cuda")
    passes = _cosmos3_stepper(walk, loop, band, extra, rows, 4, device)
    next(passes)  # the seeds are host work
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        *_, (_, last) = passes
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert all(torch.isfinite(row["latents"][0]).all() for row in last.values())


def test_cosmos3_cfg_active_uses_host_timesteps():
    """The guidance-interval test reads the host copy, with the same values
    ``.item()`` gave, and builds no new host read per call."""
    sub = _cosmos3()
    sched = sub._new_scheduler(8, "cpu", flow_shift=3.0)
    st = {"uncond": {}, "guidance_interval": (400.0, 1000.0), "scheduler": sched}
    for k in range(8):
        with _HostReads() as reads:
            active = sub._cfg_active(st, k)
        assert reads.reads == []
        want = 400.0 <= float(sched.timesteps[k].item()) <= 1000.0
        assert active == want


# ---------------------------------------------------------------- Higgs Audio


class _PageableH2D(TorchFunctionMode):
    """Records every copy of host data to another device that isn't a non-blocking
    one (from pinned memory): each waits for the stream's queued work."""

    def __init__(self):
        super().__init__()
        self.copies: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        device = kwargs.get("device")
        if func in (torch.tensor, torch.as_tensor) and device is not None and torch.device(device).type != "cpu":
            self.copies.append(func.__name__)
        if func is _T.to and args[0].device.type == "cpu" and not kwargs.get("non_blocking"):
            target = next((a for a in (*args[1:], device) if isinstance(a, (str, torch.device))), None)
            if target is not None and torch.device(target).type != "cpu":
                self.copies.append("to")
        return func(*args, **kwargs)


def test_higgs_loopback_decode_prep_copies_no_pageable_index(monkeypatch):
    """A device loop-back decode step whose rows include one fresh off its prefill splices that
    row's token in (every request's first decode step takes this path), and its prep makes no
    pageable host-to-device copy of its own. The meta device stands in for the accelerator."""
    from mstar.engine.state import Sampler
    from mstar.engine.state.calls import SamplerHandle
    from mstar.model.higgs_audio.config import HiggsAudioModelConfig
    from mstar.model.higgs_audio.submodules import HiggsAudioLLMSubmodule
    from mstar.model.keys import SAMPLER
    from mstar.model.submodule_base import ARNodeInputs

    class _Sampler:
        def loopback_tokens(self, rids):
            return torch.zeros(len(rids), dtype=torch.long, device="meta")

    sub = HiggsAudioLLMSubmodule(None, HiggsAudioModelConfig())
    sub.sampler = SamplerHandle(Sampler(SAMPLER, nodes={"LLM"}, vocab_size=8), _Sampler())
    sub.sampler.begin_step(SimpleNamespace(ctx=SimpleNamespace(padded_request_ids=["fresh", "looped"])))
    engine_inputs = SimpleNamespace(request_ids=["fresh", "looped"])
    inputs = [
        ARNodeInputs(input_ids=torch.zeros(1, dtype=torch.long, device="meta"), input_seq_len=1),
        ARNodeInputs(input_seq_len=1),
    ]
    with _PageableH2D() as h2d_copies:
        out = sub.preprocess("decode", engine_inputs, inputs)
    assert h2d_copies.copies == []
    assert out["input_ids"].shape == (2,)


def test_kokoro_chunk_prep_reads_no_tensor():
    """A request's chunk lengths ride its step metadata, so selecting its chunk reads nothing on the host."""
    from mstar.model.kokoro.config import CHUNK_LENGTHS, CHUNK_LOOP, PHONEME_IDS, REF_STYLE, SPEED
    from mstar.model.kokoro.submodules import KokoroSynthSubmodule

    sub = KokoroSynthSubmodule(torch.nn.Linear(1, 1), None)
    inputs = {
        PHONEME_IDS: [torch.zeros(2, 5, dtype=torch.long)], REF_STYLE: [torch.zeros(2, 16)], SPEED: [torch.ones(1)],
    }
    for k, length in enumerate((5, 3)):
        with _HostReads() as prep:
            row = sub.prepare_inputs("synth", _fwd(1, "synth", {CHUNK_LENGTHS: [5, 3]}, CHUNK_LOOP, k), inputs)
        assert prep.reads == [], f"chunk {k}: host reads {prep.reads}"
        assert row.input_seq_len == length and row.tensor_inputs["input_ids"].shape == (length,)
    assert sub.prepare_inputs("synth", _fwd(1, "synth", {CHUNK_LENGTHS: [5, 3]}, CHUNK_LOOP, 2), inputs) is None


def test_higgs_encoder_prep_reads_no_tensor():
    """The audio encoder's per-chunk embedding counts come from the clip's
    ``MEDIA_LAYOUT`` grid ``process_prompt`` filled, not off a lengths tensor."""
    from mstar.model.higgs_audio.config import HiggsAudioModelConfig
    from mstar.model.higgs_audio.submodules import HiggsAudioEncoderSubmodule
    from mstar.model.multimodal import MEDIA_LAYOUT

    config = HiggsAudioModelConfig()
    lens = [400, 400, 123]
    valid = [config.encoder_output_length(n) for n in lens]
    sub = HiggsAudioEncoderSubmodule(None, None, config)
    features = torch.zeros(len(lens), config.audio_num_mel_bins, 400)
    layout = {"grid": [lens], "output": ["audio_embeds"]}
    with _HostReads() as reads:
        row = sub.prepare_inputs("prefill_audio", _fwd("r", "prefill_audio", {MEDIA_LAYOUT: layout}), {
            "audio_features": [features],
        })
    assert reads.reads == []
    assert row.kwargs["valid_lengths"] == valid and row.input_seq_len == len(lens)


def test_qwen3_omni_audio_encoder_prep_reads_no_tensor():
    """Qwen3-Omni's audio encoder is the AuT node fed the API server's mel
    features: a clip's frames and its embedding count, the count the prompt
    holds placeholders for, come off its tensor's shape, with no host read."""
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

    from mstar.model.components.aut_encoder import AuTEncoder, AuTEncoderConfig
    from mstar.model.qwen3_omni.config import AUDIO_TOKENS
    from mstar.model.qwen3_omni.submodules import AudioEncoderSubmodule

    config = AuTEncoderConfig(d_model=16, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=32,
                              downsample_hidden_size=4, output_dim=8)
    sub = AudioEncoderSubmodule(AuTEncoder(config, array=AUDIO_TOKENS), config=None)
    for frames in (1234, 3000):
        with _HostReads() as reads:
            row = sub.prepare_inputs("prefill_audio", _fwd("r", "prefill_audio"), {
                "audio_features": [torch.zeros(config.num_mel_bins, frames)],
            })
        assert reads.reads == []
        assert row.input_seq_len == int(_get_feat_extract_output_lengths(torch.tensor(frames)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync-debug mode needs a GPU")
def test_qwen3_omni_vision_encoder_prep_takes_no_host_sync():
    """The vision encoder reads its attachment's grid off the step's metadata
    (``VISION_GRIDS``), so preparing a row with its patches on the device
    takes no host sync after a warm call."""
    from mstar.model.qwen3_omni.config import Qwen3OmniModelConfig
    from mstar.model.qwen3_omni.qwen3_omni_model import VISION_GRID
    from mstar.model.qwen3_omni.submodules import VisionEncoderSubmodule

    device = torch.device("cuda")
    sub = VisionEncoderSubmodule.__new__(VisionEncoderSubmodule)
    nn.Module.__init__(sub)
    sub.config = Qwen3OmniModelConfig().vision
    sub.__dict__["_cached_device"] = device
    for grid in ([1, 4, 6], [3, 4, 4]):
        fwd = _fwd("r", "prefill_vision", {VISION_GRID: grid})
        inputs = {"pixel_values": [torch.zeros(grid[0] * grid[1] * grid[2], 8, device=device)]}
        sub.prepare_inputs("prefill_vision", fwd, inputs)
        torch.cuda.synchronize()
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            row = sub.prepare_inputs("prefill_vision", fwd, inputs)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        assert row.input_seq_len == grid[0] * grid[1] * grid[2]


class _ScalarWrites(TorchFunctionMode):
    """Records every index write of a Python scalar into a tensor: on a CUDA
    tensor it copies the scalar from the host, which waits for queued work."""

    def __init__(self):
        super().__init__()
        self.writes: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is _T.__setitem__ and not torch.is_tensor(args[2]):
            self.writes.append(repr(args[1]))
        return func(*args, **(kwargs or {}))


def _qwen3_omni_thinker(device: torch.device):
    from mstar.model.qwen3_omni.config import Qwen3OmniModelConfig
    from mstar.model.qwen3_omni.submodules import ThinkerSubmodule

    config = Qwen3OmniModelConfig()
    thinker = ThinkerSubmodule.__new__(ThinkerSubmodule)
    nn.Module.__init__(thinker)
    thinker.config = config
    ids = (config.thinker.audio_start_token_id, config.thinker.audio_end_token_id,
           config.thinker.audio_token_id, config.thinker.vision_start_token_id,
           config.thinker.vision_end_token_id, config.im_start_token_id, config.assistant_token_id)
    embed = nn.Embedding(max(config.thinker_text.vocab_size, *ids) + 1, 8, device=device)
    thinker.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
    thinker._vision_bos_embed = thinker._vision_eos_embed = None
    thinker.__dict__["_cached_device"] = device
    thinker.kv = SimpleNamespace(positions=SimpleNamespace(position=lambda rid, label: 5))
    return thinker


def _qwen3_omni_prefill_rows(device: torch.device):
    """An audio and an image row, each between a text span before it and one after it."""
    texts = [torch.tensor([9, 10, 11], device=device), torch.tensor([12, 13], device=device)]
    return [
        ("prefill_audio", {"audio_embeds": [torch.zeros(7, 8, device=device)], "text_inputs": texts}),
        ("prefill_vision", {"vision_embeds": [torch.zeros(6, 8, device=device)],
                            "deepstack": [torch.zeros(6, 8, device=device)] * 2, "text_inputs": texts}),
    ]


def _qwen3_omni_fwd(walk: str):
    from mstar.model.qwen3_omni.qwen3_omni_model import TEXT_BEFORE, VISION_GRID

    return _fwd(0, walk, step_metadata={TEXT_BEFORE: 1, VISION_GRID: [1, 4, 6]})


def test_qwen3_omni_thinker_prefill_prep_writes_no_scalar():
    """The Thinker's audio and image rows set their sentinel slots with
    device fills, not index writes of Python scalars."""
    thinker = _qwen3_omni_thinker(torch.device("cpu"))
    for walk, inputs in _qwen3_omni_prefill_rows(torch.device("cpu")):
        with _ScalarWrites() as writes:
            thinker.prepare_inputs(walk, _qwen3_omni_fwd(walk), inputs)
        assert writes.writes == [], f"{walk} wrote scalars by index: {writes.writes}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync-debug mode needs a GPU")
@pytest.mark.parametrize("row", [0, 1], ids=["audio", "image"])
def test_qwen3_omni_thinker_prefill_prep_takes_no_host_sync(row):
    """An audio or image row prepares with no host sync after a warm call: an
    image's grid comes from the step's metadata, not off the device."""
    device = torch.device("cuda")
    thinker = _qwen3_omni_thinker(device)
    walk, inputs = _qwen3_omni_prefill_rows(device)[row]
    thinker.prepare_inputs(walk, _qwen3_omni_fwd(walk), inputs)
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        thinker.prepare_inputs(walk, _qwen3_omni_fwd(walk), inputs)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
