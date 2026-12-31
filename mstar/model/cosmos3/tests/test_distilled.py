"""CPU checks for the 4-step distilled Super checkpoints
(``nvidia/Cosmos3-Super-{Text2Image,Image2Video}-4Step``): the distilled
sampler config is read from ``modular_model_index.json``, requests are pinned
to the fixed schedule with guidance baked in, and the denoise loop runs the
FlowMatchEuler SDE step (seedable re-noising) with the i2v anchor re-pinned
after every step. No weights: the transformer is faked.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mstar.model.cosmos3.config import Cosmos3Config
from mstar.model.cosmos3.constants import PROMPT_LENGTHS
from mstar.model.cosmos3.cosmos3_model import Cosmos3Model
from mstar.model.cosmos3.submodules import IMAGE_GEN_LOOP, Cosmos3DiTSubmodule
from mstar.model.cosmos3.tests.stubs import bind_progress
from mstar.model.cosmos3.tests.test_rotary_table import stand_in_rotary

SIGMAS = [1.0, 0.9375, 0.8333333333333334, 0.625]

# The shipped distilled scheduler config (Cosmos3-Super-Text2Image-4Step).
SCHEDULER = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "_diffusers_version": "0.39.0",
    "base_image_seq_len": 256, "base_shift": 0.5,
    "fixed_step_requires_explicit_sigmas": True,
    "fixed_step_sampler_config": {"sample_type": "sde", "t_list": SIGMAS},
    "invert_sigmas": False, "max_image_seq_len": 4096, "max_shift": 1.15,
    "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
    "stochastic_sampling": True, "time_shift_type": "exponential",
    "use_beta_sigmas": False, "use_dynamic_shifting": False,
    "use_exponential_sigmas": False, "use_karras_sigmas": False,
}


def _fake_distilled_dir(tmp_path: Path) -> Path:
    root = tmp_path / "super4"
    (root / "transformer").mkdir(parents=True)
    (root / "scheduler").mkdir()
    # A Nano-shaped transformer config is enough: the sampler is what is under test.
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "Cosmos3OmniTransformer"}))
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps(SCHEDULER))
    (root / "model_index.json").write_text(json.dumps({
        "_class_name": "Cosmos3OmniPipeline", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }))
    (root / "modular_model_index.json").write_text(json.dumps({
        "_class_name": "Cosmos3DistilledModularPipeline", "is_distilled": True, "distilled_sigmas": SIGMAS,
    }))
    return root


def test_config_reads_distilled_sampler(tmp_path) -> None:
    cfg = Cosmos3Config.from_pretrained(_fake_distilled_dir(tmp_path))
    assert cfg.is_distilled and cfg.distilled_sigmas == tuple(SIGMAS)
    assert cfg.scheduler.scheduler_class == "FlowMatchEulerDiscreteScheduler"
    assert cfg.scheduler.stochastic_sampling and cfg.scheduler.num_train_timesteps == 1000
    # Base checkpoints keep the UniPC defaults.
    base = Cosmos3Config()
    assert not base.is_distilled and base.distilled_sigmas is None
    assert base.scheduler.scheduler_class == "UniPCMultistepScheduler"


def test_distilled_request_resolution(tmp_path) -> None:
    """Steps and guidance are fixed by the checkpoint; the other modes are
    rejected; plain t2i / i2v resolve."""
    import diffusers

    model = Cosmos3Model(model_path_hf=str(_fake_distilled_dir(tmp_path)), skip_weight_loading=True)
    assert model._scheduler_class() is diffusers.FlowMatchEulerDiscreteScheduler
    p = model._resolve_gen_params({"size": "512x512"}, ["text"], ["image"])
    assert p["num_inference_steps"] == 4 and p["guidance_scale"] == 1.0
    v = model._resolve_gen_params({"num_frames": 33}, ["image", "text"], ["video"])
    assert v["num_inference_steps"] == 4 and v["guidance_scale"] == 1.0 and v["has_image_condition"]
    # the loop's cap is what ends it, after the sigma list's four steps
    assert model._denoise_cap(["image"], p) == {IMAGE_GEN_LOOP: 4}
    assert model._denoise_cap(["video"], v) == {"video_gen_loop": 4}
    # Explicit matching values pass; anything else is a request error.
    ok = model._resolve_gen_params({"num_inference_steps": 4, "guidance_scale": 1.0}, ["text"], ["image"])
    assert ok["num_inference_steps"] == 4
    for bad, mods in (
        ({"num_inference_steps": 8}, ["text"]),
        ({"guidance_scale": 6.0}, ["text"]),
        ({"generate_sound": True, "num_frames": 33}, ["text"]),
        ({"action_mode": "policy", "domain_name": "droid_lerobot", "raw_action_dim": 10}, ["image", "text"]),
    ):
        out_mods = ["video"] if "num_frames" in bad or "action_mode" in bad else ["image"]
        with pytest.raises(ValueError, match="distilled"):
            model._resolve_gen_params(bad, mods, out_mods)
    with pytest.raises(ValueError, match="distilled"):
        model._resolve_gen_params({"num_frames": 33}, ["video", "text"], ["video"])
    model.config.enable_windowed_video = True
    with pytest.raises(ValueError, match="distilled"):
        model._resolve_gen_params({"num_frames": 61, "window_mode": "kv"}, ["text"], ["video"])
    # The base model is untouched by the distilled rules.
    base = Cosmos3Model(model_path_hf="unused", skip_weight_loading=True)
    assert base._resolve_gen_params({"num_inference_steps": 8}, ["text"], ["image"])["num_inference_steps"] == 8


def _distilled_dit(tmp_path):
    cfg = Cosmos3Config.from_pretrained(_fake_distilled_dir(tmp_path))
    sub = Cosmos3DiTSubmodule(transformer=None, config=cfg, scheduler=None)
    sub.transformer = SimpleNamespace(proj_in=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32)))
    return sub


def test_distilled_scheduler_and_sde_step(tmp_path) -> None:
    """The per-request scheduler is FlowMatchEuler over the fixed sigmas
    (timesteps = sigma x 1000, a trailing zero sigma), and one step is the
    reference SDE update with noise drawn from the request's generator."""
    sub = _distilled_dit(tmp_path)
    sampler = sub._new_scheduler(4, torch.device("cpu"), flow_shift=12.0, use_karras_sigma=True)
    assert torch.allclose(sampler.timesteps.float(), torch.tensor(SIGMAS) * 1000)
    assert torch.allclose(sampler.sigmas.float(), torch.tensor(SIGMAS + [0.0]))
    assert sampler.config.stochastic_sampling

    x = torch.randn(16, 3, 4, 4)
    v = torch.randn_like(x)
    st = {"scheduler": sampler, "sde_noise": sampler.noise(x.unsqueeze(0), torch.Generator().manual_seed(7))}
    out, solver = sub._scheduler_step(st, v, x, 0, {})
    assert solver == {}, "the distilled step carries nothing but the sample"
    eps = torch.randn((1, *x.shape), generator=torch.Generator().manual_seed(7))[0]
    ref = (1.0 - SIGMAS[1]) * (x - SIGMAS[0] * v) + SIGMAS[1] * eps
    assert torch.allclose(out, ref, atol=1e-6)
    # The last step lands on x0 exactly (sigma' = 0).
    last, _ = sub._scheduler_step(st, v, x, 3, {})
    assert torch.allclose(last, x - SIGMAS[3] * v, atol=1e-6)


def test_distilled_step_matches_diffusers_to_the_bit(tmp_path) -> None:
    """All four steps match diffusers' FlowMatchEulerDiscreteScheduler bit-for-bit,
    and one sampler serves interleaved requests without cross-request state."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    sampler = _distilled_dit(tmp_path)._new_scheduler(len(SIGMAS), torch.device("cpu"))
    reference = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, stochastic_sampling=True)
    reference.set_timesteps(sigmas=list(SIGMAS), device="cpu")
    want = torch.randn(1, 16, 3, 4, 4, generator=torch.Generator().manual_seed(0))
    got = want.clone()
    ours, theirs = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for k in range(len(SIGMAS)):
        v = torch.randn(want.shape, generator=torch.Generator().manual_seed(100 + k))
        want = reference.step(v, reference.timesteps[k], want, generator=theirs, return_dict=False)[0]
        got, solver = sampler.step(v, got, k, {}, noise=sampler.noise(got, ours))
        assert solver == {}
        assert torch.equal(got, want), f"step {k} left diffusers' update"

    alone = {}
    for seed in (1, 2):
        x, gen = torch.ones(1, 16, 2, 4, 4) * seed, torch.Generator().manual_seed(seed)
        for k in range(len(SIGMAS)):
            v = torch.randn(x.shape, generator=torch.Generator().manual_seed(100 + k))
            x, _ = sampler.step(v, x, k, {}, noise=sampler.noise(x, gen))
        alone[seed] = x
    xs = {seed: torch.ones(1, 16, 2, 4, 4) * seed for seed in (1, 2)}
    gens = {seed: torch.Generator().manual_seed(seed) for seed in (1, 2)}
    for k in range(len(SIGMAS)):
        for seed in (1, 2):
            x = xs[seed]
            v = torch.randn(x.shape, generator=torch.Generator().manual_seed(100 + k))
            xs[seed], _ = sampler.step(v, x, k, {}, noise=sampler.noise(x, gens[seed]))
    for seed in (1, 2):
        assert torch.equal(xs[seed], alone[seed]), "a step count held in the sampler would cross two requests"


def test_distilled_i2v_loop_repins_anchor(tmp_path, monkeypatch) -> None:
    """Driven through prepare_inputs / forward for the four steps with a fake
    velocity: the SDE re-noises every frame, and frame 0 is re-pinned to the
    conditioning anchor after each step."""
    sub = _distilled_dit(tmp_path)
    sub.transformer._rotary = stand_in_rotary(sub.config)
    monkeypatch.setattr(sub, "get_device", lambda: torch.device("cpu"))
    bind_progress(sub, "r", "r2", "r3")
    md = {
        "num_frames": 9, "height": 64, "width": 64, "has_image_condition": True, "guidance_scale": 1.0,
        "num_inference_steps": 4, PROMPT_LENGTHS: (7, 0),
    }
    anchor = torch.full(sub._latent_shape(64, 64, 9), 0.25)
    calls = []

    def fake_denoise(static, latents, vision_timesteps):
        calls.append(float(vision_timesteps[0]))
        vel = torch.full_like(latents, 0.5)
        vel[:, :, 0] = 0.0  # zero velocity on the clean anchor, as the transformer's unpatchify yields
        return vel

    monkeypatch.setattr(sub, "_denoise", fake_denoise)

    def first_step(rid):
        fwd = SimpleNamespace(
            request_id=rid, rid_handle=rid, random_seed=3, step_metadata=md,
            dynamic_loop_iter_counts={"video_gen_loop": 0},
        )
        return fwd, SimpleNamespace(request_ids=[rid], per_request_info={rid: fwd})

    fwd, ei = first_step("r")
    inputs = {"cond_latents": [anchor]}
    for step in range(4):
        fwd.dynamic_loop_iter_counts["video_gen_loop"] = step
        ni = sub.prepare_inputs("video_gen", fwd, inputs)
        assert ni is not None and not ni.resource_step_info.cfg
        out = sub.forward("video_gen", ei, **sub.preprocess("video_gen", ei, [ni]))
        lat = out["latents"][0]
        assert torch.equal(lat[:, :, 0], anchor[:, :, 0].to(lat.dtype)), f"anchor drifted at step {step}"
        assert not torch.equal(lat[:, :, 1], anchor[:, :, 1])
        inputs = {"latents": [lat], "cond_latents": [anchor]}
    assert calls == [1000.0, 937.5, pytest.approx(833.333, abs=0.01), 625.0]
    # Deterministic: the same seed reproduces the rollout.
    firsts = []
    for rid in ("r2", "r3"):
        fwd, ei = first_step(rid)
        ni = sub.prepare_inputs("video_gen", fwd, {"cond_latents": [anchor]})
        firsts.append(sub.forward("video_gen", ei, **sub.preprocess("video_gen", ei, [ni]))["latents"][0])
    assert torch.equal(*firsts)
