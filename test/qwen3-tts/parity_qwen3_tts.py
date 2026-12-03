#!/usr/bin/env python3
"""Parity of the M* Qwen3-TTS port against the ``qwen-tts`` reference (GPU).

Three checks, all on real weights, all against the reference package that the
checkpoint ships with (``qwen_tts`` 0.1.1, bf16 Talker, fp32 codec):

1. **Teacher-forced Talker.** The reference generates ``--frames`` greedy codec
   frames and returns the Talker hidden state that produced each one. M* is
   driven through its served path (process_prompt -> prefill -> paged
   FlashInfer decode, one step per frame) while being fed the reference's
   frames, and its group-0 logits at every frame are compared with the
   reference's. The two sides build their prefill independently, so the first
   frame validates the prompt construction as well as the backbone. A second
   reference pass over M*'s own prefill (``backbone_only``) isolates the
   backbone from the prompt if the first comparison ever fails.
2. **Teacher-forced CodePredictor.** For every frame, M*'s depth loop receives
   the reference Talker hidden state and the reference codes and its 15 group
   logits are compared with the reference ``forward_finetune`` logits.
3. **Greedy end to end.** M* generates the same number of frames on its own
   (temperature 0 on both samplers, the checkpoint's repetition penalty) and
   the codes are compared frame by frame; both code sequences are decoded to
   audio by the codec on each side and the waveform max-abs-diff is reported.

Verdict: the Talker and CodePredictor logits must differ from the reference
by less than 2% of the logit scale and agree on every confident position
(reference top-2 margin above 1.0 logit), and the codec must decode the same
codes to the same waveform (max-abs-diff below 1e-3). Raw argmax agreement
and the greedy divergence point are reported but not gated: bf16 with
different attention kernels flips near-ties, and one flipped code changes
every later frame of an autoregressive run.

The reference imports the whole ``qwen_tts`` package, which needs the
transformers it pins (4.57.3), so run this where ``qwen-tts==0.1.1`` was
installed with its dependencies, not the ``--no-deps`` serving install.

Run inside the GPU allocation (weights must already be in the HF cache)::

    python test/qwen3-tts/parity_qwen3_tts.py --repo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \\
        --frames 64 --voice vivian --language English --json results/parity_1p7b.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.resources import StepContext, StepRunner, apply_yaml_overrides, resolve_spec_dependencies
from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.state.adapters import StateSetup, node_handles, node_resources, sampling_configs
from mstar.engine.state.host_fields import HostFields
from mstar.model.qwen3_tts.config import LANGUAGE_ID_KEY, PROMPT_LAYOUT_KEY, SPEAKER_ID_KEY
from mstar.model.qwen3_tts.qwen3_tts_model import Qwen3TTSModel
from mstar.model.qwen3_tts.submodules import text_stream_start
from mstar.model.submodule_base import InputMetadata, ModelInputsFromEngine, engine_step

GREEDY_KWARGS = {"temperature": 0.0, "code_predictor_temperature": 0.0}


# ---------------------------------------------------------------------------
# Checkpoint + reference
# ---------------------------------------------------------------------------


def default_deployment(config) -> str | None:
    """The deployment YAML ``mstar serve`` would use for this checkpoint variant."""
    root = Path(__file__).resolve().parents[2] / "configs"
    if config.is_base:
        name = "qwen3tts_base.yaml"
    elif config.is_voice_design:
        name = "qwen3tts_voicedesign.yaml"
    else:
        name = "qwen3tts.yaml" if config.tts_model_size == "0b6" else "qwen3tts_1p7b.yaml"
    path = root / name
    return str(path) if path.is_file() else None


def resolve_snapshot(repo: str) -> str:
    if Path(repo).is_dir():
        return repo
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, local_files_only=True)


def load_reference(snapshot: str, device: str):
    """The reference stack: ``Qwen3TTSForConditionalGeneration`` + processor + codec."""
    from qwen_tts import Qwen3TTSModel as ReferenceModel

    return ReferenceModel.from_pretrained(
        snapshot, device_map=device, dtype=torch.bfloat16, attn_implementation="sdpa",
    )


def reference_clone_prompt(ref, args):
    """The reference's voice-clone prompt (x-vector + codes) for ``--ref-audio``, or None."""
    if not args.ref_audio:
        return None
    items = ref.create_voice_clone_prompt(
        ref_audio=args.ref_audio, ref_text=args.ref_text, x_vector_only_mode=args.x_vector_only,
    )
    return ref._prompt_items_to_voice_clone_prompt(items), items[0]


def reference_generate(ref, args, clone=None) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Greedy reference codes ``[frames, groups]`` and the hidden states behind them.

    Uses the low-level ``generate`` of the reference so the prompt layout
    (speaker, language, instruct, reference clip, streaming vs non-streaming
    text) is exactly the reference's own, independent of M*'s
    ``process_prompt``.
    """
    model = ref.model
    device = model.device
    input_ids = ref._tokenize_texts([ref._build_assistant_text(args.text)])
    instruct_ids = None
    if args.instruct:
        instruct_ids = ref._tokenize_texts([ref._build_instruct_text(args.instruct)])
    speakers = [args.voice] if args.voice else None
    non_streaming = model.tts_model_type in ("custom_voice", "voice_design")
    if args.non_streaming_mode is not None:
        non_streaming = args.non_streaming_mode
    extra = {}
    if clone is not None:
        prompt_dict, item = clone
        extra = {
            "voice_clone_prompt": prompt_dict,
            "ref_ids": [ref._tokenize_texts([ref._build_ref_text(item.ref_text)])[0]] if item.ref_text else None,
        }
    codes_list, hidden_list = model.generate(
        input_ids=input_ids,
        instruct_ids=instruct_ids,
        languages=[args.language or "auto"],
        speakers=speakers,
        non_streaming_mode=non_streaming,
        max_new_tokens=args.frames,
        do_sample=False,
        subtalker_dosample=False,
        repetition_penalty=args.repetition_penalty,
        **extra,
    )
    codes = codes_list[0].to(device)
    if codes.shape[0] < args.frames:
        print(f"reference stopped at EOS after {codes.shape[0]} frames", file=sys.stderr)
    return codes, hidden_list[0]


def reference_frame_embeds(ref, codes: torch.Tensor) -> torch.Tensor:
    """Sum of the 16 codec embeddings per frame, in the Talker width."""
    talker = ref.model.talker
    embeds = talker.get_input_embeddings()(codes[:, 0])
    residual_tables = talker.code_predictor.get_input_embeddings()
    for group in range(1, codes.shape[1]):
        embeds = embeds + residual_tables[group - 1](codes[:, group])
    return embeds


def reference_teacher_forced(ref, prefill: torch.Tensor, frame_embeds: torch.Tensor, trailing: torch.Tensor,
                             tts_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference group-0 logits and normed hidden per frame over one full sequence."""
    talker = ref.model.talker
    steps = frame_embeds.shape[0]
    text_cond = torch.stack([
        trailing[t] if t < trailing.shape[0] else tts_pad for t in range(steps)
    ])
    # Frame t's logits come from the position holding frame t-1's input; the
    # prefill's last position predicts frame 0, so the last frame input is
    # not needed as an input at all.
    inputs = torch.cat([prefill, (frame_embeds + text_cond)[:-1]], dim=0).unsqueeze(0)
    out = talker.model(inputs_embeds=inputs, use_cache=False)
    hidden = out.last_hidden_state[0, prefill.shape[0] - 1:]
    return talker.codec_head(hidden), hidden


def reference_code_predictor_logits(ref, hidden: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Reference residual-group logits ``[frames, groups-1, vocab]`` (teacher forced)."""
    talker = ref.model.talker
    cp = talker.code_predictor
    first = talker.get_input_embeddings()(codes[:, :1])
    residual = [cp.get_input_embeddings()[g - 1](codes[:, g:g + 1]) for g in range(1, codes.shape[1] - 1)]
    inputs = torch.cat([hidden.unsqueeze(1), first, *residual], dim=1)
    return cp.forward_finetune(inputs_embeds=inputs).logits


# ---------------------------------------------------------------------------
# M* side: the served path without the worker around it
# ---------------------------------------------------------------------------


class MStarTalkerDriver:
    """Drive ``TalkerSubmodule`` through declare -> admit -> plan -> forward -> commit.

    Mirrors ``Engine._drive_step`` for one eager request, on resources built
    from the model's own ``declare_state`` declaration.
    """

    def __init__(self, model: Qwen3TTSModel, talker, device: str, deployment: str | None = None,
                 max_num_pages: int = 64):
        self.model = model
        self.talker = talker
        self.device = torch.device(device)
        specs = [spec for spec in node_resources(model) if "Talker" in spec.nodes]
        by_key = resolve_spec_dependencies(specs)
        if deployment is not None:
            # The served deployment's resource overrides (e.g. the FA2 pin), so
            # the harness runs the same kernels as ``mstar serve``.
            import yaml

            apply_yaml_overrides(specs, yaml.safe_load(Path(deployment).read_text(encoding="utf-8")))
        for spec in specs:
            config = getattr(spec, "config", None)   # sampler specs carry none
            if config is not None and hasattr(config, "max_num_pages"):
                spec.apply_yaml_overrides(max_num_pages=max_num_pages)
        groups = JointGroups(tp_group=CommGroup.trivial(), sp_group=CommGroup.trivial(), instance=CommGroup.trivial())
        transfer = TransferEngineInfo("h", "h", LocalTransferEngine("h"))
        self.resources = {
            spec.resource_key: build_resource(
                spec,
                EngineResourceInfo(
                    device=self.device,
                    joint_comm_group=groups,
                    transfer_engine_info=transfer,
                    compute_dtype=torch.bfloat16,
                    dependencies={key: by_key[key] for key in spec.depends_on()},
                ),
            )
            for spec in specs
        }
        talker.bind_node_resources(self.resources)
        # the request handles' host fields, which the engine opens when it mints a handle
        self.fields = HostFields()
        talker.bind_node_state(node_handles(model, "Talker", self.resources, setup=StateSetup(host_fields=self.fields)))
        self.runner = StepRunner(self.resources)
        self.fwd_index = 0
        # per request: its ``text_in`` items, and how many chunks the decode popped
        self.text_in: dict[str, tuple[list[torch.Tensor], list[int]]] = {}
        # the decode loop's counter, which the graph holds for a request between its steps
        self.iteration = 0

    def open_request(self, rid: str, model_kwargs: dict[str, Any], prompt: dict[str, Any]) -> CurrentForwardPassInfo:
        """``prompt`` is ``process_prompt``'s metadata, which the prefill reads as step metadata."""
        settings = self.model.get_request_resource_configs([], [], model_kwargs)
        configs = sampling_configs(settings, self.model.declare_state())
        self.iteration = 0
        for config in configs.values():
            config.apply_conductor_config(seed=1234)
        self.runner.ingest_request(rid, configs)
        self.fields.open(rid)
        return CurrentForwardPassInfo(
            request_id=rid, rid_handle=rid, graph_walk="talker_prefill", fwd_index=0, random_seed=1234,
            max_tokens=8192, resource_configs=configs,
            step_metadata=dict(prompt),
        )

    def close_request(self, rid: str) -> None:
        self.runner.remove_request(rid)
        self.fields.remove_request(rid)
        self.talker.cleanup_request(rid)
        self.text_in.pop(rid, None)

    def _text_chunk(self, rid: str) -> list[torch.Tensor]:
        """The decode's next ``text_in`` chunk, as a one-shot stream pops it:
        one item each, then none: the input is absent once the stream has ended."""
        items, popped = self.text_in[rid]
        index = popped[0]
        popped[0] += 1
        return [t.to(self.device) for t in items[index:index + 1]]

    def step(self, walk: str, fwd: CurrentForwardPassInfo, inputs: dict, forward):
        """One step; ``forward(engine_inputs, **preprocessed)`` runs the compute."""
        rid = fwd.request_id
        if walk == "talker_prefill" and ("speaker_embed" in inputs or "ref_codes" in inputs):
            walk = "talker_prefill_clone"
        fwd.graph_walk = walk
        if walk == "talker_decode":
            inputs = {**inputs, **({"text_in": chunk} if (chunk := self._text_chunk(rid)) else {})}
        else:
            self.text_in[rid] = (list(inputs.get("text_in", [])), [0])
        metadata = InputMetadata(dynamic_loop_iter_counts={"talker_decode_loop": self.iteration})
        prepared = self.talker.prepare_inputs(walk, fwd, inputs, input_metadata=metadata)
        if walk == "talker_decode":
            self.iteration += 1
        step = engine_step(self.talker, walk, [rid], [prepared])
        step.set_ctx(StepContext(request_ids=(rid,), graph_walk=walk, slot=0, capture=False))
        outcome = self.runner.admit(step)
        assert outcome.ok, f"admit failed: {outcome.reason}"
        self.runner.plan(step)
        engine_inputs = ModelInputsFromEngine(
            request_ids=[rid], per_request_info={rid: fwd}, resources=dict(self.resources), step=step,
        )
        preprocessed = self.talker.preprocess(walk, engine_inputs, [prepared])
        step.begin_calls()
        out = forward(engine_inputs, **preprocessed)
        step.end_calls()
        step.check_calls()
        self.runner.commit(step)
        # the step ran: a step that fed TTS EOS marks it fed
        step.commit_calls()
        return out


@torch.no_grad()
def mstar_teacher_forced(driver: MStarTalkerDriver, tensors: dict, prompt: dict, frame_embeds: torch.Tensor,
                         greedy_kwargs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """M* group-0 logits and normed hidden per frame, fed the reference frames."""
    talker = driver.talker
    rid = "teacher-forced"
    fwd = driver.open_request(rid, greedy_kwargs, prompt)
    logits, hiddens = [], []

    def backbone(engine_inputs, input_embeds, last_token_indices, suppress_eos, text_ids=None):
        del engine_inputs, suppress_eos
        hidden = talker._main_hidden(input_embeds, text_ids)
        last = hidden.index_select(0, last_token_indices)
        hiddens.append(last[0])
        logits.append(talker.model.codec_head(last)[0])

    driver.step("talker_prefill", fwd, tensors, backbone)
    for t in range(frame_embeds.shape[0] - 1):
        # the driver feeds this step's text token
        driver.step("talker_decode", fwd, {"talker_input_embeds": [frame_embeds[t:t + 1]]}, backbone)
    driver.close_request(rid)
    return torch.stack(logits), torch.stack(hiddens)


@torch.no_grad()
def mstar_code_predictor_logits(talker, hidden: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """M* residual-group logits per frame, fed the reference hidden and codes."""
    out = []
    for t in range(codes.shape[0]):
        collected = []
        target = iter(codes[t, 1:].tolist())

        def teacher(cp_logits, collected=collected, target=target):
            collected.append(cp_logits[0])
            return cp_logits.new_tensor([next(target)], dtype=torch.long)

        talker._depth_loop(hidden[t:t + 1], codes[t:t + 1, 0], teacher)
        out.append(torch.stack(collected))
    return torch.stack(out)


@torch.no_grad()
def mstar_greedy(driver: MStarTalkerDriver, tensors: dict, prompt: dict, frames: int,
                 greedy_kwargs: dict) -> torch.Tensor:
    """M*'s own greedy generation through ``TalkerSubmodule.forward``."""
    talker = driver.talker
    rid = "greedy"
    fwd = driver.open_request(rid, greedy_kwargs, prompt)
    codes = []

    def forward(engine_inputs, **kw):
        return talker.forward(fwd.graph_walk, engine_inputs, **kw)

    out = driver.step("talker_prefill", fwd, tensors, forward)
    # ``codec_tokens`` is the list of stream items (one ``[groups]`` frame each;
    # the clone prefill leads with the reference frames): keep the new frame.
    codes.append(out["codec_tokens"][-1])
    talker.postprocess(rid, fwd, out)
    eos = talker.talker_config.codec_eos_token_id
    while len(codes) < frames and int(codes[-1][0]) != eos:
        out = driver.step("talker_decode", fwd, {"talker_input_embeds": out["talker_input_embeds"]}, forward)
        codes.append(out["codec_tokens"][-1])
        talker.postprocess(rid, fwd, out)
    driver.close_request(rid)
    codes = torch.stack(codes)
    return codes[codes[:, 0] != eos]


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


CONFIDENT_MARGIN = 1.0  # reference top-2 logit gap above which bf16 noise cannot flip the argmax


def compare_logits(name: str, ours: torch.Tensor, theirs: torch.Tensor) -> dict[str, Any]:
    """Logit-level agreement between M* and the reference over the same inputs.

    Both sides run bf16 with different attention kernels and matmul orders,
    so raw argmax agreement is bounded by near-ties. The decisive numbers are
    the mean difference relative to the logit scale and the agreement on
    *confident* positions (reference top-2 margin above ``CONFIDENT_MARGIN``),
    which an implementation bug would break and numerical noise cannot.
    """
    ours = ours.float()
    theirs = theirs.float()
    diff = (ours - theirs).abs()
    agree = (ours.argmax(-1) == theirs.argmax(-1)).float()
    top2 = theirs.topk(2, dim=-1).values
    margin = (top2[..., 0] - top2[..., 1])
    confident = margin > CONFIDENT_MARGIN
    return {
        "name": name,
        "positions": int(agree.numel()),
        "argmax_agreement": float(agree.mean()),
        "confident_positions": int(confident.sum()),
        "confident_agreement": float(agree[confident].mean()) if confident.any() else None,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "ref_logit_scale": float(theirs.abs().mean()),
        "rel_mean_diff": float(diff.mean() / theirs.abs().mean()),
        # disagreements should sit on near-ties: report the reference top-2
        # margin where the argmax differs
        "disagreement_margin_median": (
            float(margin[agree == 0].median()) if (agree == 0).any() else None
        ),
        "disagreement_margin_max": (
            float(margin[agree == 0].max()) if (agree == 0).any() else None
        ),
    }


def compare_codes(ours: torch.Tensor, theirs: torch.Tensor) -> dict[str, Any]:
    n = min(ours.shape[0], theirs.shape[0])
    equal_frames = (ours[:n] == theirs[:n]).all(dim=1)
    first_div = int(equal_frames.logical_not().nonzero()[0]) if not equal_frames.all() else n
    return {
        "frames_mstar": int(ours.shape[0]),
        "frames_reference": int(theirs.shape[0]),
        "frames_compared": n,
        "identical_frames_before_divergence": first_div,
        "group0_agreement": float((ours[:n, 0] == theirs[:n, 0]).float().mean()),
        "all_groups_agreement": float(equal_frames.float().mean()),
    }


def describe_codes(codes: torch.Tensor, audio: torch.Tensor, eos: int) -> dict[str, Any]:
    """What one greedy run produced: token diversity and the loudness of its
    audio. Greedy decoding of a codec LM can lock onto a repeated (silent)
    frame; this tells silence apart from speech on each side independently."""
    group0 = codes[:, 0]
    counts = torch.bincount(group0, minlength=1)
    return {
        "frames": int(codes.shape[0]),
        "reached_eos": bool((group0 == eos).any()),
        "unique_group0": int((counts > 0).sum()),
        "top_group0_share": float(counts.max() / max(1, group0.numel())),
        "audio_peak": float(audio.abs().max()) if audio.numel() else 0.0,
        "audio_rms": float(audio.pow(2).mean().sqrt()) if audio.numel() else 0.0,
    }


@torch.no_grad()
def decode_audio(codec, codes: torch.Tensor) -> torch.Tensor:
    """M* codec: ``[frames, groups]`` -> float waveform in [-1, 1]."""
    wav = codec.decoder(codes.t().unsqueeze(0).contiguous())
    return wav.squeeze().float()


_FP32_TOKENIZER = {}


def reference_fp32_tokenizer(snapshot: str, device: str):
    """The reference speech tokenizer in float32 (M* runs its codec in float32;
    the reference wrapper would otherwise inherit the Talker's bf16)."""
    key = (snapshot, device)
    if key not in _FP32_TOKENIZER:
        from qwen_tts import Qwen3TTSTokenizer

        _FP32_TOKENIZER[key] = Qwen3TTSTokenizer.from_pretrained(
            str(Path(snapshot) / "speech_tokenizer"), device_map=device, dtype=torch.float32,
        )
    return _FP32_TOKENIZER[key]


@torch.no_grad()
def reference_decode_audio(snapshot: str, device: str, codes: torch.Tensor) -> torch.Tensor:
    wavs, _ = reference_fp32_tokenizer(snapshot, device).decode([{"audio_codes": codes}])
    return torch.as_tensor(wavs[0]).float()


@torch.no_grad()
def reference_encode_fp32(snapshot: str, device: str, clip_path: str) -> torch.Tensor:
    """Reference encoder (float32) codes ``[frames, groups]`` for the clip."""
    tokenizer = reference_fp32_tokenizer(snapshot, device)
    return tokenizer.encode(clip_path).audio_codes[0].to(device)


def code_agreement(ours: torch.Tensor, theirs: torch.Tensor) -> dict[str, Any]:
    n = min(ours.shape[0], theirs.shape[0])
    same = (ours[:n] == theirs[:n])
    return {
        "frames": n,
        "all_groups": float(same.float().mean()),
        "per_group": [round(float(v), 3) for v in same.float().mean(dim=0)],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument(
        "--text",
        default="The quick brown fox jumps over the lazy dog while the sun sets behind the hills.",
    )
    parser.add_argument("--voice", default="vivian")
    parser.add_argument("--language", default="English")
    parser.add_argument("--instruct", default=None)
    parser.add_argument("--non-streaming-mode", type=lambda s: s.lower() == "true", default=None)
    parser.add_argument("--ref-audio", default=None, help="Base: reference clip (voice clone)")
    parser.add_argument("--ref-text", default=None, help="Base: transcript of the reference clip")
    parser.add_argument("--x-vector-only", action="store_true", help="Base: skip in-context frames")
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", default=None,
                        help="deployment YAML for resource overrides (default: the variant's)")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    if args.voice == "":
        args.voice = None

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    snapshot = resolve_snapshot(args.repo)
    t0 = time.perf_counter()
    ref = load_reference(snapshot, args.device)
    print(f"reference loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    model = Qwen3TTSModel(model_path_hf=snapshot)
    talker = model.get_submodule("Talker", device=args.device, precision=model.get_node_precision("Talker"))
    codec = model.get_submodule("Codec", device=args.device)
    deployment = args.config or default_deployment(model.config)
    print(f"resource overrides from {deployment}", file=sys.stderr)
    driver = MStarTalkerDriver(model, talker, args.device, deployment=deployment)
    print(f"M* loaded in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    request_kwargs = {"language": args.language, **GREEDY_KWARGS,
                      "repetition_penalty": args.repetition_penalty}
    if args.voice:
        request_kwargs["voice"] = args.voice
    if args.instruct:
        request_kwargs["instruct"] = args.instruct
    if args.non_streaming_mode is not None:
        request_kwargs["non_streaming_mode"] = args.non_streaming_mode
    clone = reference_clone_prompt(ref, args)
    clone_report = None
    if clone is None:
        result = model.process_prompt(args.text, ["text"], ["audio"], **request_kwargs)
    else:
        # Voice clone: M*'s load_audio -> process_prompt -> RefEncoder, compared
        # with the reference's own x-vector and codec frames for the same clip.
        clip = model.load_audio(args.ref_audio, args.device)
        request_kwargs.update({"ref_text": args.ref_text, "x_vector_only_mode": args.x_vector_only})
        result = model.process_prompt(
            args.text, ["audio", "text"], ["audio"], tensors={"audio_inputs": [clip.data]}, **request_kwargs,
        )
    tensors, prompt = dict(result.new_input_tensors), result.metadata
    if clone is not None:
        ref_encoder = model.get_submodule(
            "RefEncoder", device=args.device, precision=model.get_node_precision("RefEncoder"),
        )
        prepared = ref_encoder.prepare_inputs(
            "talker_prefill_clone", CurrentForwardPassInfo(
                request_id="clone", graph_walk="talker_prefill_clone", fwd_index=0, random_seed=0, max_tokens=0,
                step_metadata=prompt,
            ), {"audio_inputs": [clip.data]},
        )
        engine_inputs = ModelInputsFromEngine(request_ids=["clone"], per_request_info={})
        with torch.no_grad():
            encoded = ref_encoder.forward(
                "talker_prefill_clone", engine_inputs,
                **ref_encoder.preprocess("talker_prefill_clone", engine_inputs, [prepared]),
            )
        # postprocess cuts the codes to the clip's frames, as it does after an engine step
        ref_encoder.postprocess("clone", None, encoded, prepared)
        _, item = clone
        their_xvec = item.ref_spk_embedding.to(args.device).float()
        our_xvec = encoded["speaker_embed"][0].float()
        clone_report = {
            "xvector_cosine": float(torch.nn.functional.cosine_similarity(our_xvec, their_xvec, dim=0)),
            "xvector_max_abs_diff": float((our_xvec - their_xvec).abs().max()),
            "xvector_scale": float(their_xvec.abs().mean()),
        }
        tensors["speaker_embed"] = encoded["speaker_embed"]
        tensors["ref_codes"] = encoded["ref_codes"]
        if item.ref_code is not None:
            # M*'s float32 Mimi encoder vs the reference's own codes (bf16, the
            # default dtype it inherits) and vs the reference encoder in float32.
            our_codes = encoded["ref_codes"][0]
            their_codes = item.ref_code.to(args.device)
            fp32_codes = reference_encode_fp32(snapshot, args.device, args.ref_audio)
            clone_report.update({
                "ref_frames_mstar": int(our_codes.shape[0]),
                "ref_frames_reference": int(their_codes.shape[0]),
                "ref_code_agreement": code_agreement(our_codes, their_codes)["all_groups"],
                "ref_codes_vs_reference_bf16": code_agreement(our_codes, their_codes),
                "ref_codes_vs_reference_fp32": code_agreement(our_codes, fp32_codes),
                "reference_fp32_vs_bf16": code_agreement(fp32_codes, their_codes),
            })
            # The Talker comparison must see the same in-context frames on both
            # sides, so M* is fed the reference's own codes from here on.
            tensors["ref_codes"] = [their_codes]
        del ref_encoder
        torch.cuda.empty_cache()

    # 1 + 2: teacher forced against the reference's greedy frames. ``ref_hidden``
    # is the hidden state the reference's own generation used for each frame.
    ref_codes, ref_hidden = reference_generate(ref, args, clone)
    ref_hidden = ref_hidden.to(torch.bfloat16)
    frames = ref_codes.shape[0]
    theirs_logits = ref.model.talker.codec_head(ref_hidden)
    frame_embeds = reference_frame_embeds(ref, ref_codes)
    ours_logits, ours_hidden = mstar_teacher_forced(driver, tensors, prompt, frame_embeds, request_kwargs)
    talker_report = compare_logits("talker_group0_logits", ours_logits, theirs_logits)
    hidden_report = {
        "name": "talker_hidden",
        "max_abs_diff": float((ours_hidden.float() - ref_hidden.float()).abs().max()),
        "rel_diff": float((ours_hidden.float() - ref_hidden.float()).norm() / ref_hidden.float().norm()),
    }
    # Diagnostic: the reference backbone over M*'s own prefill embeddings.
    prefill, _ = talker._build_prefill(
        tensors["text_inputs"][0], prompt[PROMPT_LAYOUT_KEY],
        prompt[SPEAKER_ID_KEY], prompt[LANGUAGE_ID_KEY],
        speaker_embed=tensors.get("speaker_embed", [None])[0],
        ref_codes=tensors.get("ref_codes", [None])[0],
    )
    # the decode's text conditions: the streamed tokens, TTS EOS unless the prefill took it, then TTS PAD
    config = talker.config
    streamed = [int(t) for t in tensors.get("text_in", [])]
    if text_stream_start(prompt[PROMPT_LAYOUT_KEY]) is not None:
        streamed.append(config.tts_eos_token_id)

    def project(ids: list[int]) -> torch.Tensor:
        return talker._project_text(talker._device_ids(tuple(ids))).to(prefill.dtype)[0]

    trailing = project(streamed) if streamed else prefill.new_empty(0, prefill.shape[-1])
    backbone_logits, _ = reference_teacher_forced(
        ref, prefill, frame_embeds, trailing, project([config.tts_pad_token_id])[0],
    )
    talker.cleanup_request("layout-probe")
    backbone_report = compare_logits("backbone_only_on_mstar_prefill", ours_logits, backbone_logits)
    cp_ours = mstar_code_predictor_logits(talker, ref_hidden, ref_codes)
    cp_theirs = reference_code_predictor_logits(ref, ref_hidden, ref_codes)
    cp_report = compare_logits("code_predictor_logits", cp_ours, cp_theirs)

    # 3: greedy end to end + audio.
    ours_codes = mstar_greedy(driver, tensors, prompt, frames, request_kwargs)
    codes_report = compare_codes(ours_codes, ref_codes)
    n = codes_report["frames_compared"]
    audio_ref_codes_mstar = decode_audio(codec, ref_codes[:n])
    audio_ref_codes_ref = reference_decode_audio(snapshot, args.device, ref_codes[:n]).to(audio_ref_codes_mstar.device)
    m = min(audio_ref_codes_mstar.numel(), audio_ref_codes_ref.numel())
    codec_report = {
        "name": "codec_same_codes",
        "samples": m,
        "max_abs_diff": float((audio_ref_codes_mstar[:m] - audio_ref_codes_ref[:m]).abs().max()),
        "length_mismatch": int(audio_ref_codes_mstar.numel() - audio_ref_codes_ref.numel()),
    }
    audio_ours = decode_audio(codec, ours_codes[:n])
    eos = talker.talker_config.codec_eos_token_id
    codes_report["mstar"] = describe_codes(ours_codes[:n], audio_ours, eos)
    codes_report["reference"] = describe_codes(ref_codes[:n], audio_ref_codes_ref, eos)
    k = min(audio_ours.numel(), audio_ref_codes_ref.numel())
    e2e_audio = {
        "name": "audio_greedy_e2e",
        "samples": k,
        "max_abs_diff": float((audio_ours[:k] - audio_ref_codes_ref[:k]).abs().max()),
        "snr_db": float(10 * torch.log10(
            audio_ref_codes_ref[:k].pow(2).mean() / ((audio_ours[:k] - audio_ref_codes_ref[:k]).pow(2).mean() + 1e-12)
        )),
    }

    report = {
        "repo": args.repo, "snapshot": snapshot, "text": args.text, "voice": args.voice,
        "language": args.language, "instruct": args.instruct, "frames": int(ref_codes.shape[0]),
        "clone": clone_report,
        "talker": talker_report, "talker_hidden": hidden_report, "backbone_only": backbone_report,
        "code_predictor": cp_report,
        "greedy_codes": codes_report, "codec": codec_report, "audio": e2e_audio,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    print(json.dumps(report, indent=2))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    def faithful(report: dict[str, Any]) -> bool:
        confident = report["confident_agreement"]
        return report["rel_mean_diff"] < 0.02 and (confident is None or confident >= 0.995)

    ok = faithful(talker_report) and faithful(cp_report) and codec_report["max_abs_diff"] < 1e-3
    verdict = "PARITY OK" if ok else "PARITY FAILED"
    print(
        f"{verdict}: talker rel diff {talker_report['rel_mean_diff']:.4f}, confident agreement "
        f"{talker_report['confident_agreement']}; code predictor rel diff {cp_report['rel_mean_diff']:.4f}, "
        f"confident agreement {cp_report['confident_agreement']}; "
        f"codec max-abs-diff {codec_report['max_abs_diff']:.2e}",
        file=sys.stderr,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
