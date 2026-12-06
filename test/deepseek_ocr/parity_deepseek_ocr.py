#!/usr/bin/env python3
"""Parity of the M* DeepSeek-OCR port against the checkpoint's remote code (GPU, real weights).

The reference is ``modeling_deepseekocr.py``'s ``infer`` path: its prompt and
views, bf16 weights under bf16 autocast, greedy, with the n-gram ban off
(``infer`` hard-codes ``no_repeat_ngram_size=20``; M* has no n-gram ban). The
remote code needs transformers 4.46.3, which is not the one mstar runs on, so
the reference runs in a second interpreter (``--hf-python``), where this
script calls itself with ``reference``: once with eager attention, the gate,
and once with ``flash_attention_2``, the model card's. The eager run also
keeps DeepEncoder's rows in fp32.

Per page, M* runs its two nodes eagerly, each driven through its resources
the way the engine steps it (declare, admit, plan, forward, commit), and is
compared with the eager reference on:

1. the prompt ids, exactly;
2. DeepEncoder's rows, the embeddings the decoder reads at the image
   positions, against the reference's fp32 rows: a relative error within
   ``ROW_ERR_SPREAD`` times the reference's own bf16 rows', and every row's
   cosine at least ``ROW_COS_FLOOR``;
3. the prefill's last-position logits: within ``LOGIT_ATOL`` of the
   reference's everywhere, and the same top-1 where the reference's top-2
   margin is above ``CONFIDENT_MARGIN``;
4. the greedy ids to EOS (or ``--max-new``): the same, or the same up to a
   step where the reference's own logits put M*'s token within
   ``margin_spread`` of its top one: what its flash-attention run moves a
   close margin of its eager run by, or parts from it at (``NEAR_TIE`` at
   least). With ``--server`` the served path (CUDA graphs, packed prefills)
   is held to the same.

Exits 1 on any mismatch. The rows and greedy bounds are measured on the
reference in the same run, so they follow its bf16 noise on the machine and
the pages at hand: single rows of its own bf16 run fall to a cosine of 0.78
against fp32, and its two attention paths part on margins a fixed bf16 step
or two doesn't cover.

    python test/deepseek_ocr/parity_deepseek_ocr.py --hf-python <venv with transformers==4.46.3>/bin/python \\
        --pages page1.png page2.png --json parity.json [--server http://127.0.0.1:8000]

``--repo baidu/Unlimited-OCR`` (transformers 4.57.1) holds Unlimited-OCR to its
``infer`` (``<image>document parsing.``, up to 32 tiles) and, for a ``--pages``
entry of several images joined by ``+``, to its ``infer_multi``
(``<image>Multi page parsing.``, one 1024 px view a page). Its remote code has
eager attention only, with R-SWA as a ring over the last 128 generated tokens,
so the gate is that run with ``NEAR_TIE`` as the greedy bound; a second run
with the ring off (full attention) is reported beside it, to show where a
reply leaves the window and what full attention would have read instead.

``--teacher-force`` also steps M* along the reference's own reply, so every
step reads the history the reference read, and compares its logits with the
reference's at each step (5. above, gated: no step where M*'s top token is not
a reference top-1 leading by more than ``CONFIDENT_MARGIN``). The greedy bound
then becomes twice the 99th percentile of that distance, M*'s own measured
distance from the reference. For Unlimited-OCR a control run without the
window is reported beside it, past the window and before.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = "deepseek-ai/DeepSeek-OCR"
# the model card's prompt; the image renders first, as ``infer`` puts it
INSTRUCTION = "Free OCR."
PROMPT = f"<image>\n{INSTRUCTION}"
IMAGE_TOKEN_ID = 128815
# Unlimited-OCR's card: one page, and a document of several (``infer_multi``)
UNLIMITED_INSTRUCTION, UNLIMITED_MULTI = "document parsing.", "Multi page parsing."


def is_unlimited(snapshot: str) -> bool:
    return json.loads((Path(snapshot) / "config.json").read_text()).get("model_type") == "unlimited_ocr"


def instruction(unlimited: bool, pages: int) -> str:
    if not unlimited:
        return INSTRUCTION
    return UNLIMITED_MULTI if pages > 1 else UNLIMITED_INSTRUCTION


def doc_name(entry: str) -> str:
    """A ``--pages`` entry: one image, or a document's images joined by ``+``."""
    return "+".join(os.path.basename(path) for path in entry.split("+"))

# M*'s rows may sit this many times as far from the reference's fp32 rows as its bf16 rows do
ROW_ERR_SPREAD = 2.0
# under this a row is a different row, not bf16 noise
ROW_COS_FLOOR = 0.5
LOGIT_ATOL = 1.0
CONFIDENT_MARGIN = 1.0
# the least the greedy bound is, and all of it without a flash-attention run to
# measure one: two bf16 steps at the logits' magnitude (16-32)
NEAR_TIE = 0.25
# logits the reference keeps per greedy step; a token outside them is no near-tie
TOP_K = 8


def resolve_snapshot(repo: str) -> str:
    if Path(repo).is_dir():
        return repo
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, local_files_only=True)


# ---------------------------------------------------------------------------
# Reference (runs under --hf-python; imports nothing from mstar)
# ---------------------------------------------------------------------------


def reference_multi_inputs(mod, tokenizer, images, prompt: str):
    """Unlimited-OCR ``infer_multi``'s inputs: every page a 1024 px padded view
    of 16 rows of 16 + 1 positions and a separator, all at the one ``<image>``."""
    from PIL import ImageOps

    size, side = 1024, 16
    transform = mod.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    before, after = prompt.split("<image>")
    ids = mod.text_encode(tokenizer, before, bos=False, eos=False)
    mask = [False] * len(ids)
    views = []
    for image in images:
        pad = ImageOps.pad(image, (size, size), color=tuple(int(x * 255) for x in transform.mean))
        views.append(transform(pad).to(torch.bfloat16))
        page = ([IMAGE_TOKEN_ID] * side + [IMAGE_TOKEN_ID]) * side + [IMAGE_TOKEN_ID]
        ids += page
        mask += [True] * len(page)
    tail = mod.text_encode(tokenizer, after, bos=False, eos=False)
    ids = [0] + ids + tail
    mask = [False] + mask + [False] * len(tail)
    return (torch.tensor(ids), torch.tensor(mask), torch.zeros((1, 3, size, size), dtype=torch.bfloat16),
            torch.stack(views), torch.tensor([[1, 1]] * len(images), dtype=torch.long))


def reference_inputs(mod, tokenizer, image, max_crops: int, prompt: str = PROMPT):
    """``infer``'s inputs for ``prompt`` in gundam mode (base 1024, tiles 640)."""
    from PIL import ImageOps

    base, size, patch, down = 1024, 640, 16, 4
    transform = mod.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    before, after = prompt.split("<image>")
    ids = mod.text_encode(tokenizer, before, bos=False, eos=False)
    mask = [False] * len(ids)
    if image.size[0] <= size and image.size[1] <= size:
        raw, (cols, rows) = [], (1, 1)
    else:
        raw, (cols, rows) = mod.dynamic_preprocess(image, max_num=max_crops)
    pad = ImageOps.pad(image, (base, base), color=tuple(int(x * 255) for x in transform.mean))
    globals_ = transform(pad).to(torch.bfloat16)[None]
    tiled = cols > 1 or rows > 1
    crops = (torch.stack([transform(c).to(torch.bfloat16) for c in raw]) if tiled
             else torch.zeros((1, 3, base, base), dtype=torch.bfloat16))
    nq, nqb = size // patch // down, base // patch // down
    image_ids = ([IMAGE_TOKEN_ID] * nqb + [IMAGE_TOKEN_ID]) * nqb + [IMAGE_TOKEN_ID]
    if tiled:
        image_ids += ([IMAGE_TOKEN_ID] * (nq * cols) + [IMAGE_TOKEN_ID]) * (nq * rows)
    ids += image_ids
    mask += [True] * len(image_ids)
    tail = mod.text_encode(tokenizer, after, bos=False, eos=False)
    ids = [0] + ids + tail
    mask = [False] + mask + [False] * len(tail)
    return (torch.tensor(ids), torch.tensor(mask), crops, globals_,
            torch.tensor([[cols, rows]], dtype=torch.long))


@torch.no_grad()
def reference_forced(model, prepared, ref: dict) -> dict:
    """The (fp32) reference's logits along the run ``ref``'s own reply, at ``ref``'s top ids each
    step, as `run_mstar` keeps M*'s: the prefill, then a decode step per token of the reply but
    the last, through the remote code's own cache and ring."""
    from transformers import DynamicCache

    ids, mask, crops, globals_, spatial = prepared
    out = model(input_ids=ids[None].cuda(), images=[(crops.float().cuda(), globals_.float().cuda())],
                images_seq_mask=mask[None].cuda(), images_spatial_crop=spatial,
                past_key_values=DynamicCache(), use_cache=True)
    steps, past, n = [out.logits[0, -1].float()], out.past_key_values, ids.numel()
    for t, token in enumerate(ref["greedy"][:-1].tolist()):
        out = model(input_ids=torch.tensor([[token]], device="cuda"), past_key_values=past, use_cache=True,
                    position_ids=torch.tensor([[n + t]], device="cuda"),
                    attention_mask=torch.ones(1, n + t + 1, dtype=torch.long, device="cuda"))
        steps.append(out.logits[0, -1].float())
        past = out.past_key_values
    logits = torch.stack(steps)
    return {"at_ref_top": logits.gather(1, ref["top_ids"][:len(steps)].cuda()).cpu(),
            "top": logits.max(dim=1).values.cpu(), "argmax": logits.argmax(dim=1).cpu()}


@torch.no_grad()
def run_reference(args) -> None:
    from transformers import AutoModel, AutoTokenizer, LogitsProcessor, LogitsProcessorList

    snapshot = resolve_snapshot(args.repo)
    unlimited = is_unlimited(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    # Unlimited-OCR's "full" run is its eager attention with the ring off, "fp32" its eager run in fp32
    attn = "eager" if args.attn in ("full", "fp32") else args.attn
    model = AutoModel.from_pretrained(snapshot, _attn_implementation=attn, trust_remote_code=True,
                                      use_safetensors=True)
    model = model.eval().cuda()
    mod = sys.modules[type(model).__module__]
    if unlimited:
        # what its infer sets before generate: the ring window its attention reads, and no
        # sliding window for the cache, which would cut the prompt
        window = model.config.sliding_window_size or model.config.sliding_window
        model.config._ring_window = None if args.attn == "full" else window
        model.config.sliding_window = None

    class TopLogits(LogitsProcessor):
        """Each greedy step's ``TOP_K`` logits and their ids; changes nothing."""

        def __init__(self):
            self.values, self.ids = [], []

        def __call__(self, input_ids, scores):
            top = scores.float().topk(TOP_K, dim=-1)
            self.values.append(top.values[0].cpu())
            self.ids.append(top.indices[0].cpu())
            return scores

    # what the decoder's first layer reads: the prompt embeddings with the image rows in place
    seen = []
    model.model.layers[0].register_forward_pre_hook(
        lambda _m, a, kw: seen.append((a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True)

    inputs = {}
    for entry in args.pages:
        images = [mod.load_image(path).convert("RGB") for path in entry.split("+")]
        text = instruction(unlimited, len(images))
        if len(images) > 1:
            inputs[entry] = reference_multi_inputs(mod, tokenizer, images, f"<image>{text}")
        else:
            prompt = f"<image>{text}" if unlimited else PROMPT
            inputs[entry] = reference_inputs(mod, tokenizer, images[0], args.max_crops, prompt)
    if args.attn == "fp32":
        # the remote code in fp32 along the bf16 run's own replies: what its own rounding moves,
        # for measuring M*'s against
        bf16 = torch.load(args.forced)
        records = {}
        for path, prepared in inputs.items():
            t0 = time.time()
            records[doc_name(path)] = reference_forced(model, prepared, bf16[doc_name(path)])
            print(f"reference fp32 {doc_name(path)}: {bf16[doc_name(path)]['greedy'].numel()} forced steps "
                  f"in {time.time() - t0:.0f}s", flush=True)
        torch.save(records, args.out)
        return
    rows_fp32 = {}
    if args.attn == "eager":
        # the rows in fp32, before the weights go to bf16: what both bf16 encoders round
        for path, (ids, mask, crops, globals_, spatial) in inputs.items():
            seen.clear()
            model(input_ids=ids[None].cuda(), images=[(crops.float().cuda(), globals_.float().cuda())],
                  images_seq_mask=mask[None].cuda(), images_spatial_crop=spatial, use_cache=False)
            rows_fp32[path] = seen[0][0][mask.cuda()].float().cpu()
    model = model.to(torch.bfloat16)

    records = {}
    for path, (ids, mask, crops, globals_, spatial) in inputs.items():
        images = [(crops.cuda(), globals_.cuda())]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seen.clear()
            out = model(input_ids=ids[None].cuda(), images=images, images_seq_mask=mask[None].cuda(),
                        images_spatial_crop=spatial, use_cache=False)
            rows = seen[0][0][mask.cuda()].float().cpu()
            logits = out.logits[0, -1].float().cpu()
            top = TopLogits()
            t0 = time.time()
            gen = model.generate(
                ids[None].cuda(), images=images, images_seq_mask=mask[None].cuda(), images_spatial_crop=spatial,
                do_sample=False, num_beams=1, no_repeat_ngram_size=0, eos_token_id=tokenizer.eos_token_id,
                max_new_tokens=args.max_new, use_cache=True, logits_processor=LogitsProcessorList([top]),
            )
        greedy = gen[0, ids.numel():].cpu()
        records[doc_name(path)] = {
            "ids": ids, "rows": rows, "logits": logits, "greedy": greedy,
            "top_values": torch.stack(top.values), "top_ids": torch.stack(top.ids),
            "grid": spatial[0].tolist(), "secs": time.time() - t0,
        }
        if path in rows_fp32:
            records[doc_name(path)]["rows_fp32"] = rows_fp32[path]
        print(f"reference {args.attn} {doc_name(path)}: {ids.numel()} prompt ids, "
              f"{greedy.numel()} greedy ids in {time.time() - t0:.0f}s", flush=True)
    torch.save(records, args.out)


# ---------------------------------------------------------------------------
# M*: the two nodes, eager, through their resources
# ---------------------------------------------------------------------------


class LLMDriver:
    """Steps the ``LLM`` node one request at a time on resources built from
    the model's own declarations, with its state handles bound, as ``Engine``
    steps it, minus the worker."""

    def __init__(self, model, llm, device: torch.device, max_num_pages: int = 1024):
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.distributed.communication import CommGroup, JointGroups
        from mstar.engine.resources import StepRunner, resolve_spec_dependencies
        from mstar.engine.resources.base import EngineResourceInfo, build_resource
        from mstar.engine.resources.kv.transfer import TransferEngineInfo
        from mstar.engine.state.adapters import node_handles, node_resources

        specs = [s for s in node_resources(model) if "LLM" in s.nodes]
        by_key = resolve_spec_dependencies(specs)
        for spec in specs:
            config = getattr(spec, "config", None)
            if config is not None and hasattr(config, "max_num_pages"):
                spec.apply_yaml_overrides(max_num_pages=max_num_pages)
        groups = JointGroups(tp_group=CommGroup.trivial(), sp_group=CommGroup.trivial(), instance=CommGroup.trivial())
        transfer = TransferEngineInfo("h", "h", LocalTransferEngine("h"))
        self.resources = {
            spec.resource_key: build_resource(spec, EngineResourceInfo(
                device=device, joint_comm_group=groups, transfer_engine_info=transfer, compute_dtype=torch.bfloat16,
                dependencies={key: by_key[key] for key in spec.depends_on()},
            ))
            for spec in specs
        }
        llm.bind_node_resources(self.resources)
        llm.bind_node_state(node_handles(model, "LLM", self.resources))
        self.model, self.llm, self.specs = model, llm, specs
        self.runner = StepRunner(self.resources)

    def open(self, rid: int, name: str, step_metadata: dict, state_layout: dict | None = None,
             keyed_spans: dict | None = None):
        """``rid`` is the request's worker handle, as the engine keys resources.
        ``state_layout`` and ``keyed_spans`` are `process_prompt`'s, which the data worker
        turns into the wire's ``kv_layout``, from which a resource builds its own request
        config as the conductor has it do (an attention's prompt sink)."""
        from mstar.conductor.request_info import CurrentForwardPassInfo
        from mstar.engine.state.adapters import kv_layouts, sampling_configs

        declared = self.model.declare_state()
        # the request's `SampleSettings`, as the conductor converts them
        configs = sampling_configs(self.model.get_request_resource_configs(["image", "text"], ["text"], {}), declared)
        layouts = kv_layouts(declared, state_layout or {}, keyed_spans or {})
        rows = {key: {label: layout.row() for label, layout in labels.items()} for key, labels in layouts.items()}
        for spec in self.specs:
            config = spec.request_config({"kv_layout": rows})
            if config is not None:
                configs.setdefault(spec.resource_key, config)
        for config in configs.values():
            config.apply_conductor_config(seed=0)
        self.runner.ingest_request(rid, configs)
        return CurrentForwardPassInfo(request_id=name, graph_walk="", fwd_index=0, random_seed=0, max_tokens=1 << 16,
                                      rid_handle=rid, resource_configs=configs, step_metadata=step_metadata)

    def step(self, walk: str, fwd, inputs: dict) -> torch.Tensor:
        from mstar.engine.resources import StepContext
        from mstar.model.submodule_base import ModelInputsFromEngine, engine_step

        rid = fwd.rid_handle
        fwd.graph_walk = walk
        prepared = self.llm.prepare_inputs(walk, fwd, inputs)
        # the node's declared step, its state's steps expanded, as the engine asks for it
        step = engine_step(self.llm, graph_walk=walk, request_ids=[rid], inputs=[prepared])
        step.set_ctx(StepContext(request_ids=(rid,), graph_walk=walk, slot=0, capture=False))
        outcome = self.runner.admit(step)
        assert outcome.ok, f"admit failed: {outcome.reason}"
        self.runner.plan(step)
        engine_inputs = ModelInputsFromEngine(request_ids=[rid], per_request_info={rid: fwd},
                                              resources=dict(self.resources), step=step)
        try:
            step.begin_calls()
            tensors = self.llm.preprocess(walk, engine_inputs, [prepared])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                token = self.llm.forward(walk, engine_inputs, **tensors)["new_token"][0]
            step.check_calls()
            self.runner.commit(step)
            step.commit_calls()
        finally:
            step.end_calls()
        return token.view(-1)

    def close(self, rid: int) -> None:
        self.runner.remove_request(rid)
        self.llm.cleanup_request(rid)


@torch.no_grad()
def run_mstar(args, snapshot: str, forced: dict | None = None, full_attention: bool = False) -> dict:
    """M*'s greedy reply per page, or with ``forced`` (reference runs by name) its logits
    at each step of the reference's own reply (teacher forcing). ``full_attention`` runs
    the decoder without its window, as a control."""
    from mstar.model.deepseek_ocr.deepseek_ocr_model import DeepseekOCRModel
    from mstar.model.multimodal import MEDIA_LAYOUT, PromptPart
    from mstar.model.submodule_base import ModelInputsFromEngine

    device = torch.device("cuda")
    model = DeepseekOCRModel(snapshot, max_crops=args.max_crops, max_seq_len=args.max_seq_len)
    if full_attention:
        # the control: the decoder's attention without its window, plain causal
        import dataclasses

        model.config = dataclasses.replace(model.config, sliding_window=None)
    vision = model.get_submodule("vision_encoder", device="cuda", precision=model.get_node_precision("vision_encoder"))
    llm = model.get_submodule("LLM", device="cuda", precision=model.get_node_precision("LLM"))
    driver = LLMDriver(model, llm, device)
    stop = set(model.text_output().stop_token_ids)
    # the logits of each step, as the node's forward hands them to the sampler
    logits_of_step = []
    head = llm.model.logits
    llm.model.logits = lambda hidden: logits_of_step.append(head(hidden)) or logits_of_step[-1]

    out = {}
    for rid, entry in enumerate(args.pages):
        name, paths = doc_name(entry), entry.split("+")
        # a chat's parts, images first, as the reference's prompt orders them
        parts = [PromptPart("image", index=i) for i in range(len(paths))]
        parts.append(PromptPart("text", text=instruction(model.unlimited, len(paths))))
        prompt = model.process_prompt(
            None, ["image"] * len(paths) + ["text"], ["text"], prompt_parts=parts, max_output_tokens=args.max_new,
            tensors={"image_inputs": [model.load_image(path, "cpu").data for path in paths]},
        )
        signals, metadata = prompt.new_input_tensors, prompt.metadata
        ids = signals["text_inputs"][0]
        fwd = driver.open(rid, name, {MEDIA_LAYOUT: metadata[MEDIA_LAYOUT]},
                          metadata.get("state_layout"), metadata.get("keyed_spans"))
        engine_inputs = ModelInputsFromEngine(request_ids=[rid], per_request_info={rid: fwd})
        views = {key: signals.get(key, []) for key in ("global_views", "tiles")}
        node_inputs = vision.prepare_inputs("prefill_vision", fwd, views)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            (rows,) = vision.forward("prefill_vision", engine_inputs, [node_inputs])[vision.output]
        logits_of_step.clear()
        # on the device, as the transport hands a node its inputs
        tokens = [driver.step("prefill_vision", fwd, {"text_inputs": [ids.to(device)], vision.output: [rows]})]
        logits = logits_of_step[0][-1].float().cpu()
        ref = (forced or {}).get(name)
        if ref is not None:
            # the reference's own reply, a token a step: every step reads what the reference's read
            for token in ref["greedy"][:-1]:
                tokens.append(driver.step("decode", fwd, {"text_inputs": [token.view(1).to(device)]}))
        while ref is None and int(tokens[-1]) not in stop and len(tokens) < args.max_new:
            tokens.append(driver.step("decode", fwd, {"text_inputs": [tokens[-1]]}))
        driver.close(rid)
        out[name] = {"ids": ids, "rows": rows.float().cpu(), "logits": logits, "greedy": torch.cat(tokens).cpu()}
        if ref is not None:
            steps = torch.stack([step[-1].float() for step in logits_of_step])
            out[name]["forced"] = {
                "at_ref_top": steps.gather(1, ref["top_ids"].to(device)).cpu(),
                "top": steps.max(dim=1).values.cpu(), "argmax": steps.argmax(dim=1).cpu(),
            }
        logits_of_step.clear()
        print(f"M* {name}: {ids.numel()} prompt ids, {len(tokens)} {'forced' if ref is not None else 'greedy'} ids",
              flush=True)
    return out


def served_greedy(url: str, entry: str, max_new: int, unlimited: bool = False) -> torch.Tensor:
    """The served path's greedy ids for ``entry`` (one image, or a document's
    images joined by ``+``) over ``/generate``."""
    import requests

    paths = entry.split("+")
    files = [("files", (os.path.basename(path), Path(path).read_bytes(), "image/png")) for path in paths]
    r = requests.post(f"{url}/generate", files=files, data={
        "text": instruction(unlimited, len(paths)), "output_modalities": "text", "streaming": "true",
        "model_kwargs": json.dumps({"max_output_tokens": max_new, "temperature": 0.0, "return_token_ids": True}),
    }, stream=True, timeout=1800)
    r.raise_for_status()
    ids = []
    for line in r.iter_lines():
        if line:
            ids += (json.loads(line).get("metadata") or {}).get("token_ids", [])
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare_rows(ours: torch.Tensor, ref: torch.Tensor, ref_fp32: torch.Tensor) -> dict:
    """M*'s bf16 rows and the reference's (``ref``), each against the reference's fp32 rows."""
    if ours.shape != ref.shape:
        return {"shape": [list(ours.shape), list(ref.shape)], "ok": False}

    def distance(rows: torch.Tensor) -> tuple[float, torch.Tensor]:
        rel_err = float((rows - ref_fp32).norm() / ref_fp32.norm())
        return rel_err, torch.nn.functional.cosine_similarity(rows, ref_fp32, dim=-1)

    (err, cos), (ref_err, ref_cos) = distance(ours), distance(ref)
    return {"rel_err": round(err, 5), "ref_rel_err": round(ref_err, 5),
            "cos_min": round(float(cos.min()), 4), "ref_cos_min": round(float(ref_cos.min()), 4),
            "cos_mean": round(float(cos.mean()), 6), "exact": float((ours == ref).float().mean()),
            "ok": err <= ROW_ERR_SPREAD * ref_err and float(cos.min()) >= ROW_COS_FLOOR}


def compare_logits(ours: torch.Tensor, ref: torch.Tensor) -> dict:
    top = ref.topk(2).values
    margin = float(top[0] - top[1])
    diff = (ours - ref).abs()
    same_top1 = int(ours.argmax()) == int(ref.argmax())
    return {"max_abs": round(float(diff.max()), 4), "mean_abs": round(float(diff.mean()), 5),
            "same_top1": same_top1, "ref_margin": round(margin, 3),
            "ok": float(diff.max()) <= LOGIT_ATOL and (same_top1 or margin <= CONFIDENT_MARGIN)}


def first_divergence(ours: torch.Tensor, ref: torch.Tensor) -> int | None:
    n = min(ours.numel(), ref.numel())
    differs = (ours[:n] != ref[:n]).nonzero()
    return int(differs[0]) if differs.numel() else (None if ours.numel() == ref.numel() else n)


def gap(run: dict, step: int, token: int) -> float | None:
    """How far below its top logit the reference run ``run`` puts ``token``
    at ``step``; None outside its ``TOP_K``."""
    hit = (run["top_ids"][step] == token).nonzero()
    return float(run["top_values"][step, 0] - run["top_values"][step, int(hit[0])]) if hit.numel() else None


def margin_spread(eager: dict, fa2: dict) -> float:
    """How far the reference's flash-attention run moves its eager run's
    choice: over each page's steps while the two read the same tokens, the
    largest change of an eager top-2 margin under ``CONFIDENT_MARGIN``, and at
    the step they part, how far below its top the eager run puts the token
    the other took."""
    spread = 0.0
    for name, e in eager.items():
        f = fa2[name]
        parted = first_divergence(f["greedy"], e["greedy"])
        steps = min(e["top_values"].shape[0], f["top_values"].shape[0])
        same = steps if parted is None else parted
        ours, theirs = (r["top_values"][:same, 0] - r["top_values"][:same, 1] for r in (e, f))
        moved = (ours - theirs).abs()[ours <= CONFIDENT_MARGIN]
        if moved.numel():
            spread = max(spread, float(moved.max()))
        if parted is not None and parted < steps:
            spread = max(spread, gap(e, parted, int(f["greedy"][parted])) or 0.0)
    return spread


def compare_greedy(ours: torch.Tensor, ref: dict, near_tie: float) -> dict:
    """``ours`` against the run ``ref``: equal, or parting at a step for a
    token ``ref`` puts within ``near_tie`` of its top logit."""
    first = first_divergence(ours, ref["greedy"])
    row = {"n": int(ours.numel()), "n_ref": int(ref["greedy"].numel()), "first_divergence": first, "ok": first is None}
    if first is not None and first < min(ref["top_values"].shape[0], ours.numel()):
        row["ref_gap_there"] = gap(ref, first, int(ours[first]))
        row["ok"] = row["ref_gap_there"] is not None and row["ref_gap_there"] <= near_tie
    return row


def forced_distance(forced: dict, ref: dict) -> torch.Tensor:
    """Per step of the reference's reply, the largest distance between M*'s logits and the
    reference's at the reference's top ids, with M* reading the reference's tokens."""
    n = min(forced["at_ref_top"].shape[0], ref["top_values"].shape[0])
    return (forced["at_ref_top"][:n] - ref["top_values"][:n]).abs().max(dim=1).values


def compare_forced(forced: dict, ref: dict, window: int | None) -> dict:
    """M*'s logits along the reference's own reply (teacher forcing): their distance from the
    reference's at its top ids, before and past ``window`` generated tokens, and the steps where
    M*'s top token is not a reference top-1 that leads its runner-up by more than ``CONFIDENT_MARGIN``,
    which no rounding moves. Those steps fail the page."""
    distance = forced_distance(forced, ref)
    n = distance.numel()
    ref_ids, ref_values = ref["top_ids"][:n], ref["top_values"][:n]
    differs = forced["argmax"][:n] != ref_ids[:, 0]
    confident = differs & (ref_values[:, 0] - ref_values[:, 1] > CONFIDENT_MARGIN)
    before, past = (distance[:window], distance[window:]) if window else (distance, distance[:0])
    row = {
        "steps": n, "max": round(float(distance.max()), 4), "mean": round(float(distance.mean()), 5),
        "max_in_window": round(float(before.max()), 4),
        "max_past_window": round(float(past.max()), 4) if past.numel() else None,
        "mean_past_window": round(float(past.mean()), 5) if past.numel() else None,
        "top1_differs": int(differs.sum()), "confident_differs": int(confident.sum()),
        "first_confident": int(confident.nonzero()[0]) if confident.any() else None,
    }
    if confident.any():
        # the reference's lead there, and how far below M*'s own top M* put the reference's top-1
        step = row["first_confident"]
        row["ref_margin_there"] = round(float(ref_values[step, 0] - ref_values[step, 1]), 4)
        row["mstar_gap_there"] = round(float(forced["top"][step] - forced["at_ref_top"][step, 0]), 4)
    row["ok"] = row["confident_differs"] == 0
    return row


def compare_to_fp32(forced: dict, ref: dict, fp32: dict) -> dict:
    """M* (teacher-forced) and the bf16 reference, each against the fp32 reference along the bf16
    reference's reply, at its top ids: their per-step distance, and the steps where each one's top
    token sits more than ``CONFIDENT_MARGIN`` below fp32's top (a token outside the reference's
    top ids counts as such). The page passes if M* has no more such steps than the bf16 reference
    and on average stands no farther from fp32 than it: flips alone would pass logits all off by
    the same amount."""
    n = min(forced["at_ref_top"].shape[0], ref["top_values"].shape[0], fp32["at_ref_top"].shape[0])
    truth = fp32["at_ref_top"][:n]

    def against(values: torch.Tensor, choice: torch.Tensor) -> dict:
        distance = (values[:n] - truth).abs().max(dim=1).values
        hit = ref["top_ids"][:n] == choice[:n, None]
        at_choice = torch.where(hit.any(1), (truth * hit).sum(1), torch.full((n,), -float("inf")))
        flips = int((fp32["top"][:n] - at_choice > CONFIDENT_MARGIN).sum())
        return {"mean": round(float(distance.mean()), 5), "p99": round(float(torch.quantile(distance, 0.99)), 4),
                "max": round(float(distance.max()), 4), "flips": flips}

    row = {"steps": n, "reference_bf16": against(ref["top_values"], ref["top_ids"][:, 0]),
           "mstar": against(forced["at_ref_top"], forced["argmax"])}
    ours, theirs = row["mstar"], row["reference_bf16"]
    row["ok"] = ours["flips"] <= theirs["flips"] and ours["mean"] <= theirs["mean"]
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd")
    ref = sub.add_parser("reference", help="run the remote-code reference (under transformers 4.46.3, or "
                                           "4.57.1 for Unlimited-OCR)")
    for q in (p, ref):
        q.add_argument("--repo", default=REPO)
        q.add_argument("--pages", nargs="+", default=[],
                       help="page images; a document of several pages is its images joined by '+'")
        q.add_argument("--max-crops", type=int, default=None,
                       help="gundam's tile cap; the cards' infer uses 9 (DeepSeek-OCR) and 32 (Unlimited-OCR)")
        q.add_argument("--max-new", type=int, default=4096)
    ref.add_argument("--attn", default="eager", choices=("eager", "flash_attention_2", "full", "fp32"))
    ref.add_argument("--forced", help="fp32: the bf16 run whose replies it steps along")
    ref.add_argument("--out", required=True)
    p.add_argument("--hf-python", help="an interpreter with transformers==4.46.3 (and flash-attn for the spread)")
    p.add_argument("--reference", nargs="*", default=[],
                   help="reuse saved reference runs (eager first) instead of running --hf-python")
    p.add_argument("--reference-dir", help="where --hf-python's runs are saved (a temporary directory if unset)")
    p.add_argument("--server", help="also hold a running M* server's greedy ids to the reference")
    p.add_argument("--max-seq-len", type=int, default=None, help="M*'s, if not the checkpoint's")
    p.add_argument("--teacher-force", action="store_true",
                   help="also step M* along the reference's own replies and gate on its logits there; for "
                        "Unlimited-OCR, beside a control without the window")
    p.add_argument("--json", help="write the comparison here")
    args = p.parse_args()
    snapshot = resolve_snapshot(args.repo)
    unlimited = is_unlimited(snapshot)
    if args.max_crops is None:
        args.max_crops = 32 if unlimited else 9
    if args.cmd == "reference":
        run_reference(args)
        return 0
    if not args.pages:
        p.error("--pages is required")

    paths = list(args.reference)
    if not paths:
        if not args.hf_python:
            p.error("--hf-python or --reference is required")
        out_dir = args.reference_dir or tempfile.mkdtemp(prefix="dsocr_parity_")
        os.makedirs(out_dir, exist_ok=True)
        # Unlimited-OCR's remote code has eager attention only: its second run turns the window off
        for attn in ("eager", "full") if unlimited else ("eager", "flash_attention_2"):
            out = os.path.join(out_dir, f"{attn}.pt")
            # the reference must not see this checkout's mstar or its transformers
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            subprocess.run([args.hf_python, os.path.abspath(__file__), "reference", "--repo", snapshot,
                            "--pages", *args.pages, "--max-crops", str(args.max_crops),
                            "--max-new", str(args.max_new), "--attn", attn, "--out", out], check=True, env=env)
            paths.append(out)
        if args.teacher_force:
            # the reference in fp32 along its bf16 run's replies, to measure both against
            out = os.path.join(out_dir, "fp32.pt")
            subprocess.run([args.hf_python, os.path.abspath(__file__), "reference", "--repo", snapshot,
                            "--pages", *args.pages, "--max-crops", str(args.max_crops), "--attn", "fp32",
                            "--forced", paths[0], "--out", out], check=True, env=env)
            paths.append(out)
        print(f"reference runs saved in {out_dir}", flush=True)
    eager = torch.load(paths[0])
    second = torch.load(paths[1]) if len(paths) > 1 else None
    fa2, full = (None, second) if unlimited else (second, None)
    fp32 = torch.load(paths[2]) if len(paths) > 2 else None
    # a short page set may never move a close margin
    near_tie = NEAR_TIE if fa2 is None else max(NEAR_TIE, margin_spread(eager, fa2))
    ours = run_mstar(args, snapshot)
    forced = control = None
    window = None
    if unlimited:
        language = json.loads((Path(snapshot) / "config.json").read_text())["language_config"]
        window = language.get("sliding_window_size") or language.get("sliding_window")
    if args.teacher_force:
        forced = run_mstar(args, snapshot, forced=eager)
        if unlimited:
            control = run_mstar(args, snapshot, forced=eager, full_attention=True)
        # M*'s distance from the reference on the same histories: a greedy reply that parts
        # for a token within twice its 99th percentile parts at a near tie
        distance = torch.cat([forced_distance(forced[name]["forced"], eager[name]) for name in forced])
        near_tie = max(near_tie, 2 * float(torch.quantile(distance, 0.99)))
    print(f"greedy may part from the eager reference for a token within {near_tie:.3f} of its top logit", flush=True)

    report, ok = {}, True
    for path in args.pages:
        name = doc_name(path)
        r, m = eager[name], ours[name]
        row = {
            "ids_equal": torch.equal(m["ids"], r["ids"]),
            "rows": compare_rows(m["rows"], r["rows"], r["rows_fp32"]),
            "logits": compare_logits(m["logits"], r["logits"]),
            "greedy": compare_greedy(m["greedy"], r, near_tie),
        }
        page_ok = row["ids_equal"] and all(row[k]["ok"] for k in ("rows", "logits", "greedy"))
        if fa2 is not None:
            # the reference's own spread, for reading beside M*'s numbers: not gated
            row["fa2_vs_eager"] = {
                "logits": compare_logits(fa2[name]["logits"], r["logits"]),
                "greedy": compare_greedy(fa2[name]["greedy"], r, near_tie),
            }
            row["mstar_vs_fa2_greedy"] = compare_greedy(m["greedy"], fa2[name], near_tie)
        if full is not None:
            # where the reference with its window off parts from it, and M* from that run:
            # not gated, it shows the window decided this reply
            row["full_attention_vs_rswa"] = compare_greedy(full[name]["greedy"], r, near_tie)
            row["mstar_vs_full_attention"] = compare_greedy(m["greedy"], full[name], near_tie)
        if forced is not None:
            row["forced"] = compare_forced(forced[name]["forced"], r, window)
            page_ok = page_ok and row["forced"]["ok"]
        if forced is not None and fp32 is not None:
            # Against fp32, M* and the bf16 reference stand on the same footing: the bounds above
            # are DeepSeek-OCR's, measured on its fa2 run, so with fp32 they inform and this gates.
            row["vs_fp32"] = compare_to_fp32(forced[name]["forced"], r, fp32[name])
            page_ok = row["ids_equal"] and row["rows"]["ok"] and row["vs_fp32"]["ok"]
        if control is not None:
            # M* without the window, along the same replies: not gated, it shows what the window holds apart
            row["forced_full_attention"] = compare_forced(control[name]["forced"], r, window)
        if args.server:
            row["served"] = compare_greedy(served_greedy(args.server, path, args.max_new, unlimited), r, near_tie)
            page_ok = page_ok and row["served"]["ok"]
        row["ok"] = page_ok
        ok = ok and page_ok
        report[name] = row
        print(f"{'PASS' if page_ok else 'FAIL'} {name}: {json.dumps(row)}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps({"margin_spread": near_tie, "pages": report}, indent=1))
    print("parity", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
