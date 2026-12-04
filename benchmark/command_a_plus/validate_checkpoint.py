"""Opt-in full-checkpoint reference, TP parity, and warmed timing runs.

This script never downloads weights. Run `reference` in one process, let it exit,
then run `mstar` with torchrun using the saved reference directory. Both modes
require an explicitly supplied local checkpoint. Outputs belong in scratch space.
`--images` adds image prompts, tokenized by the HF processor for the reference.
"""

import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from mstar.model.command_a_plus.command_a_plus_model import CommandAPlusModel

PROMPTS = [
    "What is 2 + 2? Answer briefly.",
    "Complete this sentence: The capital of France is",
    "Write one short sentence greeting a new colleague.",
]


def get_cases(images):
    cases = [dict(prompt=prompt, images=[]) for prompt in PROMPTS]
    cases += [dict(prompt="Describe this image in one sentence.", images=[str(path)]) for path in images]
    if len(images) > 1:
        cases.append(dict(prompt="What do these images have in common?", images=[str(path) for path in images]))
    return cases


def image_messages(case):
    content = [{"type": "image"} for _ in case["images"]] + [{"type": "text", "text": case["prompt"]}]
    return [{"role": "user", "content": content}]


def encode(adapter, case):
    """M*'s prompt ids and, for image prompts, its tiles and their layout."""
    if not case.get("images"):
        return adapter.process_prompt(case["prompt"], ["text"], ["text"]).new_input_tensors["text_inputs"][0], None
    from mstar.model.multimodal import MEDIA_LAYOUT

    images = [adapter.load_image(path, "cpu").data for path in case["images"]]
    prompt = adapter.process_prompt(None, ["image"] * len(images), ["text"],
                                    tensors={"image_inputs": images}, messages=image_messages(case))
    inputs, metadata = prompt.new_input_tensors, prompt.metadata
    return inputs["text_inputs"][0], (torch.cat(inputs["pixel_values"]), metadata[MEDIA_LAYOUT])


def sync_all():
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


@torch.inference_mode()
def reference(args):
    from PIL import Image
    from transformers import AutoProcessor, Cohere2VisionForConditionalGeneration

    adapter = CommandAPlusModel(str(args.checkpoint))
    tokenizer = adapter._get_tokenizer()
    devices = torch.cuda.device_count()
    device_map = {
        "model.vision_tower": 0, "model.multi_modal_projector": 0,
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": devices - 1, "lm_head": 0,
    }
    for index in range(adapter.config.num_hidden_layers):
        device_map[f"model.language_model.layers.{index}"] = min(
            devices - 1, index * devices // adapter.config.num_hidden_layers,
        )
    print("Loading HF reference", device_map, flush=True)
    started = time.perf_counter()
    model, loading = Cohere2VisionForConditionalGeneration.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        device_map=device_map, attn_implementation="eager", experts_implementation="eager",
        output_loading_info=True,
    )
    model.eval()
    sync_all()
    load_seconds = time.perf_counter() - started
    write_json(args.output / "hf_loading.json", {
        key: sorted(value) if isinstance(value, set) else value for key, value in loading.items()
    })
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"HF loading was not exact: {loading}")
    print(f"HF loaded in {load_seconds:.1f}s", flush=True)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    tensors, cases = {}, []
    for case_index, case in enumerate(get_cases(args.images)):
        prompt, pixels = case["prompt"], None
        if case["images"]:
            rendered = processor.apply_chat_template(image_messages(case), tokenize=False, add_generation_prompt=True)
            images = [Image.open(path).convert("RGB") for path in case["images"]]
            # The rendered template already starts with BOS.
            hf_inputs = processor(text=rendered, images=images, add_special_tokens=False, return_tensors="pt")
            ids, pixels = hf_inputs["input_ids"][0], hf_inputs["pixel_values"].to("cuda:0", torch.bfloat16)
        else:
            ids = adapter.process_prompt(prompt, ["text"], ["text"]).new_input_tensors["text_inputs"][0]
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            )
        inputs, cache, generated, logits_rows, timings = ids[None].cuda(0), None, [], [], []
        for _step in range(args.tokens):
            sync_all()
            start = time.perf_counter()
            output = model(input_ids=inputs, pixel_values=pixels, past_key_values=cache, use_cache=True,
                           logits_to_keep=1)
            pixels = None
            sync_all()
            timings.append((time.perf_counter() - start) * 1000)
            cache = output.past_key_values
            logits = output.logits[0, -1].float().cpu()
            if not torch.isfinite(logits).all():
                raise AssertionError("HF produced non-finite logits")
            logits_rows.append(logits)
            token = logits.argmax().item()
            generated.append(token)
            inputs = torch.tensor([[token]], device="cuda:0")
            if token == adapter.config.eos_token_id:
                break
        tensors[f"case_{case_index}"] = torch.stack(logits_rows)
        top = logits_rows[0].topk(10)
        case = dict(prompt=prompt, images=case["images"], rendered_prompt=rendered, input_ids=ids.tolist(),
                    generated_ids=generated, text=tokenizer.decode(generated, skip_special_tokens=False),
                    first_top_ids=top.indices.tolist(), first_top_logits=top.values.tolist(),
                    step_ms=timings)
        cases.append(case)
        print("HF case", case_index, repr(case["text"]), flush=True)
        del output, cache
    save_file(tensors, args.output / "hf_logits.safetensors")
    write_json(args.output / "hf_reference.json", dict(
        checkpoint=str(args.checkpoint.resolve()), load_seconds=load_seconds, cases=cases,
        peak_allocated_gib=[torch.cuda.max_memory_allocated(i) / 2**30 for i in range(devices)],
    ))


class _KeepLogits:
    """The sampler, keeping the logits it last sampled from."""

    def __init__(self, sampler):
        self.sampler = sampler

    def sample(self, request_ids, logits):
        self.logits = logits
        return self.sampler.sample(request_ids, logits=logits)


class Runtime:
    def __init__(self, args, group):
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.distributed.communication import CommGroup, JointGroups
        from mstar.engine.resources.base import EngineResourceInfo, build_resource
        from mstar.engine.resources.kv.transfer import TransferEngineInfo
        from mstar.engine.resources.runner import StepRunner
        from mstar.engine.resources.spec import apply_yaml_overrides
        from mstar.engine.state.adapters import node_handles, node_resources
        from mstar.model.command_a_plus.config import KV_CACHE, SAMPLER

        self.model = CommandAPlusModel(str(args.checkpoint), max_seq_len=args.context)
        started = time.perf_counter()
        self.node = self.model.get_submodule("LLM", device=torch.device("cuda", group.rank),
                                             tp_group=group, precision=self.model.get_node_precision("LLM"))
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        print(f"rank {group.rank}: weights loaded in {self.load_seconds:.1f}s", flush=True)
        # Every rank runs its own encoder here, instead of receiving rank 0's output.
        self.vision = self.model.get_submodule(
            "vision_encoder", device=torch.device("cuda", group.rank),
            precision=self.model.get_node_precision("vision_encoder"),
        ) if args.images else None
        specs = {spec.resource_key: spec for spec in node_resources(self.model)}
        # as a server resolves them, so the pool keeps the local layers' window
        apply_yaml_overrides(list(specs.values()), {"resources": {KV_CACHE: {"max_num_pages": 256}}})
        transfer = TransferEngineInfo(f"validation_{group.rank}", "validation", LocalTransferEngine("localhost"))
        self.resources = {key: build_resource(spec, EngineResourceInfo(
            device=torch.device("cuda", group.rank), compute_dtype=torch.bfloat16,
            joint_comm_group=JointGroups(group, CommGroup.trivial(), group), transfer_engine_info=transfer,
            needs_remote_transfer=False, dependencies={dep: specs[dep] for dep in spec.depends_on()},
        )) for key, spec in specs.items()}
        self.runner = StepRunner(self.resources)
        self.node.bind_node_resources(self.resources)
        # the node samples through its handle, so the handle's sampler keeps the logits `step` reports
        self.sampler = _KeepLogits(self.resources[SAMPLER])
        self.node.bind_node_state(node_handles(self.model, "LLM", {**self.resources, SAMPLER: self.sampler}))
        self.initial_free_pages = self.resources[KV_CACHE]._arena.num_free

    def start(self, rid):
        from mstar.engine.resources import SamplingReqConfig
        from mstar.model.command_a_plus.config import SAMPLER

        self.runner.ingest_request(rid, {SAMPLER: SamplingReqConfig(
            temperature=0, top_p=1, repetition_penalty=1, ignore_eos=True,
        )})

    def step(self, rids, rows, iteration, image=None):
        """One step through the LLM node's own forward; ``image`` is
        `encode`'s tiles and layout, on the prefill."""
        from types import SimpleNamespace

        from mstar.engine.resources.step import StepContext
        from mstar.model.multimodal import MEDIA_LAYOUT
        from mstar.model.submodule_base import ModelInputsFromEngine, engine_step

        walk = "decode" if iteration else "prefill" if image is None else self.model.image_walk
        started = time.perf_counter()
        extra, info = {}, None
        if image is not None:
            pixels, layout = image
            vision = self.vision.prepare_inputs(walk, None, {"pixel_values": [pixels]})
            extra = self.vision.forward(walk, None, **self.vision.preprocess(walk, None, [vision]))
            info = SimpleNamespace(step_metadata={MEDIA_LAYOUT: layout})
        inputs = [self.node.prepare_inputs(walk, info, {"text_inputs": [row], **extra}) for row in rows]
        step = engine_step(self.node, graph_walk=walk, request_ids=rids, inputs=inputs)
        step.set_ctx(StepContext(rids, walk, iteration % 2, False))
        admitted = self.runner.admit(step)
        if not admitted.ok or not admitted.ready:
            raise RuntimeError(admitted)
        self.runner.plan(step)
        planned = time.perf_counter()
        step.begin_calls()
        engine = ModelInputsFromEngine(rids, {}, self.resources)
        output = self.node.forward_batched(walk, engine, **self.node.preprocess(walk, engine, inputs))
        step.check_calls()
        step.end_calls()
        logits, tokens = self.sampler.logits, output.row_outputs["new_token"]
        self.runner.commit(step)
        torch.cuda.synchronize()
        return logits, tokens, dict(planning_ms=(planned-started)*1000,
                                   total_ms=(time.perf_counter()-started)*1000)

    def remove(self, rid):
        self.runner.remove_request(rid)
        self.node.cleanup_request(rid)

    def check_empty(self):
        from mstar.model.command_a_plus.config import KV_CACHE

        if self.resources[KV_CACHE]._arena.num_free != self.initial_free_pages:
            raise AssertionError("KV pages were not returned after request cleanup")

    def close(self):
        for resource in self.resources.values():
            resource.cleanup()


@torch.inference_mode()
def mstar(args):
    import torch.distributed as dist

    from mstar.distributed.communication import CommGroup

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    group = CommGroup(dist.get_rank(), dist.get_rank(), list(range(dist.get_world_size())))
    group.device_group = dist.group.WORLD
    group.cpu_group = dist.new_group(backend="gloo")
    group.init_all_reduce("flashinfer", 16384)
    runtime = None
    try:
        runtime = Runtime(args, group)
        reference_info = json.loads((args.output / "hf_reference.json").read_text())
        expected = load_file(args.output / "hf_logits.safetensors")
        results, tensors = [], {}
        for index, case in enumerate(reference_info["cases"]):
            ids, image = encode(runtime.model, case)
            if ids.tolist() != case["input_ids"]:
                raise AssertionError("HF and M* input tokens differ")
            rid = f"parity_{index}"
            runtime.start(rid)
            rows, metrics, logits_rows = [ids.cuda()], [], []
            for step, reference_token in enumerate(case["generated_ids"]):
                logits, tokens, timing = runtime.step([rid], rows, step, image if step == 0 else None)
                ours = logits[0].float().cpu()
                theirs = expected[f"case_{index}"][step]
                if not torch.isfinite(ours).all() or not torch.isfinite(theirs).all():
                    raise AssertionError(f"Non-finite logits in case {index}, step {step}")
                delta = ours - theirs
                token = tokens.item()
                gap = (theirs.max() - theirs[token]).item()
                metrics.append(dict(**timing, max_abs=delta.abs().max().item(),
                                    rmse=delta.square().mean().sqrt().item(),
                                    cosine=torch.nn.functional.cosine_similarity(ours, theirs, dim=0).item(),
                                    token=token, reference_token=reference_token, reference_gap=gap,
                                    top10_overlap=len(set(ours.topk(10).indices.tolist())
                                                      & set(theirs.topk(10).indices.tolist()))))
                logits_rows.append(ours)
                # Teacher forcing compares the same prefix after any BF16 near tie.
                rows = [torch.tensor([reference_token], device="cuda")]
            runtime.remove(rid)
            runtime.check_empty()
            tensors[f"case_{index}"] = torch.stack(logits_rows)
            results.append(dict(prompt=case["prompt"], metrics=metrics))
            if rank == 0:
                print("M* parity", index, json.dumps(metrics), flush=True)
        if rank == 0:
            save_file(tensors, args.output / "mstar_logits.safetensors")
            write_json(args.output / "mstar_parity.json", results)
        # Stop before benchmarks if the same-prefix logits do not match. Keep
        # artifacts even on failure so discrepancies can be diagnosed.
        for result in results:
            for metric in result["metrics"]:
                if metric["rmse"] > args.max_rmse or metric["cosine"] < args.min_cosine:
                    raise AssertionError(f"Logit parity failed: {metric}")
                if metric["max_abs"] > args.max_abs:
                    raise AssertionError(f"Maximum logit error exceeded its bound: {metric}")
                if metric["reference_gap"] > 2 * metric["max_abs"] + 1e-6:
                    raise AssertionError(f"Greedy token outside measured rounding bound: {metric}")
        # A fresh free-running request verifies actual generated text as well.
        generated_cases = []
        for index, case in enumerate(reference_info["cases"]):
            rid = f"greedy_{index}"
            runtime.start(rid)
            ids, image = encode(runtime.model, case)
            rows, generated, timings = [ids.cuda()], [], []
            for step in range(args.tokens):
                _, tokens, timing = runtime.step([rid], rows, step, image if step == 0 else None)
                token = tokens.item()
                generated.append(token)
                timings.append(timing)
                rows = [tokens]
                if token == runtime.model.config.eos_token_id:
                    break
            runtime.remove(rid)
            runtime.check_empty()
            text = runtime.model._get_tokenizer().decode(generated, skip_special_tokens=False)
            generated_cases.append(dict(prompt=case["prompt"], ids=generated, text=text, timings=timings))
            if rank == 0:
                print("M* greedy", index, repr(generated_cases[-1]["text"]), flush=True)
        benchmark = []
        for length in args.lengths:
            if length + args.benchmark_tokens > args.context:
                raise ValueError("benchmark prompt plus output exceeds configured context")
            seed = runtime.model._get_tokenizer().encode("The quick brown fox jumps over the lazy dog. ",
                                                         add_special_tokens=False)
            prompt = (seed * (length // len(seed) + 1))[:length]
            # Warm each prefill shape before measuring; the first encounter can
            # compile a different fused-MoE configuration even after decode is warm.
            for repetition in range(2):
                rid = f"benchmark_{length}_{repetition}"
                runtime.start(rid)
                rows, timings = [torch.tensor(prompt, device="cuda")], []
                count = min(4, args.benchmark_tokens) if repetition == 0 else args.benchmark_tokens
                for step in range(count):
                    _, tokens, timing = runtime.step([rid], rows, step)
                    timings.append(timing)
                    rows = [tokens]
                runtime.remove(rid)
                runtime.check_empty()
            benchmark.append(dict(prompt_tokens=length, output_tokens=args.benchmark_tokens,
                                  prefill_ms=timings[0]["total_ms"],
                                  decode_median_ms=statistics.median(t["total_ms"] for t in timings[1:])))
            if rank == 0:
                print("M* benchmark", benchmark[-1], flush=True)
        memory = [None] * group.world_size
        dist.all_gather_object(memory, torch.cuda.max_memory_allocated() / 2**30)
        if rank == 0:
            write_json(args.output / "mstar_results.json", dict(
                tp=group.world_size, load_seconds=runtime.load_seconds, parity=results,
                greedy=generated_cases, benchmark=benchmark, peak_allocated_gib=memory,
            ))
    finally:
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "mstar"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--lengths", type=int, nargs="*", default=[])
    parser.add_argument("--images", type=Path, nargs="*", default=[], help="local images to add as prompts")
    parser.add_argument("--benchmark-tokens", type=int, default=32)
    parser.add_argument("--max-rmse", type=float, default=0.25)
    parser.add_argument("--max-abs", type=float, default=1.0)
    parser.add_argument("--min-cosine", type=float, default=0.995)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not (args.checkpoint / "model.safetensors.index.json").is_file():
        parser.error("a complete local sharded checkpoint is required")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    missing = [name for name in set(index["weight_map"].values()) if not (args.checkpoint / name).is_file()]
    if missing:
        parser.error(f"checkpoint download is incomplete; missing {sorted(missing)}")
    if args.tokens < 1 or args.benchmark_tokens < 2:
        parser.error("tokens must be positive and benchmark-tokens must be at least two")
    (reference if args.mode == "reference" else mstar)(args)


if __name__ == "__main__":
    main()
