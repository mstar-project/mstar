"""Every model serving per-request LoRA through ``module_lora_spec``, on CPU.

Per model (``lora_module_helpers.STACKS``): its node, bound by the generic path and
addressed by its own ``declare_step``, computes per row what it computes with that row's
adapter merged into the checkpoint (loaded by the model's own loader), in a batch of two
adapters and the base model, at simulated TP; its declaration binds at the released
sizes; Hub adapters are served or refused by name. Then Qwen3.5's own cases: the vision
node and the tied head. Only kernels holding no adapter are stubbed.
"""

from __future__ import annotations

import dataclasses
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml

pytest.importorskip("safetensors")
import lora_module_helpers as H  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from mstar.distributed.communication import CommGroup  # noqa: E402
from mstar.engine.resources.lora import LORA_RESOURCE_KEY, LoraReqConfig, LoraSpec  # noqa: E402
from mstar.engine.resources.lora.checkpoint import normalize_lora_key, parse_lora_key  # noqa: E402
from mstar.engine.resources.lora.serving import lora_spec  # noqa: E402
from mstar.engine.resources.spec import instance_key  # noqa: E402
from mstar.engine.resources.step import PIECEWISE_WALK, BucketKey, SlotLease, StepContext  # noqa: E402
from mstar.engine.state.adapters import node_handles, state_steps  # noqa: E402
from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP  # noqa: E402
from mstar.model.components.lora.capable import make_lora_capable  # noqa: E402
from mstar.model.components.lora.modules import _check, declared_lora_spec  # noqa: E402
from mstar.model.multimodal import MEDIA_LAYOUT  # noqa: E402
from mstar.model.qwen3_5.components.language_model import Qwen3_5ForCausalLM  # noqa: E402
from mstar.model.qwen3_5.components.vision import Qwen3_5VisionModel  # noqa: E402
from mstar.model.qwen3_5.config import VISION_ATTN, Qwen3_5Config, Qwen3_5VisionConfig  # noqa: E402
from mstar.model.qwen3_5.lora import qwen3_5_lora_roots  # noqa: E402
from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel  # noqa: E402
from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule  # noqa: E402
from mstar.model.submodule_base import engine_step, with_segment_steps  # noqa: E402
from mstar.testing_utils.model import make_model  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
# the vision node's pool, as the engine keys it (`LoraSpec.for_node`)
VISION_POOL = instance_key(LORA_RESOURCE_KEY, "vision_encoder")
# two adapters, the base model, and a1 again (sharing its slot)
ROWS = [("r0", "a1", 3), ("r1", None, 2), ("r2", "a2", 4), ("r3", "a1", 2)]
# ranks set up one at a time: the Qwen3.5 build sets the process-wide default dtype
_SETUP = threading.Lock()


def _bound(module) -> bool:
    return getattr(module, "lora_delta", None) is not None or bool(getattr(module, "lora_params", None))


def _declared(spec) -> list[str]:
    """Every target the spec declares, the opt-in (experts) ones included."""
    return sorted({**spec.targets, **spec.dropped_targets})


def _bound_modules(spec) -> int:
    """The modules a spec's bindings name (an experts module has one per parameter)."""
    return len({path.removesuffix(f".{ref.param}") if ref.param else path
                for path, ref in spec.module_map.bindings.items()})


def _unbound(stack, c, weights):
    sub = stack.build(c, CommGroup.trivial(), weights)
    sub.bind_node_resources({})
    return sub


@pytest.mark.parametrize("name,world", [(n, w) for n, f in H.STACKS.items() for w in f().worlds])
def test_mixed_batch_matches_each_rows_merged_adapter(name, world, tmp_path):
    stack = H.STACKS[name]()
    c = stack.config()
    p1, r1 = H.make_adapter(tmp_path / "a1.safetensors", stack.a1(c), 4, 8.0, 100, stack.embedding, stack.a1_rename)
    p2, r2 = H.make_adapter(tmp_path / "a2.safetensors", stack.a2(c), 2, None, 200, rename=stack.a2_rename)
    spec = stack.lora_spec(c)
    spec = H.serve(spec, {"a1": p1, "a2": p2}, **({"targets": _declared(spec)} if stack.opt_in else {}))
    base = stack.weights(c)
    rows = [stack.inputs(c, n, i) for i, (_, _, n) in enumerate(ROWS)]
    rids = [rid for rid, _, _ in ROWS]

    def rank_run(rank, group):
        with _SETUP:
            sub = stack.build(c, group, base)
            lora_pool = H.pool(spec, rank, world)
            sub.bind_node_resources({spec.resource_key: lora_pool})
            assert sum(map(_bound, sub.modules())) == _bound_modules(spec)
            H.admit_declared(lora_pool, stack.declare(sub, rids, rows), ROWS)
        with torch.no_grad():
            return stack.run(sub, rows)

    results = H.run_ranks(world, rank_run)
    plain = _unbound(stack, c, base)
    # control: unbound, the node declares no LoRA rows and holds no delta
    assert spec.resource_key not in stack.declare(plain, rids, rows).steps
    assert not any(map(_bound, plain.modules()))
    adapted = {a: _unbound(stack, c, H.merged(base, r, stack.embedding)) for a, r in (("a1", r1), ("a2", r2))}
    for i, (_, adapter, _) in enumerate(ROWS):
        with torch.no_grad():
            want = stack.run(adapted.get(adapter, plain), [rows[i]])[0]
            unadapted = stack.run(plain, [rows[i]])[0]
        for out in results:  # every rank holds the whole output
            for got, expected in zip(out[i], want, strict=True):
                torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-9)
        if adapter is not None:  # control: the adapter moves its row far past the tolerance
            assert (want[0] - unadapted[0]).abs().max() > 1e-3


# --- the released sizes ------------------------------------------------------------------------

QWEN3_5_SIZES = json.loads((FIXTURES / "qwen3_5_configs.json").read_text())["sizes"]


def _released(name: str, size: str | None = None):
    """The model's LoRA spec and config at its released size (Qwen3.5: ``size``), and per
    node the spec reaches, in the spec's order, ``(TP group -> the root it binds in,
    whether that root is TP)``."""
    if name != "qwen3_5":
        model, root = H.STACKS[name]().released()
        return declared_lora_spec(model.lora_roots()), model.config, [(lambda g: root(model.config, g), True)]
    entry = QWEN3_5_SIZES[size]
    text = Qwen3_5Config(**entry["text_config"], tie_word_embeddings=entry["tie_word_embeddings"])
    vision = Qwen3_5VisionConfig(**entry["vision_config"])
    # the model's own declaration; its vision attention reads only these two processor fields
    processor = SimpleNamespace(size={"shortest_edge": 65536}, patch_size=vision.patch_size)
    model = H.model_object(Qwen3_5DenseModel, text, vision_config=vision, _image_processor=processor)
    return declared_lora_spec(model.lora_roots()), text, [
        (lambda g: Qwen3_5ForCausalLM(text, g), True), (lambda g: Qwen3_5VisionModel(vision), False),
    ]


def _shipped() -> list[tuple[str, int]]:
    """Each Qwen3.5 size the fixture holds, at every LLM TP degree a serving config ships."""
    out = set()
    for path in (Path(__file__).resolve().parents[2] / "configs").glob("qwen3_5_*.yaml"):
        config = yaml.safe_load(path.read_text())
        size = config["model"].removeprefix("qwen3_5_").upper()
        llm = next(g for g in config["node_groups"] if "LLM" in g["node_names"])
        if size in QWEN3_5_SIZES:
            out.add((size, int(llm.get("tp_size", 1))))
    return sorted(out)


@pytest.mark.parametrize("name,size,world", [
    *((n, None, w) for n, f in H.STACKS.items() if f().released for w in (1, 2, 4)),
    *(("qwen3_5", size, w) for size, w in _shipped()),
])
def test_every_placed_module_binds_at_the_released_size(name, size, world):
    """What generic binding checks on each rank: the module is the declared target, and
    its rank-local shape is the pool's shard of it (whole, on a root that is not TP)."""
    spec, config, roots = _released(name, size)
    nodes = list(dict.fromkeys(t.node or next(iter(spec.nodes)) for t in spec.targets.values()))
    for rank in sorted({0, world - 1}):
        group = CommGroup(my_global_rank=rank, my_group_rank=rank, group_members=list(range(world)))
        for node, (build, tp) in zip(nodes, roots, strict=True):
            with torch.device("meta"):
                root = build(group if tp else CommGroup.trivial())
            for path, ref in spec.module_map.part(node).bindings.items():
                target = {**spec.targets, **spec.dropped_targets}[ref.target]
                module = root.get_submodule(path if ref.param is None else path.removesuffix(f".{ref.param}"))
                _check(make_lora_capable(module), ref.param, target, target.shard(world if tp else 1),
                       path, spec.resource_key)
            if isinstance(root, Qwen3_5ForCausalLM):
                # the delta-net's slices are this rank's [q|k|v|z|a+pad|b]
                q, k, v, z, a, pad, b = root.model.layers[config.linear_layer_indices[0]].self_attn.in_proj_blocks
                assert spec.targets["in_proj_fused"].shard(world).out_slices == (q, k, v, z, a + pad, b)


def test_expert_lora_refuses_expert_parallelism_and_more_ids_than_the_align_op_groups():
    """Startup refusals, each saying why: experts split by EP (rank 1 of 2 holds half), at
    deployment validation and at bind, and more slots than the fused-MoE align op groups
    at the released 128 experts, on the spec as the YAML sizes it."""
    from mstar.model.components import MoeParallelConfig
    from mstar.model.components.lora.modules import bind_module_lora
    from mstar.model.qwen3_omni.components.thinker import Qwen3OmniThinkerModel
    from mstar.validation.resources import _expert_lora_split_by_ep

    stack = H.STACKS["qwen3_omni_thinker"]()
    c = stack.config()
    spec = stack.lora_spec(c)
    spec = H.serve(spec, {}, targets=_declared(spec))
    group = CommGroup(my_global_rank=1, my_group_rank=1, group_members=[0, 1])
    holder = torch.nn.Module()
    with torch.device("meta"):
        holder.model = Qwen3OmniThinkerModel(c, comm_group=group, moe_parallel=MoeParallelConfig(parallel="ep"))
    with pytest.raises(ValueError, match=r"holds experts 2\.\.3 of 4 .*expert parallelism"):
        bind_module_lora(holder, {spec.resource_key: H.pool(spec, rank=1, world=2)})
    ep = {"node_names": sorted(spec.nodes), "tp_size": 2, "ep_config": {"parallel": "ep"}}
    (problem,) = _expert_lora_split_by_ep([spec], {"node_groups": [ep]})
    assert "split by expert parallelism" in problem
    assert not list(_expert_lora_split_by_ep([spec], {"node_groups": [{**ep, "ep_config": None}]}))

    released = _released("qwen3_omni_thinker")[0]
    with pytest.raises(ValueError, match="serve at most 7 slots"):
        released.apply_yaml_overrides(max_slots=8, targets=["qkv_proj", "experts_down_proj"])
    assert "experts_down_proj" not in released.targets and released.max_slots != 8


def test_the_api_server_keeps_the_experts_targets_the_yaml_names_and_refuses_them_unnamed(tmp_path):
    """Experts targets are opt-in, resolved once from the declaration: named, they survive
    the API server's resolve and any later override that names no targets, and a later
    list restores what an earlier one left out; unnamed, an adapter on them fails the
    deployment saying where to name them, a hint an adapter on a left-out linear does not
    get."""
    from mstar.engine.resources.lora.serving import resolve_lora_adapters
    from mstar.model.base import declared_resources

    stack = H.STACKS["qwen3_omni_thinker"]()
    c = stack.config()
    path, _ = H.make_adapter(tmp_path / "a1.safetensors", stack.a1(c), 4, 8.0, 100, stack.embedding,
                             stack.a1_rename)
    model = make_model(node_specs=lambda: [stack.lora_spec(c)])
    declared = stack.lora_spec(c)
    assert {"experts_gate_up_proj", "experts_down_proj"} == set(declared.dropped_targets)
    named = _declared(declared)
    config = {"resources": {"lora": {"adapters": {"a1": path}, "targets": named}}}
    spec = lora_spec(declared_resources(model, config))
    resolve_lora_adapters(spec, config)
    assert sorted(spec.targets) == named
    spec.apply_yaml_overrides(max_slots=3)
    assert sorted(spec.targets) == named
    spec.apply_yaml_overrides(targets=["qkv_proj"])
    spec.apply_yaml_overrides(targets=named)
    assert sorted(spec.targets) == named
    config = {"resources": {"lora": {"adapters": {"a1": path}, "targets": [t for t in named if t != "o_proj"]}}}
    with pytest.raises(ValueError, match=r"\['o_proj'\] are left out") as refused:
        resolve_lora_adapters(lora_spec(declared_resources(model, config)), config)
    assert "experts target" not in str(refused.value)
    config = {"resources": {"lora": {"adapters": {"a1": path}}}}
    spec = lora_spec(declared_resources(model, config))
    assert not {"experts_gate_up_proj", "experts_down_proj"} & set(spec.targets)
    with pytest.raises(ValueError, match="served only when that list names it"):
        resolve_lora_adapters(spec, config)


# --- adapters on the Hub ---------------------------------------------------------------------------

# headers (key -> shape) read off the Hub, a few per key layout and size; `refused` is a
# substring of the refusal an adapter must get, `served_without` what it is refused for
HUB = {m: json.loads((FIXTURES / f"{m}_lora_hub_keys.json").read_text())["adapters"] for m in ("qwen3_5", "orpheus")}
_OMNI_EXPERTS = {
    "base_model.model.thinker.model.layers.1.self_attn.q_proj.lora_A.weight": [2, 2048],
    "base_model.model.thinker.model.layers.1.self_attn.q_proj.lora_B.weight": [4096, 2],
    "base_model.model.thinker.model.layers.0.mlp.experts.1.gate_proj.lora_A.weight": [2, 2048],
    "base_model.model.thinker.model.layers.0.mlp.experts.1.gate_proj.lora_B.weight": [768, 2],
}
HUB["qwen3_omni_thinker"] = {
    # the experts targets are opt-in: served only where the YAML's `targets:` names them
    "moe-experts": {"refused": "served only when that list names it", "keys": _OMNI_EXPERTS},
    "moe-experts-named": {"targets": ["qkv_proj", "experts_gate_up_proj"], "keys": _OMNI_EXPERTS},
    # PEFT's `target_parameters` on the stacked experts: one A and B for the container
    "moe-experts-fused-3d": {"refused": "fused 3-D expert adapters are not read yet", "keys": {
        "base_model.model.thinker.model.layers.0.mlp.experts.lora_A.weight": [256, 2048],
        "base_model.model.thinker.model.layers.0.mlp.experts.lora_B.weight": [1536, 256],
    }},
    "moe-router": {
        "refused": "TopKRouter holds weight matrices", "targets": ["qkv_proj", "experts_gate_up_proj"],
        "keys": {**_OMNI_EXPERTS,
                 "base_model.model.thinker.model.layers.0.mlp.gate.lora_A.weight": [2, 2048],
                 "base_model.model.thinker.model.layers.0.mlp.gate.lora_B.weight": [128, 2]},
    },
}


def _validate(model: str, size: str | None, repo: str, keys: dict, targets: list[str] | None = None) -> LoraSpec:
    """What registering an adapter checks (``check_adapter_file``), from the shapes its header lists."""
    spec = (_released(model, size)[0] if size != "tiny"
            else H.STACKS[model]().lora_spec(H.tiny()))
    spec.apply_yaml_overrides(max_rank=512, targets=targets)
    spec.check_adapter(repo, H.header_info(spec, sorted(keys.items())))
    return spec


@pytest.mark.parametrize("model,repo", [(m, r) for m, entries in HUB.items() for r in sorted(entries)])
def test_hub_adapter_is_served_or_refused_by_name(model, repo):
    entry = HUB[model][repo]
    keys = entry["keys"]
    if "refused" in entry:
        with pytest.raises(ValueError, match=entry["refused"]):
            _validate(model, entry.get("size"), repo, keys, entry.get("targets"))
        if "served_without" not in entry:
            return
        keys = {k: v for k, v in keys.items() if entry["served_without"] not in k}
    spec = _validate(model, entry.get("size"), repo, keys, entry.get("targets"))
    # no module is silently dropped: each is placed on one of the model's targets
    for module in {parse_lora_key(normalize_lora_key(k))[0] for k in keys}:
        ref = spec.module_map(module)
        assert ref is not None and ref.target in spec.targets, module


@pytest.mark.parametrize("model,repo,other", [
    ("qwen3_5", "lucabaroni/qwen3.5-9b-rlvr-reward-hacking", "4B"),
    ("orpheus", "Tachyeon/orpheus-3b-sft-lora", "tiny"),
])
def test_control_an_adapter_checked_against_another_size_is_refused(model, repo, other):
    """Mechanism off for the adapter check's shape check: refused, not loaded until a request fails."""
    layer0 = {k: v for k, v in HUB[model][repo]["keys"].items() if ".layers.0." in k}
    with pytest.raises(ValueError, match="does not fit"):
        _validate(model, other, repo, layer0)


# --- Qwen3.5: the vision node --------------------------------------------------------------------

V_HIDDEN, V_INTER, PATCH, TEMPORAL, CHANNELS = 8, 16, 2, 2, 3
PATCH_NUMEL = CHANNELS * TEMPORAL * PATCH * PATCH
GRIDS = [(1, 4, 4), (1, 2, 4)]  # two images in one prompt: 16 and 8 patches
PATCHES = sum(t * h * w for t, h, w in GRIDS)
VISION_SHAPES = {  # below `model.visual.`: (out, in)
    **{f"blocks.{i}.{m}": shape for i in range(2) for m, shape in (
        ("attn.qkv", (3 * V_HIDDEN, V_HIDDEN)), ("attn.proj", (V_HIDDEN, V_HIDDEN)),
        ("mlp.linear_fc1", (V_INTER, V_HIDDEN)), ("mlp.linear_fc2", (V_HIDDEN, V_INTER)),
    )},
    "merger.linear_fc1": (4 * V_HIDDEN, 4 * V_HIDDEN),  # a row folds 2x2 patches
    "merger.linear_fc2": (H.HIDDEN, 4 * V_HIDDEN),
    "patch_embed.proj": (V_HIDDEN, PATCH_NUMEL),
}


def vision_config() -> Qwen3_5VisionConfig:
    return Qwen3_5VisionConfig(
        depth=2, hidden_size=V_HIDDEN, intermediate_size=V_INTER, num_heads=2, in_channels=CHANNELS,
        patch_size=PATCH, temporal_patch_size=TEMPORAL, spatial_merge_size=2, num_position_embeddings=16,
        out_hidden_size=H.HIDDEN,
    )


def tower(ref=None) -> Qwen3_5VisionModel:
    """The tower, random; with ``ref``'s adapter merged when given."""
    torch.manual_seed(0)
    torch.set_default_dtype(H.DTYPE)
    try:
        model = Qwen3_5VisionModel(vision_config())
    finally:
        torch.set_default_dtype(torch.float32)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) / math.sqrt(max(p.shape[-1], 1)))
        for module, (a, b, s) in (ref or {}).items():
            params[module + ".weight"] += (s * (b @ a)).view(params[module + ".weight"].shape)
    return model.requires_grad_(False).eval()


def write_vision_adapter(directory, rank=3, alpha=6.0, seed=31):
    """A vision-and-text adapter as unsloth saves one (``model.visual.*``, the patch
    embed's factors conv-shaped, a text ``q_proj`` the LLM's spec takes). Returns
    ``(path, {module: (a, b, scaling)})`` with 2-D factors."""
    directory.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    sd, ref = {}, {}
    for module, (out, inp) in VISION_SHAPES.items():
        a = (torch.randn(rank, inp, generator=g) / math.sqrt(inp)).float()
        b = (torch.randn(out, rank, generator=g) / math.sqrt(rank)).float()
        conv = module == "patch_embed.proj"
        key = f"base_model.model.model.visual.{module}"
        sd[f"{key}.lora_A.weight"] = a.view(rank, CHANNELS, TEMPORAL, PATCH, PATCH) if conv else a
        sd[f"{key}.lora_B.weight"] = b.view(out, rank, 1, 1, 1) if conv else b
        ref[module] = (a.to(H.DTYPE), b.to(H.DTYPE), alpha / rank)
    text = f"base_model.model.{H.TEXT}layers.1.self_attn.q_proj"
    sd[f"{text}.lora_A.weight"] = torch.zeros(rank, H.HIDDEN)
    sd[f"{text}.lora_B.weight"] = torch.zeros(H.PROJ_SHAPES["self_attn.q_proj"][0], rank)
    save_file(sd, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))
    return str(directory / "adapter_model.safetensors"), ref


class _FrameAttend:
    """Full attention within each frame; rows past the frames (a bucket's tail) are 0."""

    def __init__(self):
        self.lengths: list[int] = []

    def run(self, q, k, v, label=None):
        out, at = torch.zeros_like(q), 0
        for n in self.lengths:
            s = slice(at, at + n)
            out[s] = F.scaled_dot_product_attention(*(x[s].transpose(0, 1) for x in (q, k, v))).transpose(0, 1)
            at += n
        return out


def _vision_node(model, resources=None) -> VisionEncoderSubmodule:
    # byte patches to [-1, 1], as the processors' mean and std of 0.5 do
    half = torch.full((PATCH_NUMEL,), 127.5)
    sub = VisionEncoderSubmodule(model, vision_config(), "vision_embeds", (half, half))
    sub._frames = _FrameAttend()
    sub.bind_node_resources({VISION_ATTN: sub._frames, **(resources or {})})
    declaring = H.model_object(Qwen3_5DenseModel, H.tiny_config(), vision_config=vision_config(), sampling_defaults={})
    sub.bind_node_state(node_handles(declaring, "vision_encoder", {VISION_ATTN: sub._frames}))
    return sub


def _prompt(sub, grids=GRIDS):
    patches = sum(t * h * w for t, h, w in grids)
    pixels = torch.randint(0, 256, (patches, PATCH_NUMEL), generator=torch.Generator().manual_seed(5),
                           dtype=torch.uint8)
    layout = {"grid": [list(g) for g in grids], "output": ["vision_embeds"] * len(grids)}
    fwd_info = SimpleNamespace(step_metadata={MEDIA_LAYOUT: layout})
    return sub.prepare_inputs("encode", fwd_info, {"pixel_values": [pixels]})


def _engine(rid):
    return SimpleNamespace(request_ids=[rid], piecewise_runners={}, piecewise_leases={})


def _encode(sub, rid="r"):
    inp = _prompt(sub)
    sub._frames.lengths = list(inp.resource_step_info["main"])
    kwargs = sub.preprocess("encode", _engine(rid), [inp])
    # its handle open, as the engine opens it around the forward
    step = engine_step(sub, "encode", [rid], [inp])
    step.set_ctx(StepContext(request_ids=(rid,), graph_walk="encode", slot=0, capture=False))
    step.begin_calls()
    try:
        with torch.no_grad():
            return sub.forward_batched("encode", _engine(rid), **kwargs)[rid]["vision_embeds"][0]
    finally:
        step.end_calls()


def _vision_pool(paths, max_slots=2):
    """The vision node's pool, from the model's one spec as the engine builds it."""
    spec = declared_lora_spec(qwen3_5_lora_roots(H.tiny_config(), vision_config())).for_node("vision_encoder")
    spec.apply_yaml_overrides(max_slots=max_slots, max_rank=4, adapters=dict(paths))
    spec.dtype, spec.backend = H.DTYPE, "torch"
    return H.pool(H.pin_digests(spec))


def _admit(lora_pool, step, rid, adapter, walk="encode", lease=None):
    from test_lora_pool import engine_lean

    lora_pool.ingest_request(rid, None if adapter is None else LoraReqConfig(adapter=adapter))
    # lean as the engine sets it: a lease's bucket's, or what an eager step's rows allow
    lean = engine_lean(lora_pool, [rid]) if lease is None else lease.bucket.lean
    ctx = StepContext(request_ids=[rid], graph_walk=walk, slot=0, capture=False, slot_lease=lease, lean=lean)
    lora = step.steps[VISION_POOL]
    assert lora_pool.admit(lora, ctx).ok
    lora_pool.plan(lora, ctx)
    return lora, ctx


def _encode_leased(sub, lora_pool):
    """As the leased path runs it, for a step whose rows run no adapter (``can_lease``
    leases a one-row region to no other): the outer step plans only the LoRA rows of the
    patch embed and merger (attention is the region's), and the block loop's region plans
    its own, both lean."""
    region_cfg = sub.get_piecewise_accelerator_graph_configs(torch.device("cpu"), H.DTYPE)[VISION_BLOCK_LOOP]
    bucket = 32
    lease = SlotLease(slot=0, bucket=BucketKey(PIECEWISE_WALK, 1, bucket, VISION_BLOCK_LOOP, frozenset({VISION_POOL})))
    inp = _prompt(sub)
    outer = engine_step(sub, "encode", ["r"], [inp], piecewise_leases={VISION_BLOCK_LOOP: lease})
    assert set(outer.steps) == {VISION_POOL}
    _admit(lora_pool, outer, "r", None)
    kwargs = sub.preprocess("encode", _engine("r"), [inp])
    with torch.no_grad():
        hidden, cos, sin = sub._embed(
            **{name: kwargs[name] for name in ("pixel_values", "indices", "weights", "position_ids")},
        )
        seq_lens = list(kwargs["segment_lengths"]["main"])
        # the runner's step for the region (`with_segment_steps` and `state_steps` over `region_step`)
        region = state_steps(
            with_segment_steps(region_cfg.region_step(["r"], seq_lens), sub.segment_keys), sub.state_handles,
        )
        assert sum(seg.span for seg in region.steps[VISION_POOL].segments) == PATCHES
        lora, ctx = _admit(lora_pool, region, "r", None, walk=PIECEWISE_WALK, lease=lease)
        sub._frames.lengths = seq_lens
        pad = (0, 0, 0, bucket - PATCHES)
        region.set_ctx(ctx)
        region.begin_calls()
        try:
            encoded = sub.model.encode(F.pad(hidden, pad), F.pad(cos, pad), F.pad(sin, pad))[:PATCHES]
        finally:
            region.end_calls()
        lora_pool.commit(lora, ctx)
        return sub.model.merger(encoded)


@pytest.mark.parametrize("mode,adapter", [("eager", "v"), ("eager", None), ("leased", None)])
def test_qwen3_5_vision_rows_match_the_merged_tower(tmp_path, mode, adapter):
    """Every vision target: the blocks, the merger (a row per four folded patches) and the
    conv patch embed, eagerly; and a leased step on a node serving adapters, whose rows the
    patch embed and merger still need, through the piecewise block loop."""
    path, ref = write_vision_adapter(tmp_path / "v")
    lora_pool = _vision_pool({"v": path})
    sub = _vision_node(tower(), {VISION_POOL: lora_pool})
    if mode == "eager":
        step = engine_step(sub, "encode", ["r"], [_prompt(sub)])
        assert set(step.steps) == {VISION_ATTN, VISION_POOL}
        _admit(lora_pool, step, "r", adapter)
        got = _encode(sub)
    else:
        got = _encode_leased(sub, lora_pool)
    want = _encode(_vision_node(tower(ref if adapter else None)))
    assert got.shape == (PATCHES // 4, H.HIDDEN)
    # the tower ropes q and k in fp32 (as upstream), so merged and unmerged round apart
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    if adapter is not None:  # control: the adapter moves the output far past the tolerance
        assert (want - _encode(_vision_node(tower()))).abs().max() > 1e-3


def test_qwen3_5_compiled_patch_embed_with_an_adapter_row_matches_eager(tmp_path):
    """The bound patch projection (its GEMM plus the delta) compiled inside the
    ``model.embed`` region, as ``compile_regions`` compiles it (dynamic in the patch
    count): equal to eager with an adapter row, at two patch counts."""
    path, _ = write_vision_adapter(tmp_path / "v")
    lora_pool = _vision_pool({"v": path})
    sub = _vision_node(tower(), {VISION_POOL: lora_pool})
    torch._dynamo.reset()
    compiled = torch.compile(sub.model.embed, dynamic=True, backend="inductor")
    for i, grids in enumerate(([(1, 4, 4)], GRIDS)):
        rid, inp = f"r{i}", _prompt(sub, grids)
        lora, ctx = _admit(lora_pool, engine_step(sub, "encode", [rid], [inp]), rid, "v")
        assert lora_pool.active
        kwargs = sub.preprocess("encode", _engine(rid), [inp])
        args = [sub._normalize(kwargs["pixel_values"]), *(kwargs[k] for k in ("indices", "weights", "position_ids"))]
        with torch.no_grad():
            want, got = sub.model.embed(*args), compiled(*args)
        lora_pool.commit(lora, ctx)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_qwen3_5_text_only_adapter_holds_no_vision_slot(tmp_path):
    """An adapter with nothing for the tower is empty for the vision pool, known from its
    header through the linked specs: its rows are admitted with the pool full and address
    the zero adapter."""
    path, _ = write_vision_adapter(tmp_path / "v")
    text, _ = H.write_peft_adapter(tmp_path / "t", 2, ("self_attn.q_proj",), text_only=True)
    lora_pool = _vision_pool({"v": path, "t": text}, max_slots=1)
    sub = _vision_node(tower(), {VISION_POOL: lora_pool})

    def encode(rid, adapter):
        lora_pool.ingest_request(rid, LoraReqConfig(adapter=adapter))
        assert lora_pool.admit_retrieve(rid, "vision_encoder", "encode", None).ready
        ctx = StepContext(request_ids=[rid], graph_walk="encode", slot=0, capture=False)
        assert lora_pool.admit(engine_step(sub, "encode", [rid], [_prompt(sub)]).steps[VISION_POOL], ctx).ok
        return lora_pool.slot_of(rid)

    assert encode("r0", "v") == 1  # the one slot, held
    assert encode("r1", "t") == 0 and encode("r2", "t") == 0  # ready with the pool full
    assert lora_pool.slot_state(1).adapter == "v" and lora_pool.slot_state(1).refcount == 1


# --- Qwen3.5: the tied head ------------------------------------------------------------------------

def test_qwen3_5_tied_head_and_embedding_keep_each_delta_on_its_own_side(tmp_path):
    """0.8B / 2B / 4B tie the head to the embedding. PEFT adapts the two modules apart:
    the embedding takes only its delta, the head only its own, the shared table neither."""
    embed = f"{H.TEXT}embed_tokens"
    path, ref = H.make_adapter(tmp_path / "h.safetensors", {"lm_head": (64, H.HIDDEN), embed: (H.HIDDEN, 64)},
                               4, 8.0, 21, embedding=(embed,))
    base = {k: v for k, v in H.hf_text_weights().items() if k != "lm_head.weight"}
    model = H.build_stack(base, config=dataclasses.replace(H.tiny_config(), tie_word_embeddings=True))
    assert model.lm_head.weight is model.model.embed_tokens.weight
    lora_pool = H.pool(H.lora_spec({"h": path}))
    H.bind(model, H._Rows(), {LORA_RESOURCE_KEY: lora_pool})
    H.plan([lora_pool], [("r0", "h", 1), ("r1", "h", 1), ("r2", "h", 1)])  # three decode rows
    ids, hidden = torch.tensor([1, 2, 60]), H.rand(3, H.HIDDEN, seed=4)
    with torch.no_grad():
        embeds, logits = model.model.embed_tokens(ids), model.lm_head(hidden)
    table = base[embed + ".weight"]
    torch.testing.assert_close(embeds, H.merged(base, {embed: ref[embed]}, (embed,))[embed + ".weight"][ids])
    a, b, s = ref["lm_head"]
    torch.testing.assert_close(logits, hidden @ table.t() + s * (hidden @ a.t()) @ b.t())
    assert torch.equal(model.lm_head.weight, table)


def test_qwen3_5_vision_prompt_text_takes_its_embedding_delta_in_a_padded_step(tmp_path):
    """A vision prompt's text and sentinels take their adapter's embedding delta in the
    step's forward, also when a capture bucket pads the step with a dummy row: three image
    prompts on the bs-4 bucket, against merged weights. The image rows are spliced in at
    their pads as they are."""
    from mstar.model.keys import ROPE
    from mstar.model.multimodal import vision_encoder
    from mstar.model.qwen3_5.config import ATTN, SAMPLER
    from mstar.model.qwen3_5.submodules import LLMSubmodule

    embed = f"{H.TEXT}embed_tokens"
    path, ref = H.make_adapter(tmp_path / "e.safetensors", {embed: (H.HIDDEN, 64)}, 4, 8.0, 41, embedding=(embed,))
    start, end, pad = 60, 61, 62
    config = dataclasses.replace(H.tiny_config(), vision_start_token_id=start, vision_end_token_id=end,
                                 image_token_id=pad, mrope_section=[2, 1, 1])
    base = H.hf_text_weights()
    lora_pool = H.pool(H.lora_spec({"e": path}))
    encoder = vision_encoder()
    llm = LLMSubmodule(H.build_stack(base, config=config), config, vision_config(), (encoder,))
    llm.bind_node_resources({LORA_RESOURCE_KEY: lora_pool})
    # the decoder stack, head, last-token select and sampler stubbed: the forward's
    # embedded and spliced step is what reaches the stack
    H._stub_cores(llm, H._Rows(), {
        ROPE: SimpleNamespace(position=lambda rid, label: 0, pos_ids=lambda label: torch.zeros(64)),
        ATTN: SimpleNamespace(select_last_hidden=lambda hidden, label: hidden),
        SAMPLER: SimpleNamespace(sample=lambda rids, logits: logits),
    })

    table = H.merged(base, {embed: ref[embed]}, (embed,))[embed + ".weight"]
    rows, want = [], []
    for i, grid in enumerate([(1, 4, 4), (1, 2, 4), (1, 4, 2)]):
        texts = [torch.tensor([1 + i, 5]), torch.tensor([7, 8 + i, 9])]
        n = grid[1] * grid[2] // 4
        image = H.rand(n, H.HIDDEN, seed=50 + i)
        ids = torch.cat([texts[0], torch.tensor([start]), torch.full((n,), pad), torch.tensor([end]), texts[1]])
        layout = {"offset": [3], "tokens": [n], "output": [encoder.output], "grid": [list(grid)]}
        fwd_info = SimpleNamespace(request_id=f"r{i}", rid_handle=i, step_metadata={MEDIA_LAYOUT: layout})
        # prepare_inputs runs outside the planned step, before the plan below
        rows.append(llm._media_inputs(fwd_info, {"text_inputs": [ids], encoder.output: [image]}))
        want += [table[texts[0]], table[[start]], image, table[[end]], table[texts[1]]]
    (config_v,) = [c for c in llm.get_accelerator_graph_configs(torch.device("cpu"))
                   if c.capture_graph_walk == "prefill_vision"]
    padded = [*rows, *config_v.get_node_inputs(1, 0)]
    assert len(padded) == 4 and padded[-1].input_seq_len == 0

    seen = []
    llm.model.forward = lambda embeds, **_: seen.append(embeds) or embeds
    llm.model.logits = lambda hidden: hidden
    rids = [f"r{i}" for i in range(4)]
    engine = SimpleNamespace(captured=False, request_ids=rids, resources={})
    H.plan([lora_pool], [(f"r{i}", "e", row.input_seq_len) for i, row in enumerate(rows)])
    step = engine_step(llm, "prefill_vision", rids, padded)
    step.set_ctx(StepContext(request_ids=tuple(rids), graph_walk="prefill_vision", slot=0, capture=False))
    step.begin_calls()
    with torch.no_grad():
        llm._forward("prefill_vision", engine, **llm.preprocess("prefill_vision", engine, padded))
    step.end_calls()
    torch.testing.assert_close(seen[0], torch.cat(want))
