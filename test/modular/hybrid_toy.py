"""A tiny hybrid model, two GDN layers around one attention layer (as Qwen3.5
interleaves them), verifying drafts on the real `Engine` with real recurrent,
linear-attention, KV, position and sampler resources, on the CPU through
`gdn_cpu`'s and `qwen3_cpu`'s kernel stand-ins. Its KV and GDN state are declared
on the state contract, as Qwen3.5's are: the layers call their handles, and a
verifying node's GDN Value declares a verify span, which its `settle` takes back.

Its drafter proposes a reference continuation, spoiled where a test says, so a
step accepts any count the test chooses; the output must still be plain greedy
decoding's, which a dense, engine-free run of the same weights gives
(`reference_greedy`): every GDN state recomputed from zeros over the whole
sequence, so a rejected token left in a slot would show.

Everything runs in float32 (the GDN pool's state dtype), so a parity check
uses the margin rule: where two runs differ, the reference's top-2 margin there
must be a near-tie.
"""
from __future__ import annotations

import types
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from spec_toy import Driver, _batch
from torch import nn

from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.engine import Engine
from mstar.engine.precision import NodePrecision, apply_precision
from mstar.engine.resources.draft.config import DRAFT_METHODS, DraftConfig, DraftMethod
from mstar.engine.resources.draft.drafter import (
    ChunkBoundary,
    Drafter,
    DrafterDecl,
    DrafterNeeds,
    TargetOutput,
    VerifyNode,
    drafter_resources,
)
from mstar.engine.resources.kv.config import KVSpec
from mstar.engine.resources.recurrent.config import DeltaNetGeometry, RecurrentStateSpec
from mstar.engine.resources.sampler.config import SamplerSpec, SamplerStep
from mstar.engine.resources.step import Segment, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Causal,
    CausalConv,
    Entry,
    KVEntry,
    Positions,
    Read,
    Rope,
    TensorType,
    Value,
)
from mstar.engine.state import GatedDeltaNet as GatedDeltaNetOp
from mstar.model.base import KVLabel, PrefixKeys
from mstar.model.components.attention import Attention
from mstar.model.components.linear_attn import GatedDeltaNet, GDNProjLayout
from mstar.model.components.norm import RMSNorm
from mstar.model.submodule_base import (
    ARNodeInputs,
    ARNodeSubmodule,
    BatchedModelOutput,
    DeviceLoopback,
    TokenStop,
)

NODE = "LLM"
VOCAB = 64
STOP = 63
PAGE = 4
# the stack: kind of each layer, in order; a layer's index is its id in the arrays that declare it
LAYERS = ("gdn", "attn", "gdn")
KV, GDN_STATE, LINEAR_ATTN = "kv", "gdn_state", "linear_attn"
ROPE_THETA = 10_000.0


@dataclass(frozen=True)
class Shapes:
    """Where the toy runs, and in what shapes."""
    hidden: int = 32
    geometry: DeltaNetGeometry = DeltaNetGeometry(
        num_k_heads=1, num_v_heads=2, head_k_dim=8, head_v_dim=8, conv_kernel_size=4,
    )
    attn_heads: int = 2
    attn_head_dim: int = 16
    dtype: torch.dtype = torch.float32
    device: str = "cpu"
    page: int = PAGE


CPU_SHAPES = Shapes()
# the GDN layers' params FlashInfer's kernels take in fp32, which Qwen3.5's policy keeps so too
FP32_MODULES = ("*.mixer.A_log", "*.mixer.dt_bias", "*.mixer.norm.weight")
# what FlashInfer's and FA3's kernels take: head dims of 128, a bf16 model on an fp32 state
CUDA_SHAPES = Shapes(
    hidden=256, geometry=DeltaNetGeometry(num_k_heads=1, num_v_heads=2, head_k_dim=128, head_v_dim=128,
                                          conv_kernel_size=4),
    attn_heads=2, attn_head_dim=128, dtype=torch.bfloat16, device="cuda", page=16,
)


class Block(nn.Module):
    """A pre-norm residual mixer: ``x + mixer(norm(x))``."""

    def __init__(self, kind: str, shapes: Shapes, layer: int):
        super().__init__()
        self.kind = kind
        self.norm = RMSNorm(shapes.hidden)
        if kind == "gdn":
            g = shapes.geometry
            self.mixer = GatedDeltaNet(
                hidden_size=shapes.hidden, num_k_heads=g.num_k_heads, num_v_heads=g.num_v_heads,
                head_k_dim=g.head_k_dim, head_v_dim=g.head_v_dim, conv_kernel_size=g.conv_kernel_size,
                state_key=GDN_STATE, layer=layer,
            )
        else:
            self.mixer = Attention(
                hidden_size=shapes.hidden, num_heads=shapes.attn_heads, num_kv_heads=1,
                head_dim=shapes.attn_head_dim, rope_theta=ROPE_THETA, attn_key="attn", kv_key=KV, pos_key="rope",
                layer=layer,
            )


class TinyHybrid(nn.Module):
    def __init__(self, seed: int = 0, shapes: Shapes = CPU_SHAPES):
        super().__init__()
        hidden = shapes.hidden
        self.embed = nn.Embedding(VOCAB, hidden)
        self.blocks = nn.ModuleList(Block(kind, shapes, layer) for layer, kind in enumerate(LAYERS))
        self.norm = RMSNorm(hidden)
        self.head = nn.Linear(hidden, VOCAB, bias=False)
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith("norm.weight"):
                    p.fill_(1.0)
                elif name.endswith(("A_log", "dt_bias")):
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.3)
                else:
                    p.copy_(torch.randn(p.shape, generator=gen) / max(p.shape[-1], 1) ** 0.5)
        # FlashInfer's GDN kernels take A_log, dt_bias and the gated norm's weight in fp32: the policy's islands
        apply_precision(self.to(device=shapes.device), NodePrecision(shapes.dtype, fp32_modules=FP32_MODULES))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Logits of every token. On the engine each layer calls its array's handle; the dense reference
        (`dense_net`) binds no handle, so its attention takes the resource cursors."""
        x = self.embed(ids)
        for block in self.blocks:
            mixer = block.mixer
            if block.kind == "attn" and mixer.state is None:
                mixer.attend.bind_step("main")
                mixer.attend.set_layer_idx(0)
            x = x + mixer(block.norm(x))
        return self.head(self.norm(x))


class ForcedDrafter(Drafter):
    """Drafts each row's ``reference`` continuation from its anchor's position,
    spoiling draft ``j`` where ``spoil(j)``."""

    needs = DrafterNeeds(chunk_boundary=ChunkBoundary.NONE)

    def __init__(self, reference: dict[int, list[int]], spoil=lambda j: False):
        self.reference, self.spoil = reference, spoil

    def propose(self, inputs) -> torch.Tensor:
        k, n = inputs.num_draft_tokens, len(inputs.request_ids)
        anchors = inputs.resources["rope"].pos_ids("main").view(n, k + 1)[:, 0].tolist()
        rows = []
        for rid, at in zip(inputs.request_ids, anchors, strict=True):
            seq = self.reference[rid]
            row = [seq[at + 1 + j] if at + 1 + j < len(seq) else 0 for j in range(k)]
            rows.append([(t + 1) % VOCAB if self.spoil(j) else t for j, t in enumerate(row)])
        return torch.tensor(rows, dtype=torch.long)


class TableDrafter(Drafter):
    """Drafts from a device table keyed by the anchor's position and token, built
    from reference continuations: pure tensor ops, so a captured verify step
    replays it (a host-side drafter would run once, at capture)."""

    needs = DrafterNeeds(chunk_boundary=ChunkBoundary.NONE)

    def __init__(self, reference: dict[int, list[int]], k: int, spoil=lambda j: False, device="cpu",
                 positions: int = 256, prompts: dict[int, list[int]] | None = None):
        """``prompts``: where each reference's anchors start (its prompt's
        positions are never anchors, and would collide with another row's)."""
        table = torch.zeros(positions, VOCAB, k, dtype=torch.long)
        owner: dict[tuple[int, int], list[int]] = {}
        for rid, seq in reference.items():
            start = len(prompts[rid]) if prompts is not None else 0
            for at in range(start, len(seq) - 1):
                row = [seq[at + 1 + j] if at + 1 + j < len(seq) else 0 for j in range(k)]
                drafts = [(t + 1) % VOCAB if spoil(j) else t for j, t in enumerate(row)]
                if prompts is not None and owner.setdefault((at, seq[at]), drafts) != drafts:
                    raise ValueError(f"two references draft differently from token {seq[at]} at {at}")
                table[at, seq[at]] = torch.tensor(drafts)
        self.table = table.to(device)

    def propose(self, inputs) -> torch.Tensor:
        k = inputs.num_draft_tokens
        anchor = inputs.input_ids.reshape(-1).long()
        n = anchor.shape[0]
        at = inputs.resources["rope"].pos_ids("main")[: n * (k + 1)].view(n, k + 1)[:, 0].long()
        return self.table[at.clamp(max=self.table.shape[0] - 1), anchor]


class HybridLM(ARNodeSubmodule):
    """Verifies ``k`` drafts a decode step, or with no drafter decodes plainly,
    one token a step: the same build's spec-off run."""
    DECODE_CAPTURE_BATCH_SIZES = [1, 2, 4]
    PREFILL_TOKEN_BUCKETS = [16, 32]

    def __init__(self, net: TinyHybrid, k: int, drafter, accelerator_graph: bool = False):
        super().__init__()
        self.net, self.k, self.drafter = net, k, drafter
        self.verifies = drafter is not None
        self.block = k + 1 if self.verifies else 1
        self.accelerator_graph = accelerator_graph
        self.token_stop = TokenStop(
            loop="decode_loop", buffer="new_token", stop_ids=frozenset({STOP}), sampler="sampler",
            walk="decode", prefill_walks=frozenset({"prefill"}),
        )
        self.device_loopback = DeviceLoopback(walk="decode", signal="ids", sampler="sampler", buffer="new_token")

    def prepare_inputs(self, graph_walk, fwd_info, inputs, has_loopback=False, **kwargs):
        if (row := self.uniform_row_inputs(graph_walk, has_loopback)) is not None:
            return row
        # the toy's driver routes host tensors
        ids = inputs["ids"][0].reshape(-1).to(self.net.embed.weight.device)
        if graph_walk == "prefill":
            return ARNodeInputs(input_ids=ids, input_seq_len=ids.numel())
        return ARNodeInputs(input_ids=ids[-1:], input_seq_len=self.block)

    def can_batch(self, batch, model_inputs):
        return True

    def resident_walks(self) -> frozenset[str]:
        # decode's preprocess reads only the loop-back tokens; tables need a capture
        return frozenset({"decode"}) if self.accelerator_graph else frozenset()

    def get_accelerator_graph_configs(self, device, tp_world_size: int = 1):
        from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig, PackedAcceleratorGraphConfig

        if not self.accelerator_graph:
            return []

        def ids(n: int) -> ARNodeInputs:
            return ARNodeInputs(input_ids=torch.zeros(n, dtype=torch.long, device=device), input_seq_len=n)

        return [
            BatchedAcceleratorGraphConfig(
                capture_graph_walk="decode",
                single_request_inputs=ARNodeInputs(
                    input_ids=torch.zeros(1, dtype=torch.long, device=device), input_seq_len=self.block,
                ),
                capture_batch_sizes=self.DECODE_CAPTURE_BATCH_SIZES,
            ),
            PackedAcceleratorGraphConfig(
                capture_graph_walk="prefill", capture_token_lengths=self.PREFILL_TOKEN_BUCKETS,
                make_node_input=ids, capture_batch_sizes=[1, 2],
            ),
        ]

    def declare_step(self, graph_walk, request_ids, inputs, **kwargs):
        # a verify step's attention kernel, the sampler's one row a request and the GDN Value's verify flag are
        # the engine's to add (`drafter_step`)
        segments = [Segment(rid, "main", inp.input_seq_len) for rid, inp in zip(request_ids, inputs, strict=True)]
        return SubmoduleStep(
            steps={"sampler": SamplerStep(apply_penalty=False)},
            segments=segments,
            state={KV: ArrayStep(), GDN_STATE: ArrayStep()},
        )

    def preprocess(self, graph_walk, engine_inputs, inputs):
        if graph_walk == "prefill":
            return {"ids": torch.cat([inp.input_ids for inp in inputs])}
        return {"ids": self.loopback_inputs(engine_inputs, inputs)["input_ids"]}

    def forward(self, graph_walk, engine_inputs, ids, **kwargs):
        return self.forward_batched(graph_walk, engine_inputs, ids, **kwargs)

    def forward_batched(self, graph_walk, engine_inputs, ids, **kwargs):
        rids = engine_inputs.request_ids
        if graph_walk == "prefill":
            hidden = self.net(ids)
            # each prompt's last row, by the attention resource's plan (a captured step's included)
            last = engine_inputs.resources["attn"].select_last_hidden(hidden, label="main")
            # the prompt step is greedy here
            tokens = last.argmax(-1)
            return BatchedModelOutput(
                per_rid_outputs={rid: {"new_token": [tokens[i: i + 1]]} for i, rid in enumerate(rids)},
            )
        n = len(rids)
        if not self.verifies:
            tokens = self._draw(engine_inputs, self.net(ids.view(n)))
            return BatchedModelOutput(row_outputs={"new_token": tokens}, check_stop_buffers={"new_token": tokens})
        result = self.draft_verify_step(engine_inputs, ids.view(n), lambda block: TargetOutput(self.net(block)))
        return self.verify_output(result)

    @torch.compiler.disable
    def _draw(self, engine_inputs, logits: torch.Tensor) -> torch.Tensor:
        return engine_inputs.resources["sampler"].sample(list(engine_inputs.request_ids), logits=logits)


# the toy drafters load no checkpoint: a method of the toy's own, as a model serving another drafter passes
SCRIPTED = {**DRAFT_METHODS, "scripted": DraftMethod("scripted", needs_model=False)}


class HybridModel:
    """What `Engine.load_model` and validation read of a model."""

    def __init__(self, k: int, mode: str = "synchronous", stop=None, verifies: bool = True, prefix: bool = False,
                 shapes: Shapes = CPU_SHAPES):
        self.config = DraftConfig.parse({"method": "scripted", "num_draft_tokens": k, "mode": mode}, SCRIPTED)
        self._stop, self._verifies, self._prefix, self._shapes = stop, verifies, prefix, shapes

    def verify_nodes(self):
        if not self._verifies:
            return []
        loopback = DeviceLoopback(walk="decode", signal="ids", sampler="sampler", buffer="new_token")
        return [VerifyNode(NODE, "decode", self.config, ForcedDrafter.needs, token_stop=self._stop,
                           device_loopback=loopback)]

    def checkpoint_path(self):
        return None

    def declare_state(self):
        """Its KV array (the attention layer's) and its GDN Value, whose verify span is the verify block when it
        verifies, so the GDN update's `settle` takes the rejected tokens back. The sampler is a spec."""
        shapes, g = self._shapes, self._shapes.geometry
        gdn = Entry({
            "state": TensorType((g.num_v_heads, g.head_k_dim, g.head_v_dim), dtype=torch.float32),
            "conv": TensorType((g.conv_dim, g.conv_kernel_size - 1), dtype=None),
        })
        return [
            Array(
                KV, nodes={NODE}, layers=frozenset(i for i, kind in enumerate(LAYERS) if kind == "attn"),
                entry=KVEntry(heads=1, head_dim=shapes.attn_head_dim), max_len=256,
                positions=Positions(rope=Rope(theta=ROPE_THETA)),
                reads={"attn": Read(mask=Causal(), op=Attend(q_heads=shapes.attn_heads))},
            ),
            Value(
                GDN_STATE, nodes={NODE}, layers=frozenset(i for i, kind in enumerate(LAYERS) if kind == "gdn"),
                entry=gdn, updates={"conv": CausalConv(), LINEAR_ATTN: GatedDeltaNetOp(qk_l2norm=True)},
                verify_span=self.config.block if self._verifies else 1,
            ),
        ]

    def kernel_settings(self):
        return {}

    def preprocess_fingerprint(self):
        return ""

    def get_graph_walk_graphs(self):
        return {walk: SimpleNamespace(get_nodes=lambda: [NODE]) for walk in ("prefill", "decode")}

    def kv_labels(self):
        # with a prefix cache, the prompt keys its pages (a verifying decode walk keys none)
        keys = PrefixKeys(tensor="ids", walks=("prefill", "decode"), growth=True) if self._prefix else None
        return {"kv": {"main": KVLabel(growth=(("decode", "decode_loop"),), keys=keys)}}

    def chunking_policy_of(self):
        return {}

    def rebuild_policies(self):
        # no node rebuilds a dropped request (`Engine._check_rebuild_policies`)
        return {}

    def __getattr__(self, name):
        if name.startswith("get_") or name.endswith("_of"):
            return lambda *a, **kw: {}
        raise AttributeError(name)


class _HybridDecl(DrafterDecl):
    """The toy's drafters as the node declares them: no resources of their own."""
    needs = DrafterNeeds(chunk_boundary=ChunkBoundary.NONE)

    def node_resources(self, nodes):
        return []


def specs(k: int, shapes: Shapes = CPU_SHAPES, verifies: bool = True, prefix: bool = False, offload: bool = False):
    """The node's specs: its declared state's (`node_resources`), sized for the toy, and its sampler, through
    `drafter_resources` when it verifies, which holds the KV slack past the 256-token limit and makes the sampler
    a verifying one."""
    from mstar.engine.resources.attn.config import AttentionSpec
    from mstar.engine.state.adapters import node_resources

    declared = []
    for spec in node_resources(HybridModel(k, verifies=verifies, prefix=prefix, shapes=shapes)):
        if isinstance(spec, AttentionSpec) and shapes.device == "cpu":
            from qwen3_cpu import CPUAttentionSpec

            spec = CPUAttentionSpec(resource_key=spec.resource_key, nodes=spec.nodes, config=spec.config)
        if isinstance(spec, KVSpec):
            spec.config.max_num_pages, spec.config.page_size = 256, shapes.page
            spec.config.prefix_cache_salt = "toy" if prefix else None
            # host pages a request's KV offloads to (`Engine.offload_request`)
            spec.config.cpu_offload_pages = 256 if offload else 0
        if isinstance(spec, RecurrentStateSpec):
            # prompt snapshots at the KV cache's page boundaries, which a prefix hit restores
            spec.config.max_slots, spec.config.prefix_slots = 16, 8 if prefix else 0
        declared.append(spec)
    declared.append(SamplerSpec("sampler", {NODE}, vocab_size=VOCAB, enable_repetition_penalty=False))
    if not verifies:
        return declared
    config = DraftConfig.parse({"method": "scripted", "num_draft_tokens": k}, SCRIPTED)
    return drafter_resources(declared, _HybridDecl(), {NODE}, config)


def engine(k: int, drafter, mode: str = "synchronous", seed: int = 0, shapes: Shapes = CPU_SHAPES,
           captured: bool = False, prefix: bool = False, offload: bool = False) -> Engine:
    """The toy on the real Engine; ``drafter=None`` decodes plainly (``k`` unused).
    ``prefix``: a prefix cache over the KV pages and the pool's prompt snapshots
    (requests must then come in through `add_keyed`)."""
    verifies = drafter is not None
    sub = HybridLM(TinyHybrid(seed, shapes), k, drafter, accelerator_graph=captured)
    cpu = shapes.device == "cpu"
    eng = Engine(graph_runtime=None)
    eng.load_model(
        {NODE: sub}, specs(k, shapes, verifies, prefix, offload), WorkerParallelGroups(num_workers=1, global_rank=0),
        _indexed(shapes.device), transfer_engine_info=None,
        node_precisions={NODE: NodePrecision(shapes.dtype, fp32_modules=FP32_MODULES, autocast=not cpu)},
        model=HybridModel(k, mode, sub.token_stop, verifies, prefix, shapes),
    )
    if captured:
        eng.warmup()
    else:
        eng._resources["sampler"].build_accelerator_graph_buffers([], 8, 256)
    return eng


def add_keyed(driver: Driver, rid: int, prompt: list[int], max_tokens: int, k: int, page: int) -> int:
    """A request whose prompt pages are keyed (as a model's ``process_prompt``
    declares them), looked up in the prefix cache as the worker does, then its
    prompt step. Returns the prefix tokens it hit."""
    from spec_toy import _take_sampler_row

    from mstar.engine.resources.kv.config import KVReqConfig, PrefixSpan, StreamLayout
    from mstar.engine.resources.kv.keys import chain
    from mstar.engine.resources.sampler.config import SamplingReqConfig
    from mstar.model.submodule_base import ARNodeInputs

    eng = driver.eng
    whole = len(prompt) // page
    kv = KVReqConfig(
        prefix_keys={"main": chain([prompt[at: at + page] for at in range(0, whole * page, page)])},
        prefix_tail={"main": prompt[whole * page:]},
        kv_layout={"main": StreamLayout(
            spans=(PrefixSpan(len(prompt), len(prompt), "prefill"),), growth=(("decode_loop", 1),),
            scratch=2 * (k + 1), keyed_spans=1,
        )},
        loop_caps={"decode_loop": max_tokens},
    )
    sampling = SamplingReqConfig(temperature=0)
    sampling.apply_conductor_config(seed=0)
    eng.add_request(rid, {"kv": kv, "sampler": sampling})
    _take_sampler_row(eng, rid)
    inputs = ARNodeInputs(input_seq_len=len(prompt))
    # every request asks: it also tells the pool which streams the cache keys
    prefix = eng._runner.resolve_cached_prefix(rid, NODE, "prefill", inputs)
    if prefix is not None:
        eng._runner.apply_cached_prefix(rid, NODE, "prefill", inputs, prefix)
    driver.out[rid] = []
    driver._max = {**getattr(driver, "_max", {}), rid: max_tokens}
    batch = _batch("prefill", {rid: torch.tensor(prompt)}, driver._max)
    eng.prepare_inputs(batch)
    out = eng.exec_and_postprocess(batch)
    assert batch.admit_error is None, batch.admit_error
    driver.out[rid].append(int(out.per_rid_outputs[rid]["new_token"][0][0]))
    return 0 if prefix is None else prefix.tokens


class PlainDriver(Driver):
    """`spec_toy.Driver` for a plain run: one token a decode step."""

    def step(self, rids):
        batch = _batch("decode", {rid: torch.tensor([self.out[rid][-1]]) for rid in rids}, self._max)
        self.eng.prepare_inputs(batch)
        outputs = self.eng.exec_and_postprocess(batch)
        assert batch.admit_error is None, batch.admit_error
        tokens = outputs.check_stop_buffers["new_token"].reshape(-1).cpu().tolist()
        stopped = {}
        for i, rid in enumerate(rids):
            self.out[rid].append(tokens[i])
            stopped[rid] = tokens[i] == STOP or len(self.out[rid]) >= self._max[rid]
        return stopped


# ── the reference: no engine, every state from zeros ──


def _dense_gdn(mixer: GatedDeltaNet, hidden_states: torch.Tensor) -> torch.Tensor:
    """``mixer``'s forward over a whole sequence from zero state, with no handle: its projections, conv and
    delta rule written out."""
    import gdn_cpu

    n = hidden_states.shape[0]
    project = mixer._project_split if mixer.layout is GDNProjLayout.SPLIT else mixer._project_fused
    qkv, z, a, b = project(hidden_states)
    weight, bias = mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias
    width = weight.shape[1] - 1
    seq = torch.cat([qkv.new_zeros(width, qkv.shape[1]), qkv])
    qkv = F.silu(sum(weight[:, j] * seq[j: j + n] for j in range(width + 1)) + (0 if bias is None else bias))
    q, k, v = torch.split(qkv, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1)
    q = F.normalize(q.view(n, mixer.num_k_heads, mixer.head_k_dim), dim=-1)
    k = F.normalize(k.view(n, mixer.num_k_heads, mixer.head_k_dim), dim=-1)
    v = v.view(n, mixer.num_v_heads, mixer.head_v_dim)
    alpha = torch.exp(-torch.exp(mixer.A_log) * F.softplus(a + mixer.dt_bias))
    beta = torch.sigmoid(b)
    state = q.new_zeros(v.shape[1], v.shape[2], k.shape[2])
    core, _ = gdn_cpu.delta_rule(q, k, v, alpha, beta, state, k.shape[-1] ** -0.5)
    return mixer.out_proj(mixer.norm(core, z).reshape(n, mixer.value_dim))


def dense_net(seed: int = 0, like: TinyHybrid | None = None) -> TinyHybrid:
    """`TinyHybrid` with no engine, every state recomputed from zeros, on the
    CPU in float32; ``like``'s weights when given (a device model's)."""
    from qwen3_cpu import _DenseAttention, _DensePositions, copy_weights

    net = TinyHybrid(seed).eval()
    if like is not None:
        net = TinyHybrid(seed, Shapes(**{**CUDA_SHAPES.__dict__, "dtype": torch.float32, "device": "cpu"})).eval()
        copy_weights(net, like)
    attn, pos = _DenseAttention(), _DensePositions()
    for block in net.blocks:
        if block.kind == "gdn":
            block.mixer.forward = types.MethodType(_dense_gdn, block.mixer)
        else:
            block.mixer.bind_resources({"attn": attn, KV: attn, "rope": pos})
    return net


@torch.no_grad()
def margin_at(seq: list[int], like: TinyHybrid | None = None) -> float:
    """The dense reference's top-2 log-prob margin for the token after ``seq``."""
    top = dense_net(like=like)(torch.tensor(seq))[-1].log_softmax(-1).topk(2).values
    return float(top[0] - top[1])


def reference_greedy(prompt: list[int], max_tokens: int, seed: int = 0, margins: list | None = None,
                     like: TinyHybrid | None = None) -> list[int]:
    """Plain greedy decoding of `dense_net`."""
    net = dense_net(seed, like)
    seq, out = list(prompt), []
    with torch.no_grad():
        while len(out) < max_tokens:
            logp = net(torch.tensor(seq))[-1].log_softmax(-1)
            top = logp.topk(2)
            if margins is not None:
                margins.append(float(top.values[0] - top.values[1]))
            token = int(top.indices[0])
            out.append(token)
            seq.append(token)
            if token == STOP:
                break
    return out


def _indexed(device) -> torch.device:
    """The device as a worker passes it: a GPU with its index (capture sets the device by index)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device
