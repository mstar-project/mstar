"""A tiny random-weight Qwen3 target, with or without a tiny random DSpark or EAGLE-3 drafter, on the real `Engine`,
its array and sampler, played synchronously as the worker plays a drafting node: a prompt step, then decode steps each
built after the last one's token cut. And the same target and drafter recomputed densely with no engine, the oracle
the engine's tokens and drafts are checked against.

On the CPU, FlashInfer's wrappers are dense torch math (`flashinfer_reference`) and the weights are float64, so a
verify block and a one-token step agree far below the gap between a token's top two logits; every comparison also
asserts that gap (`MARGIN`), so a near tie fails loudly instead of flipping a token.
"""
from __future__ import annotations

import json
from array import array
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.engine import Engine, ExecutingBatch
from mstar.engine.precision import NodePrecision
from mstar.engine.resources.base import Rebuild
from mstar.engine.resources.kv.config import KVReqConfig, KVSpec
from mstar.engine.resources.sampler.config import SamplingReqConfig
from mstar.engine.resources.step import StepContext
from mstar.engine.state.adapters import node_resources
from mstar.engine.verify_cut import VERIFY_TOKENS
from mstar.model.submodule_base import HostRows

NODE = "LLM"
PREFILL = "prefill_text"
DECODE = "decode"
PAGE = 4
VOCAB = 97
STOP = 96
MASK = 95
DTYPE = torch.float64
# the smallest top-2 log-prob gap a compared token may have: a hundred times float32 attention's rounding
MARGIN = 1e-4

TARGET = dict(
    architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=32, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=48, vocab_size=VOCAB,
    rms_norm_eps=1e-6, rope_theta=10_000.0, max_position_embeddings=256, tie_word_embeddings=False,
    eos_token_id=STOP, torch_dtype="float32",
)
DSPARK = dict(
    architectures=["Qwen3DSparkModel"], model_type="qwen3", hidden_size=32, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=48, vocab_size=VOCAB,
    rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10_000.0, "rope_type": "default"},
    max_position_embeddings=256, block_size=4, markov_rank=8, mask_token_id=MASK,
    # the streams entering target layers 1 and 2 (the outputs of layers 0 and 1)
    target_layer_ids=[0, 1], dtype="float32", use_sliding_window=False,
)
# the speculators format; no layer ids, so it reads the default taps, the streams entering target layers 2, 1 and 0
EAGLE3 = dict(
    architectures=["Eagle3Speculator"], speculators_model_type="eagle3", draft_vocab_size=64,
    norm_before_residual=True, target_hidden_size=None,
    speculators_config={"algorithm": "eagle3", "proposal_methods": [
        {"proposal_type": "greedy", "speculative_tokens": 3}]},
    transformer_layer_config=dict(
        model_type="llama", hidden_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, intermediate_size=48, vocab_size=VOCAB, rms_norm_eps=1e-6, rope_theta=10_000.0,
        attention_bias=False, mlp_bias=False, hidden_act="silu",
    ),
)


def patch_cpu(monkeypatch, flashinfer: bool = True) -> None:
    """FlashInfer and the position resource's RoPE kernel as torch math (unless not ``flashinfer``: a device's own),
    no KV transfer engine, and a prompt's first token drawn on the CPU, where the sampler draws on CUDA or XPU only:
    argmax, as every request here is greedy. Every later token of a drafting node comes from the sampler's
    ``verify``, which runs on the CPU."""
    import sys

    from flashinfer_reference import reference_flashinfer

    from mstar.engine.resources.kv import manager as manager_mod
    from mstar.engine.resources.sampler import utils as sampler_utils

    class _NoTransfer:
        def __init__(self, *args, **kwargs):
            pass

        def get_kv_transfer_info(self, **kwargs):
            pass

        def remove_request(self, request_id):
            pass

        def cleanup(self):
            pass

    real = sampler_utils.sample_tokens

    def draw(logits, temperature=0.6, *args, **kwargs):
        if logits.device.type != "cpu":
            return real(logits, temperature, *args, **kwargs)
        assert bool((torch.as_tensor(temperature) == 0).all()), "the CPU draw is greedy only"
        return logits.argmax(-1)

    def rotate(q, k, pos_ids, cos_sin_cache, rotary_dim, interleave, rope_scale, rope_theta, *args, **kwargs):
        """The plain rotate-half RoPE an EAGLE-3 layer asks of the position resource, whose kernel is a device's
        only: in float64 angles, as the oracle's `_rope`."""
        assert cos_sin_cache is None and not interleave and rope_scale == 1 and rotary_dim in (None, q.shape[-1])
        for x in (q, k):
            x.copy_(_rope(x.double(), pos_ids, rope_theta))

    if flashinfer:
        import mstar.engine.resources.position.rope  # noqa: F401  (registers the op)

        monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
        # not on a device: capturing there imports inductor, whose decomposition table reads every op under
        # torch.ops, and a plain function in the op's place breaks it
        monkeypatch.setattr(torch.ops.mstar, "rope_apply_qk_inplace", rotate)
    monkeypatch.setattr(manager_mod, "KVTransferManager", _NoTransfer)
    monkeypatch.setattr(sampler_utils, "sample_tokens", draw)


def write_checkpoints(root: Path, target: dict | None = None, dspark: dict | None = None) -> tuple[Path, Path]:
    """Config-only checkpoint directories of the target and the drafter."""
    paths = []
    for name, config in (("target", {**TARGET, **(target or {})}), ("dspark", {**DSPARK, **(dspark or {})})):
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(config))
        paths.append(path)
    (paths[0] / "generation_config.json").write_text(json.dumps({"do_sample": False}))
    return paths[0], paths[1]


def write_eagle3(root: Path, change: dict | None = None, layer: dict | None = None) -> Path:
    """A config-only EAGLE-3 checkpoint directory, ``change`` over its top level and ``layer`` over its layer's."""
    config = {**EAGLE3, **(change or {})}
    config["transformer_layer_config"] = {**EAGLE3["transformer_layer_config"], **(layer or {})}
    path = root / "eagle3"
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    return path


def draft_block(drafter: Path, k: int, mode: str = "synchronous", *, method: str = "dspark") -> dict:
    return {"method": method, "model": str(drafter), "num_draft_tokens": k, "mode": mode}


def make_model(
    target: Path, drafter: Path | None = None, k: int | None = None, mode: str = "synchronous", *,
    method: str = "dspark",
):
    from mstar.model.qwen3.qwen3_model import Qwen3Model

    return Qwen3Model(str(target), draft=None if k is None else draft_block(drafter, k, mode, method=method))


def scrambled_d2t(draft_vocab: int, vocab: int) -> torch.Tensor:
    """A draft vocabulary's offsets that send draft id ``d`` to target id ``(7 d + 3) mod vocab``, every target id at
    most once where 7 doesn't divide ``vocab``."""
    assert vocab % 7, vocab
    ids = torch.arange(draft_vocab)
    return (ids * 7 + 3) % vocab - ids


def init_random(module: torch.nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float64) / max(p.shape[-1], 1) ** 0.5)


def _precision(device: str, dtype: torch.dtype) -> NodePrecision:
    """No autocast on the CPU (the norms would round through bfloat16); a device's ``dtype`` under autocast, as a
    served model runs."""
    return NodePrecision(dtype, autocast=torch.device(device).type != "cpu")


def build_node(model, seed: int = 0, device: str = "cpu", dtype: torch.dtype = DTYPE):
    """The node, the target's weights random from ``seed`` and the drafter's from ``seed + 1``; an EAGLE-3 drafter's
    token map scrambled (`scrambled_d2t`), so a draft id is never its target id."""
    precision = _precision(device, dtype)
    lm = model.build_lm(device, precision=precision)
    init_random(lm, seed)
    lm.requires_grad_(False).eval()
    drafter = None
    if model.drafter is not None:
        drafter = model.build_drafter(device, precision=precision)
        init_random(drafter, seed + 1)
    sub = model.make_submodule(lm, drafter)
    if model.draft_method == "eagle3":
        config = sub.drafter.config
        sub.drafter.map_tokens(scrambled_d2t(config.draft_vocab_size, config.vocab_size))
    return sub


def copy_weights(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    """``src``'s parameters into ``dst``'s by name, in ``dst``'s device and dtype: a float64 oracle of a bfloat16
    node computes on exactly its weights."""
    have = dict(src.named_parameters())
    with torch.no_grad():
        for name, p in dst.named_parameters():
            p.copy_(have[name].to(device=p.device, dtype=p.dtype))


def engine(model, seed: int = 0, device: str = "cpu", dtype: torch.dtype = DTYPE, max_num_pages: int = 256,
           prefix_cache: bool = False, sub=None, prepare=None, warmup: bool = False) -> tuple[Engine, object]:
    """The node on a real engine, with small pages so short prompts cross them. ``prepare(sub)`` edits the node
    before the engine sees it; ``warmup`` captures its graphs, as a server does on a device."""
    from mstar.engine.resources.sampler.config import SamplerSpec

    sub = sub if sub is not None else build_node(model, seed, device, dtype)
    if prepare is not None:
        prepare(sub)
    specs = node_resources(model)
    for spec in specs:
        if isinstance(spec, KVSpec):
            spec.config.page_size = PAGE
            spec.config.max_num_pages = max_num_pages
            if prefix_cache:
                spec.config.prefix_cache_salt = "qwen3"
        if isinstance(spec, SamplerSpec):
            # a greedy step takes each row's argmax, as it does past the one-kernel draw's vocabulary
            spec.greedy_capture = True
    eng = Engine(graph_runtime=None)
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    eng.load_model(
        {NODE: sub}, specs, WorkerParallelGroups(num_workers=1, global_rank=0), dev,
        transfer_engine_info=None, model=model, node_precisions={NODE: _precision(device, dtype)},
    )
    if warmup:
        eng.warmup()
    return eng, sub


class Driver:
    """Plays the worker synchronously: a prompt step, then decode steps, each built after the last was post-processed
    and, on a drafting node, cut (`Engine.cut_verify_step`), its input the last token of the row's last run."""

    def __init__(self, eng: Engine, model):
        self.eng, self.model = eng, model
        self.device = eng._device
        self.prompts: dict[int, list[int]] = {}
        self.out: dict[int, list[int]] = {}
        self.runs: dict[int, list[int]] = {}
        self.max: dict[int, int] = {}
        self.sampling: dict[int, SamplingReqConfig] = {}
        self.verifies = model.drafter is not None
        # each verify row's accepted drafts, in step order
        self.accepted: list[int] = []
        self.laid_out: dict[int, int] = {}

    def add(self, rid: int, prompt: list[int], max_tokens: int, ignore_eos: bool = False, keys=None) -> None:
        layout = self.model.kv_layout({}, len(prompt))["kv_cache"]["main"]
        kv = KVReqConfig()
        kv.apply_conductor_config(
            kv_layout={"main": layout.row()}, loop_caps=self.model.get_loop_caps(max_output_tokens=max_tokens),
            **(keys or {}),
        )
        sampling = SamplingReqConfig(temperature=0.0, top_k=0, top_p=1.0, ignore_eos=ignore_eos)
        sampling.apply_conductor_config(seed=rid)
        self.sampling[rid] = sampling
        self.eng.add_request(rid, {"kv_cache": kv, "sampler": sampling})
        sampler = self.eng._resources["sampler"]
        if sampler.ask(rid, NODE, PREFILL) is not None:
            sampler.reserve(rid, NODE, PREFILL, None)
        self.prompts[rid], self.out[rid], self.max[rid] = list(prompt), [], max_tokens

    def anchor_at(self, rid: int) -> int:
        """The position of the row's last emitted token, the anchor of its next verify block."""
        return len(self.prompts[rid]) + len(self.out[rid]) - 1

    def _batch(self, walk: str, ids: dict[int, list[int]]) -> ExecutingBatch:
        rids = list(ids)
        return ExecutingBatch(
            node_name=NODE,
            per_request_info={rid: SimpleNamespace(
                rid=rid, request_id=rid, rid_handle=rid, graph_walk=walk, max_tokens=self.max[rid],
                step_metadata={}, resource_configs={"sampler": self.sampling[rid]},
                update_publish_info=lambda published: None, dynamic_loop_iter_counts={},
            ) for rid in rids},
            step_context=StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False),
            per_request_input_tensors={
                rid: {"text_inputs": [torch.tensor(row, dtype=torch.long, device=self.device)]}
                for rid, row in ids.items()
            },
        )

    def prefill(self, rids: list[int], prefix_hit: bool = False) -> None:
        batch = self._batch(PREFILL, {rid: self.prompts[rid] for rid in rids})
        if prefix_hit:
            from mstar.model.submodule_base import ARNodeInputs

            for rid in rids:
                inputs = ARNodeInputs(input_seq_len=len(self.prompts[rid]))
                hit = self.eng._runner.resolve_cached_prefix(rid, NODE, PREFILL, inputs)
                assert hit is not None and hit.tokens > 0, "no prefix hit"
                self.eng._runner.apply_cached_prefix(rid, NODE, PREFILL, inputs, hit)
                self.hit = hit.tokens
        self.eng.prepare_inputs(batch)
        out = self.eng.exec_and_postprocess(batch)
        assert batch.admit_error is None, batch.admit_error
        self._finish(batch, out)
        for rid in rids:
            token = int(out.per_rid_outputs[rid]["new_token"][0].reshape(-1)[0])
            self.out[rid].append(token)
            self.runs[rid] = [token]

    def _finish(self, batch: ExecutingBatch, outputs) -> HostRows | None:
        """What the worker's postprocess does after the forward: the host rows, the token cut, the prefix keys."""
        host = None
        if outputs.check_stop_buffers is not None:
            rows = tuple(outputs.row_request_ids or batch.request_ids)
            host = HostRows(rows, {name: t.cpu() for name, t in outputs.check_stop_buffers.items()})
        if VERIFY_TOKENS in (outputs.check_stop_buffers or ()):
            self.eng.cut_verify_step(batch, outputs, host)
        self.eng.step_finished(batch, {
            rid: {name: [t.cpu() for t in ts] for name, ts in per.items()}
            for rid, per in outputs.per_rid_outputs.items()
        }, host_rows=host)
        self.eng.finalize_batch(batch)
        return host

    def step(self, rids: list[int]) -> dict[int, bool]:
        """One decode step over ``rids``; which rows stopped."""
        batch = self._batch(DECODE, {rid: self.runs[rid] for rid in rids})
        self.eng.prepare_inputs(batch)
        assert not batch.failed_requests, batch.failed_requests
        outputs = self.eng.exec_and_postprocess(batch)
        assert batch.admit_error is None, batch.admit_error
        host = self._finish(batch, outputs)
        stops = self.eng.check_stop_for_batch(batch, outputs.per_rid_outputs, host)
        stopped = {}
        for rid in rids:
            run = outputs.per_rid_outputs[rid]["new_token"][0].reshape(-1).cpu().tolist()
            self.out[rid] += run
            self.runs[rid] = run
            if self.verifies:
                stopped[rid] = bool(stops.get(rid))
            else:
                stopped[rid] = ((run[-1] == STOP and not self.sampling[rid].ignore_eos)
                                or len(self.out[rid]) >= self.max[rid])
        if self.verifies:
            self.accepted += host.buffers["verify_accepted"].tolist()[: len(rids)]
        return stopped

    def rebuild(self, rid: int) -> None:
        """Drop the row, then write its prompt and its reply so far in one prompt step."""
        sampled = self.out[rid]
        self.eng.drop_request(NODE, rid, len(self.prompts[rid]) + len(sampled) - 1)
        # the layout already holds what the row's last rebuild wrote
        self.eng.prepare_rebuild(NODE, rid, Rebuild(array("i", sampled[self.laid_out.get(rid, 0):])))
        self.laid_out[rid] = len(sampled) - 1
        batch = self._batch(PREFILL, {rid: self.prompts[rid] + sampled[:-1]})
        batch.step_context = replace(batch.step_context, rebuild_rids=frozenset({rid}))
        self.eng.prepare_inputs(batch)
        outputs = self.eng.exec_and_postprocess(batch)
        assert batch.admit_error is None, batch.admit_error
        self._finish(batch, outputs)
        self.eng.land_rebuild(NODE, rid)

    def run(self, rids: list[int], max_steps: int = 400, remove: bool = True) -> dict[int, list[int]]:
        live = [rid for rid in rids if not (self.out[rid][-1] == STOP or len(self.out[rid]) >= self.max[rid])]
        for _ in range(max_steps):
            if not live:
                break
            stopped = self.step(live)
            live = [rid for rid in live if not stopped[rid]]
        assert not live, "rows still running"
        if remove:
            for rid in rids:
                self.eng.remove_request(rid)
        return {rid: self.out[rid] for rid in rids}


def decode(model, prompts: dict[int, list[int]], max_tokens: int, seed: int = 0, batched: bool = True,
           prepare=None, **engine_kw) -> tuple[dict[int, list[int]], Driver]:
    """Every prompt's reply on a fresh engine. ``prepare(sub, driver)`` wraps the node before any step runs."""
    eng, sub = engine(model, seed, **engine_kw)
    driver = Driver(eng, model)
    driver.sub = sub
    if prepare is not None:
        prepare(sub, driver)
    for rid, prompt in prompts.items():
        driver.add(rid, prompt, max_tokens)
    for group in ([list(prompts)] if batched else [[rid] for rid in prompts]):
        driver.prefill(group)
        driver.run(group)
    return driver.out, driver


def forced_drafts(reference: dict[int, list[int]] | None, spoil=lambda j: False, record: list | None = None):
    """A ``prepare`` that wraps the node's drafter: the real ``propose`` runs (its scratch adds and draft-block reads
    too), ``record`` gets ``(rows, anchor positions, its drafts)``, and each row then proposes its ``reference``
    continuation, draft ``j`` spoiled where ``spoil(j)`` (``reference`` None: the real drafts). A random drafter so
    exercises every accepted count."""

    def prepare(sub, driver):
        drafter, verify = sub.drafter, sub._verify
        real = drafter.propose
        rows: dict[str, list] = {}

        def _verify(engine_inputs, input_ids, **tensors):
            rows["rids"] = list(engine_inputs.request_ids)
            return verify(engine_inputs, input_ids, **tensors)

        def propose(anchor):
            drafts = real(anchor)
            n, k = drafts.shape
            rids = rows["rids"][:n]
            ats = [driver.anchor_at(rid) for rid in rids]
            if record is not None:
                record.append((rids, ats, drafts.clone()))
            if reference is None:
                return drafts
            forced = []
            for rid, at in zip(rids, ats, strict=True):
                seq = reference[rid]
                row = [seq[at + 1 + j] if at + 1 + j < len(seq) else 0 for j in range(k)]
                forced.append([(t + 1) % VOCAB if spoil(j) else t for j, t in enumerate(row)])
            return torch.tensor(forced, dtype=torch.long, device=drafts.device)

        sub._verify = _verify
        drafter.propose = propose

    return prepare


# ── the oracle: the same weights, recomputed densely with no engine ──


def _rms(x: torch.Tensor, norm) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon) * norm.weight.double()


def _rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    angles = pos.double()[:, None] * inv[None]
    cos, sin = torch.cat([angles, angles], -1).cos()[:, None], torch.cat([angles, angles], -1).sin()[:, None]
    return x * cos + torch.cat([-x[..., d // 2:], x[..., : d // 2]], -1) * sin


def _qkv(attn, h: torch.Tensor, pos: torch.Tensor, theta: float):
    """A layer's rotated, normed q and k, and v, of ``h`` at ``pos``."""
    q, k, v = (t.double() for t in attn._project_qkv(h.to(attn.o_proj.weight.dtype)))
    q, k = _rms(q, attn.q_norm), _rms(k, attn.k_norm)
    return _rope(q, pos, theta), _rope(k, pos, theta), v


def _attend(q, k, v, seen: torch.Tensor) -> torch.Tensor:
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    scores = torch.einsum("thd,lhd->htl", q, k) * q.shape[-1] ** -0.5
    return torch.einsum("htl,lhd->thd", scores.masked_fill(~seen, -torch.inf).softmax(-1), v)


def _layer(layer, x: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
    dtype = layer.self_attn.o_proj.weight.dtype
    x = x + layer.self_attn.o_proj(attended.reshape(x.shape[0], -1).to(dtype)).double()
    return x + layer.mlp(_rms(x, layer.post_attention_layernorm).to(dtype)).double()


def dense_target(lm, ids: list[int], taps=()) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The target over ``ids`` from position 0, causal: its final hidden states, and the streams entering ``taps``."""
    theta = lm.config.rope_theta
    x = lm.embed(torch.tensor(ids, device=lm.embed_tokens.weight.device)).double()
    pos = torch.arange(len(ids))
    causal = torch.ones(len(ids), len(ids), dtype=torch.bool).tril().to(x.device)
    streams = {0: x}
    for i, layer in enumerate(lm.layers):
        q, k, v = _qkv(layer.self_attn, _rms(x, layer.input_layernorm), pos.to(x.device), theta)
        x = _layer(layer, x, _attend(q, k, v, causal))
        streams[i + 1] = x
    return _rms(x, lm.norm), (torch.cat([streams[t] for t in taps], -1) if taps else None)


def reference_greedy(lm, prompt: list[int], max_tokens: int, margins: list | None = None,
                     stops=(STOP,)) -> list[int]:
    """Plain greedy decoding of the target, the whole sequence recomputed each token; ``margins`` collects each
    token's top-2 log-prob gap."""
    seq, out = list(prompt), []
    with torch.no_grad():
        while len(out) < max_tokens:
            hidden, _ = dense_target(lm, seq)
            top = lm.logits(hidden[-1:].to(lm.lm_head.weight.dtype)).double().log_softmax(-1)[0].topk(2)
            out.append(int(top.indices[0]))
            if margins is not None:
                margins.append(float(top.values[0] - top.values[1]))
            seq.append(out[-1])
            if out[-1] in stops:
                break
    return out


def reference_drafts(lm, drafter, seq: list[int], at: int, margins: list | None = None) -> list[int]:
    """DSpark's drafts for the anchor ``seq[at]``: its context ``hidden_norm(fc(taps))`` of the target over
    ``seq[:at]``, each drafter layer's K/V of it rotated at 0..at-1; the block ``[anchor, mask x k]`` at at..at+k,
    each row over the context and the block's first ``k`` rows; rows 0..k-1 give the base logits, and the Markov head
    drafts left to right."""
    k, bb = drafter.k, drafter.backbone
    theta = bb.config.rope_theta
    with torch.no_grad():
        _, taps = dense_target(lm, seq[:at], drafter.taps)
        dtype = drafter.fc.weight.dtype
        context = drafter.hidden_norm(drafter.fc(taps.to(dtype)))
        device = context.device
        x = bb.embed(torch.tensor([seq[at]] + [drafter.config.mask_token_id] * k, device=device)).double()
        seen = torch.ones(k + 1, at + k + 1, dtype=torch.bool, device=device)
        seen[:, -1] = False
        for layer in bb.layers:
            attn = layer.self_attn
            _, ck, cv = _qkv(attn, context, torch.arange(at, device=device), theta)
            q, bk, bv = _qkv(attn, _rms(x, layer.input_layernorm), torch.arange(at, at + k + 1, device=device), theta)
            x = _layer(layer, x, _attend(q, torch.cat([ck, bk]), torch.cat([cv, bv]), seen))
        base = bb.logits(_rms(x, bb.norm)[:k].to(dtype)).double()
        prev, drafts = seq[at], []
        for i in range(k):
            logits = base[i] + drafter.markov_head(torch.tensor([prev], device=device))[0].double()
            top = logits.log_softmax(-1).topk(2)
            if margins is not None:
                margins.append(float(top.values[0] - top.values[1]))
            prev = int(top.indices[0])
            drafts.append(prev)
    return drafts


def _eagle3_qkv(drafter, hidden: torch.Tensor, following: torch.Tensor, pos: torch.Tensor, theta: float):
    """EAGLE-3's rotated q and k, its v and its residual, of rows reading ``hidden`` and the token ``following``
    each, at ``pos``: as the ``speculators`` reference computes them, the attention over ``[embedding, hidden]``, each
    RMS-normed first."""
    attn = drafter.self_attn
    normed = _rms(hidden, drafter.hidden_norm)
    embeds = _rms(drafter.embed_tokens(following).double(), drafter.input_layernorm)
    dtype = attn.o_proj.weight.dtype
    q_size, kv_size = attn.num_heads * attn.head_dim, attn.num_kv_heads * attn.head_dim
    q, k, v = attn.qkv_proj(torch.cat([embeds, normed], -1).to(dtype)).double().split([q_size, kv_size, kv_size], -1)
    rows = hidden.shape[0]
    q = _rope(q.reshape(rows, attn.num_heads, attn.head_dim), pos, theta)
    k = _rope(k.reshape(rows, attn.num_kv_heads, attn.head_dim), pos, theta)
    residual = normed if drafter.config.norm_before_residual else hidden.double()
    return q, k, v.reshape(rows, attn.num_kv_heads, attn.head_dim), residual


def _eagle3_out(drafter, attended: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    dtype = drafter.self_attn.o_proj.weight.dtype
    h = residual + drafter.self_attn.o_proj(attended.reshape(residual.shape[0], -1).to(dtype)).double()
    return h + drafter.mlp(_rms(h, drafter.post_attention_layernorm).to(dtype)).double()


def reference_eagle3_drafts(
    lm, drafter, seq: list[int], at: int, margins: list | None = None,
) -> tuple[list[int], torch.Tensor]:
    """EAGLE-3's drafts for the anchor ``seq[at]``, and its seed: the layer over the target's prompt and kept rows
    ``0 .. at - 1``, row p reading ``fc`` of the target's taps at p and the token ``seq[p + 1]``, causal; the seed is
    its output at ``at - 1``, which drafts d1. Draft ``m + 1`` is the output of a row at ``at + m - 1`` that reads the
    output before it and draft ``m``, over every row before it."""
    theta, dtype = lm.config.rope_theta, drafter.fc.weight.dtype
    device = drafter.fc.weight.device
    with torch.no_grad():
        _, taps = dense_target(lm, seq[:at], drafter.taps)
        hidden = drafter.fc(taps.to(dtype)).double()
        following = torch.tensor(seq[1:at + 1], device=device)
        q, keys, values, residual = _eagle3_qkv(drafter, hidden, following, torch.arange(at, device=device), theta)
        seen = torch.ones(at, at, dtype=torch.bool, device=device).tril()
        out = _eagle3_out(drafter, _attend(q, keys, values, seen), residual)[-1:]
        seed, drafts = out[0], []
        for m in range(drafter.k):
            top = drafter.lm_head(_rms(out, drafter.norm).to(dtype)).double().log_softmax(-1)[0].topk(2)
            if margins is not None:
                margins.append(float(top.values[0] - top.values[1]))
            drafts.append(int(drafter._to_target[top.indices[0]]))
            if m + 1 == drafter.k:
                break
            row = torch.tensor([drafts[-1]], device=device)
            q, k, v, residual = _eagle3_qkv(drafter, out, row, torch.tensor([at + m], device=device), theta)
            keys, values = torch.cat([keys, k]), torch.cat([values, v])
            out = _eagle3_out(drafter, _attend(q, keys, values, torch.ones(1, keys.shape[0], dtype=torch.bool,
                                                                            device=device)), residual)
    return drafts, seed
