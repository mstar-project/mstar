"""glm5_next past index_topk (dsa_long_context) on CPU, through the real ``Engine`` and the state contract: its key
array and Selected read, and the long-context path against itself (one-shot prefill, stepwise decode and chunked
prefill) and against dense MLA where they must agree. The k-pool selection itself is checked against the reference
indexer in test_dsa_kpool.py and through the handles in test_state_kpool.py.
"""
from __future__ import annotations

import dataclasses
import sys
import types

sys.path.insert(0, ".")

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.chunking import ChunkRange
from mstar.engine.engine import Engine, ExecutingBatch
from mstar.engine.resources import SamplingReqConfig
from mstar.engine.resources.dsa.config import INDEX_PLANES
from mstar.engine.resources.dsa.manager import DSAManager
from mstar.engine.resources.dsa.prefill import EAGER_PREFILL_KEY, PREFILL_CHUNK_TOKENS
from mstar.engine.resources.kv import manager as kv_mod
from mstar.engine.resources.kv.config import AuxPlanes, KVReqConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.step import StepContext
from mstar.engine.state import KPoolTopK, Layout, Selected, Span
from mstar.engine.state.adapters import kv_layouts
from mstar.model.base import serving_resources
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
from mstar.model.glm5_next.config import ATTN, INDEX_KEYS, KV_CACHE, PROMPT_LEN, SAMPLER, TOPK, Glm5NextModelConfig
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel, process_weights_after_loading
from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule
from mstar.model.submodule_base import InputMetadata
from mstar.testing_utils.resource import StubResource


class _GreedySampler(StubResource):
    """Argmax in place of the Triton sampler; the Resource hooks are no-ops."""

    def sample(self, request_ids, logits, **kwargs):
        return logits.argmax(-1)


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del transfer_info, kwargs
        return False

    def remove_request(self, request_id):
        del request_id


@pytest.fixture(autouse=True)
def _stubs(monkeypatch):
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(
        rmsnorm=lambda x, w, eps=1e-6: (
            x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        ).to(x.dtype) * w.to(x.dtype)
    )
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setattr(kv_mod, "KVTransferManager", _StubTransfer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _model(long_context: bool, kda_max_requests: int = 4) -> Glm5NextModel:
    """The reduced model under one config, which only ``long_context`` tells apart."""
    model = Glm5NextModel("x", config_variant="reduced", kda_conv_dtype=torch.float32,
                          kda_max_requests=kda_max_requests)
    model.config = dataclasses.replace(
        Glm5NextModelConfig.reduced_long_context(max_seq_len=1024), dsa_long_context=long_context)
    return model


def _engine(long_context: bool, seed: int = 0, pages: int | None = None, kda_max_requests: int = 4):
    """``pages``: a pool of that many 8-token pages (the sink among them)."""
    torch.manual_seed(seed)
    model = _model(long_context, kda_max_requests)
    cfg = model.config
    lm = Glm5NextForCausalLM(cfg)
    for p in lm.parameters():
        if p.dtype.is_floating_point:
            torch.nn.init.normal_(p, std=0.05)
    process_weights_after_loading(lm, torch.device("cpu"))
    lm.eval()
    sub = Glm5NextLLMSubmodule(lm, cfg)
    config = {} if pages is None else {"resources": {KV_CACHE: {"page_size": 8, "max_num_pages": pages}}}
    engine = Engine(None)
    engine.load_model(
        {"LLM": sub}, serving_resources(model, config),
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        device=torch.device("cpu"),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="e", my_session_id="s", transfer_engine=LocalTransferEngine("localhost")),
        model=model,
    )
    engine.set_chunking_policies(model.chunking_policy_of())
    greedy = _GreedySampler()
    engine._resources[SAMPLER] = greedy
    engine._submodules["LLM"].resources[SAMPLER] = greedy
    sub.node_resources[SAMPLER] = greedy
    sub.sampler.resource = greedy
    engine.warmup()
    return engine, sub, cfg


def _info(rid, walk, prompt_len=0, decode_iters=0):
    decode = walk == "decode"
    return CurrentForwardPassInfo(
        request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walk, fwd_index=0, random_seed=0,
        max_tokens=4096, resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0)},
        dynamic_loop_iter_counts={"decode_loop": decode_iters} if decode else {},
        step_metadata={PROMPT_LEN: prompt_len} if decode else {})


def _batch(walk, inputs, prompt_lens=None, decode_iters=0, chunks=None) -> ExecutingBatch:
    """A step of ``walk``; ``chunks`` maps a prefill row to the ``(start, end)`` of its prompt the step runs. Each row's
    chunk loop counter stays where a speculated chunk's step leaves it, behind its start."""
    rids = list(inputs)
    chunks = chunks or {}
    infos = {rid: _info(rid, walk, (prompt_lens or {}).get(rid, 0), decode_iters) for rid in rids}
    return ExecutingBatch(
        node_name="LLM",
        per_request_info=infos,
        per_request_input_tensors={rid: {"text_inputs": [ids]} for rid, ids in inputs.items()},
        per_request_input_metadata={
            rid: InputMetadata(dynamic_loop_iter_counts=dict(info.dynamic_loop_iter_counts))
            for rid, info in infos.items()},
        step_context=StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False),
        chunk_ranges={
            rid: ChunkRange(start, end, inputs[rid].shape[0], end if start == 0 else end - start)
            for rid, (start, end) in chunks.items()},
    )


def _step(engine, walk, inputs, prompt_lens=None, decode_iters=0, chunks=None):
    """One step of ``walk``, as `_batch` builds it."""
    chunks = chunks or {}
    rids = list(inputs)
    batch = _batch(walk, inputs, prompt_lens, decode_iters, chunks)
    engine.prepare_inputs(batch)
    assert not batch.failed_requests, batch.failed_requests
    out = engine.exec_and_postprocess(batch)
    assert batch.admit_error is None, batch.admit_error
    engine.finalize_batch(batch)
    for rid, (_, end) in chunks.items():
        if end == inputs[rid].shape[0]:
            engine.release_chunk_inputs(rid, "LLM")
    return {rid: int(out.per_rid_outputs[rid]["new_token"][0]) for rid in rids}


def _add(engine, rid):
    engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0)})


def _greedy(engine, rid, prompt, steps, prefill_cut=None, chunk=None):
    """Prefill ``prompt[:cut]`` (in chunks of ``chunk`` tokens), feed the rest one token a step, then decode ``steps``
    greedily: the first token after the prompt and ``steps`` more."""
    _add(engine, rid)
    cut = prefill_cut or len(prompt)
    head = prompt[:cut]
    if chunk is None:
        tok = _step(engine, "prefill", {rid: head})[rid]
    else:
        for start in range(0, cut, chunk):
            tok = _step(engine, "prefill", {rid: head}, chunks={rid: (start, min(start + chunk, cut))})[rid]
    it = 0
    for t in prompt[cut:].tolist():  # the prompt's tail, fed as decode steps
        tok = _step(engine, "decode", {rid: torch.tensor([t])}, {rid: cut}, it)[rid]
        it += 1
    out = [tok]
    for _ in range(steps):
        tok = _step(engine, "decode", {rid: torch.tensor([tok])}, {rid: cut}, it)[rid]
        it += 1
        out.append(tok)
    return out


# The declarations


def test_long_context_declares_a_kpool_key_array_its_latents_pick_through():
    state = {declared.name: declared for declared in _model(True).declare_state()}
    cfg = _model(True).config
    assert state[KV_CACHE].reads[ATTN].mask == Selected(of=INDEX_KEYS)
    keys = state[INDEX_KEYS]
    assert keys.reads[TOPK].op == KPoolTopK(cfg.index_topk, heads=cfg.index_n_heads, pool=cfg.index_kpool)
    assert keys.layers == set(cfg.full_attn_layer_indices) and keys.max_len == cfg.max_seq_len
    assert INDEX_KEYS not in {declared.name for declared in _model(False).declare_state()}


def test_long_context_builds_aux_planes_and_the_paged_dsa_resource():
    model = _model(True)
    specs = {spec.resource_key: spec
             for spec in serving_resources(model, {"resources": {INDEX_KEYS: {"shard_prefill": True}}})}
    cfg = model.config
    assert specs[KV_CACHE].config.aux_planes == {INDEX_PLANES: AuxPlanes(
        num_layers=len(cfg.full_attn_layer_indices), width=3 * cfg.index_head_dim)}
    assert specs[INDEX_KEYS].resource_class is DSAManager
    dsa = specs[INDEX_KEYS].config
    assert (dsa.kv_cache, dsa.topk, dsa.kpool, dsa.sm_scale, dsa.shard_prefill) == (
        KV_CACHE, cfg.index_topk, cfg.index_kpool, cfg.softmax_scale, True)


def test_a_long_context_node_keyed_for_prefix_reuse_loads_with_its_dsa_resource():
    """The DSA resource keeps its keys on the latent pages and nothing per request (`DSAManager.prefix_skip_safe`), so
    the load check that refuses a resource a prefix hit would break passes a long-context GLM-5.3 whose prompts key
    its cache."""
    from mstar.model.base import KVLabel, PrefixKeys
    from mstar.validation.resources import _unskippable_resources

    class _Keyed(Glm5NextModel):
        def kv_labels(self):
            keys = PrefixKeys("text_inputs", ("prefill",))
            return {KV_CACHE: {"main": KVLabel(keys=keys, growth=(("decode", "decode_loop"),))}}

    model = _Keyed("x", config_variant="reduced_long_context", tokenizer_mode="byte")
    specs = serving_resources(model, {})
    assert INDEX_KEYS in {spec.resource_key for spec in specs}
    assert list(_unskippable_resources(specs, model)) == []


def test_long_context_chunks_a_long_prompt_and_runs_its_later_chunks_eager():
    """A captured prefill scores pools within its bucket, so a step with a row past its prompt's first chunk takes a
    capture key no bucket has, and declares it too. The key reads where the chunk starts, which the engine puts in the
    row's metadata: a speculated chunk's step leaves the row's chunk loop counter behind it, as `_batch` does."""
    (policy,) = _model(True).get_chunking_policies()["LLM"]
    assert policy.chunkable and policy.walks == ("prefill",) and policy.max_batch_tokens == PREFILL_CHUNK_TOKENS
    assert _model(False).get_chunking_policies() == {}
    engine, sub, _ = _engine(long_context=True)
    _add(engine, 1)
    prompt = torch.randint(0, 250, (100,))
    first = _batch("prefill", {1: prompt}, chunks={1: (0, 64)})
    assert sub.cg_key_info("prefill", first.per_request_info, first.per_request_input_metadata) is None
    engine.prepare_inputs(first)
    engine.exec_and_postprocess(first)
    engine.finalize_batch(first)
    later = _batch("prefill", {1: prompt}, chunks={1: (64, 100)})
    assert [(meta.chunk_start, meta.is_final_chunk) for meta in (
        first.per_request_input_metadata[1], later.per_request_input_metadata[1])] == [(0, False), (64, True)]
    assert sub.cg_key_info("prefill", later.per_request_info, later.per_request_input_metadata) == EAGER_PREFILL_KEY
    engine.prepare_inputs(later)
    step = sub.declare_step("prefill", [1], later.inputs, per_request_info=later.per_request_info)
    assert step.cg_key_info == EAGER_PREFILL_KEY
    assert sub.cg_key_info("decode", later.per_request_info, later.per_request_input_metadata) is None


def test_a_request_between_its_chunks_keeps_its_kda_slot_in_the_prefill_cap():
    """The prefill cap counts the KDA slots a step's new requests take; a request between its prompt's chunks holds
    its own, so with every slot held its next chunk still fits."""
    engine, sub, _ = _engine(long_context=True, kda_max_requests=1)
    _add(engine, 1)
    prompt = torch.randint(0, 250, (100,))
    assert sub.max_batch_size("prefill") == 1
    _step(engine, "prefill", {1: prompt}, chunks={1: (0, 64)})
    assert sub.max_batch_size("prefill") == 1, "the request's next chunk would wait on a slot it holds"
    _step(engine, "prefill", {1: prompt}, chunks={1: (64, 100)})
    assert sub.max_batch_size("prefill") == 0


def test_long_context_refuses_a_window_dense_attention_already_serves():
    cfg = dataclasses.replace(Glm5NextModelConfig.reduced_long_context(), max_seq_len=64)
    with pytest.raises(ValueError, match="past index_topk"):  # reduced index_topk is 64
        cfg.check_long_context()


def test_long_context_takes_mtp():
    """With MTP the latents a DSA read picks through are rewound, so the k-pool indexer pools no hole: the window check
    alone stands (test_glm5next_mtp_cpu.py serves it)."""
    cfg = dataclasses.replace(Glm5NextModelConfig.reduced_long_context(), mtp_num_draft_tokens=1)
    cfg.check_long_context()


@pytest.mark.parametrize("kwargs", [
    {"dsa_long_context": "false"},
    {"dsa_long_context": True, "max_seq_len": 512.9},
    {"dsa_long_context": True, "max_seq_len": True},
])
def test_long_context_refuses_a_knob_it_would_misread(kwargs):
    """A string switch or a fractional count would otherwise load as something else."""
    with pytest.raises(ValueError, match="must be"):
        Glm5NextModel("x", config_variant="reduced", **kwargs)


def test_long_context_keys_need_the_long_context_path():
    with pytest.raises(ValueError, match="dsa_long_context"):
        Glm5NextModel("x", config_variant="reduced", max_seq_len=4096)


# The long-context path


def test_long_context_matches_dense_in_the_identity_regime():
    """Within topk / kpool complete pools DSA selects everything: same tokens as dense MLA."""
    prompt = torch.randint(0, 250, (40,))
    dense, _, cfg = _engine(long_context=False)
    sparse, _, _ = _engine(long_context=True)
    steps = cfg.index_topk - 40 - 2  # the dense engine refuses past index_topk
    assert _greedy(sparse, "a", prompt, steps) == _greedy(dense, "a", prompt, steps)


def test_a_long_prefill_equals_stepwise_decode_and_chunked_prefill():
    """Past index_topk a whole prefill, one fed its tail a token a step and one in chunks emit the same tokens: a
    chunk's keys, latents and KDA state land before the next reads them."""
    torch.manual_seed(5)
    prompt = torch.randint(0, 250, (300,))
    whole = _greedy(_engine(long_context=True)[0], "a", prompt, 12)
    stepwise = _greedy(_engine(long_context=True)[0], "a", prompt, 12, prefill_cut=200)
    chunked = _greedy(_engine(long_context=True)[0], "a", prompt, 12, chunk=37)
    assert whole == stepwise == chunked


@pytest.mark.parametrize("chunk", [None, 64])
def test_two_long_requests_batch_like_one(chunk):
    """A batched prefill, whole or in chunks of both rows, emits what each request alone does."""
    torch.manual_seed(6)
    prompts = {"a": torch.randint(0, 250, (190,)), "b": torch.randint(0, 250, (150,))}
    alone = {rid: _greedy(_engine(long_context=True)[0], rid, prompt, 6) for rid, prompt in prompts.items()}
    engine, _, _ = _engine(long_context=True)
    for rid in prompts:
        _add(engine, rid)
    toks = {}
    if chunk is None:
        toks = _step(engine, "prefill", prompts)
    else:
        done = dict.fromkeys(prompts, 0)
        while any(done[rid] < len(prompt) for rid, prompt in prompts.items()):
            live = {rid: prompt for rid, prompt in prompts.items() if done[rid] < len(prompt)}
            spans = {rid: (done[rid], min(done[rid] + chunk, len(prompt))) for rid, prompt in live.items()}
            got = _step(engine, "prefill", live, chunks=spans)
            for rid, (_, end) in spans.items():
                done[rid] = end
                if end == len(prompts[rid]):
                    toks[rid] = got[rid]
    seq = {rid: [toks[rid]] for rid in prompts}
    lens = {rid: len(prompt) for rid, prompt in prompts.items()}
    for it in range(6):
        step = _step(engine, "decode", {rid: torch.tensor([seq[rid][-1]]) for rid in prompts}, lens, it)
        for rid in prompts:
            seq[rid].append(step[rid])
    assert seq == alone


def test_one_token_prompts_prefill_in_long_mode_as_dense():
    """A prefill step of one-token prompts plans KDA as decode; its tokens are dense mode's (the identity regime)."""
    want = {}
    for long_context in (False, True):
        engine, _, _ = _engine(long_context)
        for rid in ("a", "b"):
            _add(engine, rid)
        toks = _step(engine, "prefill", {"a": torch.tensor([7]), "b": torch.tensor([42])})
        out = [toks]
        for it in range(3):
            toks = _step(engine, "decode", {rid: torch.tensor([t]) for rid, t in toks.items()}, {"a": 1, "b": 1}, it)
            out.append(toks)
        want[long_context] = out
    assert want[True] == want[False]


def test_the_engine_plans_the_key_array_s_dsa_step():
    """A long prompt's prefill: the engine planned the DSA step its key array's storage declares."""
    engine, _, _ = _engine(long_context=True)
    _add(engine, "a")
    _step(engine, "prefill", {"a": torch.randint(0, 250, (100,))})
    assert engine._resources[INDEX_KEYS].current().host.pos == list(range(100))


def _serving_kv(model, prompt_len: int, max_tokens: int) -> KVReqConfig:
    """The KV config a request opens with, as the conductor and worker build it: the layout `process_prompt` lays
    out (the prompt, then a row a decode step), its decode loop's cap, and not rebuildable, since GLM-5.3 declares no
    rebuild policy, so the pool reserves what it can grow into."""
    span = Span("ids", "prefill", prompt_len, prompt_len, "text_inputs")
    state_layout = {KV_CACHE: {"main": Layout(spans=(span,), growth=(("decode_loop", 1),))}}
    layout = kv_layouts(model.declare_state(), state_layout, {})[KV_CACHE]
    config = KVReqConfig(needed_labels=list(layout))
    config.apply_conductor_config(kv_layout={label: each.row() for label, each in layout.items()},
                                  loop_caps=model.get_loop_caps(max_output_tokens=max_tokens))
    config.rebuildable = False
    return config


def test_a_request_waits_for_room_while_another_finishes():
    """The pool can't offload pages holding index keys, so each request reserves the pages it can grow into, its
    prompt and its max_tokens, before it runs: a second that doesn't fit beside the first waits at admission until
    the first finishes, rather than both stalling mid-decode."""
    model = _model(True)
    assert model.rebuild_policies() == {}
    engine, _, _ = _engine(long_context=True, pages=8)  # 7 request pages of 8 tokens beside the sink
    # the loops that grow the pool's streams on this worker, which the worker sets from the walks it runs
    engine._resources[KV_CACHE].local_loops = {"decode_loop"}
    prompts = {rid: torch.randint(0, 250, (20,)) for rid in "ab"}
    for rid in "ab":  # each grows into 20 + 16 rows: 5 pages
        engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0), KV_CACHE: _serving_kv(model, 20, 17)})
    for rid in "ab":  # each asks, in arrival order
        engine.admit_request("LLM", rid, _info(rid, "prefill"))
    engine.admit_waiting(lambda node, rid: None)
    assert engine.admit_request("LLM", "a", _info("a", "prefill")) is None
    assert engine.admit_request("LLM", "b", _info("b", "prefill")) is not None, "b would stall a mid-decode"
    token = _step(engine, "prefill", {"a": prompts["a"]})["a"]
    for it in range(16):
        token = _step(engine, "decode", {"a": torch.tensor([token])}, {"a": 20}, it)["a"]
    engine.remove_request("a")
    engine.admit_waiting(lambda node, rid: None)
    assert engine.admit_request("LLM", "b", _info("b", "prefill")) is None
    _step(engine, "prefill", {"b": prompts["b"]})
