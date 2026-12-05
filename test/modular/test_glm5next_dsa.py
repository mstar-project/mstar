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
from mstar.engine.resources.dsa.manager import KPoolDSA
from mstar.engine.resources.kv import manager as kv_mod
from mstar.engine.resources.kv.config import AuxPlanes
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.step import StepContext
from mstar.engine.state import KPoolTopK, Selected
from mstar.model.base import serving_resources
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
from mstar.model.glm5_next.config import ATTN, INDEX_KEYS, KV_CACHE, PROMPT_LEN, SAMPLER, TOPK, Glm5NextModelConfig
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel, process_weights_after_loading
from mstar.model.glm5_next.submodules import EAGER_PREFILL_KEY, LONG_PREFILL_CHUNK_TOKENS, Glm5NextLLMSubmodule
from mstar.model.submodule_base import InputMetadata, chunk_loop_name
from mstar.testing_utils.resource import StubResource

CHUNK_LOOP = chunk_loop_name("LLM", "prefill")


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


def _model(long_context: bool) -> Glm5NextModel:
    """The reduced model under one config, which only ``long_context`` tells apart."""
    model = Glm5NextModel("x", config_variant="reduced", kda_conv_dtype=torch.float32, kda_max_requests=4)
    model.config = dataclasses.replace(
        Glm5NextModelConfig.reduced_long_context(max_seq_len=1024), dsa_long_context=long_context)
    return model


def _engine(long_context: bool, seed: int = 0, pages: int | None = None):
    """``pages``: a pool of that many 8-token pages (the sink among them)."""
    torch.manual_seed(seed)
    model = _model(long_context)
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


def _info(rid, walk, prompt_len=0, decode_iters=0, chunk_done=0):
    decode = walk == "decode"
    loops = {"decode_loop": decode_iters} if decode else ({CHUNK_LOOP: chunk_done} if chunk_done else {})
    return CurrentForwardPassInfo(
        request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walk, fwd_index=0, random_seed=0,
        max_tokens=4096, resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0)},
        dynamic_loop_iter_counts=loops, step_metadata={PROMPT_LEN: prompt_len} if decode else {})


def _step(engine, walk, inputs, prompt_lens=None, decode_iters=0, chunks=None):
    """One step of ``walk``; ``chunks`` maps a prefill row to the ``(start, end)`` of its prompt this step runs, as
    the worker's chunk Loop counts it."""
    rids = list(inputs)
    chunks = chunks or {}
    infos = {rid: _info(rid, walk, (prompt_lens or {}).get(rid, 0), decode_iters,
                        chunks[rid][0] if rid in chunks else 0) for rid in rids}
    batch = ExecutingBatch(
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
    model.config.dsa_shard_prefill = True
    specs = {spec.resource_key: spec for spec in serving_resources(model, {})}
    cfg = model.config
    assert specs[KV_CACHE].config.aux_planes == {INDEX_PLANES: AuxPlanes(
        num_layers=len(cfg.full_attn_layer_indices), width=3 * cfg.index_head_dim)}
    assert specs[INDEX_KEYS].resource_class is KPoolDSA
    dsa = specs[INDEX_KEYS].config
    assert (dsa.kv_cache, dsa.topk, dsa.kpool, dsa.sm_scale, dsa.shard_prefill) == (
        KV_CACHE, cfg.index_topk, cfg.index_kpool, cfg.softmax_scale, True)


def test_long_context_chunks_a_long_prompt_and_runs_its_later_chunks_eager():
    """A captured prefill scores pools within its bucket, so a step with a row past its prompt's first chunk takes a
    capture key no bucket has."""
    (policy,) = _model(True).get_chunking_policies()["LLM"]
    assert policy.chunkable and policy.walks == ("prefill",) and policy.max_batch_tokens == LONG_PREFILL_CHUNK_TOKENS
    assert _model(False).get_chunking_policies() == {}
    _, sub, _ = _engine(long_context=True)
    first, later = {1: _info(1, "prefill")}, {1: _info(1, "prefill", chunk_done=64), 2: _info(2, "prefill")}
    assert sub.cg_key_info("prefill", first) is None
    assert sub.cg_key_info("prefill", later) == EAGER_PREFILL_KEY
    assert sub.cg_key_info("decode", later) is None


def test_long_context_refuses_a_window_dense_attention_already_serves():
    cfg = dataclasses.replace(Glm5NextModelConfig.reduced_long_context(), max_seq_len=64)
    with pytest.raises(ValueError, match="past index_topk"):  # reduced index_topk is 64
        cfg.check_long_context()


def test_long_context_refuses_mtp():
    cfg = dataclasses.replace(Glm5NextModelConfig.reduced_long_context(), mtp_num_draft_tokens=1)
    with pytest.raises(ValueError, match="with MTP is not supported"):
        cfg.check_long_context()


@pytest.mark.parametrize("kwargs", [
    {"dsa_long_context": "false"},
    {"dsa_long_context": True, "dsa_shard_prefill": "false", "max_seq_len": 512},
    {"dsa_long_context": True, "max_seq_len": 512.9},
    {"dsa_long_context": True, "max_seq_len": True},
])
def test_long_context_refuses_a_knob_it_would_misread(kwargs):
    """A string switch or a fractional count would otherwise load as something else."""
    with pytest.raises(ValueError, match="must be"):
        Glm5NextModel("x", config_variant="reduced", **kwargs)


@pytest.mark.parametrize("key", ["max_seq_len", "dsa_shard_prefill"])
def test_long_context_keys_need_the_long_context_path(key):
    with pytest.raises(ValueError, match="dsa_long_context"):
        Glm5NextModel("x", config_variant="reduced", **{key: 4096})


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
    assert engine._resources[INDEX_KEYS].current().host_pos == list(range(100))


def _admits(engine, rid, token, prompt_len, it) -> bool:
    """Whether one decode step of ``rid`` alone admits."""
    info = _info(rid, "decode", prompt_len, it)
    batch = ExecutingBatch(
        node_name="LLM", per_request_info={rid: info},
        per_request_input_tensors={rid: {"text_inputs": [torch.tensor([token])]}},
        per_request_input_metadata={rid: InputMetadata(dynamic_loop_iter_counts={"decode_loop": it})},
        step_context=StepContext(request_ids=(rid,), graph_walk="decode", slot=0, capture=False),
    )
    engine.prepare_inputs(batch)
    engine.exec_and_postprocess(batch)
    engine.finalize_batch(batch)
    return batch.admit_error is None


@pytest.mark.xfail(strict=True, reason=(
    "aux planes rule out cpu_offload_pages, so a full pool has no victim: once the live "
    "contexts outgrow it, every decoding request waits on pages none of them frees; follow-up"))
def test_a_full_pool_still_lets_a_decoding_request_finish():
    """Two requests that together outgrow the pool: one must still decode on, or neither ever
    frees its pages (the long-context yamls admit 64 requests to about one window's pages)."""
    engine, _, _ = _engine(long_context=True, pages=8)  # 7 request pages beside the sink
    for rid in "ab":
        _add(engine, rid)
    tokens = _step(engine, "prefill", {rid: torch.randint(0, 250, (20,)) for rid in "ab"})
    live, it = set("ab"), 0
    while live and it < 40:  # each takes a page every 8 tokens until none is left
        live = {rid for rid in sorted(live) if _admits(engine, rid, tokens[rid], 20, it)}
        it += 1
    assert any(_admits(engine, rid, tokens[rid], 20, it) for rid in "ab")
