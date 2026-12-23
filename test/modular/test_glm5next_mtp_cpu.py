"""glm5_next MTP through the real ``Engine`` on CPU: greedy output with drafting on equals
greedy output with it off, whatever the drafts (the MTP layer's own, an oracle that is always
right, one that is right for a prefix), and every verify step keeps its whole block in the
KV cache (rejected rows as holes)."""
from __future__ import annotations

import dataclasses
import logging
import sys
import types

import pytest
import torch
from request_walks import run_walks
from test_glm_configs import GREEDY
from test_glm_configs import _config as glm_config

from mstar.communication.tensors import LocalTransferEngine
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.chunking import ChunkRange
from mstar.engine.engine import Engine, ExecutingBatch
from mstar.engine.resources import SamplingReqConfig
from mstar.engine.resources.kv import manager as kv_mod
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.step import StepContext
from mstar.model.base import serving_resources
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
from mstar.model.glm5_next.config import (
    COUNT,
    INDEX_KEYS,
    KDA_STATE,
    KV_CACHE,
    LABEL,
    MTP_SEED,
    PROMPT_LEN,
    SAMPLER,
    Glm5NextModelConfig,
)
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel, process_weights_after_loading
from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule
from mstar.model.submodule_base import ARNodeInputs, InputMetadata
from mstar.testing_utils.resource import StubResource
from mstar.utils.device import DeviceCapability
from mstar.worker.host_copies import HostCopies, crop_to_spans


def _batch(**kwargs) -> ExecutingBatch:
    """An ExecutingBatch as the worker builds it, each request's loop counts in its input
    metadata."""
    kwargs.setdefault("per_request_input_metadata", {
        rid: InputMetadata(dynamic_loop_iter_counts=dict(info.dynamic_loop_iter_counts))
        for rid, info in kwargs["per_request_info"].items()
    })
    return ExecutingBatch(**kwargs)

# Large enough that a continuation depends on its context: at 0.02 the greedy token is a
# function of the last token alone, and neither the cache holes nor the KDA replay could move it.
_WEIGHT_STD = 0.1


class _GreedySampler(StubResource):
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


def _build_engine(k: int, seed: int = 0, long_context: bool = False):
    """``long_context``: past index_topk (64) every MLA layer, the MTP layer's too, attends the pools its indexer
    picks, and a long prompt prefills in chunks."""
    torch.manual_seed(seed)
    model = Glm5NextModel("x", config_variant="reduced", kda_conv_dtype=torch.float32,
                          kda_max_requests=4, mtp_num_draft_tokens=k)
    if long_context:
        model.config = dataclasses.replace(
            Glm5NextModelConfig.reduced_long_context(max_seq_len=512), mtp_num_draft_tokens=k)
    cfg = model.config
    lm = Glm5NextForCausalLM(cfg)
    # the trunk's parameters come first, so both engines draw the same trunk (building
    # the MTP layer draws from the generator too, hence the reseed)
    torch.manual_seed(seed)
    for p in lm.parameters():
        if p.dtype.is_floating_point:
            torch.nn.init.normal_(p, std=_WEIGHT_STD)
    process_weights_after_loading(lm, torch.device("cpu"))
    lm.eval()
    sub = Glm5NextLLMSubmodule(lm, cfg)
    engine = Engine(None)  # no offload, so no runtime
    engine.load_model(
        {"LLM": sub}, serving_resources(model, {}),
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        device=torch.device("cpu"),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="e", my_session_id="s",
            transfer_engine=LocalTransferEngine("localhost"),
        ),
        model=model,
    )
    if long_context:
        engine.set_chunking_policies(model.chunking_policy_of())
    greedy = _GreedySampler()
    engine._resources[SAMPLER] = greedy
    engine._submodules["LLM"].resources[SAMPLER] = greedy
    sub.node_resources[SAMPLER] = greedy
    sub.sampler.resource = greedy
    engine.warmup()
    return engine, sub, cfg


def _info(rid, walk, max_tokens, decode_iter=0, ignore_eos=False, prompt_len=0):
    return CurrentForwardPassInfo(
        request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walk, fwd_index=0, random_seed=0, max_tokens=max_tokens,
        resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0, ignore_eos=ignore_eos)},
        dynamic_loop_iter_counts={"decode_loop": decode_iter},
        # the walk plan puts the prompt's length in the decode step's metadata alone
        step_metadata={PROMPT_LEN: prompt_len} if walk == "decode" else {},
    )


def _carry(out: dict) -> dict:
    """The decode loop's inputs from a step's outputs: the next token, and under MTP the count."""
    return {name: out[name] for name in ("text_inputs", COUNT) if name in out}


def _stored(engine, rid: str) -> int:
    return engine._resources[KV_CACHE]._streams[rid][LABEL].stored_len


def _step(engine, walk, inputs, max_tokens, decode_iter=0, cached=None, ignore_eos=False, prompt_lens=None,
          chunks=None):
    """One step of ``walk``; ``inputs`` holds each request's input tensors by name, and ``chunks`` maps a prefill row
    to the ``(start, end)`` of its prompt the step runs."""
    rids = list(inputs)
    chunks = chunks or {}
    batch = _batch(
        node_name="LLM",
        per_request_info={rid: _info(rid, walk, max_tokens, decode_iter, ignore_eos, (prompt_lens or {}).get(rid, 0))
                          for rid in rids},
        per_request_input_tensors=inputs,
        step_context=StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0,
                                 capture=False),
        chunk_ranges={
            rid: ChunkRange(start, end, inputs[rid]["text_inputs"][0].shape[0], end if start == 0 else end - start)
            for rid, (start, end) in chunks.items()},
    )
    engine.prepare_inputs(batch)
    assert not batch.failed_requests, batch.failed_requests
    # The cache holds the prompt and every step's whole block, rejected rows included (holes,
    # masked on the device).
    for rid, want in (cached or {}).items():
        assert _stored(engine, rid) == want, (rid, want)
    outputs = engine.exec_and_postprocess(batch)
    assert batch.admit_error is None, batch.admit_error
    engine.finalize_batch(batch)
    for rid, (_, end) in chunks.items():
        if end == inputs[rid]["text_inputs"][0].shape[0]:
            engine.release_chunk_inputs(rid, "LLM")
    # as the worker hands the stop check a step's outputs: its stop buffers where the forward set them, a spanned
    # output's cut to its spans, as the outputs are once the step has run
    cpu = torch.device("cpu")
    copies = HostCopies(device=cpu, device_capability=DeviceCapability.of(cpu))
    host, rows = copies.prematerialize_for_check_stop(outputs, None, request_ids=batch.request_ids)
    if outputs.output_spans:
        crop_to_spans(outputs)
    stops = engine.check_stop_for_batch(batch, host, host_rows=rows)
    assert not batch.failed_requests, batch.failed_requests
    return outputs.per_rid_outputs, stops


def _generate(engine, prompts: dict[str, torch.Tensor], max_tokens: int, chunk: int | None = None,
              on_decode=None) -> dict[str, list]:
    """``chunk``: prefill the prompts in chunks of that many tokens (long context). ``on_decode``: called with each
    decode step's outputs."""
    for rid in prompts:
        engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0)})
    lens = {rid: len(prompt) for rid, prompt in prompts.items()}
    whole = {rid: {"text_inputs": [p]} for rid, p in prompts.items()}
    if chunk is None:
        out, stops = _step(engine, "prefill", whole, max_tokens)
    else:
        done, out, stops = dict.fromkeys(prompts, 0), {}, {}
        while any(done[rid] < lens[rid] for rid in prompts):
            live = [rid for rid in prompts if done[rid] < lens[rid]]
            spans = {rid: (done[rid], min(done[rid] + chunk, lens[rid])) for rid in live}
            got, stopped = _step(engine, "prefill", {rid: whole[rid] for rid in live}, max_tokens, chunks=spans)
            for rid, (_, end) in spans.items():
                done[rid] = end
                if end == lens[rid]:  # a chunk short of its prompt's end emits nothing the request keeps
                    out[rid], stops[rid] = got[rid], stopped.get(rid)
    # a verify step's row of tokens is [1, sent], which the client's detokenizer reads flat
    seqs = {rid: out[rid]["new_token"][0].reshape(-1).tolist() for rid in prompts}
    nxt = {rid: _carry(out[rid]) for rid in prompts}
    live = [rid for rid in prompts if not stops.get(rid)]
    sub = engine._submodules["LLM"].submodule
    block = sub.mtp_block
    step = 0
    while live:
        # holed latents keep every step's whole block; under long context the next admit takes the rejected rows back
        cached = None if sub.config.dsa_long_context else {rid: lens[rid] + block * step for rid in live}
        out, stops = _step(engine, "decode", {rid: nxt[rid] for rid in live}, max_tokens,
                           step, cached, prompt_lens=lens)
        step += 1
        if on_decode is not None:
            on_decode(out)
        for rid in live:
            seqs[rid] += out[rid]["new_token"][0].reshape(-1).tolist()
            nxt[rid] = _carry(out[rid])
        live = [rid for rid in live if not stops.get(rid)]
    for rid in prompts:
        engine.remove_request(rid)
    for key in (KDA_STATE, MTP_SEED) if block > 1 else (KDA_STATE,):
        pool = engine._resources[key]
        assert pool.num_free_slots == pool.config.usable_slots, f"{key} kept a slot of a removed request"
    return seqs


PROMPTS = {"a": torch.tensor([5, 9, 13, 7, 21, 2]), "b": torch.tensor([44, 3, 8])}
MAX_TOKENS = 14


@pytest.fixture  # not module-scoped: it must build after _stubs hides CUDA
def reference():
    engine, _, _ = _build_engine(0)
    return _generate(engine, dict(PROMPTS), MAX_TOKENS)


def _oracle(sub, reference, wrong_every: int | None):
    """Drafts from the reference continuation at each request's position, wrong at every
    ``wrong_every``-th call when given. A step drafts d2..dk in its draft loop, then the next
    step's d1 once its verdict is in (the prefill: the first d1); wrapping the two passes tells
    the oracle which call is which, and the verdicts how far each request is."""
    calls = {"n": 0}
    where: dict = {}
    given: dict[str, list[int]] = {}  # each request's drafts for its current step, d1 first
    done: dict[str, int] = {}  # each request's tokens emitted before its current step
    real_forward, real_decode = sub._forward, sub._mtp_decode

    def at(rid, pos):
        seq = reference[rid]
        return seq[pos] if pos < len(seq) else 0

    def emit(rids, tokens, fresh):
        calls["n"] += 1
        if wrong_every and calls["n"] % wrong_every == 0:
            tokens = [(t + 1) % 256 for t in tokens]
        for rid, t in zip(rids, tokens, strict=True):
            given[rid] = [t] if fresh else [*given[rid], t]
        return torch.tensor(tokens, dtype=torch.long)

    def prefill(graph_walk, engine_inputs, *args, **kwargs):
        if graph_walk == "prefill":
            where.update(rids=list(engine_inputs.request_ids), row=None)
            done.update(dict.fromkeys(engine_inputs.request_ids, 1))
        return real_forward(graph_walk, engine_inputs, *args, **kwargs)

    def decode(engine_inputs, *args, **kwargs):
        where.update(rids=list(engine_inputs.request_ids), row=0)
        return real_decode(engine_inputs, *args, **kwargs)

    def draft(hidden, prev):
        rids = where["rids"]
        if where["row"] is None:
            return emit(rids, [at(rid, 1) for rid in rids], fresh=True)
        if where["row"] < sub.mtp_k - 1:
            where["row"] += 1
            return emit(rids, [at(rid, done[rid] + where["row"]) for rid in rids], fresh=False)
        # the verdict is in: the next step's d1 follows the accepted drafts and the bonus
        nxt = []
        for rid in rids:
            accepted = 0
            while accepted < sub.mtp_k and given[rid][accepted] == at(rid, done[rid] + accepted):
                accepted += 1
            done[rid] += accepted + 1
            nxt.append(at(rid, done[rid]))
        return emit(rids, nxt, fresh=True)

    sub._forward, sub._mtp_decode, sub._draft_tokens = prefill, decode, draft


def test_reference_depends_on_context(reference):
    """Some token is followed by different tokens: a draft keyed on the last token alone
    would fail, and so would a verify step that attends a hole or replays the wrong KDA
    prefix."""
    assert all(len(seq) == MAX_TOKENS for seq in reference.values()), reference
    successors: dict[int, set[int]] = {}
    for seq in reference.values():
        for a, b in zip(seq, seq[1:], strict=False):
            successors.setdefault(a, set()).add(b)
    assert any(len(b) > 1 for b in successors.values()), reference


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("drafts", ["mtp", "oracle", "oracle_partial"])
def test_mtp_output_equals_greedy_without_mtp(reference, k, drafts):
    engine, sub, _ = _build_engine(k)
    if drafts != "mtp":
        _oracle(sub, reference, wrong_every=3 if drafts == "oracle_partial" else None)
    got = _generate(engine, dict(PROMPTS), MAX_TOKENS)
    assert got == reference


def test_oracle_drafts_are_all_accepted():
    """With always-right drafts every step emits k + 1 tokens."""
    k = 3
    engine, sub, _ = _build_engine(k)
    ref_engine, _, _ = _build_engine(0)
    reference = _generate(ref_engine, {"a": PROMPTS["a"]}, MAX_TOKENS)
    _oracle(sub, reference, wrong_every=None)
    engine.add_request("a", {SAMPLER: SamplingReqConfig(temperature=0.0)})
    out, _ = _step(engine, "prefill", {"a": {"text_inputs": [PROMPTS["a"]]}}, MAX_TOKENS)
    first = out["a"]["new_token"][0].tolist()
    for step in range(2):
        out, _ = _step(engine, "decode", {"a": _carry(out["a"])}, MAX_TOKENS, step,
                       prompt_lens={"a": len(PROMPTS["a"])})
        emitted = out["a"]["new_token"][0].reshape(-1).tolist()
        assert len(emitted) == k + 1
        assert first + emitted == reference["a"][:len(first) + len(emitted)]
        first += emitted


def test_decode_stops_while_the_next_block_fits():
    """The context counts emitted tokens against index_topk (the cache's holes don't):
    decode stops while the step that may already be scheduled still fits, and that step
    runs."""
    k = 3
    engine, sub, cfg = _build_engine(k)
    block, limit = k + 1, cfg.index_topk
    prompt = torch.arange(2, limit - 2 * block - 9)
    engine.add_request("r", {SAMPLER: SamplingReqConfig(temperature=0.0)})
    lens = {"r": len(prompt)}
    out, stops = _step(engine, "prefill", {"r": {"text_inputs": [prompt]}}, 10 * limit, ignore_eos=True)
    step = 0
    while not stops.get("r"):
        out, stops = _step(engine, "decode", {"r": _carry(out["r"])}, 10 * limit,
                           step, ignore_eos=True, prompt_lens=lens)
        step += 1
    # the count is the reply's budget: max_tokens less the tokens sent
    real = len(prompt) + 10 * limit - int(out["r"][COUNT][0].reshape(-1)[0])
    assert real + block <= limit < real + 2 * block
    _step(engine, "decode", {"r": _carry(out["r"])}, 10 * limit, step, ignore_eos=True, prompt_lens=lens)
    assert _stored(engine, "r") == len(prompt) + block * (step + 1), "the step scheduled before the stop didn't run"
    engine.remove_request("r")


def _stop_after(prompt_len, max_tokens, per_step, k=3, context_limit=2048):
    """(verify steps, tokens emitted) when _mtp_stops ends a request that emits
    ``per_step`` tokens per step, ignore_eos."""
    sub = types.SimpleNamespace(
        mtp_block=k + 1, config=types.SimpleNamespace(eos_token_ids=(), context_limit=context_limit),
    )
    generated = 1
    for step in range(1, 100_000):
        generated += per_step
        if Glm5NextLLMSubmodule._mtp_stops(sub, False, generated, max_tokens, prompt_len):
            return step, generated
    raise AssertionError("never stopped")


@pytest.mark.parametrize("per_step", [1, 2, 3])
def test_rejected_drafts_do_not_cut_the_output_short(per_step):
    # 1024 in / 512 out: every token arrives however few drafts are accepted
    assert _stop_after(1024, 512, per_step)[1] >= 512


def test_with_no_draft_accepted_the_context_stops_inside_the_holed_rows():
    """Every verify step keeps its whole block, and the holed pool keeps k + 1 rows a token of
    the context, so the context's stop comes first."""
    steps, generated = _stop_after(16, 100_000, 1)
    assert 16 + generated + 4 <= 2048 < 16 + generated + 2 * 4, "the context stops while the next block fits"
    assert 16 + (steps + 1) * 4 <= 2048 * 4, "the steps run and the one in flight overflow the pool's rows"


def test_vocab_parallel_argmax_equals_the_full_argmax():
    """``_argmax`` over 4 emulated TP ranks, ties across shards included, against the argmax
    of the gathered logits; one gather of the ranks' (logit, id) pairs per call."""
    from types import SimpleNamespace

    from mstar.model.glm5_next.submodules import _shard_best

    torch.manual_seed(0)
    tp, vocab, hidden = 4, 64, 16
    weight = torch.randn(vocab, hidden)
    x = torch.randn(9, hidden)
    weight[5] = weight[21]  # rows 5 and 21 score the same: row 21's tie goes to shard 0
    x[0] = weight[21] * 10
    shard = vocab // tp
    locals_ = [torch.nn.functional.linear(x, weight[r * shard:(r + 1) * shard]) for r in range(tp)]

    class _Comm:
        def __init__(self):
            self.calls = 0

        def all_gather(self, t, dim=-1):
            self.calls += 1
            per_rank = [_shard_best(loc, r * shard) for r, loc in enumerate(locals_)]
            assert t.dtype == per_rank[0].dtype and t.shape == per_rank[0].shape
            return torch.cat(per_rank, dim=dim)

    full = torch.nn.functional.linear(x, weight).argmax(-1)
    for rank in range(tp):
        comm = _Comm()
        head = SimpleNamespace(weight=weight[rank * shard:(rank + 1) * shard], tp_size=tp,
                               tp_rank=rank, output_size_per_partition=shard, comm_group=comm)
        got = Glm5NextLLMSubmodule._argmax(SimpleNamespace(lm_head=head), x)
        assert torch.equal(got, full), (rank, got, full)
        assert got.dtype == torch.int64 and comm.calls == 1
    assert full[0] == 5


@pytest.mark.parametrize("mtp_next", [None, [-1, -1, 50, -1]], ids=["prompts-end", "third-chunk-short"])
def test_a_padding_row_of_a_captured_prefill_leaves_each_real_row_its_token(mtp_next):
    """A captured prefill's padding row repeats the previous row's last index, and its token goes to a sink: each
    prompt's last row pairs with its own token, the one sampled there or, for a chunk short of its prompt's end, the
    next chunk's first. ``preprocess`` gives the padding row's ``mtp_next`` -1, as any row's that ends its prompt."""
    from mstar.model.submodule_base import ARNodeInputs
    from mstar.utils.h2d import PinnedStager

    fed = []

    def embed(ids):
        fed.append(ids.clone())
        return ids.float()[:, None]

    sub = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=torch.zeros(1)), _int_stager=PinnedStager(torch.int32),
        language_model=types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=embed),
                                             mtp=lambda embeds, hidden: embeds),
        _mtp_seed=lambda hidden, token, budget: None,
    )
    rows = [ARNodeInputs(input_ids=torch.zeros(n, dtype=torch.long), input_seq_len=n) for n in (5, 3, 4, 0)]
    last = Glm5NextLLMSubmodule._last_rows(sub, rows).long()
    Glm5NextLLMSubmodule._mtp_prefill(sub, torch.arange(12), torch.zeros(12, 1), last,
                                      torch.tensor([100, 101, 102, 999]), torch.ones(12),
                                      None if mtp_next is None else torch.tensor(mtp_next))
    (ids,) = fed
    third = 102 if mtp_next is None else 50
    assert ids[last[:3]].tolist() == [100, 101, third], "the padding row's token took the third prompt's place"
    assert ids.tolist() == [1, 2, 3, 4, 100, 6, 7, 101, 9, 10, 11, third]


# -- a stop on the prefill walk -----------------------------------------------


def _serve(engine, prompt: torch.Tensor, max_tokens: int, ignore_eos=False, walks=None) -> list[int]:
    """The tokens one request sends the client, its stops going through the graph runtime;
    ``walks`` collects the walk of each step it ran."""
    engine.add_request("r", {SAMPLER: SamplingReqConfig(temperature=0.0, ignore_eos=ignore_eos)})

    def step(walk, inputs, iteration):
        if walks is not None:
            walks.append(walk)
        out, stops = _step(engine, walk, {"r": inputs}, max_tokens, iteration, ignore_eos=ignore_eos,
                           prompt_lens={"r": len(prompt)})
        return out.get("r", {}), stops.get("r", set())

    k = engine._submodules["LLM"].submodule.mtp_k
    tokens = run_walks(Glm5NextModel("x", config_variant="reduced", mtp_num_draft_tokens=k),
                       step, prompt, max_tokens, model_kwargs={PROMPT_LEN: len(prompt)})
    engine.remove_request("r")
    return tokens


def _errors(caplog) -> list[str]:
    # On the CPU the MLA resource runs its fallback, which no graph replays, so the runner drops the decode capture.
    dropped = "Dropping accelerator graph config 0 for LLM: resources cannot capture: ['attn']"
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR and r.getMessage() != dropped]


@pytest.mark.parametrize("k", [0, 3])
def test_a_stop_token_from_the_prefill_ends_the_reply(k, caplog):
    # the prefill walk has no decode_loop: its stop ends the partition, and no decode step runs
    engine, _, cfg = _build_engine(k)
    eos = cfg.eos_token_ids[1]
    greedy = engine._resources[SAMPLER]

    def eos_once(rids, logits, **kw):
        del greedy.sample  # back to the class's argmax
        return torch.full((logits.shape[0],), eos, dtype=torch.long)

    greedy.sample = eos_once
    walks = []
    assert _serve(engine, PROMPTS["a"], MAX_TOKENS, walks=walks) == [eos]
    assert walks == ["prefill"]
    assert _errors(caplog) == []


@pytest.mark.parametrize("k", [0, 3])
def test_a_prefill_stop_check_needs_only_the_rows_the_worker_copies(k):
    """The worker hands a prefill's stop check the step's stop buffers, its sampled tokens alone, and not the count
    the prefill persists for the decode loop. A check that read the count failed every request at its prefill, an
    HTTP 500 under ``mstar serve`` at TP2, where handing check_stop the engine's own outputs passed."""
    engine, _, _ = _build_engine(k)
    engine.add_request("r", {SAMPLER: SamplingReqConfig(temperature=0.0)})
    out, _ = _step(engine, "prefill", {"r": {"text_inputs": [PROMPTS["a"]]}}, MAX_TOKENS)
    assert out["r"]["new_token"][0].numel() == 1, "the prefill emits one token"


@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("max_tokens", [1, 2, 3])
def test_short_budgets_are_exact_and_name_no_missing_loop(k, max_tokens, caplog):
    engine, _, _ = _build_engine(k)
    assert len(_serve(engine, PROMPTS["a"], max_tokens, ignore_eos=True)) == max_tokens
    assert _errors(caplog) == []


# -- a verify step's tokens, cut on the device ----------------------------------


def test_the_cut_takes_the_accepted_tokens_up_to_a_stop_token_and_the_budget():
    """The device's cut per row: the accepted drafts and the token after them, cut after the first stop token (not
    under ignore_eos) and at the budget, which it takes them from. A row whose budget is spent still sends one (the
    worker drops that step), and a padding row reads zeros."""
    eos = 1
    budget = torch.tensor([[9, 1], [9, 0], [2, 1], [9, 1], [0, 1], [9, 1], [0, 0]])
    target = torch.tensor([[5, eos, 7, 8], [5, eos, 7, 8], [5, 6, 7, 8], [9, 6, 7, 8],
                           [5, 6, 7, 8], [5, 6, eos, 8], [0, 0, 0, 0]])
    accepted = torch.tensor([3, 3, 3, 0, 3, 1, 0])
    sub = types.SimpleNamespace(config=types.SimpleNamespace(eos_token_ids=(eos, 3)))
    sent, after = Glm5NextLLMSubmodule._mtp_sent(sub, budget, target, accepted)
    #                       stop  ignored  budget  none  spent  stop past the accepted  padding
    assert sent.tolist() == [2,   4,       2,      1,    1,     2,                      1]
    assert after[:, 0].tolist() == [7, 5, 0, 8, -1, 7, -1] and after[:, 1].tolist() == budget[:, 1].tolist()


@pytest.mark.parametrize("left, sent, stops", [
    (8, [5, 6, 7, 8], set()),             # 1 + 4 of 13 sent
    (0, [5, 6], {"decode_loop"}),         # the budget cut the step at max_tokens
    (6, [5, 1], {"decode_loop"}),         # a stop token
    (6, [5, 6, 7], set()),                # a draft rejected, nothing cut
])
def test_a_verify_step_stops_off_its_cut_tokens_and_the_budget_they_leave(left, sent, stops):
    """The stop check reads the tokens the step sends, cut to its span, and the budget after them off the step's host
    copy: the tokens sent are max_tokens less the budget, and a stop token among them ends the loop. Nothing it reads
    waits on the device past the step's own copy."""
    sub = Glm5NextLLMSubmodule.__new__(Glm5NextLLMSubmodule)
    logged = []
    sub.__dict__.update(mtp_k=3, config=types.SimpleNamespace(eos_token_ids=(1,), context_limit=2048),
                        _log_acceptance=logged.append)
    info = types.SimpleNamespace(graph_walk="decode", max_tokens=13, step_metadata={PROMPT_LEN: 16})
    # each a row of the step's host copy, as the worker hands the stop check a row
    out = {"new_token": [torch.tensor([sent])], COUNT: [torch.tensor([[left, 1]])]}
    assert sub.check_stop("r", info, out) == stops
    assert logged == ([] if stops else [len(sent) - 1])


def test_every_rank_cuts_a_verify_step_by_rank_0s_verdict(reference):
    """Under TP the ranks must send the same tokens and keep the same budget. A follower whose own argmax disagrees
    with rank 0's cuts by the verdict rank 0 broadcasts: here three tokens, the budget's, where its own verdict accepts
    no draft and would send one."""
    budget = 4  # the prefill's token, then three of the verify step's four
    broadcasts: list[torch.Tensor] = []

    def verify_step(engine, sub):
        """(the tokens sent, the budget after, the next input) of a request's first verify step."""
        engine.add_request("a", {SAMPLER: SamplingReqConfig(temperature=0.0)})
        out, _ = _step(engine, "prefill", {"a": {"text_inputs": [PROMPTS["a"]]}}, budget)
        out, _ = _step(engine, "decode", {"a": _carry(out["a"])}, budget, prompt_lens={"a": len(PROMPTS["a"])})
        seed = engine._resources[MTP_SEED]
        slot = seed._slots["a"]["main"].index
        return (out["a"]["new_token"][0].reshape(-1).tolist(), seed.block("budget", 0)[slot].tolist(),
                int(seed.block("token", 0)[slot]))

    engine, leader, _ = _build_engine(3)
    _oracle(leader, reference, wrong_every=None)  # every draft accepted
    lead = leader._broadcast
    leader._broadcast = lambda t: broadcasts.append(lead(t)) or broadcasts[-1]
    rank0 = verify_step(engine, leader)
    assert rank0[:2] == (reference["a"][1:budget], [0, 1])

    engine, follower, cfg = _build_engine(3)
    own = follower._argmax
    follower._argmax = lambda hidden: (own(hidden) + 1) % cfg.vocab_size
    follower._broadcast = lambda t: broadcasts.pop(0).clone()
    assert verify_step(engine, follower) == rank0


# MTP past index_topk, on the k-pool DSA

# past index_topk (64), so the prefill and every verify row pick pools
LONG_PROMPTS = {"a": torch.arange(90) % 200 + 3, "b": (torch.arange(75) * 7) % 211 + 5}


@pytest.fixture
def long_reference():
    engine, _, _ = _build_engine(0, long_context=True)
    return _generate(engine, dict(LONG_PROMPTS), MAX_TOKENS)


@pytest.mark.parametrize("k, drafts", [(1, "mtp"), (3, "mtp"), (3, "oracle"), (3, "oracle_partial")])
def test_mtp_past_index_topk_equals_greedy_without_mtp(long_reference, k, drafts):
    """Each verify row, and the MTP layer's seed pass, picks pools over the keys up to its own position, which the
    rewind left as greedy decoding's: the output is greedy's, drafts rejected, all accepted or some."""
    engine, sub, _ = _build_engine(k, long_context=True)
    if drafts != "mtp":
        _oracle(sub, long_reference, wrong_every=3 if drafts == "oracle_partial" else None)
    assert _generate(engine, dict(LONG_PROMPTS), MAX_TOKENS) == long_reference


def test_a_chunked_mtp_prefill_seeds_as_a_whole_one(long_reference):
    """A chunk short of its prompt's end pairs its last MTP row with the next chunk's first token, which its split
    carries, and keeps position 0's zeroed embedding to the prompt's first chunk: chunked, both prompts seed and emit
    as prefilled whole. The seed is compared too: verify emits greedy's tokens whatever the drafts, so a mispaired row
    shows only there."""

    def run(chunk):
        engine, sub, _ = _build_engine(3, long_context=True)
        seeds, write_seed = [], sub._mtp_seed

        def record(hidden, token, budget=None):
            seeds.append(hidden.clone())
            write_seed(hidden, token, budget)

        sub._mtp_seed = record
        return _generate(engine, dict(LONG_PROMPTS), MAX_TOKENS, chunk=chunk), seeds

    whole, whole_seeds = run(None)
    chunked, chunked_seeds = run(32)
    assert whole == chunked == long_reference
    # both prompts end on the third 32-token step, which seeds them as the one whole prefill does
    torch.testing.assert_close(chunked_seeds[2], whole_seeds[0], atol=1e-5, rtol=0)


def test_under_mtp_a_chunk_short_of_its_prompt_s_end_runs_eager():
    """Such a chunk's split carries the next chunk's first token, an input no prefill capture holds, so its step takes
    a key no capture has; a prompt in one chunk keeps every capture's."""
    from mstar.model.components.mtp_prefill import EAGER_PREFILL_KEY
    from mstar.model.glm5_next.submodules import MTP_NEXT
    from mstar.model.submodule_base import EMPTY_INPUT_METADATA

    _, sub, _ = _build_engine(3, long_context=True)
    whole = ARNodeInputs(input_ids=torch.arange(20), input_seq_len=20)
    info = types.SimpleNamespace(rid_handle=7)
    assert torch.equal(sub.split_inputs("prefill", info, whole, 0, 8).kwargs[MTP_NEXT], torch.tensor([8]))
    first = EMPTY_INPUT_METADATA._replace(is_final_chunk=False)
    assert sub.cg_key_info("prefill", {7: None}, {7: first}) == EAGER_PREFILL_KEY
    last = EMPTY_INPUT_METADATA._replace(chunk_start=8)
    assert sub.cg_key_info("prefill", {7: None}, {7: last}) is None
    assert sub.split_inputs("prefill", info, whole, 0, 20).kwargs == {}
    assert sub.cg_key_info("prefill", {7: None}, {7: EMPTY_INPUT_METADATA}) is None


def test_mtp_keeps_its_holes_unless_long_context_picks_through_its_latents():
    """The shipped config with the MTP override holds its latents with holes, whose settle marks rejected rows on the
    device, so a verify step waits on the host for nothing. Under dsa_long_context the latents are rewound, the index
    keys verify with them, the MTP layer included, and each verify step waits on the host for its count."""
    from mstar.engine.state.adapters import HOLED, LATENT, PAGED_KEYS, Holes, Rewind, RideRewind, Verify, storage_of
    from mstar.engine.state.adapters import _bindings as bindings

    def verify_binding(array):
        (bound,) = [each.binding for each in bindings(storage_of(array), array) if isinstance(each.declared, Verify)]
        return type(bound)

    shipped = glm_config("glm5_next_tp8.yaml", (GREEDY,))
    k = shipped["model_kwargs"]["mtp_num_draft_tokens"]
    assert k and not shipped["model_kwargs"].get("dsa_long_context")
    dense = {each.name: each for each in Glm5NextModel("x", config_variant="reduced", mtp_num_draft_tokens=k)
             .declare_state()}
    assert storage_of(dense[KV_CACHE]) is HOLED and verify_binding(dense[KV_CACHE]) is Holes
    long = Glm5NextModel("x", config_variant="reduced", mtp_num_draft_tokens=k)
    long.config = dataclasses.replace(Glm5NextModelConfig.reduced_long_context(), mtp_num_draft_tokens=k)
    declared = {each.name: each for each in long.declare_state()}
    assert storage_of(declared[KV_CACHE]) is LATENT and verify_binding(declared[KV_CACHE]) is Rewind
    keys = declared[INDEX_KEYS]
    assert storage_of(keys) is PAGED_KEYS and verify_binding(keys) is RideRewind
    assert keys.verify_span == k + 1 and keys.layers == declared[KV_CACHE].layers, "the MTP layer's plane too"


def test_a_rejected_block_s_index_keys_are_never_in_reach(monkeypatch):
    """A verify step writes its block's keys, then keeps a prefix: the next admit takes the rest back, and the next
    step writes its own keys over them before its first pick. Every select sees each rejected row's slot either
    written again this step or past every row's position, so no pick can name a rejected key or a pool it ends."""
    from mstar.engine.resources.dsa.manager import DSAManager

    engine, _, _ = _build_engine(3, long_context=True)
    dsa = engine._resources[INDEX_KEYS]
    page = dsa._need_kv().config.tokens_per_page
    state = {"stale": set(), "written": set(), "block": None, "checked": 0, "rejected": 0}
    plan, write_index, select = DSAManager.plan, DSAManager.write_index, DSAManager.select

    def planned(self, step, ctx):
        state["written"], state["block"] = set(), None
        return plan(self, step, ctx)

    def wrote(self, plane, k_rows, gate=None, ape=None, label=None):
        pages, offsets = self._need_kv().write_slots(label)
        written = (pages.long() * page + offsets.long()).tolist()
        state["written"].update(written)
        if state["block"] is None:
            state["block"] = written
        return write_index(self, plane, k_rows, gate, ape, label)

    def picked(self, plane, q, w, label=None):
        ctx = self.current(label)
        table = ctx.pages.tolist()
        reach = max(ctx.host.pos)
        for slot in state["stale"] - state["written"]:
            position = table.index(slot // page) * page + slot % page
            assert position > reach, f"rejected row at {position} within reach of a row at {reach}"
        state["checked"] += 1
        return select(self, plane, q, w, label)

    def decoded(out):
        kept = out["a"]["new_token"][0].numel()
        state["stale"] = (state["stale"] - state["written"]) | set(state["block"][kept:])
        state["rejected"] += len(state["block"]) - kept

    monkeypatch.setattr(DSAManager, "plan", planned)
    monkeypatch.setattr(DSAManager, "write_index", wrote)
    monkeypatch.setattr(DSAManager, "select", picked)
    _generate(engine, {"a": LONG_PROMPTS["a"]}, MAX_TOKENS, on_decode=decoded)
    assert state["rejected"], "the MTP layer's random drafts are rejected; with none the test would show nothing"
    assert state["checked"], "no step selected"
