"""GLM-5.3 prefix reuse through the real ``Engine`` on CPU: a prompt that shares an earlier prompt's pages starts from
the KV pages, the DSA index keys on them and the KDA state cached at their end, and decodes the greedy tokens a cold
engine does, on dense MLA and on the DSA path. Under MTP the model keys no prompt yet.
"""
from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

sys.path.insert(0, ".")

import pytest
import torch
from test_glm5next_mtp_cpu import _batch, _carry, _GreedySampler, _stubs  # noqa: F401 (the fixture)

from mstar.api_server.data_worker import PreprocessWorkerThread
from mstar.communication.tensors import LocalTransferEngine
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner
from mstar.engine.engine import Engine
from mstar.engine.resources import SamplingReqConfig
from mstar.engine.resources.kv.config import KVReqConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.step import StepContext
from mstar.engine.state.adapters import kv_layouts
from mstar.model.base import PrefixKeys, keyed_labels, serving_resources
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
from mstar.model.glm5_next.config import KDA_STATE, KV_CACHE, PROMPT_LEN, SAMPLER, Glm5NextModelConfig
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel, process_weights_after_loading
from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule
from mstar.utils.device import DeviceCapability
from mstar.worker.host_copies import HostCopies

MAX_TOKENS = 64
_PATHS = pytest.mark.parametrize("long_context", [False, True], ids=["dense", "dsa"])


def _model(long_context: bool) -> Glm5NextModel:
    """``long_context``: past index_topk (64) on the DSA path; else dense MLA, its index_topk raised to the window."""
    model = Glm5NextModel(
        "x", config_variant="reduced", tokenizer_mode="byte", kda_conv_dtype=torch.float32, kda_max_requests=4,
    )
    model.config = (Glm5NextModelConfig.reduced_long_context(max_seq_len=1024) if long_context
                    else dataclasses.replace(Glm5NextModelConfig.reduced(), index_topk=960, max_seq_len=1024))
    # no weights loaded, so no checkpoint to name: the deployment's salt roots the cache instead (`_engine`)
    assert model.checkpoint_path() is None
    return model


def _engine(model: Glm5NextModel, prefix_slots: int) -> tuple[Engine, Glm5NextLLMSubmodule]:
    """Without snapshot slots the KDA pool keeps every cache on the node shut."""
    torch.manual_seed(0)
    lm = Glm5NextForCausalLM(model.config)
    for p in lm.parameters():
        if p.dtype.is_floating_point:
            # large enough that the greedy token depends on its context, not the last token alone
            torch.nn.init.normal_(p, std=0.1)
    process_weights_after_loading(lm, torch.device("cpu"))
    sub = Glm5NextLLMSubmodule(lm.eval(), model.config)
    deployment = {"resources": {KV_CACHE: {"prefix_cache_salt": "a salt"}, KDA_STATE: {"prefix_slots": prefix_slots}}}
    engine = Engine(None)
    engine.load_model(
        {"LLM": sub}, serving_resources(model, deployment),
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        device=torch.device("cpu"),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="e", my_session_id="s", transfer_engine=LocalTransferEngine("localhost"),
        ),
        model=model,
    )
    engine.configure_chunking(model, deployment)
    greedy = _GreedySampler()
    engine._resources[SAMPLER] = greedy
    engine._submodules["LLM"].resources[SAMPLER] = greedy
    sub.node_resources[SAMPLER] = greedy
    sub.sampler.resource = greedy
    engine.warmup()
    return engine, sub


def _request(model: Glm5NextModel, engine: Engine, rid: str, text: str,
             ids: torch.Tensor | None = None) -> torch.Tensor:
    """Tokenize and key ``text`` as the preprocess worker and conductor do, and add it. ``ids`` stand in for the
    tokens of a ``text`` as long."""
    out = model.process_prompt(text, ["text"], ["text"])
    tensors = dict(out.new_input_tensors)
    if ids is not None:
        assert len(ids) == len(tensors["text_inputs"][0])
        tensors["text_inputs"] = [ids]
    layouts = kv_layouts(model.declare_state(), out.metadata["state_layout"], {})
    rows = {key: {label: layout.row() for label, layout in by.items()} for key, by in layouts.items()}
    worker = SimpleNamespace(
        _keyed_labels=keyed_labels(model), model=model,
        _prefix_page_sizes={KV_CACHE: engine._resources[KV_CACHE].config.tokens_per_page},
        _page_layout=lambda *args: PreprocessWorkerThread._page_layout(None, *args),
    )
    sent = PreprocessWorkerThread._prefix_keys(worker, tensors, layouts, rows, None, {})
    kv = KVReqConfig()
    kv.apply_conductor_config(
        kv_layout=rows[KV_CACHE], loop_caps={"decode_loop": MAX_TOKENS + 4},
        **{name: by[KV_CACHE] for name, by in sent.items()},
    )
    engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0), KV_CACHE: kv})
    return tensors["text_inputs"][0]


def _info(rid: str, walk: str, decode_iter: int, prompt_len: int) -> CurrentForwardPassInfo:
    return CurrentForwardPassInfo(
        request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walk, fwd_index=0, random_seed=0,
        max_tokens=MAX_TOKENS, resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0)},
        dynamic_loop_iter_counts={"decode_loop": decode_iter},
        step_metadata={PROMPT_LEN: prompt_len} if walk == "decode" else {},
    )


class Run(NamedTuple):
    # each request's emitted tokens
    tokens: dict[str, list[int]]
    # the prompt tokens its prefill ran; the rest of its prompt came from the cache
    prefilled: dict[str, int]


def _step(engine: Engine, walk: str, inputs: dict[str, dict], decode_iter: int = 0,
          prompt_lens: dict[str, int] | None = None, ran: dict[str, int] | None = None) -> dict:
    """One step, as the worker runs it; ``ran`` receives the tokens it ran of each request."""
    rids = list(inputs)
    batch = _batch(
        node_name="LLM",
        per_request_info={rid: _info(rid, walk, decode_iter, (prompt_lens or {}).get(rid, 0)) for rid in rids},
        per_request_input_tensors=inputs,
        step_context=StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False),
    )
    engine.prepare_inputs(batch)
    assert not batch.failed_requests, batch.failed_requests
    if ran is not None:
        ran.update({rid: inp.input_seq_len for rid, inp in zip(batch.prepared_rids, batch.inputs, strict=True)})
    outputs = engine.exec_and_postprocess(batch)
    assert batch.admit_error is None, batch.admit_error
    engine.finalize_batch(batch)
    # the worker's postprocess: the stop check's host rows key what the step sampled
    cpu = torch.device("cpu")
    host, rows = HostCopies(cpu, DeviceCapability.of(cpu)).prematerialize_for_check_stop(
        outputs, None, request_ids=batch.request_ids)
    engine.step_finished(batch, host, host_rows=rows)
    engine.check_stop_for_batch(batch, host, host_rows=rows)
    return outputs.per_rid_outputs


def _generate(engine: Engine, prompts: dict[str, torch.Tensor], decodes: int = 4) -> Run:
    """Prefill ``prompts`` in one step, then decode them together."""
    prefilled: dict[str, int] = {}
    out = _step(engine, "prefill", {rid: {"text_inputs": [ids]} for rid, ids in prompts.items()}, ran=prefilled)
    seqs = {rid: out[rid]["new_token"][0].reshape(-1).tolist() for rid in prompts}
    lens = {rid: len(ids) for rid, ids in prompts.items()}
    for i in range(decodes):
        out = _step(engine, "decode", {rid: _carry(out[rid]) for rid in prompts}, i, prompt_lens=lens)
        for rid in prompts:
            seqs[rid] += out[rid]["new_token"][0].reshape(-1).tolist()
    return Run(seqs, prefilled)


SHARED = "".join(f"line {i}: the quick brown fox jumps over the lazy dog. " for i in range(6))[:270]
OTHER = "an unrelated prompt that shares nothing with the others."


B_TEXT = SHARED + " but the second one asks something else."


def _warm(long_context: bool, *, prefill_graphs: bool = False) -> tuple[Glm5NextModel, Engine]:
    """An engine that served a, whose prompt shares SHARED's pages with b's."""
    model = _model(long_context)
    model.config.prefill_graphs = prefill_graphs
    warm, _ = _engine(model, prefix_slots=4)
    _generate(warm, {"a": _request(model, warm, "a", SHARED + " and then the first request ends here.")})
    warm.remove_request("a")
    return model, warm


@_PATHS
def test_a_prompt_past_a_cached_prefix_decodes_as_a_cold_run(long_context):
    model, warm = _warm(long_context)
    got = _generate(warm, {"b": _request(model, warm, "b", B_TEXT), "c": _request(model, warm, "c", OTHER)})
    cold_model = _model(long_context)
    cold, _ = _engine(cold_model, prefix_slots=0)
    ref = _generate(cold, {"b": _request(cold_model, cold, "b", B_TEXT), "c": _request(cold_model, cold, "c", OTHER)})
    page = warm._resources[KV_CACHE].config.tokens_per_page
    # what ran, not the KV cache's own hit count: the KDA pool cuts that to its snapshot
    assert got.prefilled == {"b": len(B_TEXT) - len(SHARED) // page * page, "c": len(OTHER)}
    assert ref.prefilled == {"b": len(B_TEXT), "c": len(OTHER)}
    assert got.tokens == ref.tokens, "a prefix hit changed the greedy output"


def test_mtp_keys_no_prompt_until_the_long_case_is_rerun():
    """A hit under MTP would reuse the MTP layer's row for a cached page's last token, which paired the token after the
    page as the request that filled it had it, and one of six 482k-token multikey cases was answered wrong with the
    prefix cache and MTP both on. So MTP keys nothing yet; without it the prompt and the reply are keyed."""
    assert keyed_labels(Glm5NextModel("x", tokenizer_mode="byte", mtp_num_draft_tokens=3)) == {}
    (label,) = keyed_labels(Glm5NextModel("x", tokenizer_mode="byte"))[KV_CACHE].values()
    assert label.keys == PrefixKeys("text_inputs", ("prefill",), growth=True)


def test_the_next_turn_starts_past_the_reply_s_pages():
    """Without MTP, at one rank, the reply's ids key the pages decode fills and the KDA state saved at their end: a
    turn that re-sends the prompt and the reply prefills only what follows the reply's last whole page."""
    model = _model(long_context=True)
    warm, _ = _engine(model, prefix_slots=4)
    page = warm._resources[KV_CACHE].config.tokens_per_page
    prompt = "".join(f"turn {i}: what does the fox say? " for i in range(10))[:page + 72]
    a = _request(model, warm, "a", prompt)
    # decode fills the prompt's last page
    reply = torch.tensor(_generate(warm, {"a": a}, decodes=60).tokens["a"][:58])
    warm.remove_request("a")

    turn = torch.cat([a, reply, a[:20]])
    assert len(a) // page == 1 and (len(a) + len(reply)) // page == 2
    got = _generate(warm, {"b": _request(model, warm, "b", "x" * len(turn), ids=turn)})
    assert got.prefilled == {"b": len(turn) - 2 * page}

    cold_model = _model(long_context=True)
    cold, _ = _engine(cold_model, prefix_slots=0)
    ref = _generate(cold, {"b": _request(cold_model, cold, "b", "x" * len(turn), ids=turn)})
    assert ref.prefilled == {"b": len(turn)}
    assert got.tokens == ref.tokens, "a hit on the reply's pages changed the greedy output"


@pytest.mark.parametrize("kept", [True, False])
def test_a_token_the_model_throws_away_is_not_keyed(monkeypatch, kept):
    """Qwen3-Omni runs a prompt in one part per image, and each part samples a token. Only the last part's is the
    reply's, so one more in the chain files the reply's pages where the next turn doesn't look."""
    model = _model(long_context=False)
    engine, sub = _engine(model, prefix_slots=4)
    declare = sub.declare_step

    def declare_step(*args, **kwargs):
        step = declare(*args, **kwargs)
        sample = dataclasses.replace(step.state[SAMPLER], kept_rows=None if kept else frozenset())
        return dataclasses.replace(step, state={**step.state, SAMPLER: sample})

    monkeypatch.setattr(sub, "declare_step", declare_step)
    ids = _request(model, engine, "a", OTHER)
    out = _step(engine, "prefill", {"a": {"text_inputs": [ids]}})

    kv = engine._resources[KV_CACHE]
    kv.flush_chain_backlog()
    sampled = out["a"]["new_token"][0].reshape(-1).tolist()
    page = kv.config.tokens_per_page
    assert kv._streams["a"]["main"].chain.unkeyed == ids.tolist()[len(ids) // page * page:] + (sampled if kept else [])


@_PATHS
def test_only_a_dsa_prefill_past_a_cached_prefix_leaves_its_captures(long_context):
    """The suffix fits a prefill bucket but its positions exceed it. Only DSA refuses replay."""
    model, warm = _warm(long_context, prefill_graphs=True)
    b = _request(model, warm, "b", B_TEXT)
    infos = {"b": _info("b", "prefill", 0, 0)}
    batch = _batch(
        node_name="LLM", per_request_info=infos, per_request_input_tensors={"b": {"text_inputs": [b]}},
        step_context=StepContext(request_ids=("b",), graph_walk="prefill", slot=0, capture=False),
    )
    warm.prepare_inputs(batch)
    assert not batch.chunk_ranges, "the row fits one step: only its cached prefix cuts it"
    (cut,) = batch.inputs
    page = warm._resources[KV_CACHE].config.tokens_per_page
    assert cut.chunk_start == batch.per_request_input_metadata["b"].chunk_start == len(SHARED) // page * page
    assert cut.is_final_chunk and batch.per_request_input_metadata["b"].is_final_chunk
    node = warm._submodules["LLM"]
    sub = node.submodule
    assert sub.cg_key_info("prefill", infos, batch.per_request_input_metadata) is None
    assert sub.declare_step("prefill", ["b"], [cut], per_request_info=infos).cg_key_info is None

    # CPU has no graph backend. Register a slot from the real prefill config for the lease lookup.
    runner = AcceleratorGraphRunner(
        "LLM", sub, node.resources, warm._runner, torch.device("cpu"), None, node.joint_comm_group,
        num_slots=1, head_shards=node.head_shards,
    )
    spec = next(s for s in runner._get_slot_specs() if s.bucket.graph_walk == "prefill" and s.num_tokens == 128)
    runner._register_slot(spec, object())
    node.accelerator_graph_runner = runner
    assert cut.input_seq_len <= spec.num_tokens < cut.chunk_start + cut.input_seq_len
    assert runner.select_bucket("prefill", 1, cut.input_seq_len) == spec.bucket
    if not long_context:
        assert warm.reserve_replay_slot(batch).bucket == spec.bucket
        return

    with patch.object(runner, "select_bucket", side_effect=AssertionError("DSA must refuse before bucket selection")):
        outputs = warm.exec_and_postprocess(batch)
    assert batch.step_context.slot_lease is None
    assert batch.admit_error is None and not batch.failed_requests
    assert outputs.per_rid_outputs["b"]["new_token"][0].numel() == 1
