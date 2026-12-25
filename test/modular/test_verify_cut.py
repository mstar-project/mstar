"""The token cut of a node whose decode walk verifies drafts (`mstar.engine.verify_cut`): each row's run of
``accepted + 1`` tokens ends at its first stop id and at its request's budget in tokens, its output is cut to the run,
and the stop check reads the cut's verdict."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, ".")

from mstar.engine.engine import Engine  # noqa: E402
from mstar.engine.state.calls import SamplerHandle  # noqa: E402
from mstar.engine.state.contract import Sampler  # noqa: E402
from mstar.engine.verify_cut import (  # noqa: E402
    VERIFY_ACCEPTED,
    VERIFY_EMITTED,
    VERIFY_STOPPED,
    VERIFY_TOKENS,
    SpecCounts,
    VerifyCut,
)
from mstar.model.submodule_base import (  # noqa: E402
    ARNodeSubmodule,
    BatchedModelOutput,
    HostRows,
    TokenStop,
)
from mstar.observability import catalog  # noqa: E402
from mstar.observability.recorders import EdgeTransfers  # noqa: E402
from mstar.testing_utils.engine import make_engine  # noqa: E402
from mstar.worker.rebuild import Rebuilds  # noqa: E402
from mstar.worker.worker_metrics import WorkerMetrics  # noqa: E402

EOS = 9
K = 3
STOP = TokenStop(
    loop="decode_loop", buffer="new_token", stop_ids=frozenset({EOS}), sampler="sampler", walk="decode",
    prefill_walks=frozenset({"prefill"}), verify_walk="decode",
)


def _cut() -> VerifyCut:
    return VerifyCut("LLM", STOP, SpecCounts("LLM", K))


def _info(max_tokens: int = 100, ignore_eos: bool = False):
    return SimpleNamespace(
        max_tokens=max_tokens, graph_walk="decode",
        resource_configs={"sampler": SimpleNamespace(ignore_eos=ignore_eos)},
    )


def _step(blocks: list[list[int]], accepted: list[int]) -> tuple[BatchedModelOutput, HostRows]:
    """A verify step's outputs as the worker holds them once its rows landed: each row's block under the stop's
    buffer, and the same block (``text_inputs`` is the same list, as `TokenStepNode.postprocess` sets it)."""
    tokens = torch.tensor(blocks)
    rids = tuple(range(len(blocks)))
    per_rid = {}
    for rid in rids:
        run = [tokens[rid]]
        per_rid[rid] = {"new_token": run, "text_inputs": run}
    outputs = BatchedModelOutput(per_rid_outputs=per_rid)
    host = HostRows(rids, {VERIFY_TOKENS: tokens, VERIFY_ACCEPTED: torch.tensor(accepted)})
    return outputs, host


def _runs(outputs: BatchedModelOutput) -> dict[int, list[int]]:
    return {rid: out["new_token"][0].tolist() for rid, out in outputs.per_rid_outputs.items()}


def test_a_row_emits_its_accepted_drafts_and_the_token_after_them():
    cut = _cut()
    outputs, host = _step([[1, 2, 3, 4], [5, 6, 7, 8]], accepted=[3, 1])

    cut.cut_step(outputs, host, {0: _info(), 1: _info()})

    assert _runs(outputs) == {0: [1, 2, 3, 4], 1: [5, 6]}
    # the routed loop-back signal is the same list, so it is cut with it
    assert outputs.per_rid_outputs[1]["text_inputs"][0].tolist() == [5, 6]
    assert host.buffers[VERIFY_STOPPED].tolist() == [False, False]


def test_a_stop_id_in_the_run_ends_it_and_the_reply_and_one_past_the_run_does_not():
    cut = _cut()
    outputs, host = _step([[1, EOS, 3, 4], [5, 6, EOS, 8]], accepted=[3, 1])

    cut.cut_step(outputs, host, {0: _info(), 1: _info()})

    # row 1 kept 2 tokens, and its EOS is the third, which it never emits
    assert _runs(outputs) == {0: [1, EOS], 1: [5, 6]}
    assert host.buffers[VERIFY_STOPPED].tolist() == [True, False]
    assert host.buffers[VERIFY_EMITTED].tolist() == [2, 2], "a rebuild would write ids the reply never had"


def test_ignore_eos_runs_past_a_stop_id():
    cut = _cut()
    outputs, host = _step([[1, EOS, 3, 4]], accepted=[3])

    cut.cut_step(outputs, host, {0: _info(ignore_eos=True)})

    assert _runs(outputs) == {0: [1, EOS, 3, 4]}
    assert host.buffers[VERIFY_STOPPED].tolist() == [False]


def test_the_budget_counts_the_prompt_token_and_every_earlier_run():
    cut = _cut()
    # 8 tokens: the prompt walk's first, then 4 and 3 from verify steps
    infos = {0: _info(max_tokens=8)}
    first, host = _step([[1, 2, 3, 4]], accepted=[3])
    cut.cut_step(first, host, infos)
    assert host.buffers[VERIFY_STOPPED].tolist() == [False]

    second, host = _step([[5, 6, 7, 8]], accepted=[3])
    cut.cut_step(second, host, infos)

    assert _runs(second) == {0: [5, 6, 7]}
    assert host.buffers[VERIFY_STOPPED].tolist() == [True]


def test_a_torn_down_request_starts_its_budget_over():
    cut = _cut()
    outputs, host = _step([[1, 2, 3, 4]], accepted=[3])
    cut.cut_step(outputs, host, {0: _info(max_tokens=6)})

    cut.remove_request(0)
    outputs, host = _step([[1, 2, 3, 4]], accepted=[3])
    cut.cut_step(outputs, host, {0: _info(max_tokens=6)})

    assert _runs(outputs) == {0: [1, 2, 3, 4]}


def test_the_counters_count_drafts_before_the_cut():
    cut = _cut()
    outputs, host = _step([[1, EOS, 3, 4], [5, 6, 7, 8]], accepted=[3, 0])

    cut.cut_step(outputs, host, {0: _info(), 1: _info()})

    assert (cut.spec.drafted, cut.spec.accepted, cut.spec.verify_rows) == (6, 3, 2)
    assert cut.spec.accepted_hist.tolist() == [1, 0, 0, 1]
    assert cut.spec.acceptance_length() == 2.5


def test_a_step_that_stages_its_whole_block_under_the_stop_buffer_is_refused():
    cut = _cut()
    outputs, host = _step([[1, 2, 3, 4]], accepted=[3])
    host.buffers["new_token"] = host.buffers[VERIFY_TOKENS]

    with pytest.raises(RuntimeError, match="stages 'new_token'"):
        cut.cut_step(outputs, host, {0: _info()})


def test_a_verify_walk_stops_on_the_cut_not_on_the_runtime_check():
    with pytest.raises(ValueError, match="drop runtime_check"):
        TokenStop(loop="l", buffer="b", stop_ids=frozenset(), sampler="s", verify_walk="decode", runtime_check=True)


def test_the_stop_check_reads_the_cuts_verdict():
    # the stop checks read nothing of the node but its TokenStop
    node = SimpleNamespace(token_stop=STOP)
    cut = _cut()
    outputs, host = _step([[1, EOS, 3, 4], [5, 6, 7, 8]], accepted=[3, 3])
    cut.cut_step(outputs, host, {0: _info(), 1: _info()})

    stops = ARNodeSubmodule.check_stop_batched(node, [0, 1], {0: _info(), 1: _info()}, host)

    assert stops == {0: {"decode_loop"}}
    with pytest.raises(RuntimeError, match="token cut"):
        ARNodeSubmodule.check_stop(node, "0", _info(), outputs.per_rid_outputs[0])
    # a verify step the cut never saw: its blocks would decide the stop
    _, uncut = _step([[1, EOS, 3, 4]], accepted=[3])
    with pytest.raises(RuntimeError, match="reached its stop check uncut"):
        ARNodeSubmodule.check_stop_batched(node, [0], {0: _info()}, uncut)


def _handles(verify: int):
    sampler = Sampler("sampler", nodes={"LLM"}, vocab_size=16, penalty=False, verify=verify)
    return {"sampler": SamplerHandle(sampler, resource=None)}


def test_the_engine_refuses_a_cut_its_rows_would_not_reach():
    with pytest.raises(RuntimeError, match="on the state contract"):
        Engine._verify_cut(None, "LLM", STOP, {})
    with pytest.raises(RuntimeError, match="verifies no drafts; declare Sampler\\(verify=k\\)"):
        Engine._verify_cut(None, "LLM", STOP, _handles(0))
    mixed = SimpleNamespace(get_combined_graph_walks=lambda: {"LLM": {"mixed": {"prefill", "decode"}}})
    with pytest.raises(RuntimeError, match="combined walks \\['mixed'\\]"):
        Engine._verify_cut(mixed, "LLM", STOP, _handles(K))
    # a rows-only step would route one token a row and hand the cut no output to cut
    def node(kept=frozenset(), inline=None):
        return SimpleNamespace(device_loopback_signals=lambda walk: kept if walk == "decode" else frozenset(),
                               inline_signals=lambda walk: (inline or {}) if walk == "decode" else {})

    with pytest.raises(RuntimeError, match=r"keeps \['text_inputs'\] on the device"):
        Engine._verify_cut(None, "LLM", STOP, _handles(K), node(kept=frozenset({"text_inputs"})))
    with pytest.raises(RuntimeError, match=r"keeps \['text_inputs'\] on the device"):
        Engine._verify_cut(None, "LLM", STOP, _handles(K), node(inline={"text_inputs": "new_token"}))
    # a row that reads its input off the device and routes its run is cut
    assert Engine._verify_cut(None, "LLM", STOP, _handles(K), node()).k == K
    handles = _handles(K)
    # the cut counts on the sampler, where a node that cuts its own rows counts them too
    assert Engine._verify_cut(None, "LLM", STOP, handles).spec is handles["sampler"].spec
    assert handles["sampler"].spec.k == K


def test_the_engine_cuts_a_step_of_its_verify_walk_and_refuses_verify_tokens_elsewhere():
    eng = make_engine(_verify_cuts={"LLM": _cut()})
    outputs, host = _step([[1, 2, 3, 4]], accepted=[0])
    for node, walk in (("LLM", "prefill"), ("Talker", "decode")):
        # its blocks would reach the client whole
        step = SimpleNamespace(node_name=node, step_context=SimpleNamespace(graph_walk=walk),
                               per_request_info={0: _info()})
        with pytest.raises(RuntimeError, match="names no such verify_walk"):
            eng.cut_verify_step(step, outputs, host)
    assert _runs(outputs) == {0: [1, 2, 3, 4]}

    verify = SimpleNamespace(node_name="LLM", step_context=SimpleNamespace(graph_walk="decode"),
                             per_request_info={0: _info()})
    eng.cut_verify_step(verify, outputs, host)
    assert _runs(outputs) == {0: [1]}
    assert eng.verify_cuts()["LLM"]._emitted == {0: 1}


def test_the_worker_cuts_a_step_that_hands_over_verify_tokens_before_its_stop_check():
    from test_send_registration_failure import _decode_step, _postprocess_worker

    w = _postprocess_worker(refuse=set())
    engine = w.engine_manager.get_engine("llm")
    order = []
    engine.cut_verify_step = lambda batch, outputs, host_rows: order.append(("cut", sorted(host_rows.buffers)))
    check = engine.check_stop_for_batch
    engine.check_stop_for_batch = lambda *args, **kwargs: (order.append(("stop",)), check(*args, **kwargs))[1]

    pending, outputs = _decode_step([0, 1])
    outputs.check_stop_buffers = {VERIFY_TOKENS: torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
                                  VERIFY_ACCEPTED: torch.tensor([3, 1])}
    w.pipeline._finish_step(pending, outputs)
    assert order == [("cut", [VERIFY_ACCEPTED, VERIFY_TOKENS]), ("stop",)]

    # a step that hands over no block never reaches the cut
    order.clear()
    pending, outputs = _decode_step([0, 1])
    w.pipeline._finish_step(pending, outputs)
    assert order == [("stop",)]


def test_the_worker_reports_the_cuts_counters_from_when_counting_starts():
    cut = _cut()
    outputs, host = _step([[1, 2, 3, 4]], accepted=[2])
    cut.cut_step(outputs, host, {0: _info()})
    eng = SimpleNamespace(paged_kv_caches=list, spec_counts=lambda: {"LLM": cut.spec}, prefix_tokens=dict)
    metrics = WorkerMetrics(
        "worker_0", 3600.0, frozenset({"LLM"}), eng, SimpleNamespace(pending_rows=dict), Rebuilds({}, {}),
        send=[].append, enable_transfers=lambda: EdgeTransfers("SHM"), preemptions={},
    )
    metrics.start_counting()
    outputs, host = _step([[1, 2, 3, 4], [5, 6, 7, 8]], accepted=[3, 1])
    cut.cut_step(outputs, host, {0: _info(), 1: _info()})

    snapshots = {s.name: s for s in metrics.snapshot()}

    values = {
        family.name: (snapshots[family.name].label_values, snapshots[family.name].values)
        for family in (catalog.SPEC_DRAFT_TOKENS, catalog.SPEC_ACCEPTED_TOKENS, catalog.SPEC_VERIFY_ROWS)
    }
    assert values == {
        catalog.SPEC_DRAFT_TOKENS.name: ([["LLM"]], [6]),
        catalog.SPEC_ACCEPTED_TOKENS.name: ([["LLM"]], [4]),
        catalog.SPEC_VERIFY_ROWS.name: ([["LLM"]], [2]),
    }
    # rows [3, 1] accepted: both took draft 0, one took drafts 1 and 2; the step before counting starts is left out
    per_position = snapshots[catalog.SPEC_ACCEPTED_PER_POSITION.name]
    assert dict(zip(map(tuple, per_position.label_values), per_position.values, strict=True)) == {
        ("LLM", "0"): 2, ("LLM", "1"): 1, ("LLM", "2"): 1,
    }
    assert cut.spec.accepted_per_position().tolist() == [3, 2, 1]
    assert sum(per_position.values) == values[catalog.SPEC_ACCEPTED_TOKENS.name][1][0]
