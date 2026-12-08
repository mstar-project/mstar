"""What a verify step's settle can't serve is refused at load.

A rewound array's verify counts sit on a host table until the next admit moves the streams back by them, so its pool
publishes each row's length as the step wrote it until then, and `KVManager.correct_len` moves no grouped stream.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import yaml
from test_state_declaration_checks import _StubModel
from test_state_verify import _array, _handle, _holed, _StubKV

from mstar.distributed.base import ShardingConfig
from mstar.graph.base import GraphEdge, GraphNode
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.testing_utils.model import StubModel
from mstar.validation import DeploymentError, placement, validate_deployment


def _graph(ranks, *walks, nodes=("LLM",)):
    return SimpleNamespace(section=SimpleNamespace(get_nodes=lambda: dict.fromkeys(nodes)), ranks=list(ranks),
                           graph_walks=set(walks))


def _apart(model, graphs) -> list[str]:
    return placement.instance_state_placement_problems(model, graphs)


class _Verifying(StubModel):
    """Node `llm` prefills and decodes, verifying over a paged pool."""

    def get_graph_walk_graphs(self):
        return {walk: GraphNode(name="llm", input_names=["x"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="y", output_modality="text"),
        ]) for walk in ("prefill", "decode")}

    def get_default_sharding_config(self):
        return ShardingConfig(groups=[], tp_enabled_nodes=set(), shard_dim={})

    def declare_state(self):
        return [_array(nodes={"llm"})]


def test_startup_refuses_a_rewound_node_s_walks_on_other_ranks(tmp_path):
    config = {"max_seq_len": 64, "node_groups": [
        {"node_names": ["llm"], "ranks": [0], "graph_walks": ["prefill"]},
        {"node_names": ["llm"], "ranks": [1], "graph_walks": ["decode"]},
    ]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(DeploymentError) as refused:
        validate_deployment(_Verifying(), config, str(path))
    assert any("Array 'kv' (verify_span=4, rewound pool)" in p and "'llm'" in p for p in refused.value.problems)


def test_a_rewound_node_s_walks_on_other_ranks_are_refused():
    graphs = [_graph([2, 3], "decode"), _graph([0, 1], "prefill"), _graph([2, 3], "verify")]
    problems = _apart(_StubModel(_array()), graphs)
    assert len(problems) == 1
    assert ("Array 'kv' (verify_span=4, rewound pool)" in problems[0]
            and "walks ['prefill'] on ranks [0, 1]; walks ['decode', 'verify'] on ranks [2, 3]" in problems[0])


@pytest.mark.parametrize("graphs", [
    [_graph([0, 1], "prefill"), _graph([0, 1], "decode")],
    [_graph([0, 1], "prefill", "decode"), _graph([2, 3], "encode", nodes=("vision",))],
], ids=["one-rank-set", "another-node-apart"])
def test_a_rewound_node_s_walks_on_one_rank_set_pass(graphs):
    assert _apart(_StubModel(_array()), graphs) == []


@pytest.mark.parametrize("array", [_array(span=1), _holed()], ids=["no-verify", "holes"])
def test_walks_apart_pass_where_no_verify_step_rewinds_the_pool(array):
    # a holed pool publishes only what each row kept
    graphs = [_graph([0], "prefill"), _graph([1], "decode")]
    assert _apart(_StubModel(array), graphs) == []


class _GroupedKV(_StubKV):
    config = SimpleNamespace(groups=(None, None))


def test_a_rewound_pool_grouped_by_an_attention_beside_the_contract_is_refused_at_load():
    # a sliding-window AttentionSpec the node declares itself groups the pool where `Rewind.check` can't see it
    with pytest.raises(ValueError, match="verify_span 4 over pool 'kv', which keeps 2 KV groups, and "
                                         "`KVManager.correct_len` moves no grouped stream"):
        _handle(kv=_GroupedKV())
