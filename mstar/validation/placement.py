"""Placement checks: walks and partitions, ``node_groups``, the worker graphs
they divide into, the parallel groups each worker is handed, and the weights
that pick a request's replica among them."""

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from mstar.conductor.routing import RoutingWeights
from mstar.distributed.base import PARALLEL_AXES, ShardingConfig, node_group_axis_sizes
from mstar.distributed.communication import GlobalParallelConfig
from mstar.engine.resources.context_parallel import position_pools
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig
from mstar.engine.resources.sequence_shard import sequence_parallel_refusals
from mstar.engine.resources.spec import NodeResourceSpec
from mstar.graph.base import GraphSection, self_triggered, top_level_entities
from mstar.model.base import Model, WorkerGraph

if TYPE_CHECKING:
    from mstar.model.components.moe_parallel import MoeParallelConfig

# MAX_INPUTS in rust/src/graph/spec.rs: the Rust runtime keeps a node's
# readiness in a u64 mask.
MAX_NODE_INPUTS = 64


def node_groups_problems(config: Mapping[str, Any]) -> list[str]:
    """A missing ``node_groups``, or an entry the placement checks cannot read."""
    node_groups = config.get("node_groups")
    if node_groups is None:
        return ["the config must define `node_groups`"]
    if not isinstance(node_groups, list):
        return [f"`node_groups` must be a list of entries; got {node_groups!r}"]
    return [
        problem for i, group in enumerate(node_groups)
        if (problem := _node_group_entry_problem(i, group))
    ]


# Far above any useful weight, and low enough that no replica's cost overflows to inf, where
# inf - inf would make it NaN and fail every pick.
_MAX_ROUTING_WEIGHT = 1e6


def routing_weights_problems(config: Mapping[str, Any]) -> list[str]:
    """``routing_weights``, the data-parallel replica pick's: one per term of
    the cost, each a number from 0 to ``_MAX_ROUTING_WEIGHT``, since the cost
    is a sum of weighted terms, and ``load`` above 0 when another term is, or
    nothing would spread a hot prefix."""
    weights = config.get("routing_weights")
    if weights is None:
        return []
    if not isinstance(weights, Mapping):
        return [f"routing_weights must be a mapping of {list(RoutingWeights._fields)}; got {weights!r}"]
    problems = []
    unknown = sorted(set(weights) - set(RoutingWeights._fields), key=str)
    if unknown:
        problems.append(f"routing_weights names {unknown}; it takes {list(RoutingWeights._fields)}")
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= _MAX_ROUTING_WEIGHT:
            problems.append(
                f"routing_weights.{name} must be a number from 0 to {_MAX_ROUTING_WEIGHT:g}; got {weight!r}"
            )
    if not problems and not weights.get("load", RoutingWeights._field_defaults["load"]) and any(
        weights.get(name, default) for name, default in RoutingWeights._field_defaults.items() if name != "load"
    ):
        problems.append("routing_weights.load must be above 0 while another weight is")
    return problems


def _is_count(value: Any, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _node_group_entry_problem(i: int, group: Any) -> str | None:
    if (
        not isinstance(group, dict)
        or not isinstance(group.get("node_names"), list)
        or not isinstance(group.get("ranks"), list)
        or not group["ranks"]
    ):
        return f"node_groups[{i}] needs a `node_names` list and a non-empty `ranks` list; got {group!r}"
    for key in ("node_names", "graph_walks"):
        names = group.get(key, [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            return f"node_groups[{i}]: {key} must be a list of names; got {names!r}"
    if not all(_is_count(rank, 0) for rank in group["ranks"]):
        return f"node_groups[{i}]: ranks must be integers >= 0; got {group['ranks']!r}"
    for key in (f"{axis}_size" for axis in PARALLEL_AXES):
        if not _is_count(group.get(key, 1), 1):
            return f"node_groups[{i}]: {key} must be an integer >= 1; got {group[key]!r}"
    return None


def check_placement(model: Model, config: Mapping[str, Any]) -> list[str]:
    """Problems with ``node_groups`` and the walks and partitions it places.

    ``Model.get_worker_graphs`` runs this before it divides the walks, after
    any setup a model does from ``node_groups`` (BAGEL adds its CFG walk).
    """
    malformed = node_groups_problems(config)
    if malformed:
        return malformed
    node_groups = config["node_groups"]
    walk_graphs = model.get_graph_walk_graphs()
    return [
        *_node_group_shapes(model, node_groups),
        *_walk_partitions(model, walk_graphs),
        *_node_placement(walk_graphs, node_groups),
        *_chunked_streams(model, walk_graphs),
    ]


def check_worker_graphs(
    model: Model,
    worker_graphs: Sequence[WorkerGraph],
    sharding_config: ShardingConfig,
    specs: Sequence[NodeResourceSpec] | None,
    moe_parallel: "Mapping[str, MoeParallelConfig] | None" = None,
) -> list[str]:
    """Problems with the worker graphs ``model.get_worker_graphs`` built, and
    with the parallel groups the conductor would hand each worker. With no
    ``specs`` (the model could not declare them) the checks on resource
    placement, and on what a node's SP ranks do, are skipped. ``moe_parallel``
    is each node's ``ep_config``."""
    walk_to_wgs: dict[str, list[WorkerGraph]] = {}
    for wg in worker_graphs:
        for walk in sorted(wg.graph_walks):
            walk_to_wgs.setdefault(walk, []).append(wg)
    return [
        *_input_limits(walk_to_wgs),
        *_stream_driven_walks(model, walk_to_wgs),
        *_loop_successors(walk_to_wgs),
        *_sharding_groups(worker_graphs, sharding_config),
        *_worker_parallelism(worker_graphs, specs or ()),
        *_sequence_parallel(worker_graphs, specs, moe_parallel or {}),
        *_paged_kv_on_cfg_ranks(worker_graphs, specs or ()),
        *(_rewound_walks_apart(model, worker_graphs) if specs is not None else ()),
        *(value_placement_problems(model, worker_graphs) if specs is not None else ()),
    ]


def _rewound_walks_apart(model: Model, worker_graphs: Sequence[WorkerGraph]) -> Iterator[str]:
    """A node whose verify steps rewind its pool (`rewinds`) with its walks on different ranks. Its pool publishes a
    row's length as the step wrote it until the next admit takes back what the row didn't keep, so a worker running
    another of its walks could read the rejected entries."""
    from mstar.engine.state.adapters import rewinds
    from mstar.engine.state.contract import Array

    for array in model.declare_state():
        if not isinstance(array, Array) or not rewinds(array):
            continue
        for node in sorted(array.nodes):
            placed: dict[tuple[int, ...], set[str]] = {}
            for wg in worker_graphs:
                if node in wg.section.get_nodes():
                    placed.setdefault(tuple(wg.ranks), set()).update(wg.graph_walks)
            if len(placed) > 1:
                where = "; ".join(f"walks {sorted(walks)} on ranks {list(ranks)}"
                                  for ranks, walks in sorted(placed.items()))
                yield (
                    f"Array {array.name!r}.verify_span: {array.verify_span} on node {node!r}, whose {where}: its pool "
                    "publishes a verify row's length before the next admit takes back what the row didn't keep, so "
                    "the other ranks would read the rejected entries; place the node's walks on one set of ranks"
                )


def value_placement_problems(model: Model, worker_graphs: Sequence[WorkerGraph]) -> list[str]:
    """A Value whose nodes' walks a request runs on more than one instance, as a prefill/decode split places them.

    A Value lives in the engine of the instance whose step wrote it, and nothing carries one between instances (a
    split hands over a request's KV pages alone), so a walk on the other instance would read a Value it never wrote:
    MTP's and EAGLE-3's draft seed, written by a prompt's last step and read by the first verify step, or a recurrent
    layer's state. Every walk of every node that touches one runs on the same workers (`_on_same_workers`)."""
    from mstar.engine.state.contract import Array, is_value

    values: dict[frozenset[str], list[str]] = {}
    for array in model.declare_state():
        if isinstance(array, Array) and is_value(array):
            values.setdefault(array.nodes, []).append(array.name)
    problems = []
    for nodes, names in sorted(values.items(), key=lambda item: sorted(item[0])):
        wgs = [wg for wg in worker_graphs if nodes & wg.section.get_nodes().keys()]
        if len(wgs) > 1 and not _on_same_workers(wgs):
            placed = "; ".join(f"walks {sorted(wg.graph_walks)} on ranks {wg.ranks}" for wg in wgs)
            problems.append(
                f"the Values {sorted(names)} of nodes {sorted(nodes)} live on one instance, but those nodes' walks "
                f"run on more than one ({placed}). Nothing carries a Value between instances, so a walk would read "
                f"one it never wrote; place every walk of {sorted(nodes)} on the same ranks."
            )
    return problems


def _chunked_streams(
    model: Model, walk_graphs: Mapping[str, GraphSection],
) -> Iterator[str]:
    """A chunked node's stream that its consumer would misread.

    A ``per_chunk_outputs`` edge sends each chunk's piece as an item of its
    own, so its consumer has to allow partial input. A gathered stream sends
    every piece at once, which the consumer reads as one item only if the
    connection joins them (``join_dim``) or it takes pieces anyway. A
    consumer's ChunkPolicy counts items, so either mistake hands it the first
    chunk as the whole input rather than failing.
    """
    from mstar.model.submodule_base import chunk_loop_name

    connections = {
        (conn.edge_name, conn.to_partition): conn
        for conn in model.get_partition_topology().connections
    }
    for (node, walk), policy in model.chunking_policy_of().items():
        if not policy.chunkable:
            continue
        loop = walk_graphs[walk].get_loops().get(chunk_loop_name(node, walk))
        if loop is None:
            continue
        where = f"node {node!r} in walk {walk!r}"
        per_chunk = {e.name: e for e in loop.section.outputs if e.name in policy.per_chunk_outputs}
        for name in sorted(policy.per_chunk_outputs - per_chunk.keys()):
            yield f"{where} names per-chunk output {name!r}, which is not one of its outputs"
        for edge in per_chunk.values():
            if not edge.is_streaming:
                yield (
                    f"{where} sends {edge.name!r} per chunk, but it is not a streaming edge; "
                    "only a streaming consumer can take a prompt's chunks one at a time"
                )
                continue
            conn = connections.get((edge.name, getattr(edge, "target_partition", "")))
            if conn is not None and not conn.chunk_policy_factory().allow_partial_input():
                yield (
                    f"{where} sends {edge.name!r} per chunk, but its consumer in partition "
                    f"{conn.to_partition!r} does not allow partial input; set it "
                    "(FixedChunkPolicy(allow_partial=True)), or gather the edge "
                    "(accumulated_outputs) and join it (Connection.join_dim)"
                )
        for edge in loop.accumulated_outputs:
            if not edge.is_streaming:
                continue
            conn = connections.get((edge.name, getattr(edge, "target_partition", "")))
            if conn is not None and conn.join_dim is None \
                    and not conn.chunk_policy_factory().allow_partial_input():
                yield (
                    f"{where} gathers stream {edge.name!r}, whose consumer in partition "
                    f"{conn.to_partition!r} would read each chunk's piece as an item of "
                    "its own; join them (Connection.join_dim), or send it per chunk "
                    "(per_chunk_outputs) into a consumer that allows partial input"
                )


def _describe(wg: WorkerGraph) -> str:
    return (
        f"the worker graph of {sorted(wg.graph_walks)} with nodes "
        f"{sorted(wg.section.get_nodes())} on ranks {wg.ranks}"
    )


def _node_group_shapes(model: Model, node_groups: list[dict]) -> Iterator[str]:
    sharding = model.get_default_sharding_config()
    for i, group in enumerate(node_groups):
        names, ranks = group["node_names"], group["ranks"]
        sizes = node_group_axis_sizes(group)
        instance = math.prod(sizes.values())
        if len(ranks) % instance:
            yield (
                f"node_groups[{i}] (nodes {names}) has {len(ranks)} ranks; not "
                f"divisible by its instance size ({sizes}: {instance})."
            )
        blocks = [ranks[base:base + instance] for base in range(0, len(ranks), instance)]
        if instance > 1 and any(block != sorted(block) for block in blocks):
            # torch orders a process group by global rank, the mesh by this
            # list: out of order, a gather would come back in another order
            # than the one each rank split its work by
            yield (
                f"node_groups[{i}] (nodes {names}) lists its ranks {ranks} out of order; "
                f"each lockstep instance's {instance} ranks must be ascending."
            )
        for axis, size in sizes.items():
            if axis == "sp":  # checked with the resources, in `_sequence_parallel`
                continue
            enabled = getattr(sharding, f"{axis}_enabled_nodes")
            unsupported = [node for node in names if node not in enabled]
            if size > 1 and unsupported:
                yield (
                    f"node_groups[{i}] has {axis}_size {size} and contains nodes not "
                    f"in {axis}_enabled_nodes {sorted(enabled)}: {names}"
                )
        cfg = sizes["cfg"]
        for node in names:
            branches = sharding.cfg_enabled_nodes.get(node)
            if cfg > 1 and branches is not None and branches % cfg:
                yield (
                    f"node_groups[{i}] has cfg_size {cfg}, which does not divide the "
                    f"{branches} guidance branches {node!r} runs."
                )


def _walk_partitions(model: Model, walk_graphs: Mapping[str, GraphSection]) -> Iterator[str]:
    """A walk in no partition or in two: its worker graphs are registered on no
    worker, or in both partitions."""
    partitions = model.get_partitions()
    for part in partitions:
        unknown = sorted(part.graph_walks - walk_graphs.keys())
        if unknown:
            yield (
                f"Partition {part.name!r} lists graph walks {unknown} that "
                f"get_graph_walk_graphs() does not define (walks: {sorted(walk_graphs)})."
            )
    for walk in walk_graphs:
        owners = [part.name for part in partitions if walk in part.graph_walks]
        if len(owners) != 1:
            yield (
                f"Graph walk {walk!r} is in {len(owners)} partitions {owners}; "
                "every walk must be listed in the graph_walks of exactly one "
                "PartitionDefinition from get_partitions()."
            )


def _node_placement(walk_graphs: Mapping[str, GraphSection], node_groups: list[dict]) -> Iterator[str]:
    """A node of a walk in no node_group or in two (the later group silently
    wins), a node_group naming a walk the model does not define, and a rank no
    walk runs on: the deployment starts a worker per rank ``node_groups`` names
    (``deployment_workers``), and this one would have nothing to do."""
    for i, group in enumerate(node_groups):
        unknown = sorted(set(group.get("graph_walks", [])) - walk_graphs.keys())
        if unknown:
            yield (
                f"node_groups[{i}] (nodes {group['node_names']}) lists "
                f"graph_walks {unknown}, which this model does not define "
                f"(walks: {sorted(walk_graphs)})."
            )
    used_ranks = set()
    for walk, graph in walk_graphs.items():
        for node in graph.get_nodes():
            groups = [
                i for i, group in enumerate(node_groups)
                if node in group["node_names"]
                and ("graph_walks" not in group or walk in group["graph_walks"])
            ]
            used_ranks.update(rank for i in groups for rank in node_groups[i]["ranks"])
            if len(groups) != 1:
                where = ", ".join(f"node_groups[{i}]" for i in groups) or "no node_groups entry"
                yield (
                    f"node {node!r} of graph walk {walk!r} is placed by "
                    f"{where}; place it in exactly one node_groups entry for that walk "
                    "(use graph_walks to give one node different ranks per walk)."
                )
    idle = sorted({rank for group in node_groups for rank in group["ranks"]} - used_ranks)
    if idle:
        yield f"node_groups names ranks {idle}, but no node of any graph walk runs on them."


def _input_limits(walk_to_wgs: Mapping[str, list[WorkerGraph]]) -> Iterator[str]:
    seen: set[str] = set()
    for walk, wgs in walk_to_wgs.items():
        for wg in wgs:
            for name, node in wg.section.get_nodes().items():
                if len(node.input_names) > MAX_NODE_INPUTS and name not in seen:
                    seen.add(name)
                    yield (
                        f"node {name!r} of graph walk {walk!r} has {len(node.input_names)} "
                        f"inputs; a node takes at most {MAX_NODE_INPUTS}, the width of the "
                        "Rust graph runtime's readiness mask."
                    )


def _on_same_workers(wgs: list[WorkerGraph]) -> bool:
    """Whether every request runs all of these worker graphs on the same
    workers: the conductor picks one replica for every node_group on the same
    lockstep instances (``ReplicaRouter``), so they share those instances."""
    return len({tuple(map(tuple, wg.replica_ranks)) for wg in wgs}) == 1


def _stream_driven_walks(model: Model, walk_to_wgs: Mapping[str, list[WorkerGraph]]) -> Iterator[str]:
    """Stream-driven walk shapes the runtime and conductor can't account for.

    A worker graph counts entity completions per pass, and a self-triggered
    consumer (every input streamed) is re-armed for the next chunk as soon as
    it completes, so a second top-level entity can be counted done before it
    runs, and the pass-end reset drops input it has buffered. A consumer
    gated on a non-streamed input waits for that input instead, which is
    safe when it arrives once per pass (from the conductor, say).
    Across worker graphs, self-triggered passes overlap with no pass
    identity, and the conductor reads the final-stream flag only off the
    report that closes a pass: the flag is per worker, so it is there only
    if every worker graph of the walk runs on the consumer's workers. A walk
    with no stream-consuming node is conductor driven and unaffected, and a
    TP worker graph is one worker graph on several ranks.
    """
    topology = model.get_partition_topology()
    consumer_partitions = {conn.to_partition for conn in topology.connections}
    walk_partition = {
        walk: part.name for part in model.get_partitions() for walk in part.graph_walks
    }
    for walk, wgs in walk_to_wgs.items():
        if walk_partition[walk] not in consumer_partitions:
            continue
        if not any(wg.consumes_stream for wg in wgs):
            continue
        where = f"graph walk {walk!r} of consumer partition {walk_partition[walk]!r}"
        entities = [top_level_entities(wg.section) for wg in wgs]
        triggered = sorted(
            name for ents in entities for name, e in ents.items() if self_triggered(e)
        )
        if len(wgs) > 1 and (triggered or not _on_same_workers(wgs)):
            yield (
                f"{where} consumes a stream and spans {len(wgs)} worker graphs "
                f"{[sorted(wg.section.get_nodes()) for wg in wgs]} on ranks "
                f"{[wg.ranks for wg in wgs]}. Across worker graphs a stream-driven walk "
                "is served only with every consumer gated on a non-streamed input that "
                "arrives once per pass and every worker graph on the same workers (node_groups "
                "on the same ranks, instance for instance); otherwise run it as "
                "one worker graph, or move the work after the consumer into a "
                "downstream partition fed by a StreamingGraphEdge."
            )
        if len(wgs) == 1 and len(entities[0]) > 1 and triggered:
            yield (
                f"{where} has self-triggered consumers {triggered} (every input "
                f"streamed) among {len(entities[0])} top-level entities {sorted(entities[0])} "
                "in one worker graph. Gate the consumer on a non-streamed input that "
                "arrives once per pass (from the conductor, say), or move the work "
                "after it into a downstream partition fed by a StreamingGraphEdge."
            )


def _loop_successors(walk_to_wgs: Mapping[str, list[WorkerGraph]]) -> Iterator[str]:
    """A Loop member with an edge to a node outside the Loop in the same
    worker graph.

    A worker graph counts top-level completions, and that successor
    completes once per iteration, so the pass ends before the Loop and the
    successor's later inputs are done, and the pass-end reset drops them.
    ``Loop.accumulated_outputs`` hands the successor every iteration's
    output once, when the Loop finishes.
    """
    for walk, wgs in walk_to_wgs.items():
        for wg in wgs:
            wg_nodes = wg.section.get_nodes()
            for loop in wg.section.get_loops().values():
                members = loop.get_nodes()
                for name, node in members.items():
                    for edge in node.outputs:
                        if edge.next_node in wg_nodes and edge.next_node not in members:
                            yield (
                                f"graph walk {walk!r}: node {name!r} of Loop "
                                f"{loop.name!r} sends {edge.name!r} to {edge.next_node!r}, "
                                "outside the Loop in the same worker graph. The worker graph "
                                "would report done before the Loop and its successor finish. "
                                "Send it through Loop.accumulated_outputs (every iteration's "
                                "output, once the Loop finishes) or Loop.outputs instead."
                            )


def _sharding_groups(
    worker_graphs: Sequence[WorkerGraph], sharding_config: ShardingConfig,
) -> Iterator[str]:
    """v1: one sharding group per worker graph, with the worker graph's
    tp_size, no custom graph_walks on a group holding a streaming consumer,
    and no shard_dim signal on a node whose instance is wider than its TP
    group: the fanout splits by instance rank, the weights by TP rank."""
    streaming_consumers: set[str] = set()
    node_walk_to_wg: dict[tuple[str, str], WorkerGraph] = {}
    for wg in worker_graphs:
        for name, node in wg.section.get_nodes().items():
            for walk in wg.graph_walks:
                node_walk_to_wg[(name, walk)] = wg
            if node.consumes_stream:
                streaming_consumers.add(name)
    all_walks = {walk for wg in worker_graphs for walk in wg.graph_walks}

    owner: dict[int, str] = {}
    reported: set[tuple[int, str]] = set()
    for group in sharding_config.groups:
        if group.graph_walks is not None and group.nodes & streaming_consumers:
            yield (
                f"Sharding group with nodes {sorted(group.nodes)} includes a streaming "
                f"consumer but has custom graph walk configuration {sorted(group.graph_walks)}. "
                "It is currently disallowed to set custom graph walks for TP groups that "
                "include streaming consumer nodes."
            )
        key = group.key_str()
        for walk in sorted(group.graph_walks or all_walks):
            for node in sorted(group.nodes):
                wg = node_walk_to_wg.get((node, walk))
                if wg is None:
                    continue
                prior = owner.setdefault(id(wg), key)
                if prior != key and (id(wg), "owner") not in reported:
                    reported.add((id(wg), "owner"))
                    yield (
                        f"{_describe(wg)} is claimed by two sharding groups ({prior!r} "
                        f"and {key!r}). v1 requires one TP group per worker graph; split "
                        "the worker graph or merge the groups."
                    )
                if wg.instance_size != group.tp_size and (id(wg), "tp") not in reported:
                    reported.add((id(wg), "tp"))
                    yield (
                        f"{_describe(wg)} has instance size {wg.instance_size}, but its sharding "
                        f"group has tp_size {group.tp_size}. node_groups and sharding_config disagree."
                    )

    refused: set[str] = set()
    for wg in worker_graphs:
        if wg.instance_size == wg.tp_size:
            continue
        for name, node in sorted(wg.section.get_nodes().items()):
            sharded = sorted(
                signal for signal in node.input_names | {edge.name for edge in node.outputs}
                if sharding_config.shard_dim.get(signal) is not None
            )
            if sharded and name not in refused:
                refused.add(name)
                yield (
                    f"node {name!r} takes or emits {sharded}, which have a shard_dim, but "
                    f"{_describe(wg)} spans {wg.axis_sizes}: a sharded signal is split over "
                    "the whole lockstep instance, not the TP group. Drop their "
                    "sharding_config.shard_dim entries, or set sp_size and cfg_size to 1."
                )


def _paged_kv_on_cfg_ranks(
    worker_graphs: Sequence[WorkerGraph], specs: Sequence[NodeResourceSpec],
) -> Iterator[str]:
    """A paged KV cache on a node with ``cfg_size > 1``: the pool's rank math
    (prefix publishing, transfer slices) takes every instance rank for a head
    shard, which a CFG rank isn't."""
    for spec in specs:
        if not (isinstance(spec, KVSpec) and isinstance(spec.config, PagedKVConfig)):
            continue
        wg = next((
            wg for wg in worker_graphs
            if wg.cfg_size > 1 and spec.nodes & wg.section.get_nodes().keys()
        ), None)
        if wg is not None:
            yield (
                f"KV {spec.resource_key}: a node with cfg_size > 1 can't hold a paged KV "
                f"cache, since its CFG ranks run different branches ({_describe(wg)} has "
                f"cfg_size {wg.cfg_size}). Make each branch its own node in a graph Parallel, "
                "on a node group with cfg_size 1, as BAGEL's LLM_cfg_text and LLM_cfg_img are."
            )


def _placement(groups, node: str) -> str:
    """``node``'s ranks on each mesh axis on a worker, leaving out an axis of one rank."""
    axes = ((axis, groups.axis_groups[axis].get(node)) for axis in PARALLEL_AXES)
    return f"{node} on " + ", ".join(
        f"{axis.upper()} ranks {group.group_members}" for axis, group in axes
        if group is not None and group.world_size > 1
    )


def _worker_parallelism(
    worker_graphs: Sequence[WorkerGraph], specs: Sequence[NodeResourceSpec],
) -> Iterator[str]:
    """What each worker would check of its own ``WorkerParallelGroups``, on the
    same groups the conductor hands it: every lockstep-parallel node on a
    worker in the same parallel groups (one lockstep instance), every
    resource spec's nodes on one parallel shape and, on each worker, in one
    parallel group, and no resource that journals resident moves under two
    lockstep nodes of a worker. Over every node placed on the worker; the
    engine checked only nodes it built a submodule for, so a dummy run (no
    weights) skipped the resource checks."""
    ranks = sorted({rank for wg in worker_graphs for rank in wg.ranks})
    if not ranks:
        return
    # GlobalParallelConfig and init_dist number workers by their position
    # among the deployment's ranks, and parallel groups by rank
    misplaced = sorted({
        rank for wg in worker_graphs for groups in wg._axis_ranks.values() for group in groups
        for rank in group if rank >= len(ranks) or ranks[rank] != rank
    })
    if misplaced:
        yield (
            f"the deployment uses ranks {ranks}; ranks {misplaced} are in parallel "
            "groups, which need every lower rank in use too."
        )
        return
    worker_ids = [f"worker_{rank}" for rank in ranks]
    try:
        per_worker = GlobalParallelConfig(dict(enumerate(worker_graphs)), worker_ids).per_worker_config
    except ValueError as e:
        yield str(e)
        return

    deployed: dict[str, set[str]] = {
        wid: {
            node for wg in worker_graphs if rank in wg.ranks
            for node in wg.section.get_nodes()
        }
        for rank, wid in zip(ranks, worker_ids, strict=True)
    }
    for wid, nodes in deployed.items():
        groups = per_worker[wid]
        parallel_nodes = sorted(
            node for node in nodes if groups.get_instance_world_size_for_node(node) > 1
        )
        # A worker leads or follows one instance, whose steps go out as one
        # ordered stream from its rank 0, so its lockstep nodes share it.
        if not groups.all_in_same_group(parallel_nodes):
            placed = "; ".join(_placement(groups, node) for node in parallel_nodes)
            yield (
                f"Lockstep-parallel nodes on {wid} are not in the same parallel groups: "
                f"{placed}. A worker's lockstep nodes must share one instance: the same "
                "groups on every axis, of the same ranks in the same order."
            )

    all_nodes = set().union(*deployed.values())
    any_worker = per_worker[worker_ids[0]]
    for spec in specs:
        if not spec.nodes & all_nodes:
            continue
        if not any_worker.all_have_compatible_parallel_shape(spec.nodes):
            yield (
                f"Resource spec {spec.resource_key} nodes {sorted(spec.nodes)} "
                "must use the same parallel shape across replicas"
            )
        shared: dict[tuple[str, ...], list[str]] = {}
        for wid, nodes in deployed.items():
            local = spec.nodes & nodes
            if local and not per_worker[wid].all_in_same_group(sorted(local)):
                yield (
                    f"Resource spec {spec.resource_key} local nodes {sorted(local)} "
                    f"on {wid} must all be in the same parallel group"
                )
            lockstep = tuple(sorted(
                node for node in local
                if per_worker[wid].get_instance_world_size_for_node(node) > 1
            ))
            if len(lockstep) > 1 and spec.resource_class.journals_resident_moves():
                shared.setdefault(lockstep, []).append(wid)
        # Prefix hits and page trails ride a node's own head, so a follower would take
        # a shared pool's leases and check its pages against one node's step at a time.
        # Separate pools are safe.
        for lockstep, wids in shared.items():
            yield (
                f"Resource {spec.resource_key} is shared by lockstep-parallel nodes "
                f"{list(lockstep)} on {', '.join(wids)}; the other ranks take rank 0's prefix hits and page "
                "trails on the pool per node, so a shared pool can admit out of step. "
                "Give each node a resource of its own, or place them on different workers."
            )


def _sequence_parallel(
    worker_graphs: Sequence[WorkerGraph], specs: Sequence[NodeResourceSpec] | None,
    moe_parallel: "Mapping[str, MoeParallelConfig]",
) -> Iterator[str]:
    """What a node group's SP ranks can't run (`sequence_parallel_refusals`, which the engine
    checks again at load), whether each KV pool placed over a group's ranks can stripe over
    them, and that no resource spans nodes that split heads different ways (the engine refuses
    it at load too). Without ``specs`` (the model's resources failed to resolve, which is
    reported apart) there is nothing to check this against."""
    if specs is None:
        return
    groups: dict[int, tuple[int, int, set[str]]] = {}
    for wg in worker_graphs:
        groups.setdefault(wg._group_id, (wg.tp_size, wg.sp_size, set()))[2].update(wg.section.get_nodes())
    placed_pools = [spec for spec in specs if spec.storage == "by_position"]
    for i, (tp, sp, nodes) in sorted(groups.items()):
        for spec in placed_pools:
            if spec.nodes & nodes:
                try:
                    spec.config.paged_for(spec.resource_key, tp, sp)
                except ValueError as e:
                    yield f"node_groups[{i}]: {e}"
        # node -> whether it places its KV positions over its SP ranks (heads over TP alone)
        # rather than keeping KV by head while its steps split (heads over TP x SP)
        placed = {}
        for node in sorted(nodes):
            refusals = sequence_parallel_refusals(specs, node, tp, sp, moe_parallel.get(node))
            for refusal in refusals:
                yield f"node_groups[{i}]: {refusal}"
            if sp > 1 and not refusals:
                placed[node] = any(position_pools(specs, node).values())
        mixed = sorted(
            spec.resource_key for spec in specs if len({placed[node] for node in spec.nodes & placed.keys()}) > 1
        )
        if mixed:
            yield (
                f"node_groups[{i}]: {sorted(n for n, p in placed.items() if p)} place their KV positions over "
                f"the SP ranks and {sorted(n for n, p in placed.items() if not p)} keep KV by head over them, "
                f"so they split heads different ways, yet share resources {mixed}"
            )
