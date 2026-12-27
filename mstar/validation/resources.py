"""Resource checks: the model's declarations and the deployment's ``resources:``
overrides, as every worker's engine would build them."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from mstar.engine.chunking import ChunkingManagement
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig, quantized_pools
from mstar.engine.resources.lora.config import LoraSpec
from mstar.engine.resources.position.config import PositionSpec, PosScheme
from mstar.engine.resources.recurrent.config import RecurrentStateSpec
from mstar.engine.resources.runner import topo_sort
from mstar.engine.resources.spec import (
    TOP_LEVEL_KV_CACHE,
    NodeResourceSpec,
    derive_specs,
    spec_dependency_problems,
    unknown_overrides_message,
)
from mstar.graph.base import GraphEdge, GraphSection
from mstar.graph.special_destinations import EMPTY_DESTINATION, SPECIAL_DESTINATIONS
from mstar.model.base import Model, keyed_labels, node_moe_parallel_configs
from mstar.model.submodule_base import chunk_loop_name
from mstar.streaming.topology import StreamingGraphEdge


def check_resources(
    model: Model, specs: Sequence[NodeResourceSpec], config: Mapping[str, Any],
) -> list[str]:
    """Apply ``config``'s overrides to ``specs`` and return every problem.

    A deployment this accepts passes the worker's ``apply_yaml_overrides``,
    ``resolve_spec_dependencies`` and ``topo_sort``, which still raise on the
    first problem for callers that skip validation.
    """
    problems = spec_dependency_problems(specs)
    if not problems:
        try:
            topo_sort({spec.resource_key: spec for spec in specs})
        except ValueError as e:
            problems.append(str(e))
    problems += _apply_overrides(specs, config)
    problems += _pools_without_a_share(specs, config)
    problems += _pools_without_a_budget(specs, config, model)
    problems += _expert_lora_split_by_ep(specs, config)
    problems += _uncacheable_positions(specs, model)
    problems += _unskippable_resources(specs, model)
    problems += _unknown_prefix_walks(model)
    problems += _undeclared_pools(specs, model)
    problems += _unservable_walks(specs, model)
    return problems


def resources_shape_problem(config: Mapping[str, Any]) -> str | None:
    """A ``resources:`` block that is not a mapping keyed by resource name."""
    overrides = config.get("resources") or {}
    if not isinstance(overrides, Mapping) or not all(isinstance(key, str) for key in overrides):
        return f"`resources:` must map resource keys to their overrides; got {overrides!r}"
    return None


def _apply_overrides(
    specs: Sequence[NodeResourceSpec], config: Mapping[str, Any],
) -> Iterator[str]:
    """``apply_yaml_overrides``, one ``resources:`` block at a time, so a typo
    in one block does not hide another's."""
    if "kv_cache" in config:
        yield TOP_LEVEL_KV_CACHE
    if problem := resources_shape_problem(config):
        yield problem
        return
    overrides = config.get("resources") or {}
    by_key = {spec.resource_key: spec for spec in specs}
    unknown = sorted(overrides.keys() - by_key.keys())
    if unknown:
        yield unknown_overrides_message(unknown, by_key)
    for key, kwargs in overrides.items():
        if key not in by_key:
            continue
        try:
            by_key[key].apply_yaml_overrides(**kwargs)
        except (TypeError, ValueError) as e:
            yield f"resources.{key}: {e}"
    # after the overrides, so a page size from the YAML is checked against the pool's window
    for key, message in derive_specs(by_key):
        yield f"resources.{key}: {message}"


def _sized_at_boot(specs: Sequence[NodeResourceSpec]) -> list[KVSpec]:
    """The KV pools with ``max_num_pages: auto``."""
    return [
        spec for spec in specs
        if isinstance(spec, KVSpec) and isinstance(spec.config, PagedKVConfig) and spec.config.grows_at_boot
    ]


def _pools_without_a_share(specs: Sequence[NodeResourceSpec], config: Mapping[str, Any]) -> Iterator[str]:
    """A KV pool sized at boot with no share of the GPU to size it within."""
    if config.get("gpu_memory_fraction") is not None:
        return
    for spec in _sized_at_boot(specs):
        yield (
            f"resources.{spec.resource_key}: max_num_pages: auto needs gpu_memory_fraction, the share of its GPU a "
            "worker may hold after boot. What requests take past that, such as decoded images and the tensors "
            "passed between nodes, has to fit in the rest"
        )


def _pools_without_a_budget(
    specs: Sequence[NodeResourceSpec], config: Mapping[str, Any], model: Model,
) -> Iterator[str]:
    """A KV pool sized at boot whose prompts prefill under no token budget. A step then takes as many whole prompts as
    the batch cap and the pool allow, so the larger pool runs steps that boot left no memory for. A partition that one
    with a budget streams into needs none, since its input comes in the pieces that one's steps made."""
    pools = _sized_at_boot(specs)
    if not pools:
        return
    graphs = {walk: set(graph.get_nodes()) for walk, graph in model.get_graph_walk_graphs().items()}
    chunking = ChunkingManagement(dict.fromkeys(set().union(*graphs.values())))
    try:
        unchunked = chunking.configure(model, config)
    except ValueError as e:
        yield str(e)
        return

    def bounded(node: str, walk: str) -> bool:
        return chunking.max_step_tokens(node, walk, 1) is not None

    partitions = model.get_partitions()
    feeders = {
        part.name for part in partitions
        if any(bounded(node, walk) for walk in part.graph_walks for node in graphs.get(walk, ()))
    }
    fed = {c.to_partition for c in model.get_partition_topology().connections if c.from_partition in feeders}
    prompts = {walk for part in partitions if part.name not in fed for walk in part.graph_walks}
    for spec in pools:
        labels = model.kv_labels().get(spec.resource_key, {}).values()
        decodes = {walk for label in labels for walk, _ in label.growth}
        unbounded = []
        for node in spec.nodes:
            walks = {walk for walk in prompts if node in graphs.get(walk, ())}
            # where a node has only decode walks, its prompts run in those
            unbounded += [f"{node}/{walk}" for walk in walks - decodes or walks if not bounded(node, walk)]
        if unbounded:
            whole = sorted(unchunked & spec.nodes)
            why = (
                f"run whole prompts under sequence parallelism ({whole})" if whole else "have no max_batch_tokens"
            )
            yield (
                f"resources.{spec.resource_key}: max_num_pages: auto leaves room for the largest step boot ran, and "
                f"{sorted(unbounded)} {why}, so their steps grow with the pool. Give the pool a page count"
            )


def _expert_lora_split_by_ep(specs: Sequence[NodeResourceSpec], config: Mapping[str, Any]) -> Iterator[str]:
    """LoRA on MoE experts a node splits over its ranks by expert parallelism, which
    binding refuses (it is served under TP only)."""
    groups = config.get("node_groups") or []
    try:
        ep = {node for node, c in node_moe_parallel_configs(groups).items() if c.parallel == "ep"}
        split = {node for ng in groups if ng.get("tp_size", 1) > 1 for node in ng["node_names"] if node in ep}
    except (ValueError, TypeError, KeyError, AttributeError):
        return  # a malformed node group is reported with the placement
    for spec in specs:
        if not isinstance(spec, LoraSpec):
            continue
        split_targets = sorted(
            name for name, t in spec.targets.items()
            if t.experts > 1 and split & ({t.node} if t.node else spec.nodes)
        )
        if split_targets:
            yield (
                f"resources.{spec.resource_key}: targets {split_targets} are LoRA on MoE experts, which "
                f"{sorted(split & spec.nodes)} split by expert parallelism (`ep_config: parallel: ep`); serve them "
                "with `parallel: tp`, or leave the experts targets out of `targets:`"
            )


def _uncacheable_positions(
    specs: Sequence[NodeResourceSpec], model: Model,
) -> Iterator[str]:
    """A keyed cache whose positions are not sequential.

    A cached page is reusable only at the positions it was written at, since its
    K is stored already rotated.
    """
    declared = set(keyed_labels(model))
    if not declared:
        return
    for spec in specs:
        if not isinstance(spec, PositionSpec):
            continue
        cached = declared & spec.depends_on()
        if cached and spec.config.scheme is not PosScheme.SEQUENTIAL:
            yield (
                f"resource {spec.resource_key!r} places positions by "
                f"{spec.config.scheme.value}, but it sits over "
                f"{sorted(cached)}, which the model keyed for prefix reuse; "
                "either drop the stream or give the resource a sequential "
                "scheme"
            )


def _unskippable_resources(
    specs: Sequence[NodeResourceSpec], model: Model,
) -> Iterator[str]:
    """A declared node carrying a resource that cannot skip a prefix.

    A hit takes the front of a request away from every resource on the node,
    not just the ones that answered the probe, so one that cannot account for
    tokens it never saw would plan its step against a sequence that never ran.
    A recurrent pool restores its state from snapshots instead, when every
    resource over it writes them, and the model's kernels that write its blocks
    or at least one such resource do; such a resource plans against what the
    pools restore. A pool each
    prompt's last step writes whole (a Value's ``prefill_rewrites``) needs
    nothing restored. The engine keeps the node's caches shut where any other
    pool keeps no snapshots.
    """
    declared = set(keyed_labels(model))
    if not declared:
        return
    cached_nodes = {
        node for spec in specs if spec.resource_key in declared
        for node in spec.nodes
    }
    by_key = {spec.resource_key: spec for spec in specs}
    pools = {spec.resource_key for spec in specs if isinstance(spec, RecurrentStateSpec)}
    readers = {key: [spec for spec in specs if key in spec.depends_on()] for key in pools}
    for spec in specs:
        shared = spec.nodes & cached_nodes
        if not shared or spec.resource_class.prefix_skip_safe:
            continue
        if spec.resource_key in pools and not spec.restores_prefix:
            continue
        # the model's kernels that write its blocks, or the resources over the pool, write its snapshots, and every
        # resource over it does
        if spec.resource_key in pools and (spec.writes_prefix_snapshots or readers[spec.resource_key]) and all(
            reader.writes_prefix_snapshots for reader in readers[spec.resource_key]
        ):
            continue
        # a dependency that plans from the step a hit trimmed (a sequence shard) holds nothing to restore
        # (an undeclared one is reported apart, by `spec_dependency_problems`)
        held = {dep for dep in spec.depends_on() if dep in by_key and not by_key[dep].resource_class.prefix_skip_safe}
        if held and held <= pools and spec.writes_prefix_snapshots:
            continue
        yield (
            f"resource {spec.resource_key!r} cannot serve a request whose "
            f"prefix came from the cache, but it sits on {sorted(shared)}, "
            "which the model keyed for prefix reuse; either drop the stream "
            "or give the resource the prefix hooks"
        )


def _unknown_prefix_walks(model: Model) -> Iterator[str]:
    """A declared label that names a walk the model never runs, or a growth
    loop its walk doesn't run.

    Only the named walks may file pages or be probed, so a name that matches
    nothing leaves that cache empty for good, and nothing says why.
    """
    graphs = model.get_graph_walk_graphs()
    walks = set(graphs)
    for key, by_label in model.kv_labels().items():
        for label, kv_label in by_label.items():
            named = {walk for walk, _ in kv_label.growth}
            if kv_label.keys is not None:
                named.update(kv_label.keys.walks)
            unknown = sorted(named - walks)
            if unknown:
                yield (
                    f"{type(model).__name__} declares {key!r}/{label!r} over "
                    f"{unknown}, which it never runs; its walks are "
                    f"{sorted(walks)}"
                )
            for walk, loop in kv_label.growth:
                if walk not in graphs:
                    continue
                loops = graphs[walk].get_loops()
                if loop not in loops:
                    yield (
                        f"{type(model).__name__} declares {key!r}/{label!r} growing on "
                        f"{loop!r}, which {walk!r} doesn't run; its loops are {sorted(loops)}"
                    )


def kv_format_problems(
    specs: Sequence[NodeResourceSpec], declared: Collection[str], sp_sizes: Mapping[str, int],
) -> list[str]:
    """Why each quantized pool in ``specs`` can't take its format: no Array declares it (``declared``, from
    `paged_pools`), its pages can't store the format on its nodes' SP ranks (``sp_sizes``, by node), or a resource
    over it doesn't read the format (`NodeResourceSpec.kv_formats`)."""
    problems = []
    for pool in quantized_pools(specs):
        key, cfg = pool.resource_key, pool.config
        asks = f"resources.{key}: quant stores the pool in {cfg.quant.format}"
        if key not in declared:
            problems.append(f"{asks}, and only a pool a state-contract Array declares can be quantized, so that "
                            "every write and read goes through its format. This one is declared by hand")
        if refusal := cfg.unstorable(max((sp_sizes.get(node, 1) for node in pool.nodes), default=1)):
            problems.append(f"resources.{key}: {refusal}")
        for spec in specs:
            if key in spec.depends_on() and (formats := spec.kv_formats(key, cfg)) is not None:
                if cfg.quant.format not in formats:
                    problems.append(f"{asks}, and resource {spec.resource_key!r} ({type(spec).__name__}) reads it "
                                    f"in {', '.join(sorted(map(str, formats)))} only")
    return problems


def _undeclared_pools(specs: Sequence[NodeResourceSpec], model: Model) -> Iterator[str]:
    """A paged pool with no labels. A ring pool needs none, since its size is
    fixed per request."""
    declared = model.kv_labels()
    for spec in specs:
        if isinstance(spec, KVSpec) and isinstance(spec.config, PagedKVConfig) and not declared.get(spec.resource_key):
            yield (
                f"{type(model).__name__} declares no labels for its paged pool "
                f"{spec.resource_key!r}; add them to `kv_labels`, and return each "
                "request's layout for them from `process_prompt`"
            )


def _unservable_walks(specs: Sequence[NodeResourceSpec], model: Model) -> Iterator[str]:
    """A keyed label over several walks if the cache could not serve one of
    them whole: a walk where a keyed node feeds another node in the walk's
    partition, or where no keyed node runs.

    A walk the cache serves whole completes with no outputs, so a node that
    reads them would get nothing. A label keyed over one walk is not checked,
    because its one span always runs its last token.
    """
    graphs = model.get_graph_walk_graphs()
    partition_of = {walk: p.name for p in model.get_partitions() for walk in p.graph_walks}
    by_key = {spec.resource_key: spec for spec in specs}
    for key, by_label in keyed_labels(model).items():
        for label, kv_label in by_label.items():
            if len(kv_label.keys.walks) < 2:
                continue
            if key not in by_key:
                yield (
                    f"{type(model).__name__} lays {key!r}/{label!r} out, but "
                    f"declares no resource {key!r}; its resources are {sorted(by_key)}"
                )
                continue
            keyed_nodes = by_key[key].nodes
            # _unknown_prefix_walks reports a walk the model does not run
            for walk in kv_label.keys.walks:
                if walk not in graphs:
                    continue
                nodes = graphs[walk].get_nodes()
                ran = sorted(keyed_nodes & set(nodes))
                if not ran:
                    yield (
                        f"{type(model).__name__} lays {key!r}/{label!r} out over "
                        f"{walk!r}, where none of {sorted(keyed_nodes)} runs"
                    )
                for name in ran:
                    fed = sorted(
                        {
                            edge.next_node for edge in _node_outputs(graphs[walk], name, walk)
                            if not isinstance(edge, StreamingGraphEdge)
                            or edge.target_partition == partition_of[walk]
                        }
                        - SPECIAL_DESTINATIONS
                    )
                    if fed:
                        yield (
                            f"{type(model).__name__} lays {key!r}/{label!r} out over "
                            f"{walk!r}, where {name} feeds {fed}, which would get "
                            "nothing from a walk the cache serves whole"
                        )


def streamed_partitions(specs: Sequence[NodeResourceSpec], model: Model) -> frozenset[str]:
    """The partitions a node streams into when its label is keyed over several walks.

    A walk the cache serves streams nothing for the tokens it skips, so the
    conductor doesn't cache a request that runs one of these partitions.
    """
    graphs = model.get_graph_walk_graphs()
    partition_of = {walk: p.name for p in model.get_partitions() for walk in p.graph_walks}
    nodes_of = {spec.resource_key: spec.nodes for spec in specs}
    return frozenset(
        edge.target_partition
        for key, by_label in keyed_labels(model).items()
        for kv_label in by_label.values() if len(kv_label.keys.walks) > 1
        for walk in kv_label.keys.walks
        for name in graphs[walk].get_nodes() if name in nodes_of[key]
        for edge in _node_outputs(graphs[walk], name, walk)
        if isinstance(edge, StreamingGraphEdge) and edge.target_partition != partition_of[walk]
    )


def _node_outputs(graph: GraphSection, name: str, walk: str) -> list[GraphEdge]:
    """The edges ``name``'s outputs leave the node on in ``walk``. A chunked
    node's real edges are on its chunk Loop, but for the ``per_chunk_outputs``
    its body still routes; the rest of the body's go to ``EMPTY_DESTINATION``
    or back to itself (the tick)."""
    node = graph.get_nodes()[name]
    loop = graph.get_loops().get(chunk_loop_name(name, walk))
    if loop is None:
        return node.outputs
    per_chunk = [e for e in node.outputs if e.next_node not in (EMPTY_DESTINATION, name)]
    return loop.outputs + loop.accumulated_outputs + per_chunk
