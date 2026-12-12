"""Chunked prefill's state on the engine.

Per (node, walk): the model's chunking policy and the token budget a step
runs under, after the serving config's overrides. Per row mid-prefill: its
whole prepared input, which every chunk is cut from. And the count of steps
that ran over their budget, for the warning.
"""

import logging
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from mstar.distributed.base import node_group_axis_sizes
from mstar.model.submodule_base import (
    NO_CHUNKING,
    ChunkingPolicy,
    NodeInputs,
)

if TYPE_CHECKING:
    from mstar.engine.engine import ExecutingBatch, SubmoduleManagement
    from mstar.model.base import Model

logger = logging.getLogger(__name__)

# The serving config's ``min_chunk_tokens`` unless it sets one: one KV page at
# the default page size.
DEFAULT_MIN_CHUNK_TOKENS = 128


def deployment_chunking(model: "Model", model_config: Mapping[str, Any]) -> "ChunkingManagement":
    """The chunking every worker serving ``model_config`` sets up (`ChunkingManagement.configure`), on every node,
    for a process that loads no submodule, as the conductor counts requests' pages."""
    groups = model_config.get("node_groups") or ()
    chunking = ChunkingManagement(dict.fromkeys(node for group in groups for node in group.get("node_names", ())))
    chunking.configure(model, model_config)
    return chunking


class ChunkRange(NamedTuple):
    """The tokens ``[start, end)`` a chunked row runs this step, of the
    ``total`` its whole input was measured at.

    ``stride`` is how far the chunk moves the row's chunk Loop, which counts
    the tokens run up to ``total`` (``GraphRuntime.set_loop_caps``): ``end``
    for a prompt's first chunk, whose Loop starts at 0 even when a cached
    prefix moves ``start`` on, and ``end - start`` for each later one.
    """
    start: int
    end: int
    total: int
    stride: int

    @property
    def is_final(self) -> bool:
        return self.end >= self.total

    @property
    def is_first(self) -> bool:
        """Whether this is its prompt's first chunk, which caps its chunk Loop: its stride runs from 0
        even past a cached prefix, and a later chunk's is its own span, which starts past 0."""
        return self.stride == self.end


class ChunkingManagement:
    def __init__(self, submodules: Mapping[str, "SubmoduleManagement"]):
        # the engine's own mapping, which it fills as it loads nodes
        self._submodules = submodules
        # (node, walk) -> the model's chunking policy, from set_budgets
        self._policies: dict[tuple[str, str], ChunkingPolicy] = {}
        # the serving config's max_batch_tokens: node -> budget, (node, walk) -> budget; None is off
        self._overrides: dict[str | tuple[str, str], int | None] = {}
        # (node, real walk) -> the combined walk the scheduler batches it under
        self._combined_walk_of: dict[tuple[str, str], str] = {}
        # nodes whose walks' budgets also cap their rows inside a combined step
        # (the serving config's can_override_mixed_max_tokens)
        self._override_mixed: frozenset[str] = frozenset()
        # (node, combined walk) -> walk -> the cap on that walk's rows in a step
        self._walk_caps: dict[tuple[str, str], dict[str, int] | None] = {}
        # (node, walk) -> steps that ran over the budget they were scheduled under
        self._overruns: dict[tuple[str, str], int] = {}
        # nodes the worker chunks nowhere, whatever the model declares
        self._no_chunking: frozenset[str] = frozenset()
        self._min_chunk_tokens = DEFAULT_MIN_CHUNK_TOKENS
        # (rid, node) -> a chunked row's whole input, prepared on its first chunk
        self.prepared: dict[tuple[int, str], NodeInputs] = {}
        # (rid, node) -> a prompt's whole input, out of `prepared` while its rebuild runs the steps before it
        self.aside: dict[tuple[int, str], NodeInputs] = {}

    def policy(self, node_name: str, graph_walk: str) -> ChunkingPolicy:
        """The model's, or ``NO_CHUNKING`` where it declares none.

        Declared on the model rather than the submodule because the graph build
        needs it too: a chunkable walk runs the node inside a Loop, and
        ``get_graph_walk_graphs`` is read long before any submodule loads.
        """
        return self._policies.get((node_name, graph_walk), NO_CHUNKING)

    def set_policies(
        self, policies: Mapping[tuple[str, str], ChunkingPolicy],
    ) -> None:
        """The model's ``chunking_policy_of()``, bound at load.

        Separate from ``set_budgets``: the policy is the model's and fixed, the
        budget is the deployment's and layered on top.
        """
        self._policies = dict(policies)

    def configure(self, model: "Model", model_config: Mapping[str, Any]) -> frozenset[str]:
        """Bind the model's policies under the serving config's ``max_batch_tokens``,
        ``can_override_mixed_max_tokens`` and ``min_chunk_tokens``: the one setup a worker
        runs (`EngineManager.create`) and the conductor counts pages under
        (`deployment_chunking`), so the two cut prompts alike.

        Chunked prefill is not supported under SP yet; refusing there would take SP away
        from every model that chunks, so a node of a node group with sequence parallelism
        chunks nowhere and runs its prefills whole. Returns those of this engine's nodes
        that declare a chunkable walk, for the worker to warn about.
        """
        policies = model.chunking_policy_of()
        override_mixed = model_config.get("can_override_mixed_max_tokens") or {}
        if not all(isinstance(flag, bool) for flag in override_mixed.values()):
            raise ValueError(f"can_override_mixed_max_tokens takes node -> true/false, not {override_mixed!r}")
        chunked = {node for (node, _), policy in policies.items() if policy.chunkable}
        off = frozenset(
            node for group in model_config.get("node_groups") or () if node_group_axis_sizes(group)["sp"] > 1
            for node in group.get("node_names", ()) if node in chunked
        )
        self.set_policies(policies)
        self.set_budgets(
            model_config.get("max_batch_tokens") or {}, set(model.get_graph_walk_graphs()),
            combined_walk_of=model.combined_walk_of(),
            override_mixed={node for node, flag in override_mixed.items() if flag},
            no_chunking=off,
            min_chunk_tokens=model_config.get("min_chunk_tokens", DEFAULT_MIN_CHUNK_TOKENS),
        )
        return off & self._submodules.keys()

    def max_batch_tokens(self, node_name: str, graph_walk: str) -> int | None:
        """The walk's budget, unless the serving config overrides it or the
        worker chunks nothing on the node."""
        if node_name in self._no_chunking:
            return None
        budget = self.policy(node_name, graph_walk).max_batch_tokens
        if budget is None or not self._overrides:
            return budget
        for key in ((node_name, graph_walk), node_name):
            if key in self._overrides:
                return self._overrides[key]
        return budget

    def max_step_tokens(self, node_name: str, graph_walk: str, max_rows: int) -> int | None:
        """The most tokens the scheduler gives a step of ``graph_walk`` of at
        most ``max_rows`` rows, None where it runs under no budget.

        That is the budget it was scheduled under: that of the combined walk
        it runs in, if any (a combined batch whose rows share one real walk
        runs relabelled to it, `ScheduledBatch.relabel_if_uniform`, and still
        ran under the combined walk's budget). For a combined walk's step, or
        more, by what a speculation chain's rows, one-token decode rows, take
        of ``min_chunk_tokens``. A real walk's step carries no chain rows of
        its own node: decode rows beside a prompt make the step the combined
        walk's (`MicroScheduler.label_for`), and a same-node chain on a prompt
        walk continues no row, its rows mid-prefill being the step's own.

        None too where the step may hold a prompt of a walk whose chunking
        the serving config turned off: it runs whole, however long."""
        members = [
            walk for (node, walk), combined in self._combined_walk_of.items()
            if node == node_name and combined == graph_walk
        ]
        if any(
            self.policy(node_name, walk).chunkable and not self.chunkable(node_name, walk)
            for walk in members or [graph_walk]
        ):
            return None
        walk = self._combined_walk_of.get((node_name, graph_walk), graph_walk)
        budget = self.max_batch_tokens(node_name, walk)
        if budget is None or not members:
            return budget
        # the chain's rows come off the budget first (`MicroScheduler._build_step`),
        # and `batch_builder._run_head` still runs a prompt `min_chunk_tokens` where
        # they leave it less
        return max(budget, max_rows - 1 + self.min_chunk_tokens(budget))

    def set_budgets(
        self, overrides: Mapping[str, Any], walks: set[str],
        combined_walk_of: Mapping[tuple[str, str], str] | None = None,
        override_mixed: Collection[str] = (),
        no_chunking: Collection[str] = (),
        min_chunk_tokens: int = DEFAULT_MIN_CHUNK_TOKENS,
    ) -> None:
        """Apply a serving config's ``max_batch_tokens`` and
        ``min_chunk_tokens`` to this engine's nodes.

        Overrides the budgets ``set_policies`` declared, so it runs after it.

        Per node, one budget for every walk the model budgets, or a mapping of
        walk -> budget; null turns chunking off. Only walks the model
        budgets can be overridden: elsewhere the setting would do nothing.

        A walk inside a combined walk runs in the combined walk's steps, under
        the combined walk's budget, so its own budget applies there only on a
        node in ``override_mixed`` (``can_override_mixed_max_tokens``), where
        it caps that walk's rows within the step. Elsewhere a per-walk override
        of such a walk would do nothing, so it is refused; the combined walk
        itself can be named instead.

        ``no_chunking`` names nodes this worker chunks nowhere (SP, which
        chunked prefill does not support yet). A budget set on one is still
        validated but has no effect, since the deployment, not the config, is
        what turned chunking off there.
        """
        if isinstance(min_chunk_tokens, bool) or not isinstance(min_chunk_tokens, int) \
                or min_chunk_tokens < 1:
            raise ValueError(f"min_chunk_tokens: {min_chunk_tokens!r} is not a positive int")
        self._min_chunk_tokens = min_chunk_tokens
        self._no_chunking = frozenset(no_chunking)
        self._combined_walk_of = dict(combined_walk_of or {})
        self._override_mixed = frozenset(override_mixed)
        self._walk_caps = {}
        combined_walks = {(node, combined) for (node, _), combined in self._combined_walk_of.items()}
        for node, setting in overrides.items():
            if node not in self._submodules:
                continue
            per_walk = setting if isinstance(setting, Mapping) else None
            for walk, budget in (per_walk or {None: setting}).items():
                if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 1):
                    raise ValueError(f"max_batch_tokens for {node}: {budget!r} is not a positive int or null")
                if walk is None:
                    self._overrides[node] = budget
                    continue
                if walk not in walks and (node, walk) not in combined_walks:
                    raise ValueError(f"max_batch_tokens names walk {walk!r} of {node}, which the model never runs")
                combined = self._combined_walk_of.get((node, walk))
                if combined is not None and node not in self._override_mixed:
                    raise ValueError(
                        f"max_batch_tokens for {node}/{walk}: {walk} runs in {combined!r} steps, "
                        f"under {combined!r}'s budget, so this would do nothing; set "
                        f"can_override_mixed_max_tokens for {node} to cap {walk}'s rows within "
                        f"those steps, or budget {node} (or {node}/{combined}) instead"
                    )
                if self.policy(node, walk).max_batch_tokens is None:
                    raise ValueError(f"max_batch_tokens for {node}/{walk}: the model sets no budget there to override")
                self._overrides[(node, walk)] = budget

    def min_chunk_tokens(self, budget: int, align: int = 1) -> int:
        """The fewest tokens the scheduler cuts a row to under ``budget``, or
        the whole budget when that is smaller. Without a floor, decode rows
        that fill the budget leave a prompt a token or two a step. A cut is a
        multiple of ``align`` (`Engine.chunk_alignment`), so the floor rounds up
        to one, within the budget: a floor between two multiples would leave the
        oldest prompt's share of a step too small to cut."""
        floor = min(self._min_chunk_tokens, budget)
        if align > 1:
            floor = max(align, min(-(-floor // align) * align, budget - budget % align))
        return floor

    def cut_budgets(self) -> dict[tuple[str, str], int]:
        """(node, walk) -> budget, for each budget that cuts a prompt: a chunkable
        walk's own, and that of the combined walk it runs in."""
        out: dict[tuple[str, str], int] = {}
        for node, walk in self._policies:
            if not self.chunkable(node, walk):
                continue
            for key in ((node, walk), (node, self._combined_walk_of.get((node, walk)))):
                budget = self.max_batch_tokens(*key) if key[1] is not None else None
                if budget is not None:
                    out[key] = budget
        return out

    def max_chunk_tokens(self, node_name: str, graph_walk: str) -> int | None:
        """The most tokens a step runs of one prompt row of ``graph_walk`` on ``node_name``, None where its prompts
        run whole. A step runs under its walk's budget, or the combined walk's it belongs to, and the scheduler cuts a
        chunkable row to what that budget leaves, never past it, since ``min_chunk_tokens`` is under it
        (`batch_builder._run_head`); a walk cap only cuts it shorter. A row that may run under no budget runs whole.
        Not `max_step_tokens`, which bounds a whole step of many rows."""
        if not self.chunkable(node_name, graph_walk):
            return None
        walks = {graph_walk, self._combined_walk_of.get((node_name, graph_walk), graph_walk)}
        budgets = [self.max_batch_tokens(node_name, walk) for walk in walks]
        return None if None in budgets else max(budgets)

    def walk_caps(self, node_name: str, graph_walk: str) -> dict[str, int] | None:
        """Under a combined walk on a node with ``can_override_mixed_max_tokens``:
        walk -> the most tokens that walk's rows may run in one step, for the
        walks with a budget of their own. None otherwise."""
        key = (node_name, graph_walk)
        if key not in self._walk_caps:
            caps = None
            if node_name in self._override_mixed:
                caps = {
                    walk: budget
                    for (node, walk), combined in self._combined_walk_of.items()
                    if node == node_name and combined == graph_walk
                    and (budget := self.max_batch_tokens(node, walk)) is not None
                } or None
            self._walk_caps[key] = caps
        return self._walk_caps[key]

    def chunkable(self, node_name: str, graph_walk: str) -> bool:
        """The submodule's say, unless the serving config turned the walk's
        chunking off (a null budget) or the worker chunks nothing on the node."""
        if node_name in self._no_chunking:
            return False
        if self._overrides.get((node_name, graph_walk), 0) is None:
            return False
        return self.policy(node_name, graph_walk).chunkable

    def check_budget(self, batch: "ExecutingBatch", node_inputs: list[NodeInputs]) -> None:
        """Warn when a step runs over the budget it was scheduled under: that of
        the combined walk it ran in, if any. A row too long to cut runs whole,
        and a speculation merge sizes its continuing rows by estimate, before
        their inputs exist. Logged on the 1st, 2nd, 4th, ... overrun per walk."""
        # the step's label is not always the combined walk: a combined batch
        # whose rows share one real walk is relabelled to it
        # (`ScheduledBatch.relabel_if_uniform`), and it still ran under the
        # combined walk's budget
        walk = batch.step_context.graph_walk
        walk = self._combined_walk_of.get((batch.node_name, walk), walk)
        budget = self.max_batch_tokens(batch.node_name, walk)
        if budget is None:
            return
        total = sum(inp.input_seq_len for inp in node_inputs)
        if total <= budget:
            return
        key = (batch.node_name, walk)
        count = self._overruns[key] = self._overruns.get(key, 0) + 1
        if count & (count - 1) == 0:
            logger.warning(
                "%s/%s: step of %d tokens over its budget of %d (%d overruns so far): "
                "a row too long to cut ran whole, or continuing rows ran more tokens "
                "than estimated",
                batch.node_name, walk, total, budget, count,
            )

    def release(self, rid: int, node_name: str) -> None:
        """Drop a row's whole input once its last chunk lands."""
        self.prepared.pop((rid, node_name), None)

    def set_aside(self, rid: int, node_name: str) -> None:
        """Move a prompt's whole input out of `prepared`, where its rebuild's rows prepare their own."""
        self.aside[(rid, node_name)] = self.prepared.pop((rid, node_name))

    def restore(self, rid: int, node_name: str) -> None:
        """Put a prompt's whole input back, for its rebuild and then its own chunks to cut from."""
        self.prepared[(rid, node_name)] = self.aside.pop((rid, node_name))

    def forget_request(self, rid: int) -> None:
        # over a snapshot: this runs on the main thread, while the gpu thread
        # may still be adding the next step's rows to `prepared`
        for key in [key for key in list(self.prepared) if key[0] == rid]:
            del self.prepared[key]
        for key in [key for key in self.aside if key[0] == rid]:
            del self.aside[key]
