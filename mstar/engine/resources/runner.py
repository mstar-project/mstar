"""sequencing for resource call cycle

runner only moves `.plan` outputs by putting under `StepContext.plan_results`
and handing to next. (in fact, maybe `plan` should do this and runner only moves
`StepContext`?)
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from typing import Any

import torch

from mstar.engine.resources.admission import Admission, Refusal
from mstar.engine.resources.base import (
    CachedLease,
    CachedPrefix,
    CGSlotSpec,
    PublishedInfo,
    Resource,
)
from mstar.engine.resources.spec import NodeResourceSpec, ResourceReqConfig
from mstar.engine.resources.step import (
    FULL_ADMIT_NOT_READY,
    FULL_ADMIT_OK,
    FullAdmitOutcome,
    SubmoduleStep,
)
from mstar.utils.profiler import phase_end, phase_start, range_pop, range_push

logger = logging.getLogger(__name__)


def topo_sort(resources: Mapping[str, Resource | NodeResourceSpec]) -> tuple[str, ...]:
    """Keys in dependency order; built resources at load, their specs when the
    conductor validates a deployment."""
    deps: dict[str, set[str]] = {
        key: set(resource.depends_on()) for key, resource in resources.items()
    }
    for key, required in deps.items():
        unknown = required - deps.keys()
        if unknown:
            raise ValueError(
                f"resource {key!r} depends on unknown key(s) {sorted(unknown)}; "
                f"available: {sorted(deps)}"
            )
        if key in required:
            raise ValueError(f"resource {key!r} depends on itself")

    order: list[str] = []
    remaining = dict(deps)
    while remaining:
        ready = sorted(
            key for key, required in remaining.items()
            if not (required & remaining.keys())
        )
        if not ready:
            raise ValueError(
                f"dependency cycle among resources {sorted(remaining)}"
            )
        order.extend(ready)
        for key in ready:
            del remaining[key]
    return tuple(order)


class StepRunner:
    """drives resources through per-step cycle"""

    def __init__(
        self, resources: Mapping[str, Resource],
        node_resources: Mapping[str, Collection[str]] | None = None,
        enable_nvtx: bool = False,
        declared_by: Mapping[str, Collection[str]] | None = None,
        follows: Collection[str] = (),
    ):
        """``follows`` are the nodes whose steps rank 0 of a TP instance decides for this rank."""
        # Per-resource NVTX. `engine.plan.promoted` only reports that the sweep
        # was slow; these say WHICH resource ate it. Gated because range_push
        # is a real CUDA call even with no profiler attached.
        self._nvtx = enable_nvtx
        self._resources: dict[str, Resource] = dict(resources)
        self._order = topo_sort(self._resources) # only toposort once to minimize cpu time on python
        self._preplan_order = [
            res for res in self._order if self._resources[res].supports_preplan
        ]
        self._check_preplan_deps()
        # keyset -> ordered keys; a step's resource set is fixed for a node, so
        # admit/plan/commit reuse this rather than re-filtering _order each call
        self._keys_cache: dict[frozenset[str], list[str]] = {}
        self._preplan_keys_cache: dict[frozenset[str], list[str]] = {}
        # publish runs per rid per step; most resources inherit the base
        # no-op, so settle who can actually publish once instead of calling
        # every resource bs times a step to be handed None
        self._publish_order = [
            key for key in self._order
            if type(self._resources[key]).publish is not Resource.publish
        ]
        # Same for admit_retrieve, which check_ready drives per ready request
        # per scheduler scan — the hottest sweep here. The base returns
        # ADMIT_OK, the identity for both the short-circuit and the `ready`
        # fold, so an inheritor cannot change the outcome.
        self._retrieve_order = [
            key for key in self._order
            if type(self._resources[key]).admit_retrieve
            is not Resource.admit_retrieve
        ]
        # Both sweeps run on behalf of one node and have no step to filter by,
        # so settle each node's share of them up front. `node_resources` must
        # name every node, including one that owns nothing — an absent node
        # falls back to the full sweep, which is the un-scoped behaviour.
        self._node_retrieve_order = self._per_node(node_resources, self._retrieve_order)
        self._ask_order = [key for key in self._order if type(self._resources[key]).ask is not Resource.ask]
        self._node_ask_order = self._per_node(node_resources, self._ask_order)
        if follows:
            # rank 0 asks for every rank
            self._node_ask_order = {**(self._node_ask_order or {}), **dict.fromkeys(follows, ())}
        self._admission = Admission(self._resources, self._ask_order)
        self._node_publish_order = self._per_node(node_resources, self._publish_order)
        self._trail_order = [
            key for key in self._order if self._resources[key].page_trail() is not None
        ]
        self._cap_order = [
            key for key in self._order
            if type(self._resources[key]).cap_cached_prefix is not Resource.cap_cached_prefix
        ]
        self._node_cap_order = self._per_node(node_resources, self._cap_order)
        self._node_trail_order = self._per_node(node_resources, self._trail_order)
        self._after_output_copy_keys = frozenset(
            key for key in self._order
            if type(self._resources[key]).after_output_copy is not Resource.after_output_copy
        )
        self._host_copy_order = [
            key for key in self._order if type(self._resources[key]).start_host_copy is not Resource.start_host_copy
        ]
        # publisher key -> every node of the deployment that declares it
        # (``declared_by``): a replica on another worker, under another node
        # name, reads what this one publishes. This runner's own nodes when
        # not given.
        declared_by = declared_by or {}
        self._publisher_nodes: dict[str, frozenset[str]] = {
            key: frozenset(declared_by[key]) if key in declared_by else frozenset(
                node for node, keys in (node_resources or {}).items() if key in keys
            )
            for key in self._publish_order
        }
        # publisher key -> the rids not to publish it for: those whose every
        # declaring node runs on this lockstep instance, so no other instance
        # can retrieve their state (``skip_publish``)
        self._unpublished: dict[str, set] = {key: set() for key in self._publish_order}
        # capture-time buffer allocation, likewise scoped: a node's runner has
        # no business sizing a resource it never plans against
        self._node_order = self._per_node(node_resources, list(self._order))
        # the step whose pre-plan is staged across the pre-planning resources,
        # as `_step_key` describes it; None when nothing is staged
        self._staged: tuple | None = None
        # (step key, ready, step) of the last pre_admit whose stage is still up
        self._pre_admitted: tuple | None = None
        # node -> (prompt tokens looked up, tokens of them skipped), cumulative: what
        # `mstar_prefix_cache_{query,hit}_tokens_total` count (`apply_cached_prefix`)
        self.prefix_tokens: dict[str, tuple[int, int]] = {}
        # rid -> node -> how far into its prompt `prefix_tokens` counts it as skipped there
        self._prefix_counted: dict[str, dict[str, int]] = {}

    def resolve_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, inputs,
    ) -> CachedPrefix | None:
        """The longest prefix of this walk every resource on ``node_name`` can serve.

        The smallest answer wins, because a step is one span: a resource that
        holds less than another has to be caught up by the tokens that run.
        A resource with no opinion is not an answer of zero. A resource that
        holds only some lengths then caps the agreed prefix, and the caps are
        asked again until none lowers it, since a later cap can leave less
        than an earlier one kept.
        """
        agreed = None
        for key in self._sweep(self._node_order, self._order, node_name):
            answer = self._resources[key].resolve_cached_prefix(
                rid, node_name, graph_walk, inputs,
            )
            if answer is not None and (agreed is None or answer.tokens < agreed.tokens):
                agreed = answer
        if agreed is None:
            return None
        caps = self._sweep(self._node_cap_order, self._cap_order, node_name)
        while True:
            tokens = agreed.tokens
            for key in caps:
                agreed = self._resources[key].cap_cached_prefix(rid, node_name, graph_walk, agreed)
            if agreed.tokens == tokens:
                return agreed

    def apply_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str,
        inputs, prefix: CachedPrefix | None,
    ) -> None:
        """Give every resource the agreed prefix, with the untrimmed inputs.

        The node counts a request's whole prompt as looked up at its first
        prefix, and as skipped the furthest into it any prefix reached. So its
        later walks and a step prepared again add only what they skip past that.
        """
        # the reverse of how they were leased, since a recurrent state's lease keeps the KV under it from eviction
        for key in reversed(self._sweep(self._node_order, self._order, node_name)):
            self._resources[key].apply_cached_prefix(
                rid, node_name, graph_walk, inputs, prefix,
            )
        if prefix is None or prefix.prompt is None:
            return
        counted = self._prefix_counted.setdefault(rid, {})
        queried, hit = self.prefix_tokens.get(node_name, (0, 0))
        if node_name not in counted:
            queried += prefix.prompt
        before = counted.get(node_name, 0)
        counted[node_name] = max(before, prefix.start + prefix.tokens)
        # one assignment, so a reader on another thread never sees half of it
        self.prefix_tokens[node_name] = (queried, hit + counted[node_name] - before)

    def lease_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str,
    ) -> dict[str, CachedLease]:
        leases = {}
        for key in self._sweep(self._node_order, self._order, node_name):
            lease = self._resources[key].lease_cached_prefix(rid, node_name, graph_walk)
            if lease is not None:
                leases[key] = lease
        return leases

    def adopt_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str, leases: dict[str, CachedLease],
        caught_up: bool,
    ) -> bool:
        ready = True
        for key, lease in leases.items():
            ready &= self._resources[key].adopt_cached_prefix(rid, node_name, graph_walk, lease, caught_up)
        return ready

    def release_cached_prefix(self, rid: str, node_name: str, graph_walk: str) -> None:
        # the reverse of how they were leased, as in `apply_cached_prefix`
        for key in reversed(self._sweep(self._node_order, self._order, node_name)):
            self._resources[key].release_cached_prefix(rid, node_name, graph_walk)

    def page_trails(self, node_name: str) -> dict[str, tuple[int, ...]]:
        return {
            key: self._resources[key].page_trail()
            for key in self._sweep(self._node_trail_order, self._trail_order, node_name)
        }

    def prefix_chain_keys(self, node_name: str | None) -> list[str]:
        """The node's resources with a prefix cache open right now. Empty in
        the common case, which lets the caller skip a per-request sweep that
        was six no-op calls per request per step."""
        keys: list[str] = []
        for key in self._sweep(self._node_order, self._order, node_name):
            resource = self._resources[key]
            if resource.keys_prefix_chains:
                keys.append(key)
                continue
            # a resource that overrides the hook without saying when it keys
            # is swept as before the skip existed
            cls = type(resource)
            if (
                cls.extend_prefix_chain is not Resource.extend_prefix_chain
                and cls.keys_prefix_chains is Resource.keys_prefix_chains
            ):
                keys.append(key)
        return keys

    def extend_prefix_chains(
        self, rid: str, node_name: str, graph_walk: str, outputs,
        keys: list[str] | None = None,
    ) -> None:
        """Offer this step's sampled tokens to the node's own resources."""
        if keys is None:
            keys = self._sweep(self._node_order, self._order, node_name)
        for key in keys:
            self._resources[key].extend_prefix_chain(
                rid, node_name, graph_walk, outputs,
            )

    def extend_prefix_chains_batch(
        self, request_ids: list[str], node_name: str,
        walk_of: Callable[[str], str] | str, host_rows, outputs, keys: list[str],
    ) -> None:
        """``extend_prefix_chains`` for a step: a resource with a batch form
        takes the host rows; the others are offered each request's host copy.

        ``walk_of`` rather than one walk for the step, so a combined walk comes
        through here too instead of falling back to a call per row; a step of
        one walk passes that walk itself.
        """
        for key in keys:
            resource = self._resources[key]
            batched = getattr(resource, "extend_prefix_chains_batch", None)
            if batched is not None:
                batched(request_ids, node_name, walk_of, host_rows)
                continue
            for rid in request_ids:
                per_rid = outputs.get(rid)
                if isinstance(per_rid, Mapping):
                    resource.extend_prefix_chain(
                        rid, node_name,
                        walk_of if isinstance(walk_of, str) else walk_of(rid), per_rid,
                    )

    def after_output_copy(self, step: SubmoduleStep) -> None:
        for key in self._keys_for(step):
            if key in self._after_output_copy_keys:
                self._resources[key].after_output_copy(step.get(key))

    def start_host_copy(self) -> torch.Event | None:
        copies = (self._resources[key].start_host_copy() for key in self._host_copy_order)
        return next((copy for copy in copies if copy is not None), None)

    def complete_cached_walk(self, rid: str, node_name: str, graph_walk: str) -> None:
        """Tell the node's resources that the cache served this walk whole."""
        for key in self._sweep(self._node_order, self._order, node_name):
            self._resources[key].complete_cached_walk(rid, node_name, graph_walk)

    def _check_preplan_deps(self) -> None:
        """A pre-planning resource's dependencies must pre-plan too.

        A resource's `plan` reads its dependencies' output off
        `ctx.plan_results`, so pre-planning one whose dependency stays behind
        would read a result from the wrong (in-flight) step.
        """
        preplanned = set(self._preplan_order)
        for key in self._preplan_order:
            missing = sorted(self._resources[key].depends_on() - preplanned)
            if missing:
                raise ValueError(
                    f"resource {key!r} pre-plans but its dependencies {missing} "
                    "do not; a pre-planned step would read their plan output "
                    "from the step still in flight"
                )

    @property
    def order(self) -> tuple[str, ...]:
        return self._order

    @property
    def resources(self) -> Mapping[str, Resource]:
        return self._resources

    def _keys_for(self, step: SubmoduleStep) -> list[str]:
        keyset = frozenset(step.keys())
        cached = self._keys_cache.get(keyset)
        if cached is None:
            unknown = keyset - self._resources.keys()
            if unknown:
                raise KeyError(
                    f"step declares resource key(s) {sorted(unknown)} that this "
                    f"node does not have; available: {sorted(self._resources)}"
                )
            cached = self._keys_cache[keyset] = [k for k in self._order if k in keyset]
        return cached

    @staticmethod
    def _per_node(
        node_resources: Mapping[str, Collection[str]] | None, base: list[str],
    ) -> dict[str, list[str]] | None:
        """``base`` split into each node's own share, in ``base``'s order.

        ``None`` keeps every sweep global, which is what a runner built
        without the map (a test, say) had before.
        """
        if node_resources is None:
            return None
        return {
            node: [key for key in base if key in set(keys)]
            for node, keys in node_resources.items()
        }

    def _sweep(
        self, per_node: dict[str, list[str]] | None,
        base: list[str], node_name: str | None,
    ) -> list[str]:
        if per_node is None or node_name is None:
            return base
        return per_node.get(node_name, base)

    def _preplan_keys_for(self, step: SubmoduleStep) -> list[str]:
        keyset = frozenset(step.keys())
        cached = self._preplan_keys_cache.get(keyset)
        if cached is None:
            cached = self._preplan_keys_cache[keyset] = [
                k for k in self._preplan_order if k in keyset
            ]
        return cached



    def ingest_request(
        self, rid: str,
        overrides: Mapping[str, ResourceReqConfig] | None = None,
        arrival: int | None = None,
    ) -> None:
        """open state on all resources; `overrides` are per-resource, and ``arrival`` is the conductor's number
        for the request. All or nothing: a resource that raises leaves the request on none of them."""
        for i, key in enumerate(self._order):
            try:
                self._resources[key].ingest_request(
                    rid, None if overrides is None else overrides.get(key)
                )
            except Exception:
                # the raising resource may have taken part of it too
                for done in self._order[:i + 1]:
                    try:
                        self._resources[done].remove_request(rid)
                    except Exception:
                        logger.exception(
                            "rolling back request %s on resource %s failed", rid, done,
                        )
                raise
        if arrival is not None:
            self._admission.set_arrival(rid, arrival)

    def ingest_capture_row(self, rid: str) -> None:
        """open a capture padding row on all resources"""
        for key in self._order:
            self._resources[key].ingest_capture_row(rid)

    def remove_request(self, rid: str) -> None:
        self._prefix_counted.pop(rid, None)
        for key in self._order:
            self._resources[key].remove_request(rid)
        # after the resources, which may ask when ``rid`` arrived as they give back what it held
        self._admission.remove_request(rid)
        for rids in self._unpublished.values():
            rids.discard(rid)

    @property
    def publisher_nodes(self) -> Mapping[str, frozenset[str]]:
        """Each publishing resource's declaring nodes, across the deployment."""
        return self._publisher_nodes

    def skip_publish(self, rid, keys) -> None:
        """Never publish ``keys`` for ``rid``: no other lockstep instance runs
        a node that declares them for this request. Purged on removal."""
        for key in keys:
            self._unpublished[key].add(rid)

    def never_publish(self, keys) -> None:
        """``skip_publish`` for every request: ``keys`` leave the publish
        order, so a step pays nothing for them."""
        keys = set(keys)
        self._publish_order = [k for k in self._publish_order if k not in keys]
        if self._node_publish_order is not None:
            self._node_publish_order = {
                node: [k for k in order if k not in keys]
                for node, order in self._node_publish_order.items()
            }
        for key in keys:
            self._publisher_nodes.pop(key, None)
            self._unpublished.pop(key, None)

    def _publishing(self, order: list[str], request_ids) -> list[str]:
        """``order`` minus the resources none of ``request_ids`` publishes."""
        skip = self._unpublished
        return [key for key in order if not (skip[key] and skip[key].issuperset(request_ids))]

    def admit_retrieve(
        self, rid: str, node_name: str, graph_walk: str,
        published: Mapping[str, PublishedInfo] | None = None,
    ) -> FullAdmitOutcome:
        """bring published state in, once `node_name`'s resources have admitted the request

        gives `ready=False` when still has inflights; shortcircuit on failure

        Swept over `node_name`'s own resources. Asking a node about resources
        it does not own is not just wasted work: `KVManager.get_labels`
        answers for an unrecognised node with the default `["main"]`, so the
        node ends up gated on — and able to allocate against — another node's
        cache.
        """
        waits = self.admit_request(rid, node_name, graph_walk, published)
        if waits is not None:
            return waits
        ready = True
        for key in self._sweep(
            self._node_retrieve_order, self._retrieve_order, node_name
        ):
            outcome = self._resources[key].admit_retrieve(
                rid, node_name, graph_walk,
                None if published is None else published.get(key),
            )
            if not outcome.ok:
                logger.warning(
                    "Admit + retrieve for resource %s failed with error: %s",
                    key, outcome.reason.message
                )
                return FullAdmitOutcome(outcome, key)
            ready = ready and outcome.ready
        return FULL_ADMIT_OK if ready else FULL_ADMIT_NOT_READY

    def admit_request(
        self, rid: str, node_name: str, graph_walk: str,
        published: Mapping[str, PublishedInfo] | None = None,
    ) -> FullAdmitOutcome | None:
        """None once ``rid`` is admitted on ``node_name``, else `FULL_ADMIT_QUEUED` while it waits, or why
        it can never be admitted."""
        if self._admission.admitted(rid, node_name):
            return None
        return self._admission.admit(
            rid, node_name, graph_walk, published, self._sweep(self._node_ask_order, self._ask_order, node_name),
        )

    def readmit(self, rid: str, node_name: str) -> None:
        self._admission.readmit(rid, node_name, self._sweep(self._node_ask_order, self._ask_order, node_name))

    def newer_than(self, rid: str) -> list[str] | None:
        return self._admission.newer_than(rid)

    def older_than(self, rid: str) -> list[str]:
        return self._admission.older_than(rid)

    def refusals(self) -> list[Refusal]:
        return self._admission.refusals()

    def admit_waiting(
        self, published_of: Callable[[str, str], Mapping[str, PublishedInfo] | None],
    ) -> list[tuple[str, str]]:
        return self._admission.admit_waiting(published_of)

    # ── Pre-plan bookkeeping ─────────────────────────────────────────────
    #
    # A pre-plan is staged across every pre-planning resource for one step,
    # and each resource promotes its share when that step's full `plan`
    # arrives. Only the runner sees the whole step, so it is the one that
    # decides whether the step reaching `admit`/`plan` is the staged one. Any
    # other step — a new request's prefill dispatched while a decode step sits
    # pre-planned, or the same rows re-declared without their lease — drops
    # the stage on every resource first. Otherwise a resource that promotes
    # blindly (the attention wrappers, positions) would run against the KV
    # layout its dependency just discarded and planned afresh.

    def _step_key(self, step: SubmoduleStep):
        """What identifies the step a pre-plan was staged for: its walk, the
        rows it runs (padding included), the replay slot it was leased on,
        its capture key, and every resource's segments."""
        ctx = step.ctx
        lease = ctx.slot_lease
        return (
            ctx.graph_walk,
            tuple(ctx.padded_request_ids),
            None if lease is None else lease.slot,
            step.cg_key_info,
            tuple(
                (key, tuple(step.get(key).segments or ()))
                for key in self._keys_for(step)
            ),
        )

    def _drop_stale_preplan(self, step: SubmoduleStep) -> tuple | None:
        """Returns the step's key when the stage is for this very step."""
        if self._staged is None or step.ctx.is_preplan:
            return None
        key = self._step_key(step)
        if self._staged != key:
            # Not the normal path: the worker meant to run the staged step
            # next. Name both steps so the source can be traced.
            logger.warning(
                "dropping the staged pre-plan (walk %s, %d rows) for a different "
                "step (walk %s, %d rows) that reached the GPU thread first",
                self._staged[0], len(self._staged[1]), key[0], len(key[1]),
            )
            self.clear_preplan()
            return None
        return key

    @property
    def staged(self) -> bool:
        """A pre-plan is staged and not yet promoted."""
        return self._staged is not None

    def clear_preplan(self) -> None:
        """Drop the staged pre-plan on every resource, and the record of it. The staged step won't run, so
        what its pre-admit took goes back as a refused admit's does."""
        if self._pre_admitted is not None:
            step = self._pre_admitted[2]
            self._unwind(step, self._preplan_keys_for(step))
        self._staged = None
        self._pre_admitted = None
        for key in self._order:
            self._resources[key].clear_preplan()

    def _settle_repeats(self, step: SubmoduleStep) -> None:
        """Narrow the step's replays to what its resources allow, before any
        of them reserves for it. Every resource the step declares answers.
        Called only for a step that asks for more than one."""
        ctx = step.ctx
        if ctx.resident is None:
            ctx.repeats = 1
            return
        ctx.repeats = max(1, min(
            ctx.repeats, *(self._resources[key].max_repeats(step.get(key), ctx) for key in self._keys_for(step)),
        ))

    def repeat_refusal(self, step: SubmoduleStep) -> str | None:
        """Why no step like ``step`` can ever repeat, or None: its resources
        answer on the template step, with the walk's captures done."""
        for key in self._keys_for(step):
            if self._resources[key].max_repeats(step.get(key), step.ctx) <= 1:
                return f"resource {key!r} ({type(self._resources[key]).__name__}) allows one iteration a step"
        return None

    def admit(self, step: SubmoduleStep) -> FullAdmitOutcome:
        """Reserve capacity for step. A refused admit gives back everything
        the step reserved, and drops its stage, whose plan addresses what it
        gave back.
        """
        staged_key = self._drop_stale_preplan(step)
        # A step whose ``pre_admit`` ran a step ahead, and whose stage is still
        # up for it, skips the resources that sweep covered: each would only
        # find its own reservation and no-op (0.1 ms of Python per step at
        # 128 rows, on the gpu thread). A refusal below still unwinds them.
        covered: list[str] = []
        ready = True
        pre = self._pre_admitted
        if pre is not None and staged_key is not None and pre[0] == staged_key:
            covered = self._preplan_keys_for(step)
            ready = pre[1]
            # this admit owns the stage's reservations now, so a refusal below unwinds them once
            self._pre_admitted = None
        elif step.ctx.repeats != 1:
            self._settle_repeats(step)
        admitted: list[str] = []
        for key in self._keys_for(step):
            if key in covered:
                continue
            if self._nvtx:
                range_push(f"res.admit.{key}")
            t0 = phase_start()
            try:
                outcome = self._resources[key].admit(step.get(key), step.ctx)
            finally:
                if t0 is not None:
                    phase_end(f"res.admit.{key}", t0)
                if self._nvtx:
                    range_pop()
            if not outcome.ok:
                logger.warning(
                    "Admit for resource %s failed with error: %s",
                    key, outcome.reason.message
                )
                self._unwind(step, [*covered, *admitted, key])
                # the unwind gave back the stage's pages, so a retry must plan afresh
                if self._staged is not None:
                    self.clear_preplan()
                return FullAdmitOutcome(outcome, key)
            admitted.append(key)
            ready = ready and outcome.ready
        return FULL_ADMIT_OK if ready else FULL_ADMIT_NOT_READY

    def rollback_admit(self, step: SubmoduleStep) -> None:
        """Give back everything an admitted step reserved, for a step that
        will not run: the unwind a refused ``admit`` does, over every
        resource the step declares."""
        self._unwind(step, self._keys_for(step))

    def _unwind(self, step: SubmoduleStep, keys: list[str]) -> None:
        # reverse dependency order, off a list so every rank unwinds alike
        for key in reversed(keys):
            self._resources[key].rollback_admit(step.get(key), step.ctx)

    def plan(self, step: SubmoduleStep, phase: str = "res.plan") -> dict[str, Any]:
        """plan in dependency order

        place plan in `step.ctx.plan_results` before next plan runs
        again could possibly move that into `plan` itself"""
        self._drop_stale_preplan(step)
        if not step.ctx.is_preplan:
            # the resources promote their staged share below (or plan afresh
            # if nothing was staged): either way nothing stays staged
            self._staged = None
            self._pre_admitted = None
        results = step.ctx.plan_results
        results.clear()
        step.ctx.plan_phase = phase
        for key in self._keys_for(step):
            if self._nvtx:
                range_push(f"{phase}.{key}")
            t0 = phase_start()
            try:
                results[key] = self._resources[key].plan(step.get(key), step.ctx)
            finally:
                if t0 is not None:
                    phase_end(f"{phase}.{key}", t0)
                if self._nvtx:
                    range_pop()
        return results

    def pre_admit(self, step: SubmoduleStep) -> FullAdmitOutcome:
        """admit over the pre-planning subset, a step ahead

        the later full `admit` covers the rest; these resources see their own
        state as already reserved and no-op

        Unwound on refusal exactly as ``admit`` is.
        """
        if step.ctx.repeats != 1:
            self._settle_repeats(step)
        ready = True
        admitted: list[str] = []
        for key in self._preplan_keys_for(step):
            if self._nvtx:
                range_push(f"res.pre_admit.{key}")
            t0 = phase_start()
            try:
                outcome = self._resources[key].admit(step.get(key), step.ctx)
            finally:
                if t0 is not None:
                    phase_end(f"res.pre_admit.{key}", t0)
                if self._nvtx:
                    range_pop()
            if not outcome.ok:
                # exec admits the step again and reports a failure that holds there. A lockstep KV pool refuses
                # any pre-admit that would evict.
                logger.debug(
                    "Admit for pre-planning resource %s failed with error: %s",
                    key, outcome.reason.message
                )
                self._unwind(step, [*admitted, key])
                self._pre_admitted = None
                return FullAdmitOutcome(outcome, key)
            admitted.append(key)
            ready = ready and outcome.ready
        # with a copy of the context, since the batch can drop rows from its own before the stage is thrown away
        self._pre_admitted = (self._step_key(step), ready, replace(step, _ctx=replace(step.ctx)))
        return FULL_ADMIT_OK if ready else FULL_ADMIT_NOT_READY

    def pre_plan(self, step: SubmoduleStep) -> dict[str, Any]:
        """plan the pre-planning subset, a step ahead

        `ctx.is_preplan` sends each one's output to its pending slot rather
        than the live one; the later full `plan` promotes it. Results are left
        in `ctx.plan_results` for the dependents in this same subset."""
        results = step.ctx.plan_results
        step.ctx.plan_phase = "res.pre_plan"
        for key in self._preplan_keys_for(step):
            if self._nvtx:
                range_push(f"res.pre_plan.{key}")
            t0 = phase_start()
            try:
                results[key] = self._resources[key].plan(step.get(key), step.ctx)
            finally:
                if t0 is not None:
                    phase_end(f"res.pre_plan.{key}", t0)
                if self._nvtx:
                    range_pop()
        self._staged = self._step_key(step)
        return results

    def commit(self, step: SubmoduleStep) -> None:
        """record step consumption"""
        for key in self._keys_for(step):
            if self._nvtx:
                range_push(f"res.commit.{key}")
            t0 = phase_start()
            try:
                self._resources[key].commit(step.get(key), step.ctx)
            finally:
                if t0 is not None:
                    phase_end(f"res.commit.{key}", t0)
                if self._nvtx:
                    range_pop()

    def publish(
        self,
        request_ids: list[str],
        node_name: str | None = None,
        graph_walk: str | None = None,
        request_walks: Mapping[int, str] | None = None,
    ) -> dict[str, dict[str, PublishedInfo]]:
        """durable state outward publish

        non-publish resources noop; pairs with `admit_retrieve`

        Scoped to the node whose step just ran; no other node's state moved,
        and `merge_publish_info` keeps the entry it already published."""
        order = self._publishing(
            self._sweep(self._node_publish_order, self._publish_order, node_name),
            request_ids,
        )
        if not order:
            return {rid: {} for rid in request_ids}
        publishers = [(key, self._resources[key], self._unpublished[key]) for key in order]
        out: dict[str, dict[str, PublishedInfo]] = {}
        for rid in request_ids:
            per_key: dict[str, PublishedInfo] = {}
            for key, resource, skip in publishers:
                if rid in skip:
                    continue
                info = resource.publish_for_step(
                    rid, node_name=node_name,
                    graph_walk=request_walks.get(rid, graph_walk) if request_walks else graph_walk,
                )
                if info is not None:
                    per_key[key] = info
            out[rid] = per_key
        return out

    def publish_snapshot(
        self,
        request_ids: list[str],
        node_name: str | None = None,
        graph_walk: str | None = None,
        request_walks: Mapping[int, str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """``publish``, deferred: per rid the snapshot each publisher took.

        Finished by ``publish_from_snapshots`` for the rids that need it. A rid
        with nothing to publish has no entry. Under a combined walk each rid
        is snapshotted under its own walk (``request_walks``), as ``publish``
        does: a publisher may key what it publishes on the walk."""
        order = self._publishing(
            self._sweep(self._node_publish_order, self._publish_order, node_name),
            request_ids,
        )
        if not order:
            return {}
        if request_walks:
            groups: dict[str, list[str]] = {}
            for rid in request_ids:
                groups.setdefault(request_walks.get(rid, graph_walk), []).append(rid)
        else:
            groups = {graph_walk: request_ids}
        out: dict[str, dict[str, Any]] = {}
        for walk, rids in groups.items():
            # one call per publisher for the walk's rows, then one dict per
            # request that has anything to publish
            columns = [
                (key, self._resources[key].publish_snapshot_batch(
                    rids, node_name=node_name, graph_walk=walk,
                ))
                for key in order
            ]
            for i, rid in enumerate(rids):
                per_key: dict[str, Any] = {}
                for key, snaps in columns:
                    snap = snaps[i]
                    if snap is not None and rid not in self._unpublished[key]:
                        per_key[key] = snap
                if per_key:
                    out[rid] = per_key
        return out

    def publish_from_snapshots(
        self,
        snapshots: dict[str, dict[str, Any]],
        request_ids: list[str],
        node_name: str | None = None,
        graph_walk: str | None = None,
        request_walks: Mapping[int, str] | None = None,
    ) -> dict[str, dict[str, PublishedInfo]]:
        """The published info of ``request_ids`` from their snapshots, each
        under its own walk (see ``publish_snapshot``)."""
        out: dict[str, dict[str, PublishedInfo]] = {}
        for rid in request_ids:
            snaps = snapshots.get(rid)
            if not snaps:
                continue
            walk = request_walks.get(rid, graph_walk) if request_walks else graph_walk
            per_key: dict[str, PublishedInfo] = {}
            for key, snap in snaps.items():
                info = self._resources[key].publish_from_snapshot(
                    rid, snap, node_name=node_name, graph_walk=walk,
                )
                if info is not None:
                    per_key[key] = info
            out[rid] = per_key
        return out

    def stop_growing(self, request_ids: Collection[str], node_name: str | None = None) -> None:
        """`Resource.stop_growing` for requests whose reply on ``node_name`` ended."""
        for key in self._sweep(self._node_order, self._order, node_name):
            for rid in request_ids:
                self._resources[key].stop_growing(rid)

    def publish_after_stop(
        self,
        request_ids: list[str],
        node_name: str | None = None,
        graph_walk: str | None = None,
        request_walks: Mapping[int, str] | None = None,
    ) -> dict[str, dict[str, PublishedInfo]]:
        """Publish resources configured for the end of a dynamic loop."""
        order = self._publishing(
            self._sweep(self._node_publish_order, self._publish_order, node_name),
            request_ids,
        )
        if not order:
            return {rid: {} for rid in request_ids}
        publishers = [(key, self._resources[key], self._unpublished[key]) for key in order]
        out: dict[str, dict[str, PublishedInfo]] = {}
        for rid in request_ids:
            per_key: dict[str, PublishedInfo] = {}
            for key, resource, skip in publishers:
                if rid in skip:
                    continue
                info = resource.publish_after_stop(
                    rid, node_name=node_name,
                    graph_walk=request_walks.get(rid, graph_walk) if request_walks else graph_walk,
                )
                if info is not None:
                    per_key[key] = info
            out[rid] = per_key
        return out

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
        node_name: str | None = None,
    ) -> None:
        """resources preallocate the static buffers captured replays will read

        Swept over ``node_name``'s own resources: another node's slot count and
        batch size say nothing about a resource this node's graphs never touch.
        """
        for key in self._sweep(self._node_order, self._order, node_name):
            self._resources[key].build_accelerator_graph_buffers(
                slots, max_bs, max_seq_len
            )
