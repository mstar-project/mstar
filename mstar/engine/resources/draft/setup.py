"""A verifying node's set-up at engine load: its checks against what was built,
the mode its lockstep instance agrees on, and the `NodeDraft` the engine then
calls at admit, commit, postprocess and offload.

Every check reads config, built shapes, or a value the instance agrees on
first, so a raise here is every rank's.
"""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

from mstar.engine.resources.draft.config import DraftMode
from mstar.engine.resources.draft.drafter import VerifyNode
from mstar.engine.resources.draft.node import DrafterShare, NodeDraft
from mstar.engine.resources.draft.startup import (
    log_mode,
    node_capabilities,
    node_problems,
    resolve_mode,
    submodule_problems,
)
from mstar.utils import knobs

if TYPE_CHECKING:
    from mstar.engine.engine import SubmoduleManagement
    from mstar.engine.resources.base import Resource
    from mstar.engine.resources.spec import NodeResourceSpec

logger = logging.getLogger(__name__)


def set_up_draft(
    decl: VerifyNode, mgmt: SubmoduleManagement, specs_by_key: Mapping[str, NodeResourceSpec],
    async_scheduling: tuple[bool, str], *, take_back_keys: Collection[str],
    resource_nodes: Mapping[str, Collection[str]], chunks: bool = False,
    combined: Mapping[tuple[str, str], str] | None = None,
) -> NodeDraft:
    """Check a verifying node again against what was built, pick its mode,
    and bind what its verify steps read: the sampler's ``k``, the ledger, and
    the node's share (`NodeSubmodule.bind_draft`). ``take_back_keys`` are the
    node's resources a result corrects, in dependency order; ``resource_nodes``
    the nodes of this engine that use each resource."""
    submodule = mgmt.submodule
    problems = submodule_problems(decl, submodule)
    if problems:
        raise RuntimeError("speculative decoding: " + "; ".join(problems))
    problem = layer_set_problem(submodule, mgmt.resources, decl.needs.kv)
    if problem is not None:
        raise RuntimeError(f"speculative decoding on {decl.node}: {problem}")
    stop = getattr(submodule, "token_stop", None)
    # the submodule's own, which is what runs
    decl = decl._replace(device_loopback=getattr(submodule, "device_loopback", None))
    problems = node_problems(decl, stop, specs_by_key, chunks, combined, compute_dtype=mgmt.precision.compute_dtype)
    if problems:
        raise RuntimeError("speculative decoding: " + "; ".join(problems))
    mode, reason = agreed_mode(decl, mgmt, specs_by_key, async_scheduling, resource_nodes)
    if stop.runtime_check:
        logger.info("speculative decoding on %s: the runtime stop check is off for walk %s", decl.node, decl.walk)
    mgmt.resources[stop.sampler].bind_verify(decl.config.num_draft_tokens)
    for resource in mgmt.resources.values():
        # never refuses: what a resource can't do, its capabilities said before the agreement
        resource.bind_verify_walk(decl.walk, decl.config.block, decl.config.kv_slack)
    draft = NodeDraft(decl, mode, reason, stop.sampler, stop, take_back_keys)
    if mgmt.joint_comm_group is None or mgmt.joint_comm_group.rank == 0:
        # the instance's leader logs the agreed mode once
        log_mode(decl, mode, reason)
        warn_hostless(decl.node, mgmt.resources)
    # from here every step the engine declares for the node, capture's and each replay's, carries its drafter's share
    submodule.bind_draft(DrafterShare(
        decl.walk, stop.sampler, decl.config.num_draft_tokens, stop.prefill_walks,
        decl.prefill_steps, decl.verify_steps,
    ))
    return draft


def agreed_mode(
    decl: VerifyNode, mgmt: SubmoduleManagement, specs_by_key: Mapping[str, NodeResourceSpec],
    async_scheduling: tuple[bool, str], resource_nodes: Mapping[str, Collection[str]],
) -> tuple[DraftMode, str]:
    """The node's mode, fixed here and never changed at warmup: asynchronous
    only when everything this worker can know before capture allows it, and
    every rank of the lockstep instance agrees (one MIN reduction). Under
    ``auto`` any rank that can't makes every rank synchronous; an explicit
    ``asynchronous`` then refuses on every rank."""
    blockers = []
    # this rank's environment or hardware, which the others may not share: agreed before raising
    fatal = []
    if not knobs.device_loopback_enabled():
        fatal.append("a verify walk reads its tokens off the loop-back slots, which MSTAR_DEVICE_LOOPBACK turns off")
    resident = knobs.resident_planning() != "off"
    if resident and decl.walk not in mgmt.submodule.resident_walks():
        # an asynchronous verify step replays a resident capture, which this walk never has
        blockers.append(f"walk {decl.walk!r} is not one of the submodule's resident_walks")
    declared = node_capabilities(decl, specs_by_key)
    if declared.keys() != mgmt.resources.keys():
        raise RuntimeError(
            f"speculative decoding on {decl.node}: specs {sorted(declared)} and resources "
            f"{sorted(mgmt.resources)} differ"
        )
    for key, resource in mgmt.resources.items():
        refusal = resource.resident_refusal()
        if refusal is not None:
            blockers.append(f"resource {key!r} keeps the node off resident planning ({refusal})")
        if len(resource_nodes.get(key, ())) > 1:
            blockers.append(f"resource {key!r} is shared by nodes {sorted(resource_nodes[key])}")
        # what this worker refuses beyond config, which startup and resolve_mode already read:
        # a verify refusal (`verify_backend: fa3` off Hopper) is fatal, an asynchronous one a blocker
        local = declared[key].narrowed(resource.verify_capabilities())
        if local.verify_refusal is not None and declared[key].verify_refusal is None:
            fatal.append(f"resource {key!r}: {local.verify_refusal}")
        if local.async_verify_refusal is not None and declared[key].async_verify_refusal is None:
            blockers.append(f"resource {key!r}: {local.async_verify_refusal}")
    wanted = decl.config.mode
    local = decl._replace(config=dataclasses.replace(decl.config, mode=DraftMode.AUTO))
    mode, reason = resolve_mode(local, specs_by_key, *async_scheduling, resident_planning=resident, blockers=blockers)
    if wanted == DraftMode.SYNCHRONOUS:
        mode, reason = DraftMode.SYNCHRONOUS, "configured"
    joint = mgmt.joint_comm_group
    can_run = not fatal
    if joint is not None and joint.world_size > 1:
        # every rank's due rule must be the same, or their lengths part; and a rank that can't
        # verify at all fails every rank's startup, not just its own while the others wait
        agreed, can_run = joint.agree([int(mode == DraftMode.ASYNCHRONOUS), int(not fatal)])
        if mode == DraftMode.ASYNCHRONOUS and not agreed:
            mode = DraftMode.SYNCHRONOUS
            reason = "another rank of the lockstep instance can't run asynchronous mode"
    if not can_run:
        why = "; ".join(fatal) or "another rank of the lockstep instance can't verify drafts (see its log)"
        raise RuntimeError(f"speculative decoding on {decl.node}: {why}")
    if wanted == DraftMode.ASYNCHRONOUS and mode != DraftMode.ASYNCHRONOUS:
        raise RuntimeError(f"node {decl.node!r}: asynchronous verify mode was asked for, but {reason}")
    return mode, reason


def layer_set_problem(submodule, resources: Mapping[str, Resource], joined) -> str | None:
    """Why the drafter's KV layer set (``joined``, a `KVLayerSet`) is not bound
    by exactly its layers once `bind_node_resources` has run: as many attention
    layers declaring the set (``kv_layer_set``) as it holds. A stack that forgot
    it would write the target's first layers instead of its own. Layers are counted
    by their `AttentionCallable`, so a layer-set stack gives each layer its own
    ``attend``. Which index each layer sets is not checked."""
    if joined is None:
        return None
    from mstar.engine.resources.convenience import AttentionCallable

    pool = resources.get(joined.kv_cache)
    slot = pool.layer_set(joined.name)
    callables = {
        id(attend): attend for module in submodule.modules()
        if isinstance(attend := getattr(module, "attend", None), AttentionCallable)
    }
    bound = sum(1 for attend in callables.values() if attend.kv is pool and attend.layer_set == joined.name)
    if bound != slot.num_layers:
        return (
            f"layer set {joined.name!r} of KV {joined.kv_cache!r} holds {slot.num_layers} layers, and {bound} "
            "attention layers declare it (kv_layer_set; each layer of the set needs its own attend)"
        )
    return None


def warn_hostless(node: str, resources: Mapping[str, Resource]) -> None:
    """A verifying node never drops a request, so on a KV pool with no host pool every request it serves is
    guaranteed: it reserves its whole footprint at admission, and one with no max_tokens is fitted to nearly the
    whole pool, so such requests run about one at a time."""
    from mstar.engine.resources.kv.manager import KVManager

    for key, resource in resources.items():
        if isinstance(resource, KVManager) and not resource.config.cpu_offload_pages:
            logger.warning(
                "speculative decoding on %s: KV %r has no host pool (cpu_offload_pages 0), and a verifying node "
                "never drops a request, so every request is guaranteed: it reserves its whole footprint at "
                "admission, and requests without max_tokens run about one at a time. Set "
                "resources.%s.cpu_offload_pages to let it preempt by moving requests to the host",
                node, key, key,
            )
