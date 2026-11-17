"""Startup for a node that drafts and verifies tokens: its checks, the choice of
its mode, and its set-up at engine load.

The config checks run in `validate_deployment`, before any worker spawns, so
every problem is listed at once and the ranks agree, and again at engine load
against the built submodules (`set_up_draft`), which also agrees the node's mode
across its lockstep instance and builds the `NodeDraft` the engine calls at
runtime. After capture, `check_captures` refuses what capture left. Every check
reads config, built shapes, or a value the instance agrees on first, so a raise
is every rank's. Nothing waits for a verify step to fail.
"""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mstar.engine.resources.draft.config import DraftMode
from mstar.engine.resources.draft.drafter import ChunkBoundary, VerifyNode, carry_writes, pass_selector, verify_writes
from mstar.engine.resources.draft.node import DrafterShare, DraftLag, NodeDraft
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.spec import NodeResourceSpec, VerifyCapabilities
from mstar.utils import knobs

if TYPE_CHECKING:
    from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner
    from mstar.engine.engine import SubmoduleManagement
    from mstar.engine.resources.base import Resource
    from mstar.engine.resources.resident import ResidentPlanner
    from mstar.engine.resources.sampler.resource import SamplerResource
    from mstar.model.rebuild import RebuildPolicy

logger = logging.getLogger(__name__)


def shape_problems(decl: VerifyNode, token_stop, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
    """What about the node's shape a verify walk can't run on: each step must
    sample one token id per position through the engine's sampler and stop
    through a `TokenStop` without ``withhold``."""
    from mstar.engine.resources.sampler.config import SamplerSpec

    where = f"node {decl.node!r} (walk {decl.walk!r})"
    problems = []
    if token_stop is None:
        return [f"{where}: speculative decoding needs a TokenStop to cut a verify step's tokens at"]
    if token_stop.withhold:
        problems.append(f"{where}: its TokenStop withholds outputs, which a run of tokens a row can't")
    if not token_stop.stops_on(decl.walk) or decl.walk in token_stop.prefill_walks:
        problems.append(f"{where}: its TokenStop doesn't stop the decode loop on this walk")
    loopback = decl.device_loopback
    if loopback is None or not loopback.covers(decl.walk) or loopback.sampler != token_stop.sampler:
        problems.append(
            f"{where}: a verify walk declares DeviceLoopback on itself, with the TokenStop's sampler: "
            "its next step reads each row's token off the sampler's loop-back slot"
        )
    sampler = specs.get(token_stop.sampler)
    if not isinstance(sampler, SamplerSpec) or decl.node not in sampler.nodes:
        problems.append(f"{where}: no engine sampler {token_stop.sampler!r} to verify with")
    elif not sampler.verifies:
        # ingest refuses the options verify can't honour only on a sampler that says it verifies
        problems.append(
            f"{where}: sampler {token_stop.sampler!r} doesn't set SamplerSpec.verifies, which drafter_resources "
            "sets on the one sampler serving the node"
        )
    needs = decl.needs
    if needs.carry is not None and isinstance(sampler, SamplerSpec):
        from mstar.engine.resources.draft.drafter import DRAFT_CARRY

        state = (sampler.loopback_state or {}).get(DRAFT_CARRY)
        if state is None or (state.width, state.dtype) != (needs.carry.width, needs.carry.dtype):
            have = None if state is None else (state.width, state.dtype)
            problems.append(
                f"{where}: the drafter carries {needs.carry.width} values of {needs.carry.dtype} a request, which "
                f"the sampler keeps as loop-back state {DRAFT_CARRY!r}; it declares {have}"
            )
    if needs.kv_overhang:
        problems.append(f"{where}: the drafter writes {needs.kv_overhang} KV slots past the verify block")
    missing = decl.input_kinds - needs.input_kinds
    if missing:
        problems.append(f"{where}: the drafter takes no {sorted(missing)} input, which the model accepts")
    return problems


def submodule_problems(decl: VerifyNode, submodule) -> list[str]:
    """What the built submodule says of its drafter, beside the config's
    checks: it has one, the `Drafter` protocol it is, and one that resolves
    resources (``bind_resources``) is an ``nn.Module``, the only kind
    `bind_node_resources` reaches."""
    from torch import nn

    from mstar.engine.resources.draft.drafter import Drafter

    where = f"node {decl.node!r}"
    drafter = getattr(submodule, "drafter", None)
    if drafter is None:
        return [f"{where}: a verifying node's submodule must set `drafter`"]
    problems = []
    # by class, not structure: a drafter with the protocol's names but not its signatures (an old observe)
    # would pass a runtime_checkable isinstance and fail at its first verify trace
    if Drafter not in type(drafter).__mro__:
        problems.append(f"{where}: its drafter, a {type(drafter).__name__}, is not a Drafter: subclass it")
    if hasattr(drafter, "bind_resources") and not isinstance(drafter, nn.Module):
        problems.append(
            f"{where}: its drafter defines bind_resources but is not an nn.Module, so bind_node_resources "
            "never reaches it"
        )
    return problems


def geometry_problems(decl: VerifyNode, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
    """Whether the drafter fits its target: the taps it reads are the node's
    `TapSpec` and inside the target's layers, the layer set it joins the
    target's KV pool with is there (`drafter_resources`; a set of another
    geometry has an attention binding that plans with it), its attention's query heads are the
    ones the pool's attention plans, its RoPE base is the node's positions',
    and the width it reads and its vocabulary are the target's. A mismatched
    drafter would load and draft garbage: correct output, no speedup. Its
    dtype is not checked: the drafter is materialized under its node's
    precision policy whatever its checkpoint names, so a policy wider than
    the checkpoint (fp32 params over a bf16 drafter) is an exact widening."""
    from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig
    from mstar.engine.resources.position.config import PositionSpec
    from mstar.engine.resources.taps.config import TapSpec

    where = f"node {decl.node!r}"
    needs, target, drafter = decl.needs, decl.target, decl.needs.geometry
    on_node = [spec for spec in specs.values() if decl.node in spec.nodes]
    taps = [spec for spec in on_node if isinstance(spec, TapSpec)]
    problems = []
    if needs.taps:
        own = specs.get(needs.tap_key) if needs.tap_key is not None else None
        if not isinstance(own, TapSpec) or decl.node not in own.nodes:
            problems.append(f"{where}: the drafter reads target layers {tuple(needs.taps)} from TapSpec "
                            f"{needs.tap_key!r} (DrafterNeeds.tap_key), which the node doesn't declare")
        elif tuple(own.layers) != tuple(needs.taps):
            problems.append(f"{where}: the drafter reads target layers {tuple(needs.taps)}; TapSpec "
                            f"{needs.tap_key!r} declares {tuple(own.layers)}")
        others = sorted(spec.resource_key for spec in taps if spec is not own)
        if others:
            # a captured step would read another, never written, as zeros or stale rows
            problems.append(f"{where}: declares TapSpecs {others} besides the drafter's; run_layers writes one")
    elif taps:
        problems.append(f"{where}: declares taps its drafter doesn't read")
    if drafter is None and not needs.taps and needs.kv is None:
        return problems
    if target is None:
        return problems + [f"{where}: the drafter reads the target's layers, but the model declares no target "
                           "geometry (VerifyNode.target) to check it against"]
    if needs.taps and max(needs.taps) > target.num_layers:
        problems.append(f"{where}: the drafter reads target layers {tuple(needs.taps)}; the target has "
                        f"{target.num_layers} (layer {target.num_layers} is the stream after the last)")
    for spec in taps:
        if spec.hidden_size != target.hidden_size:
            problems.append(f"{where}: TapSpec {spec.resource_key!r} is {spec.hidden_size} wide; the target's "
                            f"residual stream is {target.hidden_size}")
    if needs.kv is not None:
        kv = needs.kv
        pool = specs.get(kv.kv_cache)
        if not (isinstance(pool, KVSpec) and isinstance(pool.config, PagedKVConfig) and decl.node in pool.nodes):
            problems.append(f"{where}: the drafter's layers join KV {kv.kv_cache!r}, which is not a paged pool "
                            "of the node")
        else:
            from mstar.engine.resources.attn.config import AttentionSpec

            # the attention over the pool that plans with the drafter's set, if one does
            binding = next((spec for spec in on_node if isinstance(spec, AttentionSpec)
                            and spec.config.kv_cache == kv.kv_cache and spec.config.layer_set == kv.name), None)
            slot = pool.config.layer_sets.get(kv.name)
            if slot is not None and slot.first + slot.num_layers > pool.config.total_layers:
                problems.append(f"{where}: layer set {kv.name!r} holds layers {slot.first}.."
                                f"{slot.first + slot.num_layers - 1} of KV {kv.kv_cache!r}, which has "
                                f"{pool.config.total_layers}")
            elif slot is not None and pool.config.layer_set_storage(kv.name) and binding is None:
                # an attention over the pool's own geometry would read its storage as the pool's
                problems.append(
                    f"{where}: the drafter's layer set {kv.name!r} has a KV geometry of its own "
                    f"({kv.num_kv_heads} KV heads of {kv.head_dim}; the pool's are {pool.config.total_kv_heads} of "
                    f"{pool.config.head_dim}), and no attention over KV {kv.kv_cache!r} plans with it: declare "
                    f"one with AttentionConfig(layer_set={kv.name!r})"
                )
            elif slot is None or slot.num_layers != kv.num_layers:
                have = {name: held.num_layers for name, held in pool.config.layer_sets.items()}
                problems.append(f"{where}: the drafter joins {kv.num_layers} layers to KV {kv.kv_cache!r} as layer "
                                f"set {kv.name!r}; the pool's layer sets hold {have}")
            # the checkpoint's counts on both sides: a built pool holds one rank's slice of its heads
            planned = pool.config.total_qo_heads
            if binding is not None and binding.config.num_qo_heads is not None:
                planned = binding.config.num_qo_heads
            if drafter is not None and drafter.num_qo_heads not in (None, planned):
                problems.append(
                    f"{where}: the drafter's attention has {drafter.num_qo_heads} query heads; the attention over "
                    f"KV {kv.kv_cache!r} plans {planned}. A drafter with query heads of its own attends through "
                    f"a binding that declares them: AttentionConfig(layer_set={kv.name!r}, num_qo_heads=...)"
                )
    if drafter is not None:
        if drafter.rope_theta is not None:
            pool_key = None if needs.kv is None else needs.kv.kv_cache
            for spec in on_node:
                # it rotates through the node's positions over the pool it joins
                if isinstance(spec, PositionSpec) and spec.config.kv_cache == pool_key \
                        and spec.config.rope_theta != drafter.rope_theta:
                    problems.append(f"{where}: the drafter's rope_theta is {drafter.rope_theta}; positions "
                                    f"{spec.resource_key!r} rotate with {spec.config.rope_theta}")
                if isinstance(spec, PositionSpec) and spec.config.kv_cache == pool_key and drafter.plain_rope and (
                        spec.config.llama31_params or spec.config.rope_scale != 1.0
                        or spec.config.longrope is not None):
                    problems.append(f"{where}: the drafter rotates with plain RoPE; positions "
                                    f"{spec.resource_key!r} scale theirs")
        # the residual width matters to a drafter that reads the target's (taps, its last hidden state);
        # a separate draft model reads only tokens
        reads_width = bool(needs.taps) or needs.target_hidden
        for field, what in (("hidden_size", "residual width"), ("vocab_size", "vocabulary")):
            if field == "hidden_size" and not reads_width:
                continue
            mine, theirs = getattr(drafter, field), getattr(target, field)
            if mine != theirs:
                problems.append(f"{where}: the drafter's {what} is {mine}; the target's is {theirs}")
    return problems


def node_capabilities(decl: VerifyNode, specs: Mapping[str, NodeResourceSpec]) -> dict[str, "VerifyCapabilities"]:
    """What each resource of the verifying node says it can do, from config alone
    (`NodeResourceSpec.verify_capabilities`): for `validate_deployment` and every
    rank's startup alike."""
    from mstar.engine.resources.spec import VerifyCapabilitiesCtx

    node_specs = {key: spec for key, spec in specs.items() if decl.node in spec.nodes}
    ctx = VerifyCapabilitiesCtx(decl.node, node_specs, decl.config.block)
    return {key: spec.verify_capabilities(ctx) for key, spec in node_specs.items()}


def draft_lag(decl: VerifyNode, specs: Mapping[str, NodeResourceSpec]):
    """Where a lagged drafter's lag goes on the node's verify steps (`drafter_step`), and the problems that
    leave it nowhere to go: ``(DraftLag | None, problems)``. A drafter that doesn't lag gets ``(None, [])``."""
    from mstar.engine.resources.attn.config import AttentionSpec
    from mstar.engine.resources.position.config import PositionSpec

    needs, where = decl.needs, f"node {decl.node!r}"
    lag = needs.lag
    if lag is None:
        return None, []
    if lag.rows != 1:
        return None, [f"{where}: the drafter lags {lag.rows} rows; a draft model lags its target by one"]
    if sum(lag.passes) != decl.config.block or min(lag.passes, default=0) < 1:
        return None, [f"{where}: the drafter's passes {lag.passes} don't split the verify block of "
                      f"{decl.config.block} rows"]
    if needs.kv is None:
        return None, [f"{where}: the drafter lags the target but joins no layers to its KV pool"]
    pool, name = needs.kv.kv_cache, needs.kv.name
    on_node = [spec for spec in specs.values() if decl.node in spec.nodes]
    bindings = [spec.resource_key for spec in on_node if isinstance(spec, AttentionSpec)
                and spec.config.kv_cache == pool and spec.config.layer_set == name]
    position_specs = [spec for spec in on_node if isinstance(spec, PositionSpec) and spec.config.kv_cache == pool]
    positions = [spec.resource_key for spec in position_specs]
    problems = []
    if len(bindings) != 1:
        problems.append(f"{where}: the lagged drafter's attention plans its own extent: declare one attention over "
                        f"KV {pool!r} with AttentionConfig(layer_set={name!r}), not {len(bindings)}")
    if len(positions) != 1:
        problems.append(f"{where}: the lagged drafter rotates through the positions over KV {pool!r}; the node "
                        f"declares {len(positions)}")
    elif position_specs[0].config.longrope is not None:
        # LongRoPE rotates by table id (`LongRopeManager.apply_qk`), and its table ids keep no lagged copy
        problems.append(f"{where}: the lagged drafter rotates through positions {positions[0]!r}, which are "
                        "LongRoPE's: a draft model can't share a LongRoPE position resource")
    if problems:
        return None, problems
    return DraftLag(decl.walk, lag, pool, name, positions[0], bindings[0]), []


def resource_problems(decl: VerifyNode, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
    """Every resource of the node that a verify walk can't use, with why."""
    return [
        f"node {decl.node!r}: resource {key!r}: {caps.verify_refusal}"
        for key, caps in node_capabilities(decl, specs).items() if caps.verify_refusal is not None
    ]


def resolve_mode(
    decl: VerifyNode, specs: Mapping[str, NodeResourceSpec], async_scheduling: bool, why_not_async: str = "",
    resident_planning: bool = True, blockers: Iterable[str] = (),
) -> tuple[DraftMode, str]:
    """The node's mode and why. Asynchronous needs async scheduling on the
    node, resident planning, and every resource correctable on the device;
    ``mode: auto`` falls back to synchronous, and an explicit ``asynchronous``
    that can't be met raises ``ValueError``. Deterministic over its arguments:
    config alone in `validate_deployment`, and in the engine one rank's view,
    which `agreed_mode` agrees across the lockstep instance."""
    wanted = decl.config.mode
    if wanted == DraftMode.SYNCHRONOUS:
        return DraftMode.SYNCHRONOUS, "configured"
    blockers = list(blockers)
    if not async_scheduling:
        blockers.append(why_not_async or "async scheduling is off for the node")
    if not resident_planning:
        blockers.append("resident planning is off (MSTAR_RESIDENT_PLANNING)")
    lag, _ = draft_lag(decl, specs)
    for key, caps in node_capabilities(decl, specs).items():
        refusal = caps.async_verify_refusal
        if refusal is not None and lag is not None and key == lag.attn_key:
            # config's refusal (the flashinfer pin) only: every pass of a lagged drafter has an extent
            # of its own, which only FA3 reads on the device
            refusal = ("a lagged drafter's passes are planned on the host on FlashInfer, and asynchronous "
                       "verify reads each pass's length on the device: verify_backend fa3")
        if refusal is not None:
            blockers.append(f"resource {key!r}: {refusal}")
    if not blockers:
        return DraftMode.ASYNCHRONOUS, "every resource corrects itself on the device"
    reason = "; ".join(blockers)
    if wanted == DraftMode.ASYNCHRONOUS:
        raise ValueError(f"node {decl.node!r}: asynchronous verify mode was asked for, but {reason}")
    return DraftMode.SYNCHRONOUS, reason


def node_chunks_prompts(model, node: str) -> bool:
    """Whether the model declares a chunkable walk on ``node``."""
    if model is None:
        return False
    policies = model.chunking_policy_of() or {}
    return any(policy.chunkable for (name, _), policy in policies.items() if name == node)


def combined_problem(decl: VerifyNode, combined_walk_of: Mapping[tuple[str, str], str]) -> str | None:
    """Mixed prompt-plus-verify steps are not supported: a combined walk
    holding the verify walk would commit its rows' blocks with no take-back."""
    combined = combined_walk_of.get((decl.node, decl.walk))
    if combined is None:
        return None
    return (
        f"node {decl.node!r}: walk {decl.walk!r} verifies drafts and is a member of combined walk "
        f"{combined!r}, whose steps would commit verify blocks with no take-back; mixed prompt-plus-verify steps "
        "are not supported, so declare none on a verifying node"
    )


def model_verify_nodes(model) -> list[VerifyNode]:
    """The model's verifying nodes; none for a model, or a test's stand-in, that declares none."""
    verify_nodes = getattr(model, "verify_nodes", None)
    return list(verify_nodes()) if verify_nodes is not None else []


def rebuild_policies_of(model) -> dict[str, RebuildPolicy]:
    """The model's rebuild policies less its verifying nodes', which the engine's
    check and the worker's rebuilds read. A rebuild replays the prompt and the
    kept samples, which nothing checks against a request's verify state (its
    pending take-backs, the drafter's carry), so a verifying node never drops a
    request. From the model's declarations alone, so every rank and worker
    agrees."""
    verifying = {decl.node for decl in model_verify_nodes(model)}
    return {node: policy for node, policy in model.rebuild_policies().items() if node not in verifying}


def model_combined_walks(model) -> Mapping[tuple[str, str], str]:
    of = getattr(model, "combined_walk_of", None)
    return of() if of is not None else {}


def slack_problems(decls, specs, max_seq_len: int | None = None) -> list[str]:
    """A verifying node's KV pool holds ``2(k + 1)`` tokens a request past the
    serving limit, the reserved length of two committed steps whose results
    are unapplied, and declares them (``KVSpec.draft_slack``) so ingest holds
    a request to the serving limit and ``max_seq_len`` keeps its meaning."""
    from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig

    problems = []
    for decl in decls:
        slack = decl.config.kv_slack
        for spec in specs:
            if not (isinstance(spec, KVSpec) and isinstance(spec.config, PagedKVConfig) and decl.node in spec.nodes):
                continue
            if spec.draft_slack != slack:
                problems.append(
                    f"node {decl.node!r}: KV {spec.resource_key!r} declares draft_slack {spec.draft_slack}; "
                    f"verifying needs {slack} (DraftConfig.kv_slack), held back from the client's limit, "
                    "which drafter_resources sets"
                )
            elif max_seq_len is not None and spec.request_limit < max_seq_len:
                problems.append(
                    f"node {decl.node!r}: KV {spec.resource_key!r} holds a request to {spec.request_limit} "
                    f"positions, below the serving config's max_seq_len {max_seq_len}; set "
                    f"resources.{spec.resource_key}.max_seq_len to {max_seq_len} (the verify slack is added past it), "
                    f"or lower the serving max_seq_len to {spec.request_limit}"
                )
    return problems


def chunking_problem(decl: VerifyNode, chunks_prompts: bool) -> str | None:
    if chunks_prompts and decl.needs.chunk_boundary == ChunkBoundary.UNDECLARED:
        return f"node {decl.node!r}: its prompts prefill in chunks, and the drafter declares no chunk-boundary rule"
    return None


def unsettled_problems(decl: VerifyNode, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
    """Each recurrent pool of the node whose Value declares a verify span below the verify block: its update's
    `settle` would leave the rejected tokens in its state. Only a Value on the state contract settles, so a pool
    written by hand is refused too."""
    from mstar.engine.resources.recurrent.config import RecurrentStateSpec

    block = decl.config.block
    return [
        f"node {decl.node!r}: recurrent pool {spec.resource_key!r} settles a verify block of at most "
        f"{spec.verify_span} tokens, and the node verifies {block}; declare its Value with verify_span "
        f"{block}, so the state contract's settle takes the rejected tokens back out of its state"
        for spec in specs.values()
        if decl.node in spec.nodes and isinstance(spec, RecurrentStateSpec) and spec.verify_span < block
    ]


def settling_values(handles: Mapping[str, Any]) -> frozenset[str]:
    """The names of the Values among a node's state ``handles`` that declare a verify span, which a verify step
    settles (`DrafterShare.settling_values`)."""
    from mstar.engine.state.contract import is_value

    return frozenset(
        name for name, handle in handles.items()
        if hasattr(handle, "array") and is_value(handle.array) and handle.array.verify_span > 1
    )


def verify_span_problems(node: str, arrays: Iterable[Any]) -> list[str]:
    """Each array of ``node`` that keeps entries (not a Value) and declares a verify span: on a verifying node the
    engine's take-back gives its tokens back, and the state contract's settle would move its lengths a second time
    (`RewindRun`'s deferred correction beside the ledger's)."""
    from mstar.engine.state.contract import is_value

    return [
        f"node {node!r}: array {array.name!r} declares verify_span {array.verify_span}, and on a verifying node the "
        "engine's take-back gives its tokens back; a settle would move its lengths a second time, so leave its "
        "verify_span at 1 (only a Value the block writes in place declares one)"
        for array in arrays
        if node in array.nodes and not is_value(array) and array.verify_span > 1
    ]


def node_problems(
    decl: VerifyNode, token_stop, specs: Mapping[str, NodeResourceSpec], chunks_prompts: bool,
    combined_walk_of: Mapping[tuple[str, str], str] | None = None, max_seq_len: int | None = None,
) -> tuple[list[str], DraftLag | None]:
    """Every problem with one verifying node that its declaration and its resources show, and its drafter's lag
    (`draft_lag`): the one list both `check_deployment` (before workers spawn, ``max_seq_len`` the serving
    config's) and the engine at load (with the built submodule's ``token_stop``) run, so the two can't disagree."""
    problems = shape_problems(decl, token_stop, specs) + geometry_problems(decl, specs)
    problems += resource_problems(decl, specs) + unsettled_problems(decl, specs)
    lag, lag_problems = draft_lag(decl, specs)
    problems += lag_problems
    for problem in (chunking_problem(decl, chunks_prompts), combined_problem(decl, combined_walk_of or {})):
        if problem is not None:
            problems.append(problem)
    return problems + slack_problems([decl], specs.values(), max_seq_len), lag


def log_mode(decl: VerifyNode, mode: DraftMode, reason: str) -> None:
    logger.info(
        "speculative decoding on %s: %s, k=%d, %s mode (%s)",
        decl.node, decl.config.method, decl.config.num_draft_tokens, mode.value, reason,
    )


def check_deployment(
    decls: Iterable[VerifyNode], specs: Mapping[str, NodeResourceSpec],
    streaming_out: Mapping[str, bool], side_lane: Iterable[str], async_scheduling: Mapping[str, tuple[bool, str]],
    resident_planning: bool, chunked: Iterable[str] = (),
    combined_walk_of: Mapping[tuple[str, str], str] | None = None, max_seq_len: int | None = None,
) -> list[str]:
    """`validate_deployment`'s share: every problem with every verifying node,
    and each node's mode logged."""
    problems = []
    side = set(side_lane)
    for decl in decls:
        problems += node_problems(decl, decl.token_stop, specs, decl.node in set(chunked), combined_walk_of,
                                  max_seq_len)[0]
        if streaming_out.get(decl.node):
            problems.append(f"node {decl.node!r}: an outgoing streaming edge expects one item a step")
        if decl.node in side:
            problems.append(f"node {decl.node!r}: a side lane's steps are never pre-planned or lockstep")
        on, why = async_scheduling.get(decl.node, (True, ""))
        try:
            mode, reason = resolve_mode(decl, specs, on, why, resident_planning)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        log_mode(decl, mode, reason)
    return problems


# Engine load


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
    problems, lag = node_problems(decl, stop, specs_by_key, chunks, combined)
    problems += verify_span_problems(decl.node, (
        handle.array for handle in getattr(submodule, "state_handles", {}).values() if hasattr(handle, "array")
    ))
    if problems:
        raise RuntimeError("speculative decoding: " + "; ".join(problems))
    mode, reason = agreed_mode(decl, mgmt, specs_by_key, async_scheduling, resource_nodes)
    if stop.runtime_check:
        logger.info("speculative decoding on %s: the runtime stop check is off for walk %s", decl.node, decl.walk)
    sampler = mgmt.resources[stop.sampler]
    if decl.needs.carry is not None:
        check_carry_rows(decl, sampler, mgmt)
    sampler.bind_verify(decl.config.num_draft_tokens)
    sampler.bind_graph_reads(decl.walk, verify_writes(decl.needs))
    for resource in mgmt.resources.values():
        # never refuses: what a resource can't do, its capabilities said before the agreement
        resource.bind_verify_walk(decl.walk, decl.config.block, decl.config.kv_slack)
    draft = NodeDraft(decl, mode, reason, stop.sampler, stop, take_back_keys, lag=lag)
    if mgmt.joint_comm_group is None or mgmt.joint_comm_group.rank == 0:
        # the instance's leader logs the agreed mode once
        log_mode(decl, mode, reason)
        warn_hostless(decl.node, mgmt.resources)
    # from here every step the engine declares for the node, capture's and each replay's, carries its drafter's share
    submodule.bind_draft(DrafterShare(
        decl.walk, stop.sampler, decl.config.num_draft_tokens, stop.prefill_walks,
        carry_writes(decl.needs), verify_writes(decl.needs), decl.prefill_steps, decl.verify_steps,
        settling_values(getattr(submodule, "state_handles", {})), lag,
        None if lag is None else pass_selector(mgmt.resources, lag),
    ))
    return draft


def check_carry_rows(decl: VerifyNode, sampler, mgmt: SubmoduleManagement) -> None:
    """The drafter's carry crosses steps on the sampler's loop-back rows. A
    captured verify step reads them staged off the masters
    (`SamplerResource.bind_graph_reads`), so the masters may grow, as they do
    above one rank. Where they are fixed, a recurrent pool holding more
    requests than their rows only idles its extra slots."""
    from mstar.utils.knobs import sampler_slots

    if not sampler.fixed_loopback_masters:
        return
    from mstar.engine.resources.recurrent.pool import RecurrentStatePool

    rows = sampler_slots()
    for key, resource in mgmt.resources.items():
        if isinstance(resource, RecurrentStatePool) and resource.config.usable_slots > rows:
            logger.warning(
                "speculative decoding on %s: %r holds %d requests, the sampler's carry rows %d "
                "(MSTAR_SAMPLER_SLOTS); requests past those wait while its slots idle",
                decl.node, key, resource.config.usable_slots, rows,
            )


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


def drafter_identity(decl: VerifyNode, checkpoint_identity: Callable[[str], bytes]) -> bytes:
    """A verifying node's drafter as a prefix-cache root names it. A prompt page holds the drafter's KV layers beside
    the target's, so a page cached under one drafter must not be reused under another. Its method and the draft
    block's ``model`` (the same YAML on every rank), and what ``checkpoint_identity`` (the engine's, which names the
    target) reads of its local ``checkpoint_dir``: the safetensors index and ``config.json``, or without an index
    the shard names and sizes. A ``checkpoint_dir`` that is not a directory reads as nothing; it is logged, not
    raised, since a raise on one rank would leave the others waiting."""
    path = decl.checkpoint_dir
    if path is not None and not Path(path).is_dir():
        logger.warning(
            "speculative decoding on %s: the drafter's checkpoint_dir %r is not a directory, so the prefix cache "
            "names the drafter by its method and model name alone", decl.node, path,
        )
    files = checkpoint_identity(path) if path is not None else b""
    return fingerprint(decl.config.method, decl.config.model or "", files)


def check_captures(
    draft: NodeDraft, sampler: SamplerResource, runner: AcceleratorGraphRunner | None,
    planner: ResidentPlanner | None,
) -> None:
    """Fail startup for an asynchronous node whose capture left no verify
    bucket (its batch cap would be 0, and every request would hang) or
    planned one on the host (it would attend over the reserved lengths).
    ``runner`` is the node's accelerator graph runner or None, ``planner``
    its resident planner. Every rank must refuse alike, and every input is
    agreed across ranks but ``host_planned_by``, which each rank fills from
    its own gathers: it follows from the declarations and the agreed mode
    only while a ``resident_gather`` never branches on per-rank state. A node
    that captures nothing still needs ``sampler``'s slot masters, which its
    verify writes each row's token to: built here."""
    if not sampler.has_slot_masters:
        # eager verify steps read the masters by slot; no captured rows to size
        sampler.build_accelerator_graph_buffers([], 1, 0)
        if not sampler.has_slot_masters:
            raise RuntimeError(
                f"speculative decoding on {draft.node}: its sampler keeps no loop-back slots, which a "
                "verify walk reads its tokens from (MSTAR_DEVICE_LOOPBACK, or no DeviceLoopback)"
            )
    if not draft.asynchronous:
        return
    if runner is None or runner.max_captured_bs(draft.walk) == 0:
        dropped = [] if runner is None else [str(key) for key in runner.dropped_buckets]
        raise RuntimeError(
            f"speculative decoding on {draft.node}: asynchronous mode runs every verify step on a "
            f"resident capture of walk {draft.walk!r}, and capture left none (dropped: {dropped}); "
            "set model_kwargs.draft.mode: synchronous, or free memory for the verify buckets"
        )
    if planner is None:
        raise RuntimeError(f"speculative decoding on {draft.node}: asynchronous verify with no resident planner")
    planned = {
        str(bucket): sorted(planner.host_planned_by[bucket])
        for bucket in runner.captured_buckets(draft.walk) if bucket in planner.host_planned_by
    }
    if planned:
        raise RuntimeError(
            f"speculative decoding on {draft.node}: capture planned {planned} on the host, which an "
            "asynchronous verify step can't prove exact. Declare the walk's attention with "
            "AttentionStep(verify=True), or set model_kwargs.draft.mode: synchronous"
        )
