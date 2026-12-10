"""Shared TorchDynamo recompile-limit helpers for the engine and compiled model forwards."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def recompile_limit() -> int:
    raw = os.environ.get("MSTAR_RECOMPILE_LIMIT") or "84"
    try:
        requested = int(raw)
    except ValueError:
        logger.warning("MSTAR_RECOMPILE_LIMIT=%r is not an integer; using 84", raw)
        return 84
    limit = min(max(requested, 8), 256)
    if limit != requested:
        logger.warning("MSTAR_RECOMPILE_LIMIT=%d is outside [8, 256]; using %d", requested, limit)
    return limit


def with_recompile_limit(fn, limit: int | None):
    """Wrap ``fn``, a torch.compile'd callable, so dynamo compiles it under ``limit`` where that
    is above the current limit, for the call's duration (``AcceleratorGraphRunner.recompile_limit``
    or a DiT's ``transformer_recompile_limit`` gives a node's). None gets ``fn`` back as is.

    From torch 2.12 dynamo's config is per thread. Before it the patch is process-wide while
    the call runs, so other nodes keep the engine's limit only because a worker runs one
    compiled call at a time (capture before its loop, then its one GPU thread), and its GPU and
    plan threads set the engine's config before the loop (``StepExecutor._engine_thread_pool``)."""
    if limit is None:
        return fn

    def forward(*args, **kwargs):
        from torch._dynamo import config

        if limit <= config.recompile_limit and limit <= config.accumulated_recompile_limit:
            return fn(*args, **kwargs)
        # and dynamo's cap on a code object's entries in all, which past 256 would hold the
        # captures over it uncompiled just the same
        with config.patch(
            recompile_limit=max(limit, config.recompile_limit),
            accumulated_recompile_limit=max(limit, config.accumulated_recompile_limit),
        ):
            return fn(*args, **kwargs)

    return forward
