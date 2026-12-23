"""Shared concurrency budget for server-level request fan-outs.

Both long-upload transcription windows and whole-table request fan-outs split
one client request into many engine sub-requests. Submitting past the config's
``max_concurrent_requests`` stages extra inputs in shared memory while they wait
in the conductor, so active fan-outs split that cap between them, re-checking
their share before each submission.
"""

from __future__ import annotations

from dataclasses import dataclass

# Sub-requests kept on the engine at once for one fan-out. A batch can hold no
# more than this many sub-requests of one client request, so a small value
# starves a lone request of batching; concurrent fan-outs split the config's
# cap (FanoutShare).
PARALLEL_INFLIGHT = 32


@dataclass(slots=True)
class FanoutShare:
    """How many sub-requests one active fan-out keeps on the engine at once.

    Active fan-outs split ``cap`` (``max_concurrent_requests``) between them, at
    least one sub-request each; a lone fan-out keeps up to ``max_inflight``
    (default :data:`PARALLEL_INFLIGHT`), as does every fan-out when there is no
    cap. Only the event loop touches it.
    """

    cap: int | None
    active: int = 0

    def per_request(self, max_inflight: int = PARALLEL_INFLIGHT) -> int:
        if not self.cap:
            return max_inflight
        return max(1, min(max_inflight, self.cap // max(1, self.active)))

    def join(self) -> FanoutShare:
        self.active += 1
        return self

    def leave(self) -> None:
        self.active -= 1


def fanout_share(api) -> FanoutShare:
    """The API server's fan-out share, made on first use."""
    share = getattr(api, "fanout_share", None)
    if share is None:
        share = api.fanout_share = FanoutShare(getattr(api, "max_concurrent_requests", None))
    return share
