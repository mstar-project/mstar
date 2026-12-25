"""Metric families whose values come from a process other than the API server.

Dependency-free, so the conductor and workers can import it: they record into
:mod:`mstar.observability.recorders` by these names, and the API server builds
the Prometheus families from the same entries, so the names cannot drift.
``model_name`` is added by the API server and is not listed in ``labels``.
"""

from __future__ import annotations

from dataclasses import dataclass

COUNTER, GAUGE, HISTOGRAM = "counter", "gauge", "histogram"


@dataclass(frozen=True)
class Family:
    name: str
    kind: str
    help: str
    labels: tuple[str, ...]
    #: Histogram upper bounds, ascending, without ``+Inf``.
    buckets: tuple[float, ...] = ()


#: How often the conductor sends its status message while metrics are on.
STATUS_INTERVAL_S = 1.0

#: ``waiting``: queued at ``max_concurrent_requests``, or until a GPU has room
#: for its media, and not dispatched yet.
#: ``running``: dispatched to workers and not finished. ``draining``: finished
#: (completed, aborted or failed) and waiting for every reader to release its
#: outputs before the workers free its state; it still counts toward
#: ``max_concurrent_requests``.
CONDUCTOR_REQUEST_STATES = ("waiting", "running", "draining")

CONDUCTOR_REQUESTS = Family(
    "mstar_conductor_requests", GAUGE,
    "Requests the conductor holds, by state.",
    ("state",),
)
COMPONENT_IN_FLIGHT = Family(
    "mstar_component_in_flight", GAUGE,
    "Running requests with a pass on this graph node that the conductor "
    "dispatched and whose completion it has not received yet.",
    ("component",),
)
ROUTING_PREDICTED_SAVING = Family(
    "mstar_routing_predicted_saving_total", COUNTER,
    "Per term of the data-parallel replica cost, the saving the mirrors "
    "predicted on the replica each request was sent to, in request-equivalents: "
    "for prefix, the share of the request's prompt predicted cached there.",
    ("term",),
)
REQUEST_QUEUE_SECONDS = Family(
    "mstar_request_queue_seconds", HISTOGRAM,
    "Successful requests: the conductor taking the request in to admitting it "
    "for dispatch (zero unless it queued at max_concurrent_requests).",
    ("output_modalities",),
    buckets=(
        0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
        10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
    ),
)

KV_PAGES_USED = Family(
    "mstar_kv_pages_used", GAUGE,
    "Pages of a paged KV cache not on its free list: held by requests, or kept "
    "by the prefix cache (see mstar_kv_pages_cached).",
    ("component", "resource"),
)
KV_PAGES_TOTAL = Family(
    "mstar_kv_pages_total", GAUGE,
    "Pages of a paged KV cache that requests can hold.",
    ("component", "resource"),
)
KV_PAGES_CACHED = Family(
    "mstar_kv_pages_cached", GAUGE,
    "Pages of a paged KV cache its prefix cache names, including pages "
    "running requests also hold; the cache frees the others on demand.",
    ("component", "resource"),
)
KV_PAGES_LENT = Family(
    "mstar_kv_pages_lent", GAUGE,
    "Pages of a paged KV cache that guaranteed requests lent that aren't free.",
    ("component", "resource"),
)
STEP_SECONDS = Family(
    "mstar_step_seconds", HISTOGRAM,
    "Engine steps: from the later of the step's hand-off to the GPU thread and "
    "the end of the worker's previous step, to the end of this step's "
    "postprocess. In steady state, the interval between step completions.",
    ("component", "graph_walk"),
    buckets=(
        0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03,
        0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    ),
)
BATCH_SIZE = Family(
    "mstar_batch_size", HISTOGRAM,
    "Engine steps: rows the step's forward ran.",
    ("component", "graph_walk"),
    buckets=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0),
)
PREFIX_CACHE_QUERY_TOKENS = Family(
    "mstar_prefix_cache_query_tokens_total", COUNTER,
    "Prompt tokens looked up in the prefix cache: a request's whole keyed prompt, once per component, however many "
    "walks and KV pools it has.",
    ("component",),
)
PREFIX_CACHE_HIT_TOKENS = Family(
    "mstar_prefix_cache_hit_tokens_total", COUNTER,
    "Of those, the tokens the component skipped, which every KV and state pool on it could restore. A refused step's "
    "retry adds only what it skips beyond the first try, and a dropped request's rebuild adds nothing.",
    ("component",),
)
KV_PREEMPTIONS = Family(
    "mstar_kv_preemptions_total", COUNTER,
    "Requests chosen to move to the host or drop when another request's grant, or their own, ran short of KV pages.",
    ("component",),
)
KV_DROPS = Family(
    "mstar_kv_drops_total", COUNTER,
    "Preempted requests whose KV was dropped, to be rebuilt from their token ids and any host copies.",
    ("component",),
)
KV_REBUILD_TOKENS = Family(
    "mstar_kv_rebuild_tokens_total", COUNTER,
    "Tokens of kept history the rebuild rows prefilled, cache hits included.",
    ("component",),
)
KV_REBUILD_CACHED_PAGES = Family(
    "mstar_kv_rebuild_cached_pages_total", COUNTER,
    "Pages a rebuild row found in the prefix cache.",
    ("component",),
)
KV_PREEMPTED_AGAIN = Family(
    "mstar_kv_preempted_again_total", COUNTER,
    "Requests preempted a second time.",
    ("component",),
)
KV_RETURNS_PREEMPTED = Family(
    "mstar_kv_returns_preempted_total", COUNTER,
    "Requests preempted again before they sampled a token since they were last preempted. Only requests that "
    "keep a rebuild log are counted.",
    ("component",),
)
KV_TAKE_BACKS = Family(
    "mstar_kv_take_backs_total", COUNTER,
    "Preempted requests that moved so a guaranteed request could take back pages it lent.",
    ("component",),
)
KV_TAKE_BACK_WAITS = Family(
    "mstar_kv_take_back_waits_total", COUNTER,
    "Waits by guaranteed requests to take back pages they lent, since no request holding them could move.",
    ("component",),
)
COMPONENT_PENDING_STEPS = Family(
    "mstar_component_pending_steps", GAUGE,
    "Requests whose next step on this graph node is ready (its inputs arrived) "
    "but not in a running step: waiting for a batch slot, or for the worker to "
    "schedule the node.",
    ("component",),
)
REBUILD_HOST_BYTES_USED = Family(
    "mstar_rebuild_host_bytes_used", GAUGE,
    "Bytes of a worker's rebuild host pool that hold kept prompt ids and host "
    "copies, which a request dropped from the KV cache is rebuilt from.",
    ("component",),
)
REBUILD_HOST_BYTES_TOTAL = Family(
    "mstar_rebuild_host_bytes_total", GAUGE,
    "Bytes of a worker's rebuild host pool (the serving config's rebuild_host_mb).",
    ("component",),
)
# Speculative decoding, counted by the token cut of a node that verifies drafts
SPEC_DRAFT_TOKENS = Family(
    "mstar_spec_draft_tokens_total", COUNTER,
    "Drafts the node's verify steps checked.",
    ("component",),
)
SPEC_ACCEPTED_TOKENS = Family(
    "mstar_spec_accepted_tokens_total", COUNTER,
    "Drafts the node's verify steps accepted, before a stop or the budget cut a run.",
    ("component",),
)
SPEC_VERIFY_ROWS = Family(
    "mstar_spec_verify_rows_total", COUNTER,
    "Rows of the node's verify steps, one a request a step.",
    ("component",),
)
SPEC_ACCEPTED_PER_POSITION = Family(
    "mstar_spec_accepted_per_position_total", COUNTER,
    "Verify rows whose draft at ``position`` (0 for the first draft, up to k - 1) was accepted, so every draft "
    "before it was too, before a stop or the budget cut a run. Over mstar_spec_verify_rows_total, the acceptance "
    "rate at each position; summed over positions, mstar_spec_accepted_tokens_total.",
    ("component", "position"),
)

#: ``src`` / ``dst`` of a tensor edge into or out of the graph: the data
#: worker (a thread of the API server) sends the request's inputs and reads
#: its results. Every other endpoint is a graph node name.
TRANSFER_API_SERVER = "api_server"

_TRANSFER_LABELS = ("src", "dst", "transport")

# Counted by the consumer, once per edge read: the tensors of one graph edge it
# read from one producer, over the transport (not a tensor already in its own
# store). ``transport`` is the protocol: SHM, TCP or RDMA.
TRANSFER_BYTES = Family(
    "mstar_transfer_bytes_total", COUNTER,
    "Tensor bytes the consumer read from the producer over this edge.",
    _TRANSFER_LABELS,
)
TRANSFERS = Family(
    "mstar_transfers_total", COUNTER,
    "Tensors the consumer read from the producer over this edge.",
    _TRANSFER_LABELS,
)
TRANSFER_SECONDS = Family(
    "mstar_transfer_seconds", HISTOGRAM,
    "Consumer-side time to read one edge's tensors from the producer (one "
    "observation per edge read; the producer's own write or registration is "
    "not included).",
    _TRANSFER_LABELS,
    buckets=(
        0.00001, 0.000025, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025,
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
    ),
)

#: Families the engine workers report to the conductor (``WorkerStatus``); the
#: conductor sums the workers' series and forwards them in its status message.
WORKER_FAMILIES: dict[str, Family] = {
    f.name: f for f in (
        KV_PAGES_USED, KV_PAGES_TOTAL, KV_PAGES_CACHED, KV_PAGES_LENT, STEP_SECONDS, BATCH_SIZE,
        PREFIX_CACHE_QUERY_TOKENS, PREFIX_CACHE_HIT_TOKENS, KV_PREEMPTIONS, KV_DROPS, KV_REBUILD_TOKENS,
        KV_PREEMPTED_AGAIN, KV_RETURNS_PREEMPTED, KV_TAKE_BACKS, KV_TAKE_BACK_WAITS, KV_REBUILD_CACHED_PAGES,
        COMPONENT_PENDING_STEPS,
        REBUILD_HOST_BYTES_USED, REBUILD_HOST_BYTES_TOTAL,
        SPEC_DRAFT_TOKENS, SPEC_ACCEPTED_TOKENS, SPEC_VERIFY_ROWS, SPEC_ACCEPTED_PER_POSITION,
        TRANSFER_BYTES, TRANSFERS, TRANSFER_SECONDS,
    )
}

#: Families the conductor's status message carries, exported from the latest
#: message.
STATUS_FAMILIES: dict[str, Family] = {
    f.name: f for f in (CONDUCTOR_REQUESTS, COMPONENT_IN_FLIGHT, ROUTING_PREDICTED_SAVING)
} | WORKER_FAMILIES
