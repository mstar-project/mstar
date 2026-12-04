---
name: engine-resources
description: Pitfalls when writing or changing an engine Resource under mstar/engine/resources/ — double-buffering against the async worker, pre-plan, padding rows inside accelerator graph capture buckets, and attention-backend (FlashInfer, FlashAttention) quirks. Use before adding a new resource kind, changing how a resource stages buffers in plan(), or swapping an attention kernel.
---

# Writing an engine resource

A resource's `plan` writes device buffers that a captured graph later reads, while the async worker is already planning the next step. Mistakes here rarely raise; they make a replay read the wrong layout, or read out of bounds several frames away from the cause. Read `Resource` in [mstar/engine/resources/base.py](../../../mstar/engine/resources/base.py) and an existing manager (`kv/manager.py`, `attn/flashinfer.py`) before starting, and the [async-worker skill](../async-worker/SKILL.md) for what is in flight when `plan` runs.

## Declared state and the table below

A model on the state contract (`declare_state`) doesn't name the specs below for its state: the engine builds them from `BINDINGS` in `mstar/engine/state/adapters.py`. Read this skill to write or change a resource, or to add a binding there.

## Which resource for which state

Paths are under `mstar/engine/resources/`.

| state | resource | expresses |
|---|---|---|
| a cache that grows with the request | `KVSpec` + `PagedKVConfig`, optionally a `RetentionPolicy` (`kv/config.py`) | any length; retention keeps a protected prefix plus the newest pages |
| attention within one forward, no cache | `RaggedAttentionSpec` (`attn/ragged/config.py`) | block-diagonal per span, optionally causal |
| | `RaggedCrossAttentionSpec` | one contiguous key range per query segment |
| | `RaggedBlockCausalAttentionSpec` | each block attends its span's prefix of blocks |
| a block-causal stream, running only new tokens | paged KV + `BlockCausalAttentionSpec` (`attn/config.py`) | a row's new tokens attend its cached blocks and their own |
| a fixed-size cache per request: a sink plus a sliding window, optionally after a shared read-only prefix | `BoundedKVSpec` (`kv/bounded/`) | rows at any position in one batch; per-row source; a per-distance score term |
| a sink plus a sliding window for long chunks (a causal video DiT), attended by the model's own kernel | `RollingKVSpec` (`kv/rolling/`) | one contiguous key slice per step for a ragged kernel; no attention of its own, eager only |
| fixed-size opaque state per request (recurrent, conv tails) | `RecurrentStatePool` (`recurrent/pool.py`) | slots read and written through the step's addressing |
| per-request adapter weights (LoRA) | `LoraSpec` / `LoraAdapterPool` (`lora/`) | a slot per resident adapter, held for a request's lifetime |
| frame rings (Waypoint) | `RingKVManager` (`kv/ring/manager.py`) | to be merged into bounded KV |

For a resource a deployment turns on, one split per node, or one whose step is just the node's segments, see `NodeResourceSpec.opt_in` / `per_node` in `resources/spec.py` and `Resource.steps_from_segments`.

Prototype a new kernel standalone against a dense reference before writing the resource, and for retention, check against a brute-force simulation of the reference's cache on token ids.

## Buffers and the async worker

**`force_double_buffer` guards a race between consecutive steps; pre-plan is not what causes it.** The docstring on `Resource.force_double_buffer` is authoritative. If your resource stages a step's layout into a reused buffer a replay reads, set it.

**`supports_preplan` pays off even with no kernel-side plan to hoist.** Host work counts. On Whisper, building a page table inline cost 0.052 ms on the critical path, while promoting a pre-planned one cost 0.009 ms.

## Resident planning

The design is in the `resources/resident.py` module docstring, and what a resource overrides to join is in `resources/resident_hooks.py`; until it does, it is host-planned on its node. Two things that are easy to miss:

- **Anything that changes a row other than a resident commit has to reach `ResidentPlanner.mark_stale`**, or the next step reads the old row. In `KVManager` that is what `_touch_plan_cache(rid)` does.
- **A slot is a cache entry, not a finite resource**, so a table can hold only what a whole-row rewrite can rebuild from the host. The sampler shows the split: its per-request scalars are cells (`sampler/resident.py`), but the RNG offset, last token, seen-token mask and history only the device knows, so they stay in the sampler's own rows and a resident step reads them through an index row.

## Stateful resources move together

KV pages and recurrent (GDN/Mamba) state slots are two forms of the same per-request state. A lifecycle feature added to one usually needs its analogue in the other. Forking for a request that branches, offload/reload, what a partially-run (chunked) step leaves behind: when you change one, check the others. Recurrent forking was initially missed when KV forking learned chunked-prefill semantics.

## Capture buckets

Batch buckets are geometric (`DEFAULT_CAPTURE_BATCH_SIZES`), so a replay usually runs wider than the live batch.

- **A padded row must be well-formed, not zeroed.** The replay always runs the bucket's full width. Point padding at `SINK_PAGE` (see `KVPlanState.copy_`) and give it a length of at least 1 unless the target kernel has handling for zero-length rows.
- **Take the step's width from the bucket when captured, and from the live batch otherwise.** Eager buffers are sized to the widest batch seen; padding an eager step out to them makes the index tensors describe query rows that `q` does not have, and the kernel reads off the end. That surfaces as an asynchronous illegal memory access far from the cause, so a `q.shape[0] != expected` assertion at the call site pays for itself. A warmup at higher concurrency followed by a timed batch of 1 exposes it.
- **A resource whose kernels do nothing for most rows can sit a step out** (`Resource.lean_capture`; the LoRA pool and the sampler's argmax do). Each rank chooses from its own state, so its lean and plain kernels must issue the same collectives. Decide from `StepContext.lean` alone, not from the lease's key or the rows: under the plain bucket the kernels were recorded and need their addressing.
- **A kernel that allocates its output with `empty` leaves a bucket's padded tail holding the previous replay's values.** Not zeros, and not random: a captured graph keeps its intermediates in a private pool, so the tail is deterministically whatever the last replay wrote at that address. Varlen kernels that fill only the `cu_seqlens` range do this (the vendored `causal_conv1d_fn` is one), and in a residual stack those values compound from layer to layer until something downstream sees `inf`.
- **Mask such a tail with a select, not a multiply.** `out * mask` is `inf * 0` on exactly the elements being discarded, which is `NaN` — arithmetic masking manufactures what it was added to remove, and the result looks like the kernel's fault. Use `torch.where(keep, out, zeros)`.
- **A kernel's launch geometry can be non-capturable even when the kernel is fine.** `causal_conv1d_fn` derived its Triton grid from a device-to-host read of `query_start_loc`, then copied it back H2D, which CUDA forbids on a capturing stream. Precompute the geometry in `plan` into buffers with stable addresses; size the grid to the bucket's worst case and point the surplus programs at the kernel's skip sentinel.

## Attention backends

- **Attention over several short key ranges tiles them as one sequence** (key to range by index math) and selects the pointer before loading: per-range tile loops and a masked load per source each cost about a quarter of the kernel on the token2wav DiT.
- **A wrapper over FlashInfer plans through its `Workspace`** (`attn/workspace.py`), not on the FlashInfer wrapper directly: the float workspace can only grow before capture, since a graph records its address (`Resource.seal_capture_buffers`).
- **Verify a kernel swap numerically, not just that it runs.** FlashInfer at head_dim 72 runs and returns wrong values (see `check_flashinfer_head_dim` in `attn/wrappers.py`).
- **FlashInfer accepts `(k_cache, v_cache)` as a tuple of 4-D tensors.** With the paired 5-D layout it calls `.unbind(dim=1)` on every attention call (`flashinfer/utils.py::_unpack_paged_kv_cache`) and hands the kernel strided views.
- **FlashAttention's causal mask is bottom-right aligned** (the new queries are the last positions); `F.scaled_dot_product_attention(is_causal=True)` is top-left aligned. They disagree whenever `q_len != kv_len`, so build the mask explicitly in a reference or you will "find" an FA bug that isn't there.
- **Check that an FA build has paged KV at all.** It is a compile-time flag (`FLASH_ATTENTION_DISABLE_PAGEDKV`): a build without it imports fine and raises on the first `page_table=` call. Upstream FA2 also requires `page_block_size % 256 == 0`; a paged FA3 build accepts 16–512.

## Ragged (cacheless) attention

- **A ragged resource plans one layout per label**, and has one head layout, so spans with different head geometries need separate resources.
- **A wrapper skips a plan it already holds** (`_RaggedPrefillBase._plan`). Anything that invalidates a schedule without a plan has to clear it (`forget_plan`, as a dropped pre-plan does: its H2Ds ran on the plan stream and nothing orders the replacing step against them).
- **Cross-attention between spans of a request is its own kind** (`RaggedCrossAttentionSpec`). It keeps the self-attention resource's API unchanged; extending a resource that almost fits this way beats a model calling SDPA (see AGENTS.md invariant 1).

## Scope

KV layout is engine-side Python only; a cache-layout change needs no `rust/` change. Land a new resource kind as its own PR under the model that needs it ("Splitting work across PRs" in [AGENTS.md](../../../AGENTS.md)), and document it in `docs/adding_models.rst` (invariant 9).
