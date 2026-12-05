# Agent instructions for M*

These apply to AI-assisted contributions to `mstar-project/mstar` and to the automated PR reviewer in [`.github/review/`](.github/review/), which cites the invariants below by number. Humans: see [CONTRIBUTING.md](CONTRIBUTING.md).

The rules a scan of the source can decide are tests, not prose: [test/modular/test_invariant_lints.py](test/modular/test_invariant_lints.py) (invariants 1, 2, 3, 7, 8, 9, 11, 15), [test/modular/test_state_lint.py](test/modular/test_state_lint.py) (2), [test/ci/test_cpu_selection.py](test/ci/test_cpu_selection.py) (where tests run) and [test/modular/test_agent_doc_references.py](test/modular/test_agent_doc_references.py) (this file and the skills name only what exists). Their failure messages say what to do. This file keeps what they can't check.

A human submitter must understand and defend every line of an AI-assisted PR, and must say in the PR description which tests were run and what the results were.

When explaining a correctness or performance result, point to the evidence for the mechanism: the code path, a profile, `TORCH_LOGS` output, a test that fails without the fix. An unverified mechanism is labeled a hypothesis; plausible, unverified explanations have been wrong often enough here that they cost more than they save.

When a hang, crash or bug has several plausible causes, don't add a mechanism per cause. Each mechanism must be independently correct and keep the invariants; remove one that doesn't work or can't be reasoned to be correct, and don't add a second while the first is unproven. In concurrency-sensitive code (TP lockstep especially), reasoning goes further than trying fixes.

## Layer map

| Layer | Path | Owns |
| --- | --- | --- |
| API server | `mstar/api_server/` | tokenization, media loading, and the deprecated Python HTTP frontend (`--python-frontend`, invariant 15) |
| Conductor | `mstar/conductor/` | request lifecycle, graph-walk transitions, worker selection |
| Worker | `mstar/worker/` | one process per GPU: micro-scheduler, async execution, tensor routing |
| Engine | `mstar/engine/engine.py` | compiles forwards, captures accelerator graphs, batches, runs admit/plan/forward/commit |
| Resources | `mstar/engine/resources/` | paged KV, attention plans, positions, samplers, etc. |
| Models | `mstar/model/` | computation graph, tokenization, resource *declarations*, submodules |
| Graph | `mstar/graph/` | M* graph primitives and logic |
| Communication | `mstar/communication/` | ZMQ control mesh, tensor transport (RDMA/TCP/SHM) |
| Rust | `rust/` | the graph runtime, vendored transport, SHM arena, and the HTTP API server (`rust/server/`, `mstar-server`) |

Background: [docs/architecture.rst](docs/architecture.rst). Model authoring, end to end: [docs/adding_models.rst](docs/adding_models.rst).

## Invariants

### 1. Models declare, the engine executes

Accelerator graphs, attention wrappers, sampling, batching and resource lifecycle are engine features; a model declares what it needs. Put something in the engine rather than a model when:

1. **Another model would want it** (recurrent state, a sampling variant, a new kind of attention).
2. **A better implementation should be a config edit**, not a sweep through model packages.
3. **It has ordering-sensitive bookkeeping around capture**: pre-planning, double-buffering, capture and replay, admit/evict/reload, sequence-length counters. Mistakes there corrupt request data instead of raising.
4. **It touches the system beyond the forward**: request lifecycle, data between ranks, node schedule and readiness. An over-subscribed resource is backpressure the scheduler resolves by eviction, not an exception or an OOM inside a forward.

Model code that reimplements an engine mechanism is a defect even when it works: it silently opts out of batching, capture, eviction, offload and backpressure. The lints forbid raw capture, streams and synchronization, and direct use of resource storage under `mstar/model/`; capture is declared as an `AcceleratorGraphConfig` (`mstar/engine/accelerator_graph_config.py`), state in `Model.declare_state()`, other resources in `Model.get_node_resources()`, and each step's effect in `NodeSubmodule.declare_step()`. Two rules the lints can't see:

- **Batch selection is the micro-scheduler's.** Implement `can_batch` and `forward_batched`, set `input_seq_len` in `prepare_inputs`. Stacking a given batch's tensors in `preprocess` is fine.
- **Don't hold a resource's plans or index its storage.** No keeping `resource.current` to select rows later; the resource exposes the access, driven by the step (`RecurrentStatePool.gather` / `scatter_`, `attend` over the current plan), so eager and captured paths address rows the same way.

Recurrent/mamba state wrappers, sampling logic and other things needing pre-planning belong in a new `Resource` under `mstar/engine/resources/` (read [.claude/skills/engine-resources/SKILL.md](.claude/skills/engine-resources/SKILL.md) first). Cross-layer abstractions (session state, bidirectional streaming) belong to the system; when that work would block a model, land the per-model version, note it, and assign the system work. Lightweight state may live in the model (Qwen3-Omni's fixed dense KV for its code predictor).

The converse: **model-level concerns don't leak into engine code.** Behavior only some models need is an engine helper the model opts into. Example: only the last chunk of a chunked prompt samples a real token, so rather than the engine filtering sampler rows for every model, a wrapper around a submodule's `SamplerStep` (#365, open PR) is called by the submodules that need it.

### 2. Resources are declared per graph node, and a node gets only what it declares

The engine builds one object per declaration and binds it into the submodule and its layers (`attn_key` / `kv_key` / `pos_key`); a node that declares nothing receives nothing. A new model package declares its state in `declare_state` and is listed in `PORTED` in `test/modular/test_state_lint.py`; `UNPORTED` only shrinks (checked). When the contract can't declare a model's state yet, the mask or op and its binding in `mstar/engine/state/adapters.py` land first, in their own PR. Per-deployment sizing goes in the config YAML under `resources:`, not Python constants.

### 3. Submodule forwards are mostly tensor-in, tensor-out

Aim for `forward` / `forward_batched` to be compilable and capturable: no host syncs (checked), no data-dependent Python control flow, no shapes outside a declared capture bucket, no I/O. Per-request bookkeeping goes in `prepare_inputs` / `preprocess`, stopping decisions in `check_stop`.

### 4. A change for one model must not degrade the others

Global changes for one model (the `torch.compile` configuration, a default that disables the async worker, a process-wide env var, an allocator setting) regress the rest; make them configurable per node or resource. Engine changes must not assume every model is an autoregressive LLM (diffusion and flow models exist). A globally beneficial change is tested on other models and lands as its own PR under the model work.

### 5. There is one graph runtime, and it is in `rust/`

A change to the graph runtime, wire format or edge semantics lands in `rust/` with a `test/rust` case. `mstar/graph/runtime/rust.py` wraps it; the control mesh's one transport is the extension's ZeroMQ one, wrapped by `mstar/communication/rust_communicator.py`.

### 6. Be careful about CPU overhead

GPU work per step can be ~2 ms, so per-request CPU cost limits batch scaling. What has bitten:

- a dataclass or other Python object built per request per step;
- scheduling changes that check more requests per step;
- per-tensor work or transfers that could be batched;
- many small objects across the Python/Rust boundary: prefer columnar `requests: list[int], values: list[int]` to `list[tuple]`;
- large objects over ZMQ: per-request bulk data travels as a tensor edge, not in `step_metadata` or kwargs, which are pickled;
- a per-step message field whose type the wire codec can't encode falls back to pickle silently (`wire._encoder(T).__name__` says which path; a `@dataclass` of lists encodes typed, a `NamedTuple` of `deque`s doesn't);
- work repeated every pass for backlogged rows: do the cheap checks (is the batch already full?) before touching queues, and compute a waiting row's facts once, stored on the object that carries the row rather than a side dict.

Measure worker-level changes (Qwen3.5 0.8B at concurrency 32-64 is a good litmus test). See #368 for overheads that have bitten.

### 7. Keep the async worker in mind

The worker speculates step N+1 through the graph while step N runs (`enable_async_scheduling`, default on; `MSTAR_TP_ASYNC_SCHED` for lockstep-parallel nodes). **Read [.claude/skills/async-worker/SKILL.md](.claude/skills/async-worker/SKILL.md) before changing the main loop, GPU or plan thread, speculation or postprocess**, and reason about a change in terms of its stage order, which thread runs it and what is in flight then; unsubstantiated guesses produce plausible, wrong conclusions.

- Speculation wastes the last step of a dynamic loop. Flow and diffusion nodes know their iteration count, so they declare it in `Model.get_loop_caps` and nothing speculates past it; a node that can do neither sets `enable_async_scheduling=False`.
- A host sync outside `check_stop` (which gets prematerialized CPU tensors) collapses the pipeline to serial. So does building a device tensor from host data per row in `prepare_inputs`; host-known values travel in `step_metadata`.
- A new resource doing H2D into fixed buffers sets `force_double_buffer` (`Resource.force_double_buffer`).
- Moving GIL-holding Python to another thread adds contention, not parallelism; for a host-bound step, delete work.

### 8. Configs map nodes to hardware; code stays hardware-agnostic

`configs/*.yaml` `node_groups` map nodes to ranks; the same model code runs on one GPU or many. Don't branch on rank counts or device indices in model code; contain hardware branching in the engine or worker, ideally as its own resource (as `XPUPagedAttentionManager` does). Vendor and architecture checks go through `mstar.platforms.current_platform` (checked): ROCm PyTorch calls AMD GPUs `cuda` and reports an MI300X as capability 9.4.

### 9. Update the documentation

`docs/*.rst` is canonical during the Mintlify migration; a guide with a `docs/mintlify/` counterpart changes in both in the same PR. Models go in `docs/models.rst`, resources in `docs/adding_models.rst`, extra install steps in `docs/installation.rst`. Every `MSTAR_*` name read under `mstar/` needs a row in `docs/environment_variables.rst` and the `.mdx` (checked); remove debugging and A/B knobs once there's a winner, and put deployment tuning in the serving config. Likewise A/B code paths added for performance and delete those that don't measurably help an SLO.

### 10. Performance claims come from the repo's own harnesses

No speedup without a number. Start with `benchmark/worker_phases/` (its [README](benchmark/worker_phases/README.md) says which phases are waits and how to tell CPU- from GPU-bound); end to end, `python -m benchmark.runner` and the per-model scripts in `benchmark/`. Read [.claude/skills/benchmarking/SKILL.md](.claude/skills/benchmarking/SKILL.md) before running one. A hot-path PR says which harness ran on what hardware, across several models and workloads (a win on `image_to_text` that costs `text_to_text` is a regression); don't tune to one benchmark.

Invariants 11-14 apply when the change touches their area.

### 11. Ranks in a lockstep instance must stay in lockstep

Every rank in a node's TP×SP×CFG block ([mstar/distributed/communication.py](mstar/distributed/communication.py)) runs the same collectives in the same order with the same shapes, failure paths included. The failure that actually happens: a readiness scan, admission check, capture decision or early `return` that reads per-rank state, so one rank branches differently and the instance deadlocks at the next collective. Control flow for the instance comes from state all ranks agree on, or is reduced across the group first (`accelerator_graph_runner.py` ANDs capture flags and barriers once per spec, pass or fail). Review every new early return, `continue` or exception path in worker and engine loops against this; a hang costs far more than an error.

Lockstep is also about **when**. The main thread runs ahead of the GPU thread, which admits, so the main thread may be applying teardowns and scanning readiness while admit reads that state. Every mutation of replicated state lands before the step is broadcast or after it has admitted, never between.

A decision only one rank can derive (e.g., a KV eviction victim from per-rank stamps) is made by one rank and replayed by the others from an **ordered** journal, replayed verbatim; a set of offloads plus a set of reloads can't say whether a request ended up resident. Teardowns release pages without offloading, so they carry the step they followed. Subgroup creation is a collective too (gloo subgroups use `use_local_synchronization=True`, checked).

### 12. Async partitions coordinate through streaming edges

Partitions keep independent walks; data crosses on streaming edges buffered in `StreamBuffer`s. Partitions that must advance together use producer-triggered walks (#385: a `Connection`'s `consumer_walk` hook assigns streamed items their consumer walk) rather than a second mechanism, or say why it doesn't fit. Deciding a streaming partition is finished is easy to get subtly wrong; read Qwen3-Omni and Orpheus first.

### 13. Cross-request prefix reuse

Read [.claude/skills/prefix-caching/SKILL.md](.claude/skills/prefix-caching/SKILL.md) before touching the KV cache.

### 14. Worker-local request handles don't leave the process

Workers key state by small recycled integer handles ([mstar/worker/rid_table.py](mstar/worker/rid_table.py)); messages carry the request id string.

- A handle on the wire, or in a log line meant to be matched across ranks, is a bug: translate at the send site.
- New handle-keyed state is purged when the handle is released (add it to the list in `rid_table.py`); clearing at the top of a per-step routine isn't enough, because early returns skip it.
- An unknown rid off the wire is expected; one from local state is a bug. Handle the `None` lookup explicitly and say which it is.

### 15. API surfaces land in the Rust frontend

`mstar-server` (`rust/server/`) is the default HTTP frontend; the Python one (`--python-frontend`) is deprecated. A new adapter, endpoint, request field, response format or stream shape lands in `rust/server/` in the same PR as its Python counterpart, with a `test/rust/` case sending the same request to both (`test_rust_openai_adapters.py`, `test_rust_frontend.py`); a model's adapter is a class in `ADAPTER_REGISTRY` plus an `OpenAIAdapter` type in `rust/server/src/adapters/` and its row in `ADAPTERS`. `NOT_PORTED` stays empty (checked). A behavior change to a surface both serve changes both. Per-request data-worker code (`process_prompt`, tokenization, model-decoded media) stays in Python.

## Testing

```bash
ruff check .                          # CI enforces this
# the CPU Core CI job's tests, no GPU or weights
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m pytest test/modular test/distributed test/chatterbox test/kokoro \
    test/omnivoice test/sampling_test mstar/model/*/tests benchmark/worker_phases \
    -q -p xdist -n 8 --dist worksteal --timeout=120 --basetemp=$(mktemp -d /tmp/s_XXXX)
pytest test/integration/              # needs GPU + weights
cd rust && cargo test --release --no-default-features --features python
cargo build --release --manifest-path server/Cargo.toml && (cd server && cargo test --release)
pytest ../test/rust/                  # runs mstar-server; skips without a build
```

Run `python -m pytest mstar_sim/audits` after a FlashInfer bump or a change to functions wrapped by `mstar_sim/patches.py`.

- **The CPU suite takes 4-5 minutes on 8 CPUs from a local disk.** Much longer means something is wrong. From a network volume it took 4x longer and added failures that read like transport bugs; use a local-disk worktree. While iterating, run the modules your change touches. It needs the Rust extension (`maturin develop --release -m rust/Cargo.toml`); a stale build is refused at startup with the rebuild command to run as given.
- **New test modules under the CPU Core paths run in CI as soon as they exist** (`scripts/ci/select_cpu_tests.py`), so they pass or skip on a CPU-only machine (`pytest.importorskip`, `skipif`; a test broken on `main` gets a `skip` naming the fixing PR). A reference package named like an mstar model (`kokoro`, `chatterbox`, `omnivoice`) needs a guard on a submodule only the reference has.
- **Modular tests run models in dummy mode, and several fakes stub worker internals by name**, so renaming a private can break them without a grep hit: run the suite. Build the smallest real object (`make_worker`, `make_scheduler`, `make_services` in `mstar/testing_utils/worker.py`) and call the real method rather than copying its body into a fake.
- **A bug that only reproduces through a server gets a standalone harness before the third attempt**: build the resources, drive `admit`/`plan`/`commit` by hand, capture and replay ([test/modular/test_gdn_cuda_graph.py](test/modular/test_gdn_cuda_graph.py)). Inside a captured graph, return `torch.isfinite(x).all()` per layer as an extra output to name the first bad kernel.
- **Compare failing test sets against `main`**, not counts; some modular tests fail there. Bit-exact CPU tests can depend on the thread count (two wan22 cases in `test_wan_vae_decode.py` fail at `OMP_NUM_THREADS` 4-8); retry with 2 and pin `torch.set_num_threads` in new ones. Output-quality artifacts are checked against the reference implementation too, over several samples.
- **After a rebase, check every resolution that kept both sides**; two such merges once reinstated removed behavior and defeated a guard, and only the modular tests caught them.
- CI has no GPU: a PR whose change runs on the GPU says which GPU tests it ran, on what hardware and torch/CUDA build, rerun on the pushed commit (real-weights tests skip without a cached checkpoint, so a CPU pass shows only that they import).
- Unix-socket paths are limited to ~107 characters: use a short `--basetemp` (and a different one per run) or the ZMQ tests fail with `File name too long`.

## Splitting work across PRs

Recommended, not blocking: land system changes (`mstar/engine/`, `mstar/worker/`, `mstar/conductor/`) separately from, or stacked under, the model PR that needs them; consider stacking capture and tuning on a correct eager MVP (unless the model is unusably slow without graphs).

## Style and structure

The reviewer may cite these as **S1**-**S4**.

**S1. Name your aggregates.** A `NamedTuple` or frozen dataclass for a value, a `@dataclass(slots=True)` for state updated in place, instead of a long tuple crossing function boundaries.

**S2. Comments are for an outside reader.** Concise; why, not what; no references to a plan's steps or narration of one debugging session when the general statement is the justification; match the file's density. Once the code settles, cut what you wrote down to the TL;DR and what a reader wouldn't guess, and check comments under changed code for staleness, especially lifecycle and ordering claims.

**S3. Reach for a class when the shape calls for one**: several implementations of one concept (attention backends) want a base class rather than module globals; a cluster of fields and methods accreting on `Worker` or `Engine` wants its own object; behavior different enough to need a mode-switching optional argument may want a sibling class (`RaggedCrossAttentionSpec` beside the self-attention classes).

**S4. Keep abstractions semantically coherent.** Split by what each concern needs (per-request state vs static settings), and add a feature to an existing path as a branch rather than a parallel copy unless there's a stated reason.

Keep PRs focused, and say why in the description when adding a dependency.
