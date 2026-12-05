---
name: async-worker
description: The worker's asynchronous step loop — what runs on which thread and stream, what each stage waits on, how speculation and pre-plan are rolled back on failure, and what breaks the overlap. Load this before changing anything in the worker's step path — StepPipeline's main loop (mstar/worker/step_pipeline.py), StepExecutor and GpuStepBody's GPU and plan threads and postprocess (step_executor.py), the Speculator (speculation.py), HostCopies (host_copies.py) or executing_batch.py — and before concluding that a worker-level change has a bug.
---

# The worker's async step loop

The worker does not run one batch at a time. While batch N's kernels are on the GPU it is already scheduling, planning and launching batch N+1, and post-processing batch N-1. Almost every subtlety in `mstar/worker/` follows from that. `StepPipeline._pass` (`step_pipeline.py`) is one turn of the loop below.

**Do not pattern-match this code** (AGENTS.md invariant 7): the normal and speculative paths deliberately differ. Reason about a change, or a suspected bug, in terms of the stage order below, which thread it runs on, and what is still in flight at that moment; if you are reviewing and can't, say nothing. A guess that looks right is usually wrong.

## Threads and streams

| Runs on | What |
| --- | --- |
| Main thread | The loop below: messages, tensor readiness, scheduling, speculation, postprocess |
| `StepExecutor` GPU thread (1 worker) | `GpuStepBody`: declare → admit → plan → forward launch → commit |
| Plan thread (1 worker) | Pre-plan for N+1, on its own CUDA stream, gated on N's commit event |
| Side stream | D2H copies for `check_stop` pre-materialization |
| A side lane's stream | A side lane's steps (see "Steps beside the chain") |

`knobs: step_threads: serial` runs the GPU and plan threads' work on the main thread (`InlineExecutor`), so the stages keep their order and host work overlaps the GPU only.

`MSTAR_TP_ASYNC_SCHED` (default: the deployment config's `tp_async_sched`, else `1`; see `tp_async_sched_setting` in `lockstep.py`) lets lockstep-parallel (TP/SP/CFG) nodes speculate too. Off is still a supported path: a change that only works with speculation on needs testing with it off as well. The other knobs and their defaults are in [docs/environment_variables.rst](../../../docs/environment_variables.rst); check it rather than assuming.

## One iteration

The loop is circular, so this starts at an arbitrary point: **batch N is running on the GPU and postprocess for N-1 has just finished.** The code numbers its stages more coarsely (the `_preamble` docstring and the comments in `_pass`); the list below splits them.

**0. Deferred teardown** (`StepPipeline._deferred_teardown`). It first waits for N to have admitted, since everything after it moves pages (`_await_admit_settled`). Then `lockstep.flush_moves`, the ready removes, `_report_failures` (the conductor hears of requests refused for good since last pass), the drains and `preemption.make_room`.

**1. CPU preamble — overlaps GPU(N).** `InputIngest` reads messages, tensors from other ranks and stream buffers. Removes and drains are only recorded there and run at the end of the preamble, which also launches or finishes a side-lane step.

**2. Speculate the composition of N+1 — overlaps GPU(N).** Two shapes:

- **Speculative step** (`Speculator._try_speculate_next`): assume every output batch N declared in the M* graph will be produced, work out which node(s) become ready next, choose one, then pull in any out-of-batch requests that can run in the same N+1. The TP leader broadcasts the head immediately, during forward N, so followers build theirs concurrently.
- **Yield-away step**: still overlapped, but takes a fresh batch from the micro-scheduler (typically a different node), when the chain hits `MSTAR_MAX_CONSECUTIVE_SPEC_STEPS` or the scheduler's policy says so (`scheduler.chain_yields`). On single-walk workers the fairness peek finds nothing else ready and the worker always speculates.

**3. Arm pre-plan** (`StepExecutor.arm_preplan`). The plan thread waits on N's commit event only, while the main thread is about to release the GIL in `await_gpu`.

**4. Wait for GPU(N)'s CPU side.** `await_gpu` returns when the GPU thread has launched all of N's kernels and output shapes are known. **The GPU is still running.** A TP follower runs `follow_await` first, so the leader's decision is settled before N is post-processed.

**5. Reconcile, then roll back on failure.** Thread N's outputs into the speculative batch (`Speculator.thread_outputs`) and handle N's failures. The branches clear speculation for different reasons:

- `admit_error` — admit refused N, so no forward ran. `_handle_admit_failure` pushes the GraphNodes back to the scheduler queue and, on KV OOM, offloads or holds the failed rids. Postprocess is skipped.
- `failed_requests` — a per-rid stage blamed specific requests. The speculation was built from N's rids and may thread outputs the failed rids never produced, so it is dropped; the rest of the batch still post-processes and routes.
- A **non-yield-away** speculation depended on N's outputs, so if they are invalid it cannot run. A **yield-away** speculation is independent of N, but `_handle_admit_failure` (`Admission.relieve`) may have paused or offloaded rids, so its pre-plan is reset anyway.

**6. Launch N+1.** Submit to the GPU thread; the main thread blocks briefly on the step's `launch_started_event` to stay off the GIL until the forward launches. Pre-plan staleness is checked on the GPU thread after `prepare_inputs`. From submission on, the GPU thread owns the pre-plan.

**7. Postprocess N.** Wait for the GPU work (`event_sync`), D2H the outputs, pre-materialize on the side stream, run `check_stop`, extend prefix hash chains from the host copy of sampled tokens, then route and send. The side stream exists because the default stream has GPU(N+1) queued behind GPU(N)'s outputs by now.

If nothing was speculated, `_pass` instead schedules a fresh batch after postprocess and submits it with no pre-plan and no GIL hold-off.

## Steps beside the chain

A node whose group sets `side_stream: true` runs its `side_stream_walks` on a side lane (`StepPipeline._launch_side`, `_finish_side`), one step at a time, never speculated, pre-planned or lockstep. It costs no pass and the chain never yields to it.

- **Overlap needs its own capture stream.** Graphs captured on one stream must not run at once; the chain never overlaps its own, but a side step overlaps all of them. Sharing a capture stream, a prefill beside a codec window derailed about 1 in 2000 rows at c=8: the sentence reads fine, EOS never comes, and the request runs to the frame cap. Seeded c=1 and WER both miss it (at c=1 a prefill never overlaps a codec step), so soak at c=8 and count runaways.
- **Its inputs land before it launches**, and its windows collate on the lane's stream (`StepExecutor._execute_on_lane`), so there is no fence. Postprocess frees its inputs, which include main-stream allocations, so it waits for the step to land.
- **It lands between two chain steps, whenever it finishes.** Postprocess state that assumes the next postprocess is the chain's next step does not hold for it: only a chain step clears the pending loop stops (`_finish_step`), or the speculative step past an EOS gets routed and the audio gains a frame. A seeded byte compare finds this; WER does not.
- **It fails alone.** A raise in a side step fails its rows, not the chain's, and a chain error (`StepPipeline._handle_error`) leaves the side step to finish.

## What breaks it

Invariant 7 in [AGENTS.md](../../../AGENTS.md) covers host syncs outside `check_stop`, moving GIL-holding work to another thread, `force_double_buffer` and loop caps. In addition:

- **A host sync costs more than the sync.** Whisper's decoder once pushed its prompt ids to the device and read them back with `.tolist()`. That cost 8.4 ms of `prepare_inputs` against a 1.9 ms step, because the read blocked on the encoder's queued work.
- **Adding a wait can be close to free**, because a thread parked on an event releases the GIL its own GPU and plan threads were competing for. A per-iteration wait measured at 1.55 ms on a TP follower left `iter_total` lower, not higher. Measure the net, not the wait.
- **A loop-back edge that isn't produced every step for every row.** Speculation assumes each declared output arrives; a row whose loop-back input never comes (a submodule that pops it for some requests) drops out of speculation, and decode splits into alternating half-batches. Route outputs a row doesn't feed back to `EMPTY_DESTINATION`.
- **Per-rank divergence.** Speculation, the fairness peek, admission and pre-plan all run per rank; see invariant 11. Readiness scans with per-rank side effects are the recurring case.

## Verifying a change here

`test/modular/test_micro_scheduler.py`, `test_admit_failure_handling.py`, `test_worker_drain.py` and `test_graph_speculation.py` cover the failure and backpressure paths. Several fakes stub worker privates **by name**, so a rename can break them with no grep hit at the definition — run the suite.

For timing effects, `benchmark/worker_phases/` reports these stages by name (`speculate`, `follow_await`, `await_gpu`, `submit_spec`, `gpu_submit_queued`, `iter_total`); see the [benchmarking skill](../benchmarking/SKILL.md). If `await_gpu` collapses toward zero and `iter_total` does not improve, the overlap is gone.
