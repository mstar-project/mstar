---
name: diffusion-scaffold
description: Building an image/video flow or diffusion model on M*'s DiT scaffold (mstar/model/components/diffusion/, DenoiseLoopSubmodule) — bucket keys, schedules and seeding, multi-stage recipes, ragged attention spans, compile and per-bucket accelerator graphs, and the loop cap that ends a request's denoise loop. Use when porting a DiT-style model, writing a DenoiseLoopSubmodule subclass, or changing the scaffold itself.
---

# The DiT scaffold

`mstar/model/components/diffusion/` holds what every text → flow transformer → VAE model shares, including the `DenoiseLoopSubmodule` that runs as the body of a model's `Loop("denoise_loop", dit)`. `flux2_klein` and `z_image` are the references to read; `ltx2_5`, `minimax_h3` and `wan22` also subclass it. `cosmos3` predates it; don't copy its self-compiled, uncaptured loop.

**Read the module docstring of `denoise_loop.py` first.** It is the contract: what the base does, the hooks a model implements, and the conventions (bucket key, `STEP_SCALARS`, `step_key` / `StepBucket`, `attention_segments`, the loop cap). This skill covers the judgment behind those hooks. Read the [add-mstar-model skill](../add-mstar-model/SKILL.md) for the port as a whole.

## The bucket key

- **Too fine a key means no batching, too coarse means wrong output.** Two requests that differ in something the key leaves out are stacked into one forward and one of them is computed with the other's layout. A row-independence test (each row of a batched forward equals that request run alone) catches this.
- **The key comes from host values.** Request geometry decided in `process_prompt` travels in `step_metadata` / `kwargs`; nothing in `bucket_key_for` should read a device tensor.
- **A per-step variant (the linears' dtype under `linear_dtype_steps`) goes through `step_key`**, not separate overrides of `prepare_inputs` and `cg_key_info`: those can then disagree, and a mixed step runs a row at a time.

Batching rarely buys throughput for a large video DiT: one 544×960×121 row is already ~8k tokens and saturates the GEMMs, so two rows cost two steps' time. It still matters for smaller image models and costs nothing to keep correct.

## Schedules and seeding

- **Match the reference's RNG exactly.** `seed_latents` draws from a CPU generator the base seeds per request; draw the same shapes in the same order and dtype as the reference pipeline, or the comparison against the oracle is meaningless from step 0. A recipe that draws more than once (a second stage's noise) has to continue the same generator, not reseed.
- `schedule_for` must read nothing but its three arguments, since the base memoizes by them. A per-step value beyond sigma and timestep (a guidance scale) is a `StepScalar` entry, not a `prepare_inputs` override.
- Host data goes to the device through `to_device_nonblocking` (`mstar/utils/h2d.py`); `tensor.to(device)` from pageable memory blocks the GPU thread and stalls the pre-plan.
- For UniPC, subclass `UniPCDenoiseLoopSubmodule` (`components/diffusion/unipc.py`, the one port of the scheduler). Keep its host sigma in `unipc_convert_model_output`: a 0-dim device tensor would round the multiply in the operand's dtype.

## Multi-stage recipes

A recipe such as LTX-2.5's two-stage distilled one (half-resolution denoise → latent upsampler → a short refine schedule at full resolution) is several walks over the same `dit` node, each with its own schedule and bucket key. **Iteration 0 of a later stage is not fresh noise**: it is the previous stage's output (upsampled) blended with noise at the stage's first sigma. That belongs in the seeding hook `initial_loop_back`, not in `denoise`. Caps are keyed by loop name, so a model whose stages share one loop (ltx2_5) declares no cap and runs `max_iters`.

## Attention

Every attention in the DiT should go through the read of an array with `max_len=0`, so the model gets the engine's kernels and `backend: sdpa` on the read's resource can swap them. A layer holds its id as a 0-d CPU tensor: an int on the module recompiles the frame per layer when the read breaks the graph.

- A model with more than one head geometry (LTX-2.5's video 32×128 and audio 32×64 heads) gets one resource per geometry.
- Cross-attention between spans of a request (video queries over text keys) is a read with `queries=`; see "Cross-attention between spans" in `docs/adding_models.rst`. Don't fall back to SDPA for it because the shapes are fixed inside a bucket.
- A DiT's read declares `packed=False`.

## Compile and capture

- The model compiles its transformer region with `compile_utils.compile_transformer_forward`, which keeps the exact-op exclusions that preserve eager rounding. Compiling mostly buys the memory-bound elementwise work (modulation, fp32 norms, RoPE, gating), which on LTX-2.5 was ~45% of an eager step.
- Each `capture_buckets` entry is captured per batch size in `capture_batch_sizes` and costs startup, so capture the shapes you serve, not every shape you accept.
- Capture removes the launch gaps of a compiled-but-eager step, but ragged attention breaks the compiled graph per layer only if the resource does not set `compile_op=True`. Measure both before deciding a model needs capture.

## State

Anything per request beyond the loop-back edges and the base's memos lives in `self.request_state(fwd_info.rid_handle)`, keyed by the integer handle, not the `request_id` string (invariant 14).

## Validating

Share the initial noise with the oracle and compare the velocity at every step teacher-forced (each step fed the oracle's input), then the free-running loop, then the decoded media. A few-step distilled sampler amplifies kernel-level differences, so hold the result to the reference's own spread under a different SDPA kernel rather than to the oracle's bytes (see Phase 4 of add-mstar-model).
