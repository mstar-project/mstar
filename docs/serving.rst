Serving
=======

``mstar`` has two ways to start a server:

- ``mstar serve <model>`` — a one-command wrapper with sensible per-model defaults (most
  single-GPU; a few multi-GPU). Best for getting started and single-node runs.
- ``mstar-serve --config <yaml>`` — the low-level entry point that takes an explicit
  config. Use it for custom layouts, disaggregation, and tensor parallelism.

``mstar serve`` resolves a default config for the model, fills in the plumbing that
``mstar-serve`` needs (socket/upload dirs, a single-node-safe tensor protocol, the HF
cache), and then delegates to it.

mstar serve
-----------

.. code-block:: bash

   mstar serve <model> [options]

``<model>`` is one of ``bagel``, ``bagel_cfg_parallel``, ``qwen3_omni``, ``orpheus``,
``pi05``, ``vjepa2``, ``vjepa2_ac`` (or pass ``--config`` for any other deployment).

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Option
     - Default
     - Description
   * - ``--host``
     - ``0.0.0.0``
     - Bind address.
   * - ``--port``
     - ``8000``
     - HTTP port.
   * - ``--api-key``
     - ``MSTAR_API_KEY``, else off
     - Require ``Authorization: Bearer <key>`` on every route except ``/health``
       and ``/metrics`` (see :ref:`api-key`).
   * - ``--gpus``
     - all visible
     - Sets ``CUDA_VISIBLE_DEVICES`` (e.g. ``0`` or ``0,1,2``).
   * - ``-O``, ``--compile-level``
     - ``MSTAR_COMPILE_LEVEL``, else ``1``
     - How much the captured forwards' compiles tune at startup. ``-O0``: torch.compile's
       default mode, no tuning. ``-O1``: coordinate descent, which fuses the decode GEMMs
       with their epilogues. ``-O2``: full max-autotune, which adds the GEMM template
       search. Qwen3.5-0.8B on an H200 with an empty cache started in 170 s / 320 s /
       1,294 s at the same throughput; Qwen3-TTS was 25-30% slower at ``-O0`` (c=1).
       Use ``-O2`` for numbers quoted against other engines. Compiles a model runs itself
       (e.g. a diffusion VAE decode) keep their own mode.
   * - ``--config``
     - model default
     - Override the resolved default config with a path to your own YAML.
   * - ``--cache-dir``
     - HF default
     - HuggingFace weight cache directory.
   * - ``--tensor-comm-protocol``
     - ``SHM``
     - Tensor transport: ``SHM`` (safe single-node default), ``TCP``, or ``RDMA``.
   * - ``--socket-path-prefix``
     - ``/tmp/mstar_<user>_<port>/``
     - ZMQ IPC socket prefix; one per server, so servers on other ports do
       not share sockets.
   * - ``--upload-dir``
     - ``/tmp/mstar_uploads_<user>/``
     - Temp directory for uploaded media.
   * - ``--log-level``
     - ``INFO``
     - ``DEBUG`` / ``INFO`` / ``WARNING`` / ``ERROR``.
   * - ``--log-stats``
     - off
     - Print a per-request profile when each request finishes (see
       :ref:`request-profiling`).
   * - ``--log-stats-file``
     - stdout
     - Append the per-request profiles to this file instead of stdout
       (implies ``--log-stats``).
   * - ``--enable-metrics``
     - off
     - Serve Prometheus metrics at ``/metrics`` (see :ref:`serving-metrics`).
       Needs ``.[metrics]``.
   * - ``--otlp-traces-endpoint``
     - off
     - Export API request traces to this OTLP traces URL (see
       :ref:`serving-tracing`). Needs ``.[tracing]``.
   * - ``--enable-nvtx``
     - off
     - Emit NVTX markers for CUDA profiling. Disabled on XPU and CPU.
   * - ``--timeout``
     - ``600``
     - Per-request timeout (seconds).
   * - ``--tcp-transfer-device``
     - (auto)
     - Network device for TCP tensor transport.

Each model maps to a default config (override with ``--config``):

.. list-table::
   :header-rows: 1
   :widths: 22 44 12

   * - Model
     - Default config
     - GPUs
   * - ``bagel``
     - ``configs/bagel_single_gpu.yaml``
     - 1
   * - ``bagel_cfg_parallel``
     - ``configs/bagel_cfg_parallel.yaml``
     - 3
   * - ``orpheus``
     - ``configs/orpheus_colocated.yaml``
     - 1
   * - ``qwen3_omni``
     - ``configs/qwen3omni_2gpu.yaml``
     - 2
   * - ``pi05``
     - ``configs/pi05.yaml``
     - 1
   * - ``vjepa2``
     - ``configs/vjepa2.yaml``
     - 1
   * - ``vjepa2_ac``
     - ``configs/vjepa2_ac.yaml``
     - 1

mstar-serve
-----------

.. code-block:: bash

   mstar-serve --config configs/<model>.yaml [options]

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Option
     - Default
     - Description
   * - ``--config`` *(required)*
     - —
     - Path to the YAML config.
   * - ``--host`` / ``--port``
     - ``0.0.0.0`` / ``8000``
     - Bind address / HTTP port.
   * - ``--api-key``
     - ``MSTAR_API_KEY``, else off
     - Require ``Authorization: Bearer <key>`` on every route except ``/health``
       and ``/metrics`` (see :ref:`api-key`).
   * - ``--tensor-comm-protocol``
     - ``RDMA``
     - ``RDMA``, ``TCP``, or ``SHM``.
   * - ``--cache-dir``
     - HF default
     - HuggingFace weight cache directory.
   * - ``--socket-path-prefix``
     - ``/tmp/mstar_<user>_<port>/``
     - ZMQ IPC socket prefix (shared with conductor/workers). The Dynamo
       worker (``python -m mstar.integrations.dynamo``) has no HTTP port, so
       it defaults to a new directory per launch and removes it at exit.
   * - ``--upload-dir``
     - ``/tmp/mstar_uploads``
     - Temp directory for uploaded media.
   * - ``--timeout``
     - ``600``
     - Per-request timeout (seconds).
   * - ``--mooncake-port``
     - ``8080``
     - Port for the Mooncake RDMA transfer engine.
   * - ``--tcp-transfer-device``
     - (auto)
     - Network device for TCP tensor transport.
   * - ``--enable-nvtx``
     - off
     - Emit NVTX markers for CUDA profiling. Disabled on XPU and CPU.
   * - ``--log-stats``
     - off
     - Print a per-request profile when each request finishes (see
       :ref:`request-profiling`).
   * - ``--log-stats-file``
     - stdout
     - Append the per-request profiles to this file instead of stdout
       (implies ``--log-stats``).
   * - ``--enable-metrics``
     - off
     - Serve Prometheus metrics at ``/metrics`` (see :ref:`serving-metrics`).
       Needs ``.[metrics]``.
   * - ``--otlp-traces-endpoint``
     - off
     - Export API request traces to this OTLP traces URL (see
       :ref:`serving-tracing`). Needs ``.[tracing]``.
   * - ``--log-level``
     - ``INFO``
     - ``DEBUG`` / ``INFO`` / ``WARNING`` / ``ERROR``.

.. note::

   ``mstar serve`` defaults the tensor protocol to ``SHM`` (safe on a single node),
   whereas ``mstar-serve`` defaults to ``RDMA``. On a single node without RDMA, pass
   ``--tensor-comm-protocol SHM`` to ``mstar-serve``.

.. _api-key:

API key
-------

Both commands listen on all interfaces by default and accept requests from anyone who
can reach the port. If no gateway in front of the server authenticates clients, set a
key or bind ``--host 127.0.0.1``; the server logs a warning at startup while no key is
set.

.. code-block:: bash

   export MSTAR_API_KEY="$(openssl rand -hex 32)"
   mstar serve qwen3_omni            # or: mstar-serve --config ... [--python-frontend]

With a key set, every HTTP route except ``/health`` and ``/metrics`` (see
:ref:`serving-metrics`) answers ``401`` unless the request carries
``Authorization: Bearer <key>``, and WebSocket routes (``/v1/realtime``,
``/generate/ws``) refuse the handshake without it. The check is one middleware over the
whole app (``mstar-server`` and the Python frontend alike), and the comparison takes the same time
however much of the key matches. CORS preflights still get their answer, since browsers
send them without credentials. ``--api-key`` overrides the environment variable, but
prefer the variable: a command-line flag is visible to every local user in the process
list. An empty value turns the check off, so ``--api-key ""`` disables a key set in the
environment, and so does a variable that expands to nothing (``--api-key "$UNSET_VAR"``).

Clients send the key as their API key: ``MStarClient(base_url, api_key=...)`` (it reads
``MSTAR_API_KEY`` when not given one) or ``OpenAI(base_url=..., api_key=...)``; see
:doc:`clients`.

Under NVIDIA Dynamo, Dynamo's own frontend serves HTTP and does not forward
``Authorization`` to backends, so the M\* worker cannot check a key there: authenticate at
Dynamo's frontend or a gateway in front of it.

No Dynamo surface carries a live call's appends: the Dynamo worker
(``python -m mstar.integrations.dynamo``) serves one-shot calls, whose input ends with the
request. For live input, serve the model with ``mstar serve`` and call it over
``/v1/realtime`` or ``/generate/ws``.

Config files
------------

A config maps the model's computation-graph nodes to physical GPU ranks. The keys:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Meaning
   * - ``model``
     - Registry key of the model (see :doc:`models`).
   * - ``max_seq_len``
     - Required, but nothing reads it: it neither sizes the KV cache nor caps context.
       A KV cache's length limit is its own ``max_seq_len``, set by the model or under
       ``resources: <kv>:`` (see the resource overrides below).
   * - ``node_groups``
     - List of placements. Each entry assigns ``node_names`` to ``ranks``, optionally
       scoped to specific ``graph_walks`` and/or parallelized with ``tp_size``,
       ``sp_size`` and ``cfg_size``. An ``ep_config`` block picks TP or EP for the
       group's MoE experts. ``side_stream: true`` runs the group's node beside the
       worker's main chain of steps (see below).
   * - ``resources``
     - *(optional)* Per-resource overrides, keyed by the model's resource names (see
       below).
   * - ``max_concurrent_requests``
     - *(optional)* How many requests run at once. Requests past the cap wait in the
       conductor's queue, except a live call (open client input), which is refused with
       a 503.
   * - ``unpausable_outputs``
     - *(optional)* The output modalities a pause would break, such as ``[audio]``. A request
       that streams one of them reserves its whole KV footprint and is never preempted once it
       starts (see below). Defaults to the model's ``UNPAUSABLE_OUTPUTS``, which is ``[audio]``
       unless the model declares otherwise. ``[]`` gives a voice deployment a fast first chunk
       under KV pressure, at the cost of a pause when its requests are preempted.
   * - ``routing_weights``
     - *(optional)* The weights of the data-parallel replica pick (see below), one per
       term: ``load`` for the live requests on a replica, and ``prefix`` for the share of
       the prompt predicted in its KV prefix cache. Each is a number from 0 to 1e6; ``load``
       defaults to 1.0 and ``prefix`` to 8.0. Any other key, or ``load: 0`` while another
       weight is above 0, fails loading. ``prefix: 0`` picks by load alone, and ``prefix: 1``
       or less keeps a hit below one live request, so it only breaks ties. At data
       parallelism, warmup copies run with ``prefix_cache=False``, so
       they still spread but do not warm the prefill that starts from cached pages; a
       warmup spec that sets ``prefix_cache`` keeps its own value.
   * - ``gpu_memory_fraction``
     - *(optional)* The share of its GPU each worker may hold once CUDA-graph capture is
       done, for workers that share a GPU (see below). Unset, capture plans against
       whatever is free. A node that sets ``capture_cudnn_benchmark`` is held to the
       share while its captures are sized, so its eager step must fit in it.
   * - ``mps``
     - *(optional)* ``true`` runs the workers as clients of a CUDA MPS control daemon the
       conductor starts in a private directory, so workers that share a GPU overlap their
       kernels instead of time-slicing (the ASR ``*_split`` configs, and the speech ones:
       ``chatterbox*_split``, ``omnivoice_split``, ``cosyvoice3_split``, ``qwen3tts_split``, ``qwen3tts_base_split``). NVIDIA only, and it
       needs ``nvidia-cuda-mps-control`` on ``PATH``. The conductor stops the daemon on
       shutdown; on Linux the daemon also gets SIGTERM if the conductor is killed. Default
       ``false``.
   * - ``max_call_input_mb``
     - *(optional, default 512)* For a model that takes live client input: how many MiB
       of files (and append text) one call may send over its whole life, its opening
       message's included, and of decoded audio samples a route appends
       (``/v1/realtime``: 4 bytes a sample at the stream's rate, server-padded silence
       included).
       A live call's opening message past it is refused, and an append that would pass
       it ends the call with a 400; a one-shot request is not counted. It caps a call's input, not memory:
       decoded input is larger than its files, and how much of it waits in buffers
       depends on how fast the model consumes it.
   * - ``client_streams``
     - *(optional)* For a model that takes live client input: per client stream (by
       its edge name, e.g. ``audio_in``), overrides of the limits the model declares on
       it (``ClientStreamLimits``, see :doc:`adding_models`). ``max_items``: what the
       stream may carry over a call's life, in the model's units (items, or the frames
       or samples a model counts per item); a call past it ends with a 400. A deployment
       may set a bound the model leaves open (``null`` is none) or lower one it
       declares, which is the most the model can take, but not raise or lift it: a
       model sizes its buffers from its own settings (for ``nemotron_duplex``, raise
       ``max_session_s`` instead). An unknown stream, key or value fails loading. Unlike
       ``max_call_input_mb`` it counts what the model was handed, not bytes uploaded.
   * - ``model_kwargs``
     - *(optional)* Server-init model parameters (see below).
   * - ``openpi``
     - *(optional)* For a robot policy, a model that declares ``Model.robot_io`` and
       ``Model.load_decoded_image`` (pi0.5 today). Serves openpi's policy WebSocket at ``/`` (see
       :doc:`clients`), mapping an openpi observation onto the request, as openpi's
       per-robot input and output transforms do. ``images``: the observation keys of the
       cameras, in slot order. ``state``: the keys whose values are joined, in order,
       into the robot state. ``action_dims``: how many leading action dims a reply keeps
       (default all). ``metadata``: the frame sent on connect (default ``{}``). A block
       the model can't serve (more cameras than ``num_cameras``, an unknown key) stops
       the server at startup.
   * - ``ws_per_message_deflate``
     - *(optional, default true)* Whether the server offers per-message deflate on its
       WebSocket routes; it applies to every route.
       Deflate shrinks 80 ms speech frames to 49-73% of their size as base64 JSON and to
       55-90% as binary PCM, and digital silence to 1-2%, but compressing every frame
       costs the event loop: about 8% of it at 32 live Nemotron VoiceChat calls on
       ``/generate/ws``, whose configs turn it off. Turn it off where the server's
       event loop, not the network, is the bottleneck. ``mstar-server``, the default
       frontend, offers no deflate whatever this says, so this applies only under
       ``--python-frontend``.
   * - ``ws_max_message_mb``
     - *(optional)* The largest WebSocket message the server reads, in MiB, on every
       WebSocket route; by default the HTTP body limit, ``MSTAR_MAX_BODY_MB``. A larger one
       closes its socket with ``1009`` before any handler sees it, so the client gets no
       error frame. Raise it for clients that send big uncompressed frames, such as several
       raw camera images in one openpi observation.
   * - ``scheduling``
     - *(optional)* Which (node, walk) a worker's next step goes to (see "Walk priorities" in
       :doc:`adding_models`). ``policy``: ``priority`` (the default) or ``round_robin``, which
       turns the model's priorities off. ``max_wait``: the most of a worker's chain steps (side-lane steps not counted) a ready key
       may go without running before it goes first, for every key its entry leaves unbounded.
       ``walk_priorities``: a list of entries ``{node, walk, priority, max_wait}``, each naming
       a node, a walk or both, which replaces the model's list; the most specific entry for a
       pair decides. An entry naming nothing the model runs, a negative priority, a
       ``max_wait`` under 1, two entries for the same target or an unknown field fail
       loading. For example ``scheduling: {walk_priorities: [{walk: talker_prefill, priority:
       1}, {node: Talker, walk: talker_decode, max_wait: 4}]}``.
   * - ``speculation_mixes_walks``
     - *(optional)* Per node, ``true``/``false`` for every walk of the node's combined
       walks, or a mapping of walk -> ``true``/``false``. On for a walk, a speculation
       chain on it merges ready rows of the other walks of its combined walk, so
       decode steps take in new prompts, and their chunks, as they arrive. Off, a chain
       keeps to its own walk and yields to the others, and a step mixes walks only
       when the scheduler builds one fresh. Defaults to on where the combined walk
       has a token budget (``max_batch_tokens``), and off where it has none, since a
       merged prompt then runs whole. Naming a node with no combined walk, or a
       walk outside its combined walks, fails loading.
   * - ``max_batch_tokens``
     - *(optional)* Per node, one token budget for every walk the model budgets, or a
       mapping of walk -> budget; null turns a walk's chunking off. Overrides the
       model's defaults. See *Chunked prefill budgets* below.
   * - ``prefill_token_buckets``
     - *(optional)* Per node, a mapping of name -> ladder: the token counts a packed
       graph capture is taken at, in place of the model's. A name is a walk the
       node runs, for its packed captures on that walk (the model's
       ``capture_token_lengths``; CosyVoice3's ``prefill`` steps replay its
       ``prefill_voice`` capture, so name ``prefill_voice``), or the label of
       one of its piecewise packed regions, for that region's ``total_tokens``
       (BAGEL's ``vit_block_loop``, OmniVoice's ``backbone_layers``). A step
       pads to the smallest rung that holds it, and a longer one runs eagerly.
       A walk's ladder is a list, or a
       mapping of min batch size -> list for a ladder per range of batch sizes:
       ``{1: [...], 2: [...]}`` captures one request on the first and every larger
       batch on the second (a larger batch size's ladder must reach at least as
       far). A walk's ladder runs to the first rung that holds the most tokens a
       step its capture replays runs: its token budget (``max_batch_tokens``; a walk
       inside a combined walk runs under the combined walk's), or, for a combined
       walk's steps, past it where the capture's widest batch of one-token decode
       rows leaves a prompt less than ``min_chunk_tokens``, which then still runs
       that many. The rungs past it, which no step would reach, are dropped and
       logged. A ladder is kept whole
       where its steps run under no budget or may hold a prompt of a walk whose
       chunking ``max_batch_tokens`` turned off, which runs whole, as is a
       region's. A vision tower's ``vision_block_loop`` and an AuT encoder's
       ``aut_encode`` (Qwen3-Omni, Qwen3-ASR) pack a step up to their ladder's top;
       every other region keeps its own batch cap. A tower's attention resource is
       sized from the model's own top rung, and a batch with more attention segments
       than it holds is split into its requests, a request still over it running
       eagerly, so a ladder past that rung replays its longer steps only with the
       resource raised under ``resources``: ``vision_attn: {max_segments_per_step: N}``
       for a vision tower's ``vision_block_loop`` (Qwen3.5, Qwen3-Omni, Muse Glimmer; N
       frames or windows a step), and ``audio_attn: {max_segments_per_request: N}`` for
       Qwen3-Omni's ``aut_encode`` (N 8 s windows a clip). Each rung adds captures,
       graph memory and startup time. Loading fails, before any weights load, if the
       setting is not a mapping of node -> name -> ladder, names a node in no node
       group or a walk of the model that does not run the node (a node runs the walks
       it is in and its combined walks), a ladder is not a non-empty list of distinct
       positive ints, or a name that is no walk has a mapping. Warmup fails on a walk
       whose steps replay another walk's capture, naming that walk, on a walk the node
       captures by batch size alone (a ``decode`` capture), on a walk of a node whose
       model captures no walk at all (a vision tower, an AuT encoder), naming its
       regions, on a name that is neither a walk nor a region of the node or is both
       (on a node whose model declares no region, every name that is no walk), and on a
       region captured by batch size alone; a walk or region the node captures nothing
       for at this deployment (a model that turns its captures off, such as GLM-5.2 with
       ``dsa_long_context``) is logged and skipped. Loading also fails where a model
       refuses a region whose buckets it uses elsewhere: CosyVoice3's
       ``flow/solve_new_frames`` takes ``model_kwargs.flow_new_frame_buckets``. The
       key replaces ``model_kwargs.prefill_token_buckets``,
       ``prefill_batched_token_buckets`` (GLM-5.2), ``backbone_token_buckets``
       (OmniVoice) and ``lm_prefill_token_buckets`` (CosyVoice3), which fail loading.
   * - ``can_override_mixed_max_tokens``
     - *(optional)* Per node, ``true`` to let a walk inside a combined walk take a budget
       of its own under the step's. See *Chunked prefill budgets* below.
   * - ``speculate_mid_prefill``
     - *(optional, default true)* Per node, ``true``/``false`` for every walk it chunks,
       or a mapping of walk -> ``true``/``false``. On, a prompt mid-prefill takes its
       next chunk in the step speculated during the current one, so a lone long prompt
       pays no scheduling gap between chunks; other ready work still goes first after
       every prompt step. Off, the next chunk waits for the current one to land. Naming
       a node or walk the model does not chunk fails loading.
   * - ``batch_builder``
     - *(optional, default* ``fifo`` *)* How the worker composes a step under a token
       budget (``max_batch_tokens``). ``fifo`` serves prompts in the order they started:
       a prompt mid-prefill takes the budget before a newer one, so it finishes first,
       and prompts short enough for an equal share still go in whole. ``fair_share``
       splits the budget max-min fair over every waiting prompt, so each advances every
       step and all finish late together.
   * - ``min_chunk_tokens``
     - *(optional, default 128)* The fewest tokens a prompt cut by chunked prefill runs
       in a step, or the whole budget if that is smaller; with less left, it waits a step. A positive int, for every
       chunked walk. Where a node cuts whole KV pages (Qwen3.5 with its prefix cache on), it rounds
       up to a page. See *Chunked prefill budgets* below.
   * - ``rebuild_host_mb``
     - *(optional, default 64, or 1024 where a node copies media)* MiB of pinned host memory a worker serving a
       node whose model declares a rebuild policy sets aside at startup for what its requests are rebuilt from
       after a drop from the KV cache: their prompt ids, and, where the node's rebuild policy copies what a walk
       reads besides the ids, those copies too, such as Qwen3.5's encoder output for a prompt with images or
       video at one rank. A request takes its room when it arrives, 8 B a token (int64) and its copies at the
       values per slot the policy declares in the node's dtype, and gives back what it doesn't use once its
       prompt and copies are kept. One the pool can't hold then is never dropped on that node, though it can
       still move to the host with ``cpu_offload_pages``. Every rank of a TP, SP or CFG node keeps the ids,
       since each rank rebuilds the requests its first rank drops, and every rank but the first sets aside twice
       this, since it also holds the ids of requests the first rank has torn down until it tears them down too.
       A non-negative int, and 0 sets no pool aside, so no request is dropped there and the node preempts as
       one with no rebuild policy does. The pool is rounded up to a power of two, as the pinned allocator would
       round it anyway.
   * - ``warmup_requests``
     - *(optional)* Requests the server runs after the workers are ready and before it
       binds, so no client pays a shape's first-request cost (torch.compile of a step,
       a cold cache). Each entry is a ``/generate`` request in yaml form: ``text``,
       ``output_modalities``, ``model_kwargs``, and ``files``, a list of media
       inputs in prompt order (text follows them). A file is a path or
       ``hf://<owner>/<repo>/<path>`` (a file in a model's HF repo, fetched into
       ``--cache-dir``); its modality comes from the extension, or give
       ``{path: ..., modality: ...}``.
       ``repeat: N`` sends ``text`` N times over, a long prompt for a path only
       long prompts take (a long-context prefill). Each entry is sent as many
       times at once as the most data-parallel replicas any of the model's worker
       graphs is served by (the replicas the conductor picks from; a node group no
       walk places adds none). The conductor's pick (least loaded, ties to the
       replica picked longest ago) puts a group's copies on every one of its
       replicas in whatever order they finish, so every replica warms. When some
       worker graph has fewer replicas than that, such as one DiT instance beside a
       replicated VAE, the entry first runs once alone, so that graph also warms its
       one-request shape before the copies reach it together. A malformed or failing warmup
       is logged and skipped.
   * - ``dist_timeout_s``
     - *(optional)* Timeout in seconds for the NCCL world group and its parallel
       subgroups during weight load and warmup; serving keeps PyTorch's default.
       Unset keeps PyTorch's default throughout. Raise it only where weight load,
       JIT or CUDA-graph capture can exceed that default.
   * - ``tp_allreduce``
     - *(optional)* Small-message all-reduce path of every TP, SP and CFG group:
       ``nccl`` (default), ``symm_oneshot``, ``symm_multimem`` or ``flashinfer``;
       any other value fails at startup. ``flashinfer`` sends 2-D bf16 CUDA messages
       up to ``tp_allreduce_max_kb`` through FlashInfer's one-kernel all-reduce.
       The symmetric-memory modes send
       contiguous bf16 and fp32 CUDA messages up to ``tp_allreduce_max_kb`` through
       torch symmetric memory: one-shot reads every peer's buffer over NVLink and
       reduces locally, multimem uses NVLS multicast (NVSwitch and driver support).
       Larger messages stay on NCCL, and so does one-shot inside a
       ``torch.compile``'d forward. Both are CUDA-graph capturable. Reduction order
       differs from NCCL's, so bf16 results can differ at the last bit. Falls back
       to NCCL, with a warning, where the chosen path cannot be set up on every
       rank of the group.
   * - ``tp_allreduce_max_kb``
     - *(optional)* Largest message, in KiB, the non-NCCL path takes;
       larger ones go to NCCL. It is also the size of the buffer each group
       rendezvouses. Default 512.
   * - ``tp_async_sched``
     - *(optional)* Async scheduling for the parallel nodes: ``true``
       (default), ``false`` or a list of node names (see ``MSTAR_TP_ASYNC_SCHED``, which
       overrides it).
   * - ``preprocess_workers``
     - *(optional)* Requests the data worker prepares at once, for a model that
       declares ``PREPROCESS_PARALLEL``. Default: as many as fit the CPUs left
       beside the API server's intra-op threads (``preprocess_torch_threads``),
       at most 8; ``1`` prepares inline. It must be a positive integer, for any
       model: the server refuses to start on another value. See :doc:`adding_models`.
   * - ``knobs``
     - *(optional)* Engine knobs for this deployment, by name: ``device_loopback``,
       ``sampler_ingraph_scatter``, ``sampler_slots``, ``ingraph_decode_rope``,
       ``kv_chain_lazy_steps``, ``kv_pinned_indptrs``,
       ``gc_gen0_threshold``, ``pre_plan``, ``step_threads``, ``step_thread_core``, ``idle_hold``,
       ``compile_deterministic`` and ``resident_planning`` (``true``/``false`` or an integer;
       ``step_threads`` takes ``threaded``, the default, or ``serial``, ``step_thread_core`` takes ``auto``, the default, ``off``, ``always``, ``siblings`` or a CPU number,
       ``idle_hold`` ``off``, the default, or ``qos``, see :ref:`host-idle`, and ``resident_planning``
       ``auto``, the default, or ``off``). ``compile_deterministic`` reaches
       Qwen3.5's text walks and no other model (see :doc:`models`). Each one's environment variable
       (``MSTAR_DEVICE_LOOPBACK`` and so on; see
       :doc:`environment_variables`) overrides it when set, and an unknown name
       fails at startup. For example ``knobs: {kv_chain_lazy_steps: 4,
       kv_pinned_indptrs: true}``, or ``knobs: {pre_plan: false}``
       (``whisper_large_v3_turbo.yaml``).

Node names are model-specific — they are the node names appearing in the model's graph
walks (e.g. BAGEL's ``vit_encoder`` / ``vae_encoder`` / ``LLM``, Orpheus's ``LLM`` /
``snac_decoder``).

**Resource overrides.** A model declares the KV caches, attention backends, positions and
samplers that its nodes need. Each declaration has a ``resource_key``. A deployment tunes
them by that name:

.. code-block:: yaml

   resources:
     kv_cache:
       max_num_pages: 1024      # also: page_size, max_seq_len, cpu_offload_pages,
                                # prefix_cache, prefix_cache_salt, prefix_cache_tp,
                                # context_parallel, dtype
     talker_attn:
       flashinfer_backend: fa2  # also: backend (flashinfer / dense), decode_tensor_cores, decode_fmha,
                                # dtype
     vit_attn:                  # a cacheless (ragged) attention resource
       max_segments_per_request: 2  # also: max_segments_per_step, max_tokens_per_request,
                                    # flashinfer_backend, dtype
     seq_shard:                 # a node's sequence shard (SP ranks)
       min_tokens: 2048         # steps below this run copied on every SP rank; also: exchange
     linear_attn:               # a recurrent layer's resource (GDN, Mamba-2)
       backend: flashinfer
     sampler:
       greedy_capture: false    # also: enable_logprobs, enable_processed_logprobs

Use one block per resource. A model with two caches, such as Whisper's decoder cache and
its encoder context, can therefore size each one separately. If a block names a resource
that the model does not declare, or sets a key that the resource does not accept, loading
fails. A misspelled setting is never silently ignored. A top-level ``kv_cache:`` block is
no longer read. It raises an error with a message describing the migration.

``backend: sdpa`` on the resource of a declared read within a step runs each read on it
through torch's SDPA, as a DiT's reference pipeline does, and builds no resource, so its block
takes no other key. A read whose queries come packed can't run on SDPA, and loading refuses it.

``greedy_capture: false`` on a sampler stops all-greedy steps from taking each row's
argmax, and the engine from capturing a twin of each batched bucket for them. A sampler
whose vocabulary is past 4096 has them by default (see ``SamplerSpec`` in
:doc:`adding_models`), so a deployment that never samples greedily can save their capture
memory and time this way.

``dtype`` (for example ``dtype: bfloat16``) sets one resource's storage dtype: a float
of 16 bits or more. fp8 and fp4 are refused, since a quantized cache needs scales, not a
cast. A paged KV cache in float32 is a load error too: the attention backends that read
paged caches take float16 and bfloat16 only. Paged and ring KV caches,
attention, cross-attention and ragged attention accept it. Without it, a resource takes
the dtype its model declared for it, and otherwise the dtype of the nodes that use it. An
attention resource takes its KV cache's dtype before its nodes'. Without autocast, a node's
dtype is its param dtype; under autocast, the autocast dtype. A resource whose nodes keep
their build dtypes without autocast, or compute in different dtypes, and that declares no
dtype fails at load. The full resolution order is in :doc:`adding_models`.

**Node precision.** Each node runs under the precision policy its model declares: the
dtype its params are cast to, the modules kept fp32, and whether its forward runs under
autocast. A ``nodes:`` block tightens it for one deployment:

.. code-block:: yaml

   nodes:
     LLM:
       precision:
         param_dtype: float32     # also: fp32_modules: [...], autocast: false

YAML can turn autocast off but not on, add fp32 modules but not remove the model's, and
cannot give a param dtype to a node pinned to its build dtype. A block that widens a
tensor the model allocates narrower fails at load, since its weights would load already
rounded. That includes ``param_dtype: float32``, or an added fp32 module, for a node
whose model builds it in bfloat16 whatever the policy says.
The old model-wide ``autocast_dtype:`` key raises an error at load. See :doc:`adding_models`.

``prefix_cache: false`` turns cross-request prefix reuse off for that cache, and
``prefix_cache_salt`` keeps two otherwise identical deployments off each other's
cached pages. A single request opts out by sending ``prefix_cache=False``, which
travels with its other ``model_kwargs``. Above one rank the cache stays off unless
``prefix_cache_tp: true`` is set as well: rank 0 then decides each hit and the other
ranks adopt it. ``prefix_cache_tp`` can't be combined with ``cpu_offload_pages``, and the
cache's nodes must run on one TP group, with no replicas and no walks placed on other
ranks. Loading fails otherwise. A cache that keeps
a sliding window (``AttentionConfig.sliding_window``) has no prefix cache yet: its
``prefix_cache`` goes off (logged at info), and a serving config that sets
``prefix_cache: true`` on it is refused.

A node on ``sp_size`` above 1 shares each step over its SP ranks along two axes. A model that
declares a sequence shard (a ``SeqShard``: Qwen3.5's LLM, Qwen3-Omni's Thinker, the DiTs of
Cosmos3, LTX-2.5, Wan2.2 and MiniMax-H3, and MiniMax-H3's video decoder) splits a step's
tokens over them; its ``min_tokens`` runs smaller steps copied on every
rank instead (default 0: every step that can split does). A captured step decides from its
bucket's size, not its prompt's. A node with a resource whose split steps run eagerly only (a
ring, ``kv_gather``, a recurrent layer such as Qwen3.5's) never splits a captured step: the
shard sets its own floor at load, for each walk it splits, one past that walk's largest captured
bucket (from the node's capture configs, so the same on every rank). A step that fits a bucket
runs copied in its graph, and a bigger one runs eagerly and splits; ``min_tokens`` only raises that
floor, as a measured crossover does (Qwen3-Omni's Thinker, whose all_gather split replays in a graph).
Separately, ``context_parallel: true`` stores a paged pool's K/V by position rather than by
head: each request's positions split over the ranks that would otherwise hold the same KV
heads, the TP ranks that share a KV head or the node's SP ranks, which is how a model whose
attention takes no split steps runs on ``sp_size`` above 1. Raise ``max_num_pages`` by that
factor to turn the freed memory into context. A node on SP ranks needs at least one of the two.

The sequence shard's ``exchange`` picks how a split step reaches the node's paged attentions,
from where their KV is stored. ``auto`` (the default; Qwen3-Omni's Thinker and Qwen3.5 default to ``none``) splits by Ulysses over KV stored by head,
and over KV stored by position runs the node's steps copied (KV capacity alone). Over KV stored by
position, ``all_gather`` splits them, and ``ring`` also bounds the attention phase's memory to
this rank's tokens and runs eager only. ``ulysses`` (by head) states the default, and ``none``
never splits. What every SP rank stores whole takes its own exchange wherever the node splits:
a sliding-window attention over KV stored by position (whose window layers stay whole on each
rank, so its decode needs no collective; CPU-tested only) gathers the
step's keys (``kv_gather``); a recurrent layer's resource (``linear_attn``) takes ``ulysses`` where each TP rank's
heads split ``sp_size`` ways, and ``state_passing`` where they don't (CPU-tested only, as
Mamba-2's split is), picked from the model's head counts. A value the node's
storage can't take fails at load, at any SP size, and so does ``ring`` over an attention backend
other than ``flashinfer`` (when the engine builds it); ``ring`` beside a ``kv_gather`` attention or
a recurrent layer fails at load on SP ranks:

.. code-block:: yaml

   resources:
     kv_cache:
       context_parallel: true   # store K/V by position over the SP ranks
     seq_shard:
       min_tokens: 8192
       exchange: all_gather     # auto / none / ulysses (by head) / all_gather / ring (by position)

Ragged (cacheless) attentions run Ulysses over the labels the shard lists, whatever ``exchange`` says;
a shard that never splits (``none``, or ``auto`` over KV stored by position) stops them splitting too.

A step's peak memory is its residents plus the larger of its attention and its MLP or MoE phase,
so ring lowers it only where attention is the larger, which comes with more SP ranks (about four
for Qwen3-Omni's Thinker, estimated from its geometry; the measured peaks are in
:doc:`adding_models`). Chunked prefill stays off on SP ranks.
**Sequence and context parallelism** in :doc:`adding_models` covers what each combination does,
how to pick, and what is refused.

A request waits at the head of its pool's queue until its reservation fits beside the
reservations already admitted. A request behind it starts first when its own pages fit, output
included, less the cached part of its prompt that running requests keep from eviction and, on a
node with recurrent state, that a snapshot can restore. While the head waits, no request behind it starts in the pages such a request
frees. A cache hit on a page only the prefix index holds counts as a page the request takes. A request that can't fit in its
pool at its full output length gets a 400 if it asked for that length, and otherwise has the
model's default length cut until it fits. A request that can be rebuilt reserves only its
prompt, so a decode step can find no page outside the reservations. The worker then takes pages
from the newest requests, those that arrived after the request that ran short, until they cover
its shortage. Each moves to the host when the host pool (``cpu_offload_pages``) can hold all of
its pages, and is otherwise dropped if it can be rebuilt from its token ids. The request that
ran short gets the pages freed, up to its shortage. When the newer requests can't cover it, it
moves to the host if the host pool can hold all of its pages, and otherwise waits holding its
pages. A request on the host, a dropped one and one waiting for pages wait outside the queue, so a
new prompt that fits still starts, unless one of them is the oldest request in its pool, which no
newer prompt passes unless its room is already allotted. They are tried oldest first, before the queue. The oldest refused request that moves can let
in moves newer requests that wait holding pages, to the host or by a drop as above, and the pages they free are set aside for
it. A request on the host returns once its pages and one more page fit, or every page its
grant needed when it moved itself, and its pages are then copied back. A dropped request returns
once its prompt, or its history and one more page if that is larger, fits, counting no prompt page
another request holds, then recomputes its KV in prefill chunks cut by its walk's chunk budget, and isn't dropped again until it writes a token past
that. A request that streams an output in
``unpausable_outputs`` reserves its whole footprint in every pool, with every cache hit counted,
and is never dropped or moved to the host. Voice requests then queue when the pool is short and
are never preempted mid-stream. A request with images, video or audio can be dropped at one rank
when its node's rebuild policy names the walks its prompt runs in: the worker keeps a host copy of
what each prefill step read, the encoder's output included, and rebuilds the request by running
those steps again in order: a Qwen3.5 chat with images or a video, a Bagel image chat, a
Qwen3-Omni request with audio or images in and text out, or a Higgs Audio transcription. A Qwen3-Omni
request with video in and text out and a Bagel think-mode edit with no guidance key only part of their
prompt, which a rebuild can't key again, so they are rebuilt only with the prefix cache off for the
request or the server. A request no drop can free, because it holds KV made from another node's outputs or from
media it keeps no copies of, or a node that keeps no token ids writes its KV, moves only to the host: when
it is admitted the host pool sets room aside for its prompt, and it reserves only its prompt. The room
grows with each page the request takes after that, so its move always fits. Bagel generations, which
write a label per guidance, and requests with media above one rank are such requests. When the host
pool has no room for it at admission, or later once the device has room for the rest of its
footprint, the request reserves its whole footprint in that pool, as a voice request does, and the
host pool logs it. While the device has no room for that either, nothing is logged: newer requests
move for it as for any request that runs short, and otherwise it moves to the host, into the room
set aside for it, and returns once its whole footprint fits. So ``cpu_offload_pages`` also sets how
many pages such requests can hold with only their prompt reserved.

Above one rank, rank 0 makes each of these decisions, and the other ranks apply them before the
step that follows, so every rank admits each step from the same reservations. On a node with a
second paged KV cache, such as Whisper's decoder, a decode step that finds no page and nothing to
offload holds its requests until they time out. Elsewhere, a request that runs short, when moving
or dropping the newer requests wouldn't cover it and the host pool can't hold it, waits holding its
pages until its shortage fits. Several such requests can wait on each
other. ``max_concurrent_requests`` prevents both. It caps how many requests run at once, and the
pool's pages divided by the pages one request needs, prompt and output together, is a safe value.
``cpu_offload_pages`` lets a full pool move a request to the host instead of dropping it. An
offload frees only the device pages no other running request reads, though, so a request that
shares most of its prompt frees little. Offload helps a pool that runs short now and then. It
doesn't replace the cap. With a host pool and the prefix cache on, a cached page is copied to the
host once no request holds it, and a later request whose prefix the device evicted copies it back
from there. So the host pool should hold more pages than the device's prefix cache.

**Chunked prefill budgets.** A walk that supports chunked prefill runs at most its token
budget per step, and a longer prompt is split across steps. Each model sets its own
budgets:

.. list-table::
   :header-rows: 1

   * - Model
     - Node
     - Chunked walks
     - Default budget
   * - Qwen3.5
     - ``LLM``
     - ``prefill_text`` (in ``mixed``)
     - 2048
   * - Qwen3-Omni
     - ``Thinker``
     - ``prefill_text``, ``prefill_audio``, ``prefill_vision`` (in ``thinker_mixed``)
     - 1024
   * - BAGEL
     - ``LLM``
     - ``prefill_text`` (in ``mixed_text``)
     - 1024
   * - Orpheus
     - ``LLM``
     - ``prefill`` (in ``mixed``)
     - 512

A deployment can override them per node, either with one budget for every walk
the model budgets or with a budget per walk; null turns a walk's chunking off. A prompt
that is cut runs at least ``min_chunk_tokens`` tokens a step (default 128), or the whole
budget if that is smaller. When less than that is left of a step's budget, the prompt waits
for the next step rather than running the step over its budget. Under ``fifo`` the first
prompt in line, started or not, keeps that much of each step from the other prompts, so a
stream of short ones cannot hold it off.

A node whose resources keep state only on a grid of tokens counted from where a chunk starts
(``Resource.chunk_alignment``) cuts its prompts to whole multiples of that grid, so each
chunk starts on it. Qwen3.5 with its prefix cache on cuts whole KV pages (128 tokens by
default), since its GDN snapshots sit on page boundaries. There ``min_chunk_tokens`` rounds
up to a page, a budget under a page fails loading, and one under three pages logs a warning:
a step can then leave up to a page, less one token, of its budget unused.

Most chunked walks run inside a combined walk, which batches a node's prompts and its
decode rows into one step: ``mixed`` for Qwen3.5's and Orpheus's LLM, ``mixed_text`` for
BAGEL's, ``thinker_mixed`` for Qwen3-Omni's Thinker. Such a step runs under the combined
walk's budget, so that is the one to set, by naming the node or the combined walk:

.. code-block:: yaml

   max_batch_tokens:
     LLM: 512                    # every budgeted walk of LLM, its combined walk's too
     Thinker:
       thinker_mixed: 1024       # the budget of a Thinker step

A walk inside a combined walk takes a budget of its own only on a node listed in
``can_override_mixed_max_tokens``. There the walk's budget, its own or the model's, caps
that walk's rows within each step, under the step's budget, and null keeps its prompts
whole:

.. code-block:: yaml

   can_override_mixed_max_tokens: {Thinker: true}
   max_batch_tokens:
     Thinker:
       prefill_vision: 512       # vision rows take at most 512 of a step's tokens
       prefill_audio: null       # audio prompts run whole

Loading fails if a node is not in any node group, if a walk is one the model never runs, if
the model sets no budget for that walk, or if the walk is inside a combined walk and its
node does not set ``can_override_mixed_max_tokens``: there the budget would do nothing.

Under tensor parallelism the leader rank cuts the chunks and the other ranks run the same
ones. Chunked prefill is not supported under sequence parallelism yet: a node with an SP
degree above one runs its prefills whole, whatever the model and these budgets say, and
logs a warning at load.

**Data-parallel routing.** A node group whose ``ranks`` hold several lockstep instances
(``cfg_size * sp_size * tp_size`` ranks each, or one rank) runs each request on one of them, its
replica. The conductor picks it per request, at ingest, as the replica with the lowest
cost: ``routing_weights.load`` times the live requests on the replica (counted per set of
groups that pick together, for each request with a partition on them that is not done at
ingest), plus the price of what the conductor predicts about the request there. Ties go
to the replica picked longest ago, so requests that never overlap still take turns. Every
term is in request-equivalents. Groups whose replicas sit on the same ranks, replica for
replica, take one pick together.

Today the one prediction is the KV prefix cache's, on the replicas that run any walk a
KV label keys the cache on (``kv_labels``): ``routing_weights.prefix``
times minus the share of the request's prompt positions (every label's, keyed or not)
the replica's caches are predicted to hold, all the caches on the replica together. At
the default weights a prompt held whole is worth up to 8 live requests: a request
follows its prefix to a busier replica, and a hot prefix spreads once its replica runs
about 8 times its hit share more requests than another. The term is a share rather than
a token count so that one weight fits models whose prefill and decode costs differ.

The prediction runs the worker's own prefix index and page ownership (``PrefixIndex``,
``PageArena``) per replica, with no storage, and takes a request's steps at dispatch: its
lease of the matched pages, its own pages, evicting on a shortfall, the index entries of
its whole pages, and the page of an image or other item that ends inside one, cached up
to the item's end. Its end releases its pages; a request that ends before a pass of it
comes back (aborted while queued, say) also takes back the entries only it made. Workers send
nothing for it, so it does not see admit timing, decode growth, preemption or a reply's
tokens, and it is approximate: a wrong prediction makes a request slower, never wrong.
With no cache that opens (one replica, ``prefix_cache: false``, no walk that keys it,
replicas above one rank, where the cache stays off: ``prefix_cache_tp`` on a pool with
replicas fails at startup, or a keyed node whose recurrent state pool keeps no snapshots,
``prefix_slots: 0``) the pick is the replica with the fewest live requests.

**Single GPU.** Everything on rank 0:

.. code-block:: yaml

   model: "bagel"
   max_seq_len: 32768
   node_groups:
     - {node_names: [vit_encoder], ranks: [0]}
     - {node_names: [vae_encoder, vae_decoder], ranks: [0]}
     - {node_names: [LLM], ranks: [0]}

**Several workers on one GPU.** A worker is one process per rank, and by default rank
``n`` runs on device ``n``. ``rank_devices`` maps ranks onto devices explicitly, so two
node groups can run as separate workers on the same GPU: a heavy autoregressive node then
never waits for a light node's steps on its worker loop (a TTS talker and its codec):

.. code-block:: yaml

   node_groups:
     - {node_names: [Talker], ranks: [0]}
     - {node_names: [Codec], ranks: [1]}
   rank_devices: {1: 0}

At start-up a worker sizes every CUDA-graph bucket of its nodes with a capture it throws
away, then captures the cheapest buckets across all of them while its largest eager step
still fits beside them; a bucket left out runs eagerly. Workers sharing a GPU see each
other's memory only as used, so the first to capture can take the other's room. Set
``gpu_memory_fraction`` (``0.45`` for two workers, say) to bound what each plans for. It
counts PyTorch allocations, not the CUDA context or NCCL buffers, so leave room for those.

Workers that share a GPU time-slice it by default: one process's kernels wait for the
other's. ``mps: true`` makes the conductor start a CUDA MPS control daemon of its own
before it spawns the workers, run every worker as its client so their kernels overlap,
and quit the daemon at shutdown. The daemon uses a private pipe directory, so other
processes on the GPU are unaffected. ``nvidia-cuda-mps-control`` (part of the NVIDIA
driver) must be on ``PATH``. The ``*_split.yaml`` configs for Whisper, Qwen3-ASR, the three
Chatterbox models, OmniVoice and CosyVoice3 set it, and so do ``qwen3tts_split.yaml`` (the 0.6B) and ``qwen3tts_base_split.yaml``.

**A light node beside a heavy one, on one worker.** ``side_stream: true`` on a node
group runs that node's steps on a lane of their own instead of the worker's main chain:
they take no turn on it, run on a second CUDA stream beside its steps, and whatever
comes ready meanwhile batches into the next one. It applies to the walks the node's
submodule declares in ``side_stream_walks`` (Qwen3-TTS's ``Codec`` declares
``codec_chunk``, but no config sets the field while it holds its ``codec_state`` pool), and keeps both nodes on one
worker and one CUDA context, unlike a split with MPS. Startup fails with a
``ValueError`` naming the field where the lane can't apply: a TP, SP or CFG node, a node
alone on its worker, a device without streams, a node that also runs walks on the
chain or holds resources, or a side walk that isn't the node's alone, is part of a
combined walk, or has output spans or a stop check. Without the field the node runs on
the chain:

.. code-block:: yaml

   node_groups:
     - {node_names: [Talker], ranks: [0], graph_walks: [talker_prefill, talker_decode]}
     - {node_names: [Codec], ranks: [0], graph_walks: [codec_chunk], side_stream: true}

**Disaggregation.** The same node can live on different GPUs *per graph walk* — e.g.
prefill, decode, and image generation on three GPUs:

.. code-block:: yaml

   node_groups:
     - {node_names: [LLM], ranks: [0], graph_walks: [prefill_text, prefill_vit, prefill_vae]}
     - {node_names: [LLM], ranks: [1], graph_walks: [decode]}
     - {node_names: [LLM], ranks: [2], graph_walks: [image_gen, image_gen_head, image_gen_guided2, image_gen_guided3]}

Because placement is config-only, the *same* model code runs single-GPU or fully
disaggregated. ``configs/`` ships several layouts per model (``*_single_gpu``,
``*_colocated``, ``*_pd_disaggregated``, ``*_cfg_parallel``, …).

**Tensor parallelism.** Shard a node across GPUs with ``tp_size`` and that many ``ranks``:

.. code-block:: yaml

   model: "orpheus"
   max_seq_len: 131072
   node_groups:
     - {node_names: [LLM], ranks: [0, 1], tp_size: 2, graph_walks: [prefill, decode]}
     - {node_names: [snac_decoder], ranks: [0], graph_walks: [snac_chunk]}

A node must be declared TP-enabled by the model to be eligible for ``tp_size > 1``; the
weight loaders then shard parameters automatically, with no model-code changes. See
:ref:`Tensor parallelism <tensor-parallelism>` in the model guide for the model-side
details.

**Sequence and guidance parallelism.** ``sp_size`` splits a node's token sequence over
that many ranks (Ulysses: an all-to-all around attention), and ``cfg_size`` splits its
classifier-free-guidance branches, each rank running its share of them and the noise
predictions gathered every step. ``sp_size`` needs the node to declare a sequence shard
(``SeqShardSpec``) or place its KV positions over the SP ranks, ``cfg_size`` needs the model to
declare the node CFG-enabled, and ``cfg_size`` must divide the node's guidance branches (two for
Wan2.2).
The axes compose: a group's ``ranks`` form lockstep instances of
``cfg_size * sp_size * tp_size`` ranks, laid out ``[cfg][sp][tp]`` (TP on adjacent ranks),
each instance's ranks listed in ascending order, and the conductor routes each request to
one whole instance:

.. code-block:: yaml

   model: "wan22"
   max_seq_len: 512
   node_groups:
     - {node_names: [text_encoder, vae_encoder, vae_decoder], ranks: [0]}
     # one guidance branch per pair of ranks, each branch's tokens split over its pair
     - {node_names: [dit], ranks: [0, 1, 2, 3], cfg_size: 2, sp_size: 2}

Several lockstep-parallel nodes can share GPUs when, on each worker, they are in the same
groups on every axis, each declared parallel on those axes by the model. The ranks then run
every node's steps in one order. The conductor refuses lockstep nodes on one worker in
different groups, and two lockstep nodes on one worker that share a paged KV cache:
rank 0 replicates the page moves it makes on a pool (host offloads and reloads, for example)
per node, riding on one node's next step, so two nodes on one pool could admit out of step on
a follower. Until rank 0 journals a shared pool's moves in one stream, place such nodes on
different workers.

**Expert parallelism.** By default a TP group shards every MoE expert along its
intermediate dimension. An ``ep_config`` block on the node group instead gives each rank
whole experts. Attention and dense MLPs stay TP-sharded:

.. code-block:: yaml

   model: "qwen3_omni"
   max_seq_len: 32768
   node_groups:
     - node_names: [Thinker]
       ranks: [0, 1]
       tp_size: 2
       ep_config:
         parallel: ep          # each rank holds 64 of the 128 experts at full width
     - {node_names: [audio_encoder, vision_encoder], ranks: [0]}
     - {node_names: [Talker], ranks: [2]}
     - {node_names: [Code2Wav], ranks: [2]}

.. list-table::
   :header-rows: 1

   * - ``ep_config`` key
     - Meaning
   * - ``parallel``
     - ``tp`` (default) or ``ep``.
   * - ``ep_group``
     - The ranks EP spans. Only ``tp``, the group's TP ranks, exists today.
   * - ``debug_check_routing``
     - Device-assert that every rank routes each token to the same experts. Costs one
       all-gather per MoE layer; off by default. Needs ``parallel: ep``.
   * - ``log_expert_load_every``
     - Every N steps, log the per-rank and per-layer expert load. 0 (default) is off.
       Needs ``parallel: ep``.
   * - ``mask_padding``
     - Skip CUDA-graph padding rows in the routed experts, TP or EP. Off by default;
       it gave no throughput gain on Qwen3-Omni at 8 GPUs.

The number of experts must divide evenly by the group size. A node must be declared
EP-enabled by the model; an ``ep_config`` on any other node, an unknown key, or two
per-walk groups giving one node different ``ep_config`` blocks fails at start-up. See
``configs/qwen3omni_thinker_ep2.yaml``.

model_kwargs
------------

``model_kwargs`` are model parameters fixed at server start (not per request) — they are
baked into the model's config dataclass and into CUDA-graph captures. For example, the
Pi0.5 DROID deployment (``configs/pi05_droid.yaml``) loads the DROID fine-tune (whose
``config.json`` sets the 15-step action horizon), fixes the camera count, and carries the
DROID robot's normalization stats:

.. code-block:: yaml

   model: "pi05"
   max_seq_len: 2048
   model_kwargs:
     model_path_hf: "lerobot/pi05_droid"
     num_cameras: 2
     norm_stats:  # openpi's DROID quantiles, 8 dims each
       state: {q01: [...], q99: [...]}
       actions: {q01: [...], q99: [...]}
   node_groups:
     - {node_names: [vit_encoder], ranks: [0]}
     - {node_names: [LLM], ranks: [0]}

With ``norm_stats`` set, Pi0.5 takes the raw robot state in ``robot_state`` and returns
actions in robot units, as openpi's policy server does. ``norm_stats`` can also be the path
of an openpi ``norm_stats.json``. Without it, ``robot_state`` must already be normalized to
[-1, 1]. Either way it is a list of 1 to ``state_dim`` finite numbers (the checkpoint's
``max_state_dim``, 32 when it sets none); anything else is a 400.

Per-request knobs (``temperature``, ``voice``, ``max_output_tokens``, …) are sent by the
client instead — see :doc:`clients`, and :ref:`generation-parameters` for what each
sampling knob means.
Give each request its own ``seed`` for independent
samples. A seed fixes a request's tokens whatever it is batched with only where M\* draws
with one kernel that reads each row's own seed: on CUDA, a sampler whose vocabulary is at
most 4,096 tokens (the talker and code-predictor samplers of Qwen3-TTS and Qwen3-Omni),
with none of ``min_p``, the windowed penalty, ``min_tokens``, ``top_p_first`` or processed
log-probs enabled on its node, on eager and captured steps alike. Every other sampler (every
text LLM, and Fish S2 Pro's 4,097-token semantic head) draws through FlashInfer, which
reads the first row's seed for the whole batch and folds each row's batch position into
its random stream, so there the same seed and settings sample the same tokens only in the
same batch, such as a request sent alone.

Restarts and the compile cache
------------------------------

On a first start Inductor compiles every capture bucket (tuning it at ``-O1`` and
``-O2``), and FlashInfer JIT-builds its kernels. Both cache the results, and a
start that finds them skips that work. Qwen3.5-0.8B on an H200 took 320 s to start with an
empty cache at the default ``-O1`` (1,294 s at ``-O2``); a warm start skips Inductor's
compile and tuning. torch's default cache in ``/tmp`` already survives a process restart on
the same host; M*'s default keeps it across a new container or a reboot that clears ``/tmp``.

To keep it, persist these (all under ``~/.cache`` by default):

- ``$XDG_CACHE_HOME/mstar/torchinductor``: Inductor's compiled graphs and autotune picks
  (``TORCHINDUCTOR_CACHE_DIR``), and in its ``triton`` subdirectory Triton's compiled kernels,
  Inductor's and others' alike (``TRITON_CACHE_DIR``)
- ``~/.cache/flashinfer``: FlashInfer's JIT builds (it follows ``FLASHINFER_WORKSPACE_BASE``,
  default home, not ``$XDG_CACHE_HOME``)
- ``$HF_HOME``: the weights (``$XDG_CACHE_HOME/huggingface`` by default)

``$XDG_CACHE_HOME`` defaults to ``~/.cache``. M* sets both variables unless you export them,
and ``TRITON_CACHE_DIR`` follows an exported ``TORCHINDUCTOR_CACHE_DIR``.

In a container, mount these from a volume rather than only ``~/.cache/huggingface``.
Inductor keys compiled graphs and ``-O1``'s picks on the torch build. On CUDA and ROCm,
compiled graphs (and ``-O2``'s GEMM timings) also key on the Triton build, the device (its
name on CUDA, its gfx arch on ROCm) and the CUDA or HIP version; on XPU, on none of those.
``-O1``'s picks key on the kernel source, which names the compute capability and SM count but
not the GPU model, so give each GPU model (or each ROCm card sharing an arch) its own cache
if one home serves several. Neither key covers the ``ptxas`` that built a kernel or the driver: after changing
either, delete the cache or set torch's ``TORCH_COMPILE_CACHE_KEY_TAG`` to a new value.

The default trades torch's node-local ``/tmp`` for home. Nothing prunes the cache, and every
upgrade, ``-O`` level and changed graph adds to it; it is safe to delete, which costs only the
next start's compile. On a quota-limited or network-mounted home (NFS), or a volume that
concurrent jobs on several hosts share, export ``TORCHINDUCTOR_CACHE_DIR`` to a node-local
path and copy a warm cache in at job start.

.. _host-idle:

Host idle states
----------------

A decode step hands work between a worker's main, GPU and plan threads several
times, and every step's tokens go from the API server's message thread to the
frontend. On a host whose idle cores drop into deep C-states each handoff to a
sleeping core waits for it to wake, and a core that sleeps between handoffs stays
at a low clock under the ``powersave`` governor, so a small model's step is mostly
host time spent waking CPUs. Two knobs deal with it:

- ``step_thread_core`` pins those threads. ``always`` gives each worker three cores,
  one hardware thread of each, and the API server a core of its own. ``siblings``
  puts a worker's three threads on one core's hardware threads (two cores of an L2
  cluster where there is no SMT), which keeps that core awake. ``auto`` pins nothing
  and logs one line saying why for this host, since neither layout has beaten no pin
  on every host it was measured on (table below). ``off`` never pins, a number names
  the first worker's core. Under a job's mask too small for every GPU the container
  can open (8 cores on a node of four GPUs), ``always`` and ``siblings`` size by the
  GPUs the server was given, and a lock per core keeps servers that share ``/tmp``
  on different cores.
- ``idle_hold: qos`` asks the kernel to keep every CPU out of deep idle states
  through ``/dev/cpu_dma_latency`` for the server's life. It needs a device most
  containers hide, and it logs what it got.

Qwen3.5-0.8B tok/s at c=1 / 8, ``benchmark.runner`` at ``-O2``, the server ``taskset``
to 8 cores (with their siblings where the CPU has SMT), medians over server sessions:

.. list-table::
   :header-rows: 1

   * - Host
     - no pin
     - ``always`` (three cores)
     - ``siblings``
     - every core held out of idle
   * - 2x B300, Xeon 6767P (SMT, an L2 per core, C6 170 µs)
     - 548 / 3939
     - 526 / 3851
     - 808 / 5670
     - c=1: no pin 906, three cores 935, ``siblings`` 753
   * - 2x B300, Xeon 6740E (no SMT, four cores to an L2 cluster, C6S 270 µs)
     - 371 / 2688
     - not measured
     - 527 / 3635 (two cores of a cluster)
     - 636 / 4251, no pin
   * - H100 VM without deep idle states (a handoff 22 µs)
     - 529 (c=1) / 6520 (c=16)
     - not measured
     - 419 / 5526 (an earlier ``auto``, the same layout)
     - not measured
   * - H200, 2-socket AMD EPYC (C2 800 µs), 16-CPU mask
     - 634 / 3617
     - not measured
     - 506 / 3103 (an earlier ``auto``, the same layout)
     - not measured

The last column is a ``SCHED_IDLE`` spinner on each server CPU, a stand-in for
``idle_hold: qos`` where the device is hidden: the hold itself has not been measured.
With the cores held awake, ``siblings`` loses to no pin and three separate cores are
level with it, so ``auto`` names the hold first when it is set.

Pinning has other costs. ``siblings`` on the 6740E raised 0.8B's time to first token
at high concurrency (c=64 67 → 86 ms) while raising its throughput, and FLUX.2 klein
at c=1 lost about 12% there (c=8 level). A low-duty model with eager host work can
leave it ``off``.

Details are in :doc:`environment_variables` under ``MSTAR_STEP_THREAD_CORE``.

.. _tensor-transport:

Tensor transport
----------------

Workers route tensors directly to one another using one of three transports, selected with
``--tensor-comm-protocol``:

- ``SHM`` — shared memory; the safe default for single-node deployments.
- ``TCP`` — works anywhere; used for some multi-node setups.
- ``RDMA`` — lowest latency for multi-GPU / multi-node, via the Mooncake transfer engine
  (requires RDMA-capable networking).

``TCP`` and ``RDMA`` run Mooncake's transfer engine, which does not authenticate its peers.
Each worker's engine picks its handshake and data ports at startup, so restrict by host: only
the deployment's own hosts should reach the workers. The model extras require
``mooncake-transfer-engine`` 0.3.13.post1
or newer: earlier than 0.3.12.post1, any host that reaches the TCP data port can read or
write the worker's memory (CVE-2026-103764), and a worker warns at startup if it finds such a
version. Two denial-of-service issues on the handshake port (CVE-2026-103760 and
CVE-2026-103761) are still open in 0.3.13.post1.

.. _request-profiling:

Request profiling
-----------------

Pass ``--log-stats`` (to either ``mstar serve`` or ``mstar-serve``) to print a per-request
profile when each request finishes. Add ``--log-stats-file <path>`` to append the profiles
to a file instead of stdout (it implies ``--log-stats``):

.. code-block:: bash

   mstar serve bagel --log-stats
   mstar-serve --config configs/orpheus_colocated.yaml --log-stats-file stats.txt

The report has four sections (any that has no data is omitted):

.. code-block:: text

   ============================================================
    Request profile: 3f9c1e2a-…
   ============================================================
    Inputs:
      text         x1           72 B
      image        x1        1.1 MiB
    Outputs:
      image        x1        1.1 MiB
   ------------------------------------------------------------
    Timeline:
      recv → preprocess done                       62.6 ms
      preprocess done → conductor ingest            2.3 ms
      conductor ingest → first chunk              133.7 ms
      first chunk → last chunk                    683.3 ms
      last chunk → conductor done                   1.5 ms
      conductor done → finish                       3.1 ms
      total                                       886.5 ms
   ------------------------------------------------------------
    Graph timings (CPU, ms) — total over request (avg per exec):
                                    all                 fwd                 pre               post*
      LLM
        decode     n=588      3277.9 (   5.57)    2858.0 (   4.86)     243.0 (   0.41)     176.9 (   0.30)
        prefill    n=1          8.78 (   8.78)      4.24 (   4.24)      3.47 (   3.47)      1.06 (   1.06)
      * post overlaps the next step / another in-flight batch under
        speculative scheduling, so it is not necessarily additive.
   ------------------------------------------------------------
    Tensor transfer   size / transport-time / count:
      rx (received over the wire), by source → dest:
        worker_0 → worker_1
          hidden                  106.7 MiB      78.7 ms  (x49)
      tx (registered/written for send), by source:
        worker_0
          hidden                  106.7 MiB       0.90 ms  (x49)
   ============================================================

**Inputs / Outputs** — per-modality count and byte size. Inputs are the *raw*
client-supplied bytes (uploaded file sizes on disk, UTF-8 length of the prompt), not the
much larger decoded tensors, so they line up with what was sent over the wire.

**Timeline** — wall-clock stage boundaries for the request as it flows
``api server → conductor → workers → api server``. Stages are ordered by their actual
timestamp, so a stage is never negative even when two checkpoints race (e.g. the API
server's ``last chunk`` and the conductor's ``done`` can arrive in either order). All
timestamps are ``time.perf_counter()``; they are comparable across the api-server,
conductor, and worker processes because those run on the **same host** (``perf_counter`` is
``CLOCK_MONOTONIC``, which is boot-relative and shared).
This implementation will be updated when multi-node support is added.

**Graph timings** — CPU time per ``(node, graph_walk)``, accumulated over the request.
Each cell shows the **total over the request** and, in parentheses, the **average per
execution** (``n`` is the execution count, so e.g. one entry covers all ``588`` decode
steps). The columns:

- ``all`` — the full node execution (= ``pre`` + ``fwd`` + ``post``).
- ``fwd`` — the GPU forward region. Because execution is asynchronous and *not* synced
  (a sync would serialize the pipeline), this measures the CPU launch/enqueue span of the
  whole batch, not per-request GPU time.
- ``pre`` — input preparation / preprocessing before the launch.
- ``post`` — CPU postprocess after the forward. Marked ``post*`` because under
  speculative scheduling it can overlap the next step's forward or another in-flight
  batch, so it is **not necessarily additive**.

**Tensor transfer** — bytes moved between entities via the tensor transport
(:ref:`above <tensor-transport>`). ``rx`` (received) is grouped by ``source → dest``; ``tx``
(sent) is grouped by source only — the sender registers/writes data without knowing a
priori which worker will read it (and may register data that is never sent), so there is no
per-destination breakdown. ``size`` is total bytes, the time is transport cost (the
RDMA-read or SHM file-read time on ``rx``; the registration / serialize-and-write time on
``tx``), and ``count`` is the number of tensors.

.. note::

   Per-node and transfer profiling runs with ``--log-stats`` or request tracing.
   The data worker also reports preprocess timing when metrics or tracing is enabled.

.. _serving-tracing:

Request tracing
---------------

Pass ``--otlp-traces-endpoint http://localhost:4318/v1/traces`` to either
``mstar serve`` or ``mstar-serve`` to export sampled request traces from the API
server. Install ``mstar-ai[tracing]`` first. The endpoint is the full OTLP
traces URL. The default wire format is HTTP/protobuf; set
``OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=grpc`` for gRPC. Standard OpenTelemetry
service-name, header and sampler environment variables apply. An unsupported
protocol or missing tracing extra fails before model loading.

Tracing is off by default and starts after warmups. This first API-server slice
exports a root ``request`` span and ``preprocess``, ``graph`` and ``delivery``
children when their existing timestamps are available. The current default
Rust frontend and the deprecated Python frontend both produce these API
spans. For ``/v1/chat/completions`` and ``/generate``, either frontend passes
an incoming W3C ``traceparent`` to the API server. ``/generate/ws`` uses the
handshake header as the parent for each call on that socket. A valid parent is
used for the request span; a malformed one starts a root trace. When tracing
is enabled, the workers collect
their existing per-request node timings. Each ``node.activity`` child of ``graph``
spans the first to last step in the conductor's retained timing for one node
and walk. Its execution count and CPU-measured phase sums use the same batch-wide
timing as ``--log-stats``; a missing forward-end stamp folds later work into the
forward sum. The window does not divide GPU time between requests or show gaps
between repeated steps. With several ranks, the last report for a node and walk
may replace an earlier rank's timing. Tracing turns on worker profiling for all
requests, including ones the sampler drops, so transfer accounting and periodic
arena logs also run. It does not print a per-request profile unless
``--log-stats`` is set. The timing conversion assumes the current same-host
process clocks; worker hosts outside that clock domain need a separate clock
mapping. At DEBUG log level, API submission, conductor queue, intake and
completion, and worker intake log the same ``trace_id`` with the request ID.
One worker may log intake for several partitions of that request.
``MSTAR_LOG_REQUESTS=1`` enables these request lines in all three processes
without enabling other DEBUG logs. A trace ID can appear in logs when the
sampler drops its span. Later worker step logs still use their request
IDs and are not automatically tagged. Other
routes, HTTP server spans, transfer spans and exemplars remain
in `issue #771 <https://github.com/mstar-project/mstar/issues/771>`_.

.. _serving-metrics:

Metrics
-------

Pass ``--enable-metrics`` (to either ``mstar serve`` or ``mstar-serve``) to serve
Prometheus metrics at ``GET /metrics``. It needs the ``metrics`` extra
(``pip install 'mstar-ai[metrics]'``); without it the server stops at startup with that
hint. Off by default, and ``/metrics`` answers 404 then. Like ``/health``, it needs no
API key even when one is set, the usual convention for scrape endpoints. It exposes
request counts, latencies and the model name (never prompts or outputs); if that
matters for a deployment, keep the port on an internal network.
``mstar-server`` serves the same text as the Python frontend: it asks the API server for
it over the bridge, so both frontends show the same names, and it answers ``503`` if the
bridge does not reply within two seconds, as ``/health`` does.

:doc:`metrics` documents every family in one place, with a Prometheus and Grafana setup.

Requests are counted when they leave the API server, from the first request after the
warmup requests. Every family has a ``model_name`` label (the config's ``model``);
``output_modalities`` is the request's output modalities, sorted and comma-joined
(e.g. ``audio,text``).

- ``mstar_requests_total{model_name, output_modalities, outcome}``: counter.
  ``outcome`` is ``success`` (the result went to the HTTP layer), ``error`` (the
  request failed in the engine, preprocessing or result delivery), ``abort`` (the client
  went away, or its finished result was dropped unread) or ``timeout`` (``--timeout``
  expired). Requests refused before they were submitted (a 400 for a bad form, a 409
  for a ``request_id`` in flight) are not counted here but in
  ``mstar_http_refusals_total``.
- ``mstar_requests_in_flight{model_name}``: gauge, requests the API server holds
  (submitted and not yet returned, failed or aborted).
- ``mstar_e2e_request_latency_seconds{model_name, output_modalities}``: histogram over
  successful requests, from submission (after the request body was read) to the result
  leaving the API server.
- ``mstar_time_to_first_output_seconds{model_name, output_modalities}``: histogram over
  successful requests, from submission to the first result chunk of any modality
  reaching the API server. It is measured on the server, so it does not include the
  network to the client, and a non-streaming client sees nothing until the end.
- ``mstar_http_refusals_total{model_name, route, status}``: counter, HTTP requests the
  frontend answered with a 4xx status without submitting them to the API server: ``401``
  (missing or wrong API key), ``413`` (body over ``MSTAR_MAX_BODY_MB``), ``422`` (body
  that fails validation), ``400`` (a bad form field or request), ``409`` (a
  ``request_id`` in flight), ``404`` (unknown route, or a model without the endpoint),
  ``405`` (wrong method), plus ``503`` when the Rust frontend's
  ``MSTAR_MAX_CONCURRENT_REQUESTS`` cap turns a request away. ``route`` is the route's
  path as declared (``/v1/chat/completions``), ``unmatched`` when no route matches.
  A request that was submitted and then failed counts once, as an ``error`` in
  ``mstar_requests_total``, never here. WebSocket handshakes are not counted.
  ``mstar-server`` keeps these counts and sends them with each
  ``/metrics`` request, so the API server exports them under the same name.
- ``mstar_request_queue_seconds{model_name, output_modalities}``: histogram over
  successful requests, from the conductor taking the request in to admitting it for
  dispatch. Zero unless the request queued at ``max_concurrent_requests``.

While metrics are on, the conductor sends the API server a status message every second
(nothing when they are off). These gauges show its latest one, so they can be up to a
second old:

- ``mstar_conductor_requests{model_name, state}``: requests the conductor holds.
  ``state`` is ``waiting`` (queued at ``max_concurrent_requests``, not dispatched yet),
  ``running`` (dispatched to workers, not finished) or ``draining`` (completed, aborted
  or failed, and waiting for every reader to release its outputs before the workers free
  its state; it still counts toward ``max_concurrent_requests``).
- ``mstar_component_in_flight{model_name, component}``: per graph node (the
  ``node_names`` of the config's ``node_groups``), running requests with a pass on that
  node that the conductor dispatched and has not heard back from. The conductor sees
  whole passes, so a node running a request's decode loop counts it once for the loop.
- ``mstar_routing_predicted_saving_total{model_name, term}``: counter, per term of the
  data-parallel replica cost, the saving predicted on the replica each request went to,
  in request-equivalents. For ``prefix``, each request adds the share of its prompt
  predicted cached there.
- ``mstar_conductor_status_age_seconds{model_name}``: seconds since the API server
  received the last status message, or since metrics were enabled before the first one.
  More than a few seconds means the conductor stopped reporting.

The engine workers also send the conductor their own metrics every second, which it
adds to its status message, so these can be up to two seconds old. ``component`` is the
graph node; a node with replicas on several workers shows their sum, and the ranks of a
TP, SP or CFG instance count once (the instance's first rank reports).
The histograms and counters count from the first request after the warmup requests, as
the API server's do (the gauges show the current state), so read them with ``rate()``
or ``increase()``.

- ``mstar_kv_pages_used{model_name, component, resource}``,
  ``mstar_kv_pages_total{model_name, component, resource}``: pages of each paged KV
  cache (``resource`` is its key in the model, since a node can have several, e.g.
  Whisper's decoder self and cross attention caches). Used counts every page off the
  free list, including the pages the prefix cache keeps; a cache two nodes of one
  worker share shows under each node.
- ``mstar_kv_pages_cached{model_name, component, resource}``: pages the prefix cache
  names. Some may also be in use by running requests; the cache frees the others when a
  request needs the room.
- ``mstar_rebuild_host_bytes_used{model_name, component}``,
  ``mstar_rebuild_host_bytes_total{model_name, component}``: bytes of the worker's
  rebuild host pool (``rebuild_host_mb``) that hold kept prompt ids and host copies, and the pool's size.
  A prompt the pool has no room for keeps no ids, so its request is never dropped.
- ``mstar_step_seconds{model_name, component, graph_walk}``: histogram over engine
  steps that ran a forward. A step counts from when the worker hands it to its GPU
  thread, or from the end of the previous step if that was later, to the end of its
  postprocess (outputs on the host, stop check, routing). Overlapping steps are not
  counted twice: in steady state this is the interval between step completions, and
  ``rate(..._sum)`` is the share of time the worker had a step running.
- ``mstar_batch_size{model_name, component, graph_walk}``: histogram, rows the step's
  forward ran.
- ``mstar_prefix_cache_query_tokens_total{model_name, component}``,
  ``mstar_prefix_cache_hit_tokens_total{model_name, component}``: counters, prompt
  tokens looked up in the prefix cache (once per request, its whole keyed prompt) and
  tokens found there. Only models that key their prompts for prefix reuse (BAGEL,
  Orpheus, Qwen3.5 and Qwen3-Omni's Thinker) count, and above one rank only with
  ``prefix_cache_tp`` set. Qwen3.5's hit counts the KV cache's tokens before its
  recurrent pool cuts the hit to a snapshot.
- ``mstar_component_pending_steps{model_name, component}``: gauge, requests whose next
  step on the node is ready (its inputs arrived) and not running: waiting for room in a
  step or for the worker to pick the node.

Tensor transfers between graph nodes (:ref:`tensor transport <tensor-transport>`) are
counted by the reader, once per edge read: the tensors of one graph edge that one worker
read from one producer. The workers send them with the engine metrics above, and the
API server adds the results its data worker read:

- ``mstar_transfer_bytes_total{model_name, src, dst, transport}``: counter, tensor bytes
  read over the edge.
- ``mstar_transfers_total{model_name, src, dst, transport}``: counter, tensors read over
  the edge.
- ``mstar_transfer_seconds{model_name, src, dst, transport}``: histogram, one observation
  per edge read: the reader's time to read that edge's tensors, which is the SHM file
  read and copy, the copy out of the SHM arena, or the RDMA or TCP read. A GPU reader of
  the arena only issues its host-to-device copies in that time; they finish
  asynchronously. The producer's own work (serializing, staging into the arena,
  registering memory) is not included; it is the ``tx`` time of
  :ref:`request profiling <request-profiling>`.

``src`` is the graph node that produced the tensors and ``dst`` the node that reads them.
An edge the conductor joined from several producers (one input name produced in several
walks or nodes) is one read per producing node, with its read time split between them by
bytes.
``api_server`` stands for the request's inputs (as ``src``) and its results (as ``dst``),
which the API server's data worker sends and reads. ``transport`` is the protocol:
``SHM`` (the arena on CUDA and CPU, and the tensors it spills to files; other
accelerators send every tensor as a file until the arena is measured there), ``TCP``
or ``RDMA``. A
tensor already on the reader (one it made, or one it read once
for two of its nodes) moves nothing and is not counted. With tensor parallelism every
rank counts its own read, of its slice or of the whole tensor when the edge is
replicated, so an edge two ranks read is two reads. Like the data worker, the workers
count from the first request after the warmup requests.

Where a successful request's time went, from the timestamps every request already
carries (same ``model_name`` and ``output_modalities`` labels; the conductor's
timestamps are compared with the API server's, which assumes both run on one host, as
they do today):

- ``mstar_request_preprocess_seconds``: histogram, from submission to the data worker
  handing the preprocessed request to the conductor, including its wait in the data
  worker's queue.
- ``mstar_request_engine_seconds``: histogram, from the conductor dispatching the
  request to the workers (after any admission wait) to the conductor finishing it.
- ``mstar_request_delivery_seconds``: histogram, from the conductor finishing the
  request to the result leaving the API server (the last chunks' postprocessing and
  transfer, and the client handler picking it up).

Output, per output modality (``modality`` is the chunk's modality, e.g. ``audio``):

- ``mstar_output_chunks_total{model_name, modality}`` and
  ``mstar_output_bytes_total{model_name, modality}``: counters of the result chunks (and
  their bytes) that reached the API server, for every request whatever its outcome;
  error chunks are not counted.
- ``mstar_output_audio_seconds_total{model_name}``: counter, seconds of audio in those
  chunks (16-bit PCM at the chunk's sample rate and channel count).
- ``mstar_time_to_first_chunk_seconds{model_name, modality}``: histogram over
  successful requests, from submission to the first chunk of each output modality
  reaching the API server (time to first audio, first image, first video frame).

The data worker (a thread in the API server that loads each request's media and runs
the model's prompt processing, preprocessing one request at a time) reports its own
work.
``input_modalities`` is the request's input modalities, sorted and comma-joined like
``output_modalities``:

- ``mstar_data_worker_preprocess_seconds{model_name, input_modalities}``: histogram over
  requests whose preprocessing finished, from the data worker taking the request off its
  queue to handing it to the conductor. Unlike ``mstar_request_preprocess_seconds`` it
  leaves out the wait in the queue, and it counts requests whatever their outcome later.
- ``mstar_data_worker_preprocess_failures_total{model_name, input_modalities}``:
  counter, requests whose preprocessing failed in the data worker, each once, whatever
  raised: a file count or media length over its limit, a file that cannot be decoded,
  the model's prompt processing, or handing the inputs on. The client gets the error
  (a 400 for a bad input), so the request also ends as ``outcome="error"`` in
  ``mstar_requests_total`` unless its client had already gone. That counter counts
  failures from every stage by output modalities; this one only the data worker's
  preprocessing, by input modalities (failures turning results into output chunks are
  not counted here).
- ``mstar_upload_size_bytes{model_name, modality}``: histogram, the size on disk of
  each image, audio or video file a request carried to the data worker (``modality`` is
  ``image``, ``audio`` or ``video``), whether the request succeeded or failed. Every
  route writes its media to a file first: an upload as received, inline media (a
  ``data:`` URL, base64 files on ``/generate/ws``) after base64 decoding. The realtime
  route and long transcriptions send WAV files they write from the decoded audio, so
  those count the WAV sizes. Requests refused before they were submitted (an oversized
  body, a bad form) are not counted.
- ``mstar_data_worker_queue_depth{model_name}``: gauge, read at scrape time, requests
  submitted and not yet taken up by the data worker (the one it is working on is not
  counted). A request whose client went away still counts until the data worker takes
  it up.

.. code-block:: bash

   mstar serve kokoro --enable-metrics
   curl -s localhost:8000/metrics | grep '^mstar_'
