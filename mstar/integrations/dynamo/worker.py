"""Embed an M* server and serve it on a Dynamo runtime endpoint.

Launch plumbing mirrors the standalone entrypoint (lightweight model →
APIServer → conductor process → SETUP_DONE gate); instead of binding
uvicorn, the server registers with the Dynamo runtime and serves the
bridge handlers. Registration derives from the model's OpenAI adapter
capabilities: chat, speech, and images share one endpoint (their bodies
are distinguishable), video generation gets its own (a minimal video
body looks like an image body), so do transcriptions (one with a
``prompt`` looks like an image body too), and realtime gets its own
bidirectional endpoint (streaming-input requests are a different wire
shape than the unary ones). Models with a tensor spec (KServe Predict v2
shapes, e.g. pi05) register a TensorBased card on its own endpoint — for
those the spec, not an OpenAI adapter, is what makes the model servable
here.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import multiprocessing as mp
import shutil
import signal
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

from mstar.api_server.openai.adapters import get_adapter
from mstar.integrations.dynamo.bridges import (
    RealtimeBridge,
    RequestBridge,
    TensorBridge,
    get_tensor_spec,
)
from mstar.utils.config_yaml import load_config
from mstar.utils.socket_prefix import per_launch_socket_prefix

if TYPE_CHECKING:
    from mstar.api_server.entrypoint import APIServer

logger = logging.getLogger(__name__)


class _Surface(NamedTuple):
    """One Dynamo registration: an endpoint suffix plus how to serve it."""

    suffix: str
    model_input: Any
    model_type: Any
    handler: Callable
    bidirectional: bool = False
    register_kwargs: dict | None = None


def build_server(args) -> tuple[APIServer, mp.process.BaseProcess, str]:
    """Start conductor + GPU workers and the API-server core (no HTTP)."""
    # Engine imports live here so importing this module (registration
    # mapping, --help) never loads the model stacks.
    from mstar.api_server.auth import keep_api_key_from_children

    # Dynamo's frontend serves HTTP here; this worker never checks a key, so
    # an exported one must not reach the conductor and workers either.
    keep_api_key_from_children(None)
    from mstar.model.registry import get_model_class, model_init_kwargs

    config = load_config(args.config)
    if config.get("openpi") is not None:
        logger.warning("The openpi WebSocket (`openpi:` in the config) is served by mstar-serve's Python frontend "
                       "only; the Dynamo worker serves without it")
    model_name = config.get("model", "dummy")
    yaml_model_kwargs = config.get("model_kwargs", {}) or {}

    model = get_model_class(model_name)(
        cache_dir=args.cache_dir,
        **{**model_init_kwargs(model_name), **yaml_model_kwargs},
    )
    from mstar.api_server.entrypoint import (
        APIServer,
        _conductor_process_target,
        _set_preprocess_threads,
        install_deployment_cpus,
    )
    from mstar.communication.communicator import CommProtocol

    # before the workers exist: under ``auto`` this takes the GPUs' locks
    install_deployment_cpus(config)
    _set_preprocess_threads(model, config)
    # the deployment config, as the native server passes it: prefix-cache keys,
    # LoRA adapters and request limits all come from it
    server = APIServer(
        socket_path_prefix=args.socket_path_prefix,
        upload_dir=args.upload_dir,
        timeout_seconds=args.timeout,
        tensor_comm_protocol=CommProtocol(args.tensor_comm_protocol),
        model=model,
        model_name=model_name,
        model_config=config,
    )

    ctx = mp.get_context("spawn")
    conductor_proc = ctx.Process(
        target=_conductor_process_target,
        args=(
            model_name,
            args.config,
            args.socket_path_prefix,
            False,  # enable_nvtx
            False,  # log_stats
            args.log_level,
            args.cache_dir,
            CommProtocol(args.tensor_comm_protocol),
            "",     # tcp_transfer_device
        ),
        # the config every process reads (``resolve_lora_spec``)
        kwargs={"model_config": config},
    )
    conductor_proc.start()
    logger.info("Conductor process started (pid=%d, model=%s)", conductor_proc.pid, model_name)
    # Without the handle the liveness polling in finalize_setup / _process_messages
    # is inert, and a dead conductor would hang this process instead of failing it.
    server.conductor_proc = conductor_proc
    return server, conductor_proc, model_name


def _model_type(adapter):
    """Map adapter capabilities onto the Dynamo registration vocabulary."""
    from dynamo.llm import ModelType

    model_type = None
    if adapter.supports_chat:
        model_type = ModelType.Chat
    if adapter.supports_speech:
        model_type = ModelType.Audios if model_type is None else model_type | ModelType.Audios
    if adapter.supports_images:
        model_type = ModelType.Images if model_type is None else model_type | ModelType.Images
    return model_type


def _surfaces(server: APIServer, model_name: str, served: str) -> list[_Surface]:
    """The Dynamo registrations ``model_name`` gets, from its adapter's
    capabilities and its tensor spec. Every surface registers under the same
    served name: the frontend keeps one worker set per (model, type), so each
    type routes to its own endpoint while sharing the name."""
    from dynamo.llm import ModelInput, ModelType

    adapter = get_adapter(model_name)
    model_type = _model_type(adapter) if adapter is not None else None
    supports_videos = adapter is not None and getattr(adapter, "supports_videos", False)
    supports_realtime = adapter is not None and getattr(adapter, "supports_realtime", False)
    supports_transcriptions = adapter is not None and getattr(adapter, "supports_transcriptions", False)
    tensor_spec = get_tensor_spec(model_name)
    if (model_type is None and not supports_videos and not supports_realtime
            and not supports_transcriptions and tensor_spec is None):
        raise SystemExit(
            f"model {model_name!r} has no OpenAI adapter surface or tensor spec "
            "to register; models without one are served via the native /generate only"
        )

    bridge = RequestBridge(server, adapter, served) if adapter is not None else None

    specs = []
    if model_type is not None:
        specs.append(_Surface("", ModelInput.Text, model_type, bridge.generate))
    if supports_videos:
        specs.append(_Surface("_videos", ModelInput.Text, ModelType.Videos,
                              bridge.videos))
    if supports_transcriptions:
        specs.append(_Surface("_transcriptions", ModelInput.Text, ModelType.Transcriptions,
                              bridge.transcriptions))
    if supports_realtime:
        realtime_bridge = RealtimeBridge(server, adapter, served)
        specs.append(_Surface("_realtime", ModelInput.Text, ModelType.Realtime,
                              realtime_bridge.generate, bidirectional=True))
    if tensor_spec is not None:
        tensor_bridge = TensorBridge(server, tensor_spec, served)
        specs.append(_Surface(
            "_tensor", ModelInput.Tensor, ModelType.TensorBased,
            tensor_bridge.generate,
            register_kwargs={"tensor_model_config": tensor_spec.model_config(served)},
        ))
    return specs


def serve(server: APIServer, model_name: str, args) -> None:
    """Register with the Dynamo runtime and serve until shutdown."""
    import uvloop
    from dynamo.llm import WorkerType, register_model
    from dynamo.llm.exceptions import InvalidArgument
    from dynamo.runtime import DistributedRuntime, dynamo_worker

    from mstar.integrations.dynamo.bridges import _BadRequestError

    if not issubclass(_BadRequestError, InvalidArgument):
        raise RuntimeError("_BadRequestError must subclass dynamo.llm.exceptions.InvalidArgument")

    served = args.served_model_name or model_name
    specs = _surfaces(server, model_name, served)

    @dynamo_worker()
    async def _run(runtime: DistributedRuntime):
        # docker stop and pod evictions send SIGTERM; as PID 1 the default
        # disposition drops it, abandoning in-flight requests and leaving
        # the endpoint registered. Route it into the runtime's graceful
        # shutdown (SIGINT already unwinds via KeyboardInterrupt).
        loop = asyncio.get_running_loop()
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signal.SIGTERM, runtime.shutdown)
        # Conductor death is detected on the message thread, so hop to the loop.
        server.set_on_fatal(lambda: loop.call_soon_threadsafe(runtime.shutdown))
        surfaces = []
        for surface in specs:
            endpoint = runtime.endpoint(
                f"{args.namespace}.{args.component}.{args.endpoint}{surface.suffix}"
            )
            await register_model(
                surface.model_input,
                surface.model_type,
                endpoint,
                args.model_path,
                served,
                worker_type=WorkerType.Aggregated,
                needs=[],
                **(surface.register_kwargs or {}),
            )
            serve_fn = (endpoint.serve_bidirectional_endpoint if surface.bidirectional
                        else endpoint.serve_endpoint)
            surfaces.append((f"{args.endpoint}{surface.suffix}={surface.model_type}",
                             serve_fn(surface.handler, graceful_shutdown=True)))
        logger.info(
            "MSTAR_DYNAMO_READY model=%s component=%s.%s surfaces=%s",
            served, args.namespace, args.component,
            ", ".join(name for name, _ in surfaces),
        )
        await asyncio.gather(*(serve_coro for _, serve_coro in surfaces))

    uvloop.install()
    asyncio.run(_run())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="mstar — serve a deployment as a Dynamo backend worker"
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--model-path", required=True,
                        help="HF snapshot dir backing the frontend-side model card")
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--socket-path-prefix", default=None,
                        help="ZMQ IPC socket prefix; default a new /tmp/mstar_<user>_* "
                             "directory per launch, removed at exit")
    parser.add_argument("--upload-dir", default="/tmp/mstar_uploads")
    parser.add_argument("--tensor-comm-protocol", default="RDMA",
                        help="Tensor transfer protocol: RDMA, TCP, or SHM (shared memory)")
    parser.add_argument("--namespace", default="mstar")
    parser.add_argument("--component", default="backend")
    parser.add_argument("--endpoint", default="generate")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    from mstar.utils.logging_config import configure_request_log, log_off_thread, quiet_noisy_loggers

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s [dynamo_worker] %(name)s: %(message)s",
    )
    quiet_noisy_loggers()
    configure_request_log()
    log_off_thread()

    # No HTTP port to key the prefix on, and replicas of one endpoint
    # (same namespace, component and endpoint) commonly share a host.
    owned_prefix = None
    if args.socket_path_prefix is None:
        owned_prefix = args.socket_path_prefix = per_launch_socket_prefix()
        logger.info("IPC socket prefix: %s", owned_prefix)
    try:
        _serve_until_shutdown(args)
    finally:
        if owned_prefix is not None:
            shutil.rmtree(owned_prefix, ignore_errors=True)


def _serve_until_shutdown(args) -> None:
    from mstar.api_server.entrypoint import (
        DeadConductorError,
        _data_parallel_replicas,
        _node_replicas,
        _run_warmup_requests,
        _shutdown_conductor_process,
    )

    server, conductor_proc, model_name = build_server(args)
    exit_code = 0
    try:
        # Same gate the native server binds behind: every worker has loaded
        # weights, warmed up, and captured CUDA graphs.
        server.finalize_setup()
        # as the native server counts them, so a session on a replicated node is refused here too
        server.node_replicas = _node_replicas(server.model, args.config)
        # before Dynamo can route here, as the native server runs them before it binds
        warmups = (server.model_config or {}).get("warmup_requests") or []
        if warmups:
            _run_warmup_requests(server, warmups, _data_parallel_replicas(server.model, args.config),
                                 cache_dir=args.cache_dir)
        serve(server, model_name, args)
    except KeyboardInterrupt:
        pass
    except DeadConductorError as e:
        logger.error("%s", e)
        exit_code = 1
    finally:
        server.cleanup()
        _shutdown_conductor_process(conductor_proc)
    # A worker or conductor death is a failed run, as on the native path.
    if server.fatal_error is not None:
        exit_code = 1
    if exit_code:
        raise SystemExit(exit_code)
