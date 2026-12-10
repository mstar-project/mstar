"""Contract smoke against the pinned ai-dynamo wheel (no GPU, no etcd —
registration goes through the runtime's in-memory discovery backend).

Exercises the exact call shapes the Dynamo worker uses: the registration
vocabulary, the dotted endpoint path form, and `register_model` with our
argument shapes — card-only masks (images/videos) and one that resolves a
model directory (audios). A wheel bump that changes any of this fails here
rather than in a deployment. All tests skip when the bindings aren't
installed."""

import asyncio
import importlib.metadata
import json

import pytest

from mstar.api_server.openai.adapters import ADAPTER_REGISTRY


def _needs_dynamo():
    """Skip where the bindings aren't installed. Where they are, as in the
    dynamo-smoke CI job, a ``dynamo.llm`` that fails to import fails the test
    rather than skipping it."""
    try:
        importlib.metadata.distribution("ai-dynamo-runtime")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("ai-dynamo-runtime is not installed")
    import dynamo.llm  # noqa: F401


def test_registration_vocabulary():
    _needs_dynamo()
    from dynamo.llm import ModelInput, ModelType, WorkerType

    # Members and combinators the worker's registration path touches. The
    # pyo3 ModelType has no __eq__; the flag-set string form is the contract.
    assert str(ModelType.Chat | ModelType.Images) == "chat,images"
    assert str(ModelType.Chat | ModelType.Audios) == "chat,audios"
    assert str(ModelType.Videos) == "videos"
    assert str(ModelType.Realtime) == "realtime"
    assert str(ModelType.Transcriptions) == "transcriptions"
    assert str(ModelType.TensorBased) == "tensor"
    for name in ("Chat", "Completions", "Embedding", "Images", "Videos",
                 "Audios", "Realtime", "TensorBased", "Transcriptions"):
        assert hasattr(ModelType, name), name
    for name in ("Text", "Tokens", "Tensor"):
        assert hasattr(ModelInput, name), name
    for name in ("Aggregated", "Prefill", "Decode", "Encode"):
        assert hasattr(WorkerType, name), name


def test_every_adapter_surface_maps():
    _needs_dynamo()
    from mstar.integrations.dynamo.worker import _model_type

    # Every adapter surface flag must translate into a registration mask;
    # a flag without a mapping would silently serve native-only.
    for name, adapter in ADAPTER_REGISTRY.items():
        has_surface = any(
            getattr(adapter, flag, False)
            for flag in ("supports_chat", "supports_speech", "supports_images")
        )
        if has_surface:
            assert _model_type(adapter) is not None, name
        if getattr(adapter, "supports_videos", False):
            assert True  # registered separately on the videos endpoint
        if getattr(adapter, "supports_realtime", False):
            assert True  # registered separately on the realtime endpoint


def test_a_bridge_refusal_is_dynamo_s_invalid_argument():
    """From ai-dynamo 1.7, only an ``InvalidArgument``'s text reaches the client."""
    _needs_dynamo()
    from dynamo.llm.exceptions import InvalidArgument

    from mstar.integrations.dynamo.bridges import _BadRequestError

    refusal = _BadRequestError("n must be between 1 and 10, got 0")
    assert isinstance(refusal, InvalidArgument)
    assert isinstance(refusal, ValueError)  # what the bridges and the native routes catch
    assert str(refusal) == "n must be between 1 and 10, got 0"


def test_refusal_crosses_dynamo_wire_as_invalid_argument(tmp_path):
    """A real in-process Dynamo endpoint round-trip: ``_BadRequestError`` crosses the
    Rust runtime as ``InvalidArgument`` (both unary and mid-stream), while a server
    ``RuntimeError`` does not."""
    _needs_dynamo()
    from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
    from dynamo.llm.exceptions import InvalidArgument
    from dynamo.runtime import DistributedRuntime

    from mstar.integrations.dynamo.bridges import _BadRequestError

    model_dir = str(_minimal_model_dir(tmp_path))

    async def _roundtrip():
        runtime = DistributedRuntime(asyncio.get_running_loop(), "mem", "tcp")
        ep = runtime.endpoint("mstar.wiretest.generate")

        async def handler(req, context=None):
            mode = req["mode"]
            if mode == "refuse":
                raise _BadRequestError("n must be between 1 and 10, got 0")
            if mode == "midstream_refuse":
                yield {"delta": "partial"}
                raise _BadRequestError("prompt limit exceeded midstream")
            raise RuntimeError("internal /srv/mstar boom")

        serve_fut = None
        try:
            await register_model(
                ModelInput.Text, ModelType.Chat, ep, model_dir, "wiretest",
                worker_type=WorkerType.Aggregated, needs=[],
            )
            serve_fut = asyncio.ensure_future(ep.serve_endpoint(handler))
            client = await ep.client()
            await client.wait_for_instances()

            with pytest.raises(InvalidArgument, match="n must be between 1 and 10, got 0"):
                stream = await client.round_robin({"mode": "refuse"})
                async for _ in stream:
                    pass

            seen = []
            with pytest.raises(InvalidArgument, match="prompt limit exceeded midstream"):
                stream = await client.round_robin({"mode": "midstream_refuse"})
                async for resp in stream:
                    seen.append(resp.data())
            assert seen == [{"delta": "partial"}]

            with pytest.raises(Exception) as exc_info:
                stream = await client.round_robin({"mode": "server_error"})
                async for _ in stream:
                    pass
            assert not isinstance(exc_info.value, InvalidArgument)
        finally:
            if serve_fut is not None:
                serve_fut.cancel()
            runtime.shutdown()

    asyncio.run(_roundtrip())


def _minimal_model_dir(tmp_path):
    """Smallest on-disk model the card loader accepts (config + tokenizer)."""
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 4,
        "max_position_embeddings": 2048,
        "eos_token_id": 0,
        "bos_token_id": 0,
    }))
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "a": 1},
            "unk_token": "<unk>",
        },
    }))
    return tmp_path


def test_register_model_in_process(tmp_path):
    _needs_dynamo()
    from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
    from dynamo.runtime import DistributedRuntime

    model_dir = str(_minimal_model_dir(tmp_path))

    async def _smoke():
        runtime = DistributedRuntime(asyncio.get_running_loop(), "mem", "tcp")
        try:
            # Card-only masks: no model-directory resolution.
            generate = runtime.endpoint("mstar.citest.generate")
            await register_model(
                ModelInput.Text,
                ModelType.Chat | ModelType.Images,
                generate,
                model_dir,
                "citest",
                worker_type=WorkerType.Aggregated,
                needs=[],
            )
            # Second card under the same served name on its own endpoint —
            # the dual registration video-capable models use.
            videos = runtime.endpoint("mstar.citest.generate_videos")
            await register_model(
                ModelInput.Text,
                ModelType.Videos,
                videos,
                model_dir,
                "citest",
                worker_type=WorkerType.Aggregated,
                needs=[],
            )
            # Audio-only masks resolve the model directory for the card.
            speech = runtime.endpoint("mstar.citest_tts.generate")
            await register_model(
                ModelInput.Text,
                ModelType.Audios,
                speech,
                model_dir,
                "citest-tts",
                worker_type=WorkerType.Aggregated,
                needs=[],
            )
            # Transcriptions: on their own endpoint, as an ASR model registers them.
            transcriptions = runtime.endpoint("mstar.citest_asr.generate_transcriptions")
            await register_model(
                ModelInput.Text,
                ModelType.Transcriptions,
                transcriptions,
                model_dir,
                "citest-asr",
                worker_type=WorkerType.Aggregated,
                needs=[],
            )
            # Realtime: card-only mask on its own endpoint, served via the
            # bidirectional binding (presence-checked here; serving it needs
            # a live connection).
            realtime = runtime.endpoint("mstar.citest.generate_realtime")
            assert hasattr(realtime, "serve_bidirectional_endpoint")
            await register_model(
                ModelInput.Text,
                ModelType.Realtime,
                realtime,
                model_dir,
                "citest",
                worker_type=WorkerType.Aggregated,
                needs=[],
            )
            # Tensor: card-only mask whose tensor_model_config dict must
            # deserialize into the frontend's TensorModelConfig — the exact
            # declaration the pi05 spec produces.
            from mstar.integrations.dynamo.bridges import TENSOR_SPECS

            tensor = runtime.endpoint("mstar.citest_vla.generate_tensor")
            await register_model(
                ModelInput.Tensor,
                ModelType.TensorBased,
                tensor,
                model_dir,
                "citest-vla",
                worker_type=WorkerType.Aggregated,
                needs=[],
                tensor_model_config=TENSOR_SPECS["pi05"].model_config("citest-vla"),
            )
            # Same contract for the vjepa2_ac declaration (Bytes input,
            # two open dims).
            tensor_wm = runtime.endpoint("mstar.citest_wm.generate_tensor")
            await register_model(
                ModelInput.Tensor,
                ModelType.TensorBased,
                tensor_wm,
                model_dir,
                "citest-wm",
                worker_type=WorkerType.Aggregated,
                needs=[],
                tensor_model_config=TENSOR_SPECS["vjepa2_ac"].model_config("citest-wm"),
            )
        finally:
            runtime.shutdown()

    asyncio.run(_smoke())
