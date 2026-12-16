"""Prefix keys ride the request record, chained where the tokens already are.

The KV resource never sees tokens, and the prompt's ids sit on the host only
before the copy to device, so the keys that name a prompt's pages are chained on
the preprocess worker and travel to the manager as ordinary request metadata.
Paging them needs the deployment's page size, not the model's default, which is
why the worker resolves the specs the same way the engine does.
"""

from __future__ import annotations

import queue
import sys
import threading
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from test_ingest_unpersist import _conductor, _ToyModel

from mstar.api_server.data_worker import PreprocessWorkerThread, _kv_page_sizes
from mstar.api_server.request_types import PreprocessInput
from mstar.conductor.conductor import Conductor
from mstar.conductor.request_info import WalkStep
from mstar.engine.resources import SamplingReqConfig
from mstar.engine.resources.kv.config import KVReqConfig, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.keys import chain
from mstar.graph.base import GraphEdge, GraphNode, Sequential
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import (
    KVLabel,
    LabelLayout,
    PrefixKeys,
    ProcessPromptOutput,
    Span,
    TensorAndMetadata,
    keyed_labels,
)
from mstar.model.orpheus.config import OrpheusModelConfig
from mstar.model.orpheus.orpheus_model import OrpheusModel
from mstar.streaming.topology import StreamingGraphEdge
from mstar.testing_utils.model import StubModel
from mstar.utils.ipc_format import NewRequestConductor

PAGE_SIZE = 16
PROMPT = list(range(100))


class _RecordingCommunicator:
    """Keeps what the worker sent the conductor."""

    def __init__(self):
        self.sent = []

    def get_all_new_messages(self):
        return []

    def send(self, entity, msg):
        self.sent.append(msg)


class _StubTensorManager:
    """Stores no tensor; the request never reaches a device."""

    def store_and_return_tensor_info(self, request_id, tensors, **kwargs):
        return {}

    def register_for_send(self, request_id, tensor_infos, **kwargs):
        pass

    def set_persist(self, uuid, persist):
        pass


class _Model(StubModel):
    def __init__(
        self, declares: bool = True, metadata: dict | None = None,
        decode_walk: str | None = None, lays_out: bool = True,
    ):
        self._declares = declares
        self._metadata = metadata
        self._decode_walk = decode_walk
        self._lays_out = lays_out

    def kv_labels(self):
        if not self._declares:
            return {}
        growth = () if self._decode_walk is None else ((self._decode_walk, "decode_loop"),)
        return {"kv": {"main": KVLabel(growth=growth, keys=PrefixKeys(
            "text_inputs", ("prefill",), growth=self._decode_walk is not None,
        ))}}

    def checkpoint_path(self):
        # a model that names no checkpoint and sets no salt keys nothing
        return "/a/checkpoint"

    def declare_state(self):
        return []

    def kernel_settings(self):
        return {}

    def node_specs(self):
        return [KVSpec(
            resource_key="kv", nodes={"LLM"},
            config=PagedKVConfig(
                num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096,
                # the deployment overrides this; a key paged at 128 would
                # never match one the engine paged at PAGE_SIZE
                max_num_pages=64, page_size=128,
            ),
        )]

    def process_prompt(self, *args, **kwargs):
        tensors = {"text_inputs": [torch.tensor(PROMPT, dtype=torch.long)]}
        if not self._lays_out:
            return tensors
        layout = LabelLayout(spans=(Span("ids", "prefill", len(PROMPT), len(PROMPT), "text_inputs"),))
        return ProcessPromptOutput(tensors, {"kv_layout": {"kv": {"main": layout}}, **(self._metadata or {})})


def _worker(model, model_config: dict | None) -> PreprocessWorkerThread:
    return PreprocessWorkerThread(
        in_queue=queue.Queue(), result_tensor_queue=queue.Queue(),
        out_queue=queue.Queue(), profile_queue=queue.Queue(),
        cleanup_request_queue=queue.Queue(), abort_request_queue=queue.Queue(),
        reads_done_queue=queue.Queue(), discard_tensor_queue=queue.Queue(),
        stop_event=threading.Event(), communicator=_RecordingCommunicator(),
        tensor_manager=_StubTensorManager(), model=model,
        model_config=model_config,
    )


def _deployment(page_size: int = PAGE_SIZE) -> dict:
    return {
        "model": "stub", "resources": {"kv": {"page_size": page_size}},
        "node_groups": [{"node_names": ["LLM"], "ranks": [0]}],
    }


def _apply_chain(cfg, key: str, model_kwargs: dict | None) -> None:
    """One config's share of the conductor's loop over a request's chains."""
    kwargs = model_kwargs or {}
    cfg.apply_conductor_config(
        seed=1,
        prefix_keys=(kwargs.get("prefix_keys") or {}).get(key),
        prefix_tail=(kwargs.get("prefix_tail") or {}).get(key),
        prefix_decode=(kwargs.get("prefix_decode") or {}).get(key),
        prefix_root=kwargs.get("prefix_root"),
        prefix_cache=kwargs.get("prefix_cache"),
    )


def _handed_over(model_kwargs: dict, key: str = "kv") -> KVReqConfig:
    """The config one resource ends up with, as the conductor's loop builds it."""
    cfg = KVReqConfig()
    _apply_chain(cfg, key, model_kwargs)
    return cfg


def _run(worker: PreprocessWorkerThread, model_kwargs: dict | None = None) -> dict:
    """Preprocess one request and return the kwargs the conductor was sent."""
    worker._process_input(PreprocessInput(
        request_id="r0", text="hello", file_paths=None,
        input_modalities=["text"], output_modalities=["text"],
        model_kwargs=model_kwargs or {},
    ))
    return worker.communicator.sent[-1].body.model_kwargs


# ── what the worker chains ──────────────────────────────────────────────


def test_a_declared_stream_arrives_as_one_key_a_page():
    worker = _worker(_Model(), _deployment())

    keys = _run(worker)["prefix_keys"]["kv"]["main"]

    pages = -(-len(PROMPT) // PAGE_SIZE)
    assert len(keys) == pages, f"{len(PROMPT)} tokens keyed into {len(keys)} pages"
    assert keys == chain([
        PROMPT[at:at + PAGE_SIZE] for at in range(0, len(PROMPT), PAGE_SIZE)
    ]), "the worker's chain is not the one the manager will recompute"


@pytest.mark.parametrize("suffix", ["", "_dspark"])
def test_inkling2_vision_keeps_text_keys_and_never_keys_a_prompt_with_images(tmp_path, monkeypatch, suffix):
    from PIL import Image
    from test_startup_graph_validation import ROOT, _shipped_model

    def worker_for(variant):
        path = ROOT / "configs" / f"inkling2_mini{suffix}{variant}.yaml"
        config, model = _shipped_model(path, tmp_path, monkeypatch)
        return _worker(model, config)

    plain, vision = worker_for(""), worker_for("_vision")
    text = _run(plain)
    assert set(text["prefix_keys"]) == ({"kv_cache", "draft_kv"} if suffix else {"kv_cache"})
    assert _run(vision)["prefix_keys"] == text["prefix_keys"]
    path = tmp_path / "input.png"
    Image.new("RGB", (41, 50), color="red").save(path)
    vision._process_input(PreprocessInput(
        request_id="picture", text="look " * 100, file_paths={"image": [str(path)]},
        input_modalities=["text", "image"], output_modalities=["text"], model_kwargs={},
    ))
    kwargs = vision.communicator.sent[-1].body.model_kwargs
    assert kwargs["media_layout"]["tokens"] == [4]
    assert not {"prefix_keys", "prefix_tail", "prefix_decode"} & kwargs.keys()


@pytest.mark.parametrize("suffix", ["", "_dspark"])
def test_inkling2_image_reuse_keys_both_pools_by_the_ordered_prepared_images(tmp_path, monkeypatch, suffix):
    import yaml
    from PIL import Image
    from test_startup_graph_validation import ROOT, _inkling2

    path = ROOT / "configs" / f"inkling2_mini{suffix}_vision.yaml"
    config = yaml.safe_load(path.read_text())
    config["model_kwargs"]["image_prefix_cache"] = True
    model = _inkling2(config["model"], config["model_kwargs"], tmp_path, monkeypatch)
    worker = _worker(model, config)
    assert "prefix_root" not in _run(worker)

    def picture(name, color, size=(80, 80)):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", size, color).save(path)
        return str(path)

    red, blue = picture("red", "red"), picture("blue", "blue")
    wide = picture("wide", "red", (160, 40))  # identical flattened patches, different grid

    def send(first, second, text="look " * 300, **kwargs):
        worker._process_input(PreprocessInput(
            request_id=f"picture{len(worker.communicator.sent)}", text=text, file_paths={"image": [first, second]},
            input_modalities=["text", "image", "image"], output_modalities=["text"], model_kwargs=kwargs,
        ))
        return worker.communicator.sent[-1].body.model_kwargs

    original = send(red, blue)
    same = send(picture("copy", "red"), blue)
    assert original["media_layout"]["tokens"] == [4, 4]
    assert original["prefix_root"] == same["prefix_root"]
    assert original["prefix_keys"] == same["prefix_keys"]
    assert set(original["prefix_keys"]) == ({"kv_cache", "draft_kv"} if suffix else {"kv_cache"})
    spoofed = {k: original[k] for k in ("prefix_root", "prefix_keys", "kv_layout", "media_layout")}
    changed = send(wide, blue, **spoofed)
    assert changed["media_layout"] != original["media_layout"]
    for other in (changed, send(red, red), send(blue, red)):
        assert other["prefix_root"] == original["prefix_root"]
        for pool, labels in original["prefix_keys"].items():
            cfg = _handed_over(other, pool)
            assert cfg.prefix_root == other["prefix_root"]
            size = worker._prefix_page_sizes[pool]
            offset = original["media_layout"]["offset"][0]
            # Both pools bind the page containing the first image. In a partial
            # tail, protect its preceding page before decode replaces the tail.
            whole = len(labels["main"]) - bool(cfg.prefix_tail["main"])
            shared = min(offset // size, whole - 1)
            assert shared >= 1
            before, after = labels["main"], cfg.prefix_keys["main"]
            assert before[:shared] == after[:shared]
            assert set(before[shared:]).isdisjoint(after[shared:])
    shifted = send(red, blue, text="x" + "look " * 300)
    assert shifted["prefix_keys"] != original["prefix_keys"]
    disabled = send(red, blue, prefix_cache=False, **spoofed)
    assert not {"prefix_root", "prefix_keys", "prefix_tail", "prefix_decode"} & disabled.keys()


def test_the_deployments_page_size_is_the_one_that_pages_the_stream():
    worker = _worker(_Model(), _deployment(page_size=32))

    keys = _run(worker)["prefix_keys"]["kv"]["main"]

    assert len(keys) == -(-len(PROMPT) // 32), (
        "the model's declared page size was used instead of the deployment's"
    )


def test_an_undeclared_model_sends_no_keys():
    worker = _worker(_Model(declares=False), _deployment())

    assert "prefix_keys" not in _run(worker), "an undeclared model was keyed"


def test_a_worker_without_a_deployment_config_keys_no_stream():
    worker = _worker(_Model(), None)

    assert "prefix_keys" not in _run(worker), (
        "a stream was keyed without a page size to page it by"
    )


def test_the_tail_the_manager_cannot_see_travels_with_the_keys():
    worker = _worker(_Model(), _deployment())

    cfg = _handed_over(_run(worker))

    whole = len(PROMPT) // PAGE_SIZE
    assert cfg.prefix_tail == {"main": PROMPT[whole * PAGE_SIZE:]}, (
        "the page the generation finishes is keyed over the prompt's last "
        "tokens, and the manager has no other way to see them"
    )


def test_a_node_that_chains_its_decode_says_where_the_token_arrives():
    worker = _worker(_Model(decode_walk="decode"), _deployment())

    cfg = _handed_over(_run(worker))

    assert cfg.prefix_decode == {"main": "text_inputs"}, (
        "the manager was not told which output carries the sampled token"
    )


def test_a_node_that_does_not_chain_its_decode_sends_no_name():
    worker = _worker(_Model(decode_walk=None), _deployment())

    cfg = _handed_over(_run(worker))

    assert cfg.prefix_decode is None, (
        "a node that never said its decode ids are the token it sampled would "
        "have its generation keyed anyway"
    )


# ── keys a client sent ──────────────────────────────────────────────────

_PLANTED = {
    "prefix_keys": {"kv": {"main": [b"another request's page"]}},
    "prefix_tail": {"kv": {"main": [7, 7, 7]}},
    "prefix_decode": {"kv": {"main": "text_inputs"}},
}


def test_keys_a_client_sent_never_reach_an_undeclared_models_cache():
    worker = _worker(_Model(declares=False), _deployment())

    cfg = _handed_over(_run(worker, dict(_PLANTED)))

    assert (cfg.prefix_keys, cfg.prefix_tail, cfg.prefix_decode) == (None, None, None), (
        "a request named pages by keys it made up, and would attend whatever "
        "another request left under them"
    )


def test_a_declared_model_is_keyed_by_its_own_prompt_not_by_the_client():
    worker = _worker(_Model(), _deployment())

    cfg = _handed_over(_run(worker, dict(_PLANTED)))

    assert cfg.prefix_keys == {"main": chain([
        PROMPT[at:at + PAGE_SIZE] for at in range(0, len(PROMPT), PAGE_SIZE)
    ])}, "the client's keys survived beside the ones the worker chained"
    assert cfg.prefix_tail == {"main": PROMPT[len(PROMPT) // PAGE_SIZE * PAGE_SIZE:]}, (
        "the client's tail replaced the prompt's own"
    )
    assert cfg.prefix_decode is None, (
        "the client made a node chain its generation that never declared it"
    )


class _Recording(_Model):
    """Keeps the keyword arguments its prompt processing was handed."""

    def process_prompt(self, *args, **kwargs):
        self.handed = kwargs
        return super().process_prompt(*args, **kwargs)


def test_a_clients_prefix_keys_never_reach_process_prompt():
    model = _Recording()
    worker = _worker(model, _deployment())

    _run(worker, dict(_PLANTED))

    assert not {"prefix_keys", "prefix_tail", "prefix_decode"} & set(model.handed), (
        "process_prompt was handed keys the client made up, and a model that "
        f"reads them would key the prompt by them: {sorted(model.handed)}"
    )


# ── the metadata fold ───────────────────────────────────────────────────


def test_the_metadata_fold_leaves_the_requests_own_kwargs_alone():
    worker = _worker(_Model(metadata={"from_process_prompt": 1}), _deployment())

    kwargs = _run(worker, {"voice": "tara"})

    assert kwargs["voice"] == "tara", "the fold dropped the request's own kwargs"
    assert kwargs["from_process_prompt"] == 1, "the metadata never arrived"


def test_a_declared_label_with_no_layout_sends_no_keys():
    worker = _worker(_Model(lays_out=False), _deployment())

    kwargs = _run(worker, {"voice": "tara"})

    assert kwargs["voice"] == "tara", "the request's own kwargs were dropped"
    assert "prefix_keys" not in kwargs, "keys were guessed for a label its request never laid out"


# ── the handover to the resource config ─────────────────────────────────


def test_each_resource_config_is_handed_only_its_own_chain():
    worker = _worker(_Model(), _deployment())
    prefix_keys = _run(worker)["prefix_keys"]
    configs = {"kv": KVReqConfig(), "other_kv": KVReqConfig()}

    # what the conductor does once the configs are resolved
    for key, cfg in configs.items():
        cfg.apply_conductor_config(seed=1, prefix_keys=prefix_keys.get(key))

    assert configs["kv"].prefix_keys == prefix_keys["kv"], (
        "the resource that keyed this stream was not handed its chain"
    )
    assert configs["other_kv"].prefix_keys is None, (
        "a resource was handed another resource's chain"
    )


def test_a_cache_every_engine_holding_it_keeps_shut_is_not_keyed():
    class _Thinker(StubModel):
        """A cache on a two-rank node without prefix_cache_tp, so its engines keep it shut."""

        def declare_state(self):
            return []

        def kernel_settings(self):
            return {}

        def node_specs(self):
            return [KVSpec("kv", {"Thinker"}, PagedKVConfig(
                num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, page_size=PAGE_SIZE,
            ))]

        def checkpoint_path(self):
            return "/a/checkpoint"

    # qwen3omni_thinker_tp2's placement: rank 2 holds none of the cache's nodes
    config = {"node_groups": [
        {"node_names": ["Thinker"], "ranks": [0, 1], "tp_size": 2},
        {"node_names": ["audio_encoder", "vision_encoder"], "ranks": [0]},
        {"node_names": ["Talker"], "ranks": [2]},
        {"node_names": ["Code2Wav"], "ranks": [2]},
    ]}
    assert _kv_page_sizes(_Thinker(), config) == {}, (
        "every prompt was keyed and its media hashed for a cache no engine opens"
    )


# ── one request opting out ──────────────────────────────────────────────


def test_a_request_can_turn_the_cache_off_for_itself():
    configs = {"kv": KVReqConfig()}

    # what the conductor does with a request that sent prefix_cache=False
    for cfg in configs.values():
        cfg.apply_conductor_config(seed=1, prefix_cache=False)

    assert configs["kv"].prefix_cache is False, (
        "a request that asked for no cache would still be matched"
    )


def test_a_request_that_says_nothing_is_still_cached():
    cfg = KVReqConfig()

    cfg.apply_conductor_config(seed=1, prefix_keys={"main": [b"k"]})

    assert cfg.prefix_cache is True, (
        "a request that never mentioned the cache was opted out of it"
    )


class _Talking(_ToyModel):
    """Keys a layout on an LLM that streams every prefill walk to a talker,
    which runs only when the request asks for audio."""

    def __init__(self):
        def llm():
            return GraphNode(name="LLM", input_names=["text_inputs"], outputs=[
                GraphEdge(next_node=EMIT_TO_CLIENT, name="new_token", output_modality="text"),
                StreamingGraphEdge(next_node="talker", name="hidden", target_partition="Talker"),
            ])

        vit = GraphNode(name="vit", input_names=["pixels"], outputs=[GraphEdge(next_node="LLM", name="text_inputs")])
        talker = GraphNode(name="talker", input_names=["hidden"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
        ])
        super().__init__(
            {"prefill": llm(), "prefill_image": Sequential([vit, llm()]), "talk": talker}, None,
            groups={"LLM": ["prefill", "prefill_image"], "Talker": ["talk"]},
        )

    def node_specs(self):
        return [KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64,
        ))]

    def kv_labels(self):
        return {"kv": {"main": KVLabel(keys=PrefixKeys("text_inputs", ("prefill", "prefill_image")))}}

    def walk_plan(self, partition_name, input_modalities, output_modalities, input_signals, model_kwargs):
        if partition_name == "LLM":
            return [WalkStep("prefill")]
        return [WalkStep("talk")] if "audio" in output_modalities else []


def test_a_request_whose_talker_runs_is_not_cached(tmp_path, monkeypatch):
    conductor = _conductor(_Talking(), [{"node_names": ["vit", "LLM", "talker"], "ranks": [0]}], tmp_path, monkeypatch)

    layout = LabelLayout(spans=(Span("ids", "prefill", 4, 4, "text_inputs"),))
    cached = {}
    for out in ("audio", "text"):
        conductor._do_ingest_request(NewRequestConductor(
            request_id=out, initial_signals={}, initial_input_modalities=["text"],
            initial_output_modalities=[out], input_metadata={},
            model_kwargs={"kv_layout": {"kv": {"main": layout.row()}}},
        ))
        cached[out] = conductor.requests[out].resource_configs["kv"].prefix_cache

    assert cached == {"audio": False, "text": True}, (
        "a request whose prefill streams to a running talker was cached, so a "
        "walk the cache serves would leave the talker short of rows"
    )


# ── a config for every resource that declared a stream ──────────────────


class _SamplerOnlyModel(_Model):
    """Declares a stream and asks for no config of its own, as Orpheus did."""

    def get_request_resource_configs(self, input_modalities, output_modalities, model_kwargs):
        del input_modalities, output_modalities, model_kwargs
        return {"sampler": SamplingReqConfig()}


def _conductor_configs(model, model_kwargs: dict | None = None) -> dict:
    """The configs a request is opened with, as the conductor resolves them:
    the model's own, a default for anything it declared a stream for, and then
    each handed its own chain."""
    declared = {key: tuple(labels) for key, labels in model.kv_labels().items()}
    configs = Conductor._get_resource_configs(
        SimpleNamespace(model=model, _kv_labels=declared, _node_resources=list, _declarations=model.declare_state),
        ["text"], ["text"], model_kwargs or {},
    )
    for key, cfg in configs.items():
        _apply_chain(cfg, key, model_kwargs)
    return configs


def test_a_model_returning_only_a_sampler_config_still_gets_its_keys():
    model = _SamplerOnlyModel()
    model_kwargs = _run(_worker(model, _deployment()))

    handed = _conductor_configs(model, model_kwargs).get("kv")

    assert handed is not None and handed.prefix_keys == model_kwargs["prefix_keys"]["kv"], (
        "the resource that declared the stream was handed no config of its "
        "own, so the chain the worker built for it went nowhere"
    )


def test_orpheus_is_handed_a_config_for_the_stream_it_declares():
    orpheus = OrpheusModel.__new__(OrpheusModel)
    orpheus.config = OrpheusModelConfig()

    configs = _conductor_configs(orpheus)

    assert set(keyed_labels(orpheus)) <= set(configs), (
        "orpheus returns a sampler config alone, so the resource it declared "
        "a stream for had nothing to carry its chain"
    )


# ── a stream an image walk writes too ───────────────────────────────────
# An image's pages carry the whole SHA-256 of the file as sent, with how it was
# read and preprocessed. A digest cut short, or folded into an id, is how
# LMCache and SGLang served one request another image's KV.


class _LaidOut(_Model):
    """A model whose layout is its text, then one image written by a separate walk."""

    def __init__(self, image: Span, rewrites: bytes | None = None):
        text = Span("ids", "prefill", len(PROMPT), len(PROMPT), "text_inputs")
        super().__init__(metadata={"kv_layout": {"kv": {"main": LabelLayout(spans=(text, image))}}})
        self._rewrites = rewrites

    def kv_labels(self):
        walks = ("prefill", "prefill_image")
        return {"kv": {"main": KVLabel(keys=PrefixKeys("text_inputs", walks))}}

    def preprocess_fingerprint(self):
        return "stub"

    def load_image(self, filepath, device):
        if self._rewrites is not None:
            with open(filepath, "wb") as file:
                file.write(self._rewrites)
        return TensorAndMetadata(torch.zeros(3, 2, 2))

    load_video = load_image


def _image(params=("default",), modality="image") -> Span:
    return Span("digest", "prefill_image", 30, 1, (modality, 0), params)


def _laid_out_kwargs(tmp_path, content: bytes, image: Span, rewrites: bytes | None = None) -> dict:
    """Preprocess one request with a file holding ``content`` and return the kwargs the conductor was sent."""
    path = tmp_path / "file0"
    path.write_bytes(content)
    modality = image.source[0]
    worker = _worker(_LaidOut(image, rewrites), _deployment())
    worker._process_input(PreprocessInput(
        request_id="r0", text="hello", file_paths={modality: [str(path)]},
        input_modalities=["text", modality], output_modalities=["text"], model_kwargs={},
    ))
    return worker.communicator.sent[-1].body.model_kwargs


_LARGE = b"\x89PNG" + bytes(range(256)) * 512
# Each pair is two runs of one layout that differ in something that changes what the image's walk writes.
_APART = {
    "content": ((b"\x89PNG one", _image()), (b"\x89PNG two", _image())),
    "a large file's last byte": ((_LARGE + b"\x00", _image()), (_LARGE + b"\x01", _image())),
    "preprocessing": ((b"\x89PNG same", _image()), (b"\x89PNG same", _image(params=("vllm",)))),
    "a parameter's type": ((b"\x89PNG same", _image(params=(True,))), (b"\x89PNG same", _image(params=("True",)))),
    "modality": ((b"GIF89a same", _image()), (b"GIF89a same", _image(modality="video"))),
}


@pytest.mark.parametrize(("one", "other"), _APART.values(), ids=_APART.keys())
def test_images_that_write_different_kv_key_apart_from_their_first_page(tmp_path, one, other):
    keys = [
        _laid_out_kwargs(tmp_path, content, image)["prefix_keys"]["kv"]["main"]
        for content, image in (one, other)
    ]

    differs = [page for page, (a, b) in enumerate(zip(*keys, strict=True)) if a != b]
    assert differs[:1] == [len(PROMPT) // PAGE_SIZE], (
        "two images whose walks write different KV share keys past the text "
        "before them, so one is served the other's"
    )


def test_a_file_rewritten_while_it_was_loaded_runs_its_request_uncached(tmp_path):
    kwargs = _laid_out_kwargs(tmp_path, b"\x89PNG one", _image(), rewrites=b"\x89PNG another")

    assert kwargs.get("prefix_cache") is False and "prefix_keys" not in kwargs, (
        "a file that changed after it was decoded was keyed by bytes nobody decoded, "
        "or its request was sent on without turning the cache off"
    )
