"""Real preprocessing and SHM transfers for kwargs formerly sent through pickle.

Tokenization is stubbed for Pi0.5; the state discretizer and model preprocessing
are real. Cosmos worker preparation is checked separately with its optional
dependencies installed.
"""

import queue
import threading

import numpy as np
import pytest
import torch

import mstar.communication.wire_types  # noqa: F401 (registers message tags)
from mstar.api_server.data_worker import PreprocessWorkerThread
from mstar.api_server.request_types import PreprocessInput
from mstar.communication.codec import WireCodec
from mstar.communication.communicator import BaseCommunicator
from mstar.communication.tensors import SharedMemoryCommunicationManager
from mstar.distributed.base import ShardingConfig
from mstar.graph.base import GraphEdge, WorkerGraphStateRegistry
from mstar.model.cosmos3.cosmos3_model import Cosmos3Model
from mstar.model.pi05.pi05_model import Pi05Model
from mstar.model.vjepa2.vjepa2_model import VJepa2Model


class _Communicator(BaseCommunicator):
    def __init__(self):
        self.sent = []

    def send(self, entity_id, msg):
        # Exercise the actual codec on the preprocessing/conductor boundary.
        self.sent.append((entity_id, WireCodec.decode(WireCodec.encode(msg))))

    def get_all_new_messages(self):
        return []

    def register_event_for_poll(self, event):
        pass

    def poll_for_messages(self, timeout_ms=20):
        return False


class _Tokenizer:
    def encode_prompt(self, prompt):
        return torch.tensor(list(prompt.encode()), dtype=torch.long)


def _manager(tmp_path, entity, device, communicator):
    manager = SharedMemoryCommunicationManager(
        entity, "localhost", device, communicator, shm_dir=str(tmp_path),
    )
    sharding = ShardingConfig(tp_enabled_nodes=set(), groups=[], shard_dim={})
    sharding.setup({})
    manager.register_request("r", sharding)
    return manager


def _case(name, convert):
    if name == "pi05":
        model = Pi05Model("unused", skip_weight_loading=True)
        model.tokenizer = _Tokenizer()
        return model, {"robot_state": convert(np.linspace(-1, 1, 32).tolist())}, {}
    if name == "cosmos_policy":
        # DROID's state, with the policy's 1 - gripper applied on the way to the DiT
        model = Cosmos3Model("unused", skip_weight_loading=True)
        model.config.inverted_action_dims = (7,)
        state = [0.1 * i for i in range(8)]
        return model, {
            "robot_state": convert(state), "action_mode": "policy", "domain_name": "droid_lerobot",
            "action_chunk_size": 3, "guidance_scale": 1.0, "height": 64, "width": 64,
        }, {"action_inputs": torch.tensor([state[:7] + [1 - state[7]]])}
    if name == "cosmos":
        model = Cosmos3Model("unused", skip_weight_loading=True)
        action = convert([[0.1 * i] * 7 for i in range(2)])
        return model, {
            "action": action, "action_mode": "forward_dynamics", "domain_id": 0,
            "action_chunk_size": 3, "num_frames": 4, "guidance_scale": 1.0,
            "height": 64, "width": 64,
        }, {"action_inputs": torch.as_tensor(action)}
    model = VJepa2Model(
        "unused", skip_weight_loading=True,
        predictor_kind="masked" if name == "masked" else "ac",
    )
    if name == "masked":
        kwargs = {"context_mask": convert([0, 1]), "target_mask": convert([2, 3])}
    else:
        kwargs = {"actions": convert([[0.1] * 7]), "states": convert([[0.2] * 7])}
        if name == "extrinsics":
            model.config.ac_predictor.use_extrinsics = True
            kwargs["extrinsics"] = convert([[0.3] * 6])
        if name == "mpc":
            kwargs.update(goal_hidden=convert([[0.4] * 8]), mpc=True)
    tensors = {k: torch.as_tensor(v) for k, v in kwargs.items() if k != "mpc"}
    return model, kwargs, tensors


# What each case asks for; the rest ask for video.
_OUTPUTS = {"cosmos_policy": ["action"]}


@pytest.mark.parametrize("case", ["ac", "extrinsics", "masked", "mpc", "pi05", "cosmos", "cosmos_policy"])
@pytest.mark.parametrize("representation", [
    "cpu", "cuda", "noncontiguous-cpu", "noncontiguous-cuda", "list", "numpy",
])
def test_model_kwargs_reach_workers_through_preprocessing_and_shm(
    case, representation, tmp_path,
):
    if "cuda" in representation and not torch.cuda.is_available():
        pytest.skip("CUDA tensor kwargs require a GPU")
    device = "cuda:0" if "cuda" in representation else "cpu"
    convert = {
        "cpu": torch.tensor,
        "cuda": lambda v: torch.tensor(v, device=device),
        "noncontiguous-cpu": lambda v: torch.tensor(v).repeat_interleave(2, dim=-1)[..., ::2],
        "noncontiguous-cuda": lambda v: torch.tensor(v, device=device).repeat_interleave(2, dim=-1)[..., ::2],
        "list": lambda v: v,
        "numpy": np.asarray,
    }[representation]
    model, kwargs, expected_tensors = _case(case, convert)
    original_kwargs = dict(kwargs)
    file_paths = None
    if case == "pi05":
        # a pi0.5 request needs a camera image
        from PIL import Image

        Image.new("RGB", (8, 8)).save(tmp_path / "camera.png")
        file_paths = {"image": [str(tmp_path / "camera.png")]}
    communicator = _Communicator()
    sender = _manager(tmp_path, "api_server", device, communicator)
    receiver = _manager(tmp_path, "worker_0", device, communicator)
    worker = PreprocessWorkerThread(
        in_queue=queue.Queue(), result_tensor_queue=queue.Queue(), out_queue=queue.Queue(),
        profile_queue=queue.Queue(), cleanup_request_queue=queue.Queue(), abort_request_queue=queue.Queue(),
        reads_done_queue=queue.Queue(), discard_tensor_queue=queue.Queue(), stop_event=threading.Event(),
        communicator=communicator, tensor_manager=sender, model=model,
    )
    try:
        outputs = _OUTPUTS.get(case, ["video"])
        worker._process_input(PreprocessInput("r", "Pick up the cup", file_paths, [], outputs, kwargs))
        request = next(msg.body for entity, msg in communicator.sent if entity == "conductor")
        for name, value in original_kwargs.items():
            assert kwargs[name] is value
            assert worker.request_model_kwargs["r"][name] is value
        for name in model.PREPROCESS_ONLY_KWARGS:
            assert name not in request.model_kwargs
        if case == "mpc":
            assert request.model_kwargs["mpc"] is True
        if case == "cosmos":
            from test_ingest_unpersist import plan_step

            plan = model.walk_plan("default", ["text"], ["video"], request.initial_signals, request.model_kwargs)
            prefill = plan[0]
            assert prefill.step_metadata["raw_action_dim"] == 7
            assert "action" not in prefill.step_metadata
            inputs = plan_step(model, plan, 0, request.initial_signals).inputs
            action_edge = next(e for e in inputs if e.name == "action_inputs")
            assert action_edge.tensor_info == request.initial_signals["action_inputs"]
            _assert_prefill_ready(model, prefill.walk, inputs)
        if case == "cosmos_policy":
            from test_ingest_unpersist import plan_step

            # Only the state's width reaches the conductor; the values ride the edge.
            assert request.model_kwargs["robot_state_dim"] == 8
            plan = model.walk_plan("default", ["text"], outputs, request.initial_signals, request.model_kwargs)
            prefill = plan[0]
            assert prefill.step_metadata["raw_action_dim"] == 8 and prefill.step_metadata["action_state_rows"] == 1
            assert prefill.step_metadata["action_chunk_size"] == 3 and prefill.step_metadata["num_frames"] == 4
            inputs = plan_step(model, plan, 0, request.initial_signals).inputs
            action_edge = next(e for e in inputs if e.name == "action_inputs")
            assert action_edge.tensor_info == request.initial_signals["action_inputs"]
            _assert_prefill_ready(model, prefill.walk, inputs)
        edges = [GraphEdge(next_node="node", name=name, tensor_info=infos)
                 for name, infos in request.initial_signals.items()]
        receiver.start_read_tensors("r", edges)
        transferred = {name: [receiver.get_tensor(i.uuid) for i in infos]
                       for name, infos in request.initial_signals.items()}
        for name, expected in expected_tensors.items():
            received = transferred[name][0]
            assert received.device == torch.device(device)
            torch.testing.assert_close(received.cpu(), expected.cpu(), check_dtype=False)
        if case == "pi05":
            # State values must survive as prompt tokens, rather than being discarded.
            prompt = bytes(transferred["text_inputs"][0].cpu().tolist()).decode()
            assert "State:" in prompt and "Action:" in prompt
    finally:
        receiver.force_cleanup_request("r")
        sender.force_cleanup_request("r")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_cosmos_worker_prepares_action_values(device):
    pytest.importorskip("diffusers")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA action preparation requires a GPU")
    from dataclasses import asdict

    from diffusers import UniPCMultistepScheduler

    from mstar.model.cosmos3.components.transformer import Cosmos3OmniTransformer
    from mstar.model.cosmos3.submodules import Cosmos3DiTSubmodule
    from mstar.model.cosmos3.tests.test_action import _cfg

    model, kwargs, _ = _case("cosmos", lambda v: torch.tensor(v, device=device))
    output = model.process_prompt("Pick up the cup", [], ["video"], **kwargs)
    conductor_kwargs = {k: v for k, v in kwargs.items() if k not in model.PREPROCESS_ONLY_KWARGS}
    conductor_kwargs.update(output.metadata)
    prefill = model.walk_plan(
        "default", ["text"], ["video"], {name: [] for name in output.new_input_tensors}, conductor_kwargs,
    )[0]
    config = _cfg()
    scheduler = UniPCMultistepScheduler.from_config(asdict(config.scheduler))
    dit = Cosmos3DiTSubmodule(Cosmos3OmniTransformer(config).to(device), config, scheduler=scheduler)
    # Run the actual worker preparation: the shorter trajectory repeats its last
    # action to fill the requested chunk, and padding beyond raw_action_dim is zero.
    # a three-token prompt, which the tokenizer-less model leaves unmeasured
    md = {**prefill.step_metadata, model.PROMPT_LENGTHS: (3, 0)}
    settings = dit._settings(md, 0, output.new_input_tensors, torch.device(device))
    action = dit._clean_action(md, settings, output.new_input_tensors, torch.device(device)).cpu()
    expected = torch.tensor([[[0.0] * 7, [0.1] * 7, [0.1] * 7]])
    torch.testing.assert_close(action[:, :, :7], expected)
    assert torch.count_nonzero(action[:, :, 7:]) == 0


def test_cosmos_prefill_without_action_has_ready_empty_input():
    from test_ingest_unpersist import plan_step

    model = Cosmos3Model("unused", skip_weight_loading=True)
    plan = model.walk_plan("default", ["text"], ["image"], {"text_inputs": []}, {})
    inputs = plan_step(model, plan, 0, {"text_inputs": []}).inputs
    _assert_prefill_ready(model, plan[0].walk, inputs)
    assert next(e for e in inputs if e.name == "action_inputs").tensor_info == []


def test_cosmos_tokenized_prompt_infers_action_width_before_routing(monkeypatch):
    from mstar.model.cosmos3.components import packing

    model, kwargs, _ = _case("cosmos", torch.tensor)
    model.tokenizer = object()
    monkeypatch.setattr(packing, "tokenize_prompt", lambda *args, **kw: ([1, 2, 3], [1, 2, 3]))
    output = model.process_prompt("Pick up the cup", [], ["video"], **kwargs)
    assert output.metadata["action_shape"] == [2, 7]
    torch.testing.assert_close(output.new_input_tensors["action_inputs"][0], kwargs["action"])


def _assert_prefill_ready(model, walk, inputs):
    graph = model.get_graph_walk_graphs()[walk]
    nodes = graph.get_nodes()
    registry = WorkerGraphStateRegistry(graph)
    for node in nodes.values():
        node._managing_registry = registry
    for edge in inputs:
        assert nodes[edge.next_node].ingest_input(edge)
    assert nodes["dit"].ready_signals.is_ready


@pytest.mark.parametrize("representation", ["cpu", "numpy", "list"])
def test_pi05_rollout_kwargs_transport_across_worker_and_wire(representation, tmp_path):
    from PIL import Image

    convert = {
        "cpu": torch.tensor,
        "numpy": np.asarray,
        "list": lambda v: v,
    }[representation]

    model = Pi05Model("unused", skip_weight_loading=True)
    model.tokenizer = _Tokenizer()
    rollout_cfg = {"sde_type": "flow_sde", "noise_level": 0.5, "sde_step": 1, "return_state": True}
    kwargs = {
        "camera_mask": convert([True, False, True]),
        "tokenized_prompt": convert([2, 11, 22, 0]),
        "tokenized_prompt_mask": convert([True, True, True, False]),
        "rollout": rollout_cfg,
    }
    original_kwargs = dict(kwargs)
    img_paths = []
    for idx in range(3):
        p = tmp_path / f"cam_{idx}.png"
        Image.new("RGB", (8, 8)).save(p)
        img_paths.append(str(p))

    communicator = _Communicator()
    sender = _manager(tmp_path, "api_server", "cpu", communicator)
    receiver = _manager(tmp_path, "worker_0", "cpu", communicator)
    worker = PreprocessWorkerThread(
        in_queue=queue.Queue(), result_tensor_queue=queue.Queue(), out_queue=queue.Queue(),
        profile_queue=queue.Queue(), cleanup_request_queue=queue.Queue(), abort_request_queue=queue.Queue(),
        reads_done_queue=queue.Queue(), discard_tensor_queue=queue.Queue(), stop_event=threading.Event(),
        communicator=communicator, tensor_manager=sender, model=model,
    )
    try:
        worker._process_input(PreprocessInput("r", None, {"image": img_paths}, [], ["action"], kwargs))
        request = next(msg.body for entity, msg in communicator.sent if entity == "conductor")
        for name, value in original_kwargs.items():
            assert kwargs[name] is value
            assert worker.request_model_kwargs["r"][name] is value
        for name in model.PREPROCESS_ONLY_KWARGS:
            assert name not in request.model_kwargs
        assert "active_camera_mask" in request.model_kwargs
        assert request.model_kwargs["active_camera_mask"] == [True, False, True]
        assert request.model_kwargs["rollout"] == rollout_cfg

        plan = model.walk_plan("default", ["image", "text"], ["action"], request.initial_signals, request.model_kwargs)
        assert [step.walk for step in plan] == [Pi05Model.ROLLOUT_WALK]
        assert plan[0].step_metadata["camera_mask"] == [True, False, True]
        assert plan[0].step_metadata["rollout"] == {
            "sde_type": "flow_sde",
            "noise_level": 0.5,
            "sde_step": 1,
            "return_state": True,
            "ignore_last": False,
        }

        edges = [
            GraphEdge(next_node="node", name=name, tensor_info=infos)
            for name, infos in request.initial_signals.items()
        ]
        receiver.start_read_tensors("r", edges)
        text_ids = receiver.get_tensor(request.initial_signals["text_inputs"][0].uuid)
        assert text_ids.tolist() == [2, 11, 22]
    finally:
        receiver.force_cleanup_request("r")
        sender.force_cleanup_request("r")
