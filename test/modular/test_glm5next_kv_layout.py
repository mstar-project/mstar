"""GLM-5.3-Flash's paged KV layout, through the real conductor: each request is held to the
cache rows its prompt leaves, and under MTP a decode step counts its whole k + 1 block, which
the holed pool keeps."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

import pytest
import yaml
from test_glm_configs import LONG, _config
from test_kv_layout_intake import _Comm, _preprocess, _ScriptDoneError

import mstar.conductor.conductor as conductor_mod
from mstar.conductor.conductor import Conductor
from mstar.engine.state.adapters import kv_layouts
from mstar.model.base import serving_resources
from mstar.model.glm5_next.config import KV_CACHE
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel
from mstar.utils.ipc_format import ConductorMessage, ConductorMessageType, NewRequestConductor, SetupDone
from mstar.validation.resources import _undeclared_pools, _unknown_prefix_walks

PROMPT = len("hello")  # _preprocess's prompt, a token per byte

_K = pytest.mark.parametrize("k", [0, 3], ids=["plain", "mtp"])


def _model(**kwargs) -> Glm5NextModel:
    return Glm5NextModel(model_path_hf="", tokenizer_mode="byte", **kwargs)


def _rows(model: Glm5NextModel) -> int:
    """The cache rows a request may hold: the latent pool's, ``max_len`` for each verify block's row."""
    (pool,) = (spec for spec in serving_resources(model, {}) if spec.resource_key == KV_CACHE)
    return pool.config.max_seq_len


def _conduct(model: Glm5NextModel, model_kwargs: dict, tmp_path, monkeypatch, config: dict | None = None) -> list:
    """What the real conductor sends for one request: a NEW_REQUEST, or its refusal. ``config`` is the serving
    config, by default the model's window on one rank."""
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config or {
        "max_seq_len": model.config.max_seq_len, "node_groups": [{"node_names": ["LLM"], "ranks": [0]}],
    }))
    comm = _Comm()
    monkeypatch.setattr(Conductor, "_launch_workers", lambda self: None)
    monkeypatch.setattr(conductor_mod, "make_communicator", lambda **kw: comm)
    conductor = Conductor(model, str(path), socket_path_prefix=str(tmp_path / "s"))
    comm.batches.extend([
        [ConductorMessage(ConductorMessageType.SETUP_DONE, SetupDone(w)) for w in conductor.worker_ids],
        [ConductorMessage(ConductorMessageType.NEW_REQUEST, NewRequestConductor(
            request_id="r", initial_signals={}, initial_input_modalities=["text"],
            initial_output_modalities=["text"], input_metadata={}, model_kwargs=model_kwargs,
        ))],
    ])

    def poll():
        if not comm.batches:
            raise _ScriptDoneError

    conductor._poll_worker_liveness = poll
    with pytest.raises(_ScriptDoneError):
        conductor.run()
    return comm.sent


def _dispatched(sent: list):
    [new_request] = [msg.body for msg in sent if getattr(msg.message_type, "name", "") == "NEW_REQUEST"]
    return new_request


def _failed(sent: list) -> list[int]:
    return [msg.body.status for msg in sent if getattr(msg, "message_type", None) == "request_failed"]


@_K
def test_the_label_is_declared_and_grows_by_the_block(k):
    model = _model(mtp_num_draft_tokens=k)

    assert list(_undeclared_pools(serving_resources(model, {}), model)) == []
    assert list(_unknown_prefix_walks(model)) == []
    state_layout = model.process_prompt("hello", ["text"], ["text"]).metadata["state_layout"]
    layout = state_layout[KV_CACHE]["main"]
    assert [(span.walk, span.length) for span in layout.spans] == [("prefill", PROMPT)]
    # the model counts the entry a step keeps; the holed latents' storage makes it the whole block
    assert layout.growth == (("decode_loop", 1),)
    assert kv_layouts(model.declare_state(), state_layout, {})[KV_CACHE]["main"].growth == (("decode_loop", k + 1),)


def test_a_request_that_asks_no_length_fills_the_cache_rows(tmp_path, monkeypatch):
    model = _model()
    rows = _rows(model)
    assert rows == model.config.context_limit

    new_request = _dispatched(_conduct(model, _preprocess(model, {}, KV_CACHE), tmp_path, monkeypatch))

    cap = new_request.loop_caps["decode_loop"]
    # each decode step stores one row
    assert PROMPT + cap == rows
    assert cap <= model.max_decode_steps()
    assert new_request.request_info.max_tokens == cap + 1


@pytest.mark.parametrize(
    "kwargs", [{}, {"dsa_long_context": True, "max_seq_len": 8192}], ids=["holed", "rewound"],
)
def test_under_mtp_a_request_that_asks_no_length_runs_to_the_most_max_tokens_may_ask(tmp_path, monkeypatch, kwargs):
    """MTP decode stops two verify blocks short of the window, where process_prompt holds a max_tokens. A request
    that names none is capped there too, so its reply ends on its count ("length") and not on the device's stop short
    of a cap the cache rows sized ("stop")."""
    model = _model(mtp_num_draft_tokens=3, **kwargs)
    room = model.config.context_limit - 2 * 4 + 1 - PROMPT

    new_request = _dispatched(_conduct(model, _preprocess(model, {}), tmp_path, monkeypatch))

    assert new_request.request_info.max_tokens == room
    # the prefill emits the first token
    assert new_request.loop_caps["decode_loop"] == room - 1


def test_a_request_with_no_max_tokens_reserves_the_long_context_window(tmp_path, monkeypatch):
    """On the 1M deployment glm.mdx gives (glm5_next_tp8.yaml with its long-context override) a request that names
    no max_tokens may run to the end of the window, and the footprint the conductor sends each rank, which its pool
    reserves at admission, is the whole window. No deployment budget cuts it short."""
    config = _config("glm5_next_tp8.yaml", (LONG,))
    model = _model(**config["model_kwargs"])
    rows = _rows(model)
    assert rows == config["max_seq_len"]

    sent = _conduct(model, _preprocess(model, {}, KV_CACHE), tmp_path, monkeypatch, config)

    new_requests = [msg.body for msg in sent if getattr(msg.message_type, "name", "") == "NEW_REQUEST"]
    assert len(new_requests) == sum(len(group["ranks"]) for group in config["node_groups"])
    for new_request in new_requests:
        # the prefill emits the first token, and each decode step stores one row
        assert new_request.request_info.max_tokens == rows - PROMPT + 1
        kv = new_request.request_info.resource_configs[KV_CACHE]
        assert {label: layout.positions(kv.loop_caps) for label, layout in kv.kv_layout.items()} == {"main": rows}


@_K
def test_the_most_tokens_the_context_holds_are_admitted(tmp_path, monkeypatch, k):
    """The rows rejected drafts take never refuse a request the context holds: the room is
    the window's after the prompt, under MTP two verify blocks short of it."""
    model = _model(mtp_num_draft_tokens=k)
    max_tokens = model.config.context_limit - PROMPT - (2 * (k + 1) - 1 if k else 0)

    sent = _conduct(model, _preprocess(model, {"max_output_tokens": max_tokens}, KV_CACHE), tmp_path, monkeypatch)

    assert _failed(sent) == []
    # the prefill emits the first token
    assert _dispatched(sent).loop_caps["decode_loop"] == max_tokens - 1


@pytest.mark.parametrize("past", [0, 1])
def test_mtp_refuses_a_max_tokens_the_window_cant_hold(past):
    """Under MTP decode stops two verify blocks short of the window, inside the rows the
    conductor holds a request to, so process_prompt refuses a max_tokens past that (a 400)
    rather than cut it short."""
    model = _model(mtp_num_draft_tokens=3)
    prompt = "x" * 1000
    room = model.config.context_limit - 2 * 4 + 1 - len(prompt)
    if past:
        with pytest.raises(ValueError, match=f"emits at most {room} tokens"):
            model.process_prompt(prompt, ["text"], ["text"], max_output_tokens=room + 1)
    else:
        model.process_prompt(prompt, ["text"], ["text"], max_output_tokens=room)


@pytest.mark.parametrize("past", [0, 1])
def test_max_tokens_past_the_rows_its_prompt_leaves_is_a_400(tmp_path, monkeypatch, past):
    """Without MTP the conductor refuses it; under MTP the window binds first."""
    model = _model()
    # the prompt's rows and a row per decode step fill the cache; the last token is never stored
    fits = _rows(model) - PROMPT + 1

    sent = _conduct(model, _preprocess(model, {"max_output_tokens": fits + past}, KV_CACHE), tmp_path, monkeypatch)

    assert _failed(sent) == ([400] if past else []), f"max_tokens {fits + past}"
    if not past:
        _dispatched(sent)
