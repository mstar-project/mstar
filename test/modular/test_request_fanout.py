"""Modular tests for RustFrontendBridge request fan-out and FanoutShare."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from mstar.api_server.entrypoint import MAX_REQUEST_ID_LEN, check_request_id
from mstar.api_server.fanout_share import FanoutShare
from mstar.api_server.rust_frontend import RustFrontendBridge
from mstar.model.base import RequestFanout


class _FakeServer:
    def __init__(self, plan_fn, *, max_concurrent_requests: int = 4):
        self.max_concurrent_requests = max_concurrent_requests
        self.model = SimpleNamespace(
            needs_request_fanout=lambda mk: bool(mk.get("fanout")),
            plan_request_fanout=plan_fn,
        )
        self.submitted: list[tuple[str, dict]] = []
        self.aborted: list[str] = []
        self._by_id: dict[str, dict] = {}
        self.in_flight = 0
        self.in_flight_at_collect: list[int] = []

    def submit_request(self, *, request_id: str, **kwargs):
        check_request_id(request_id)
        self._by_id[request_id] = kwargs
        self.submitted.append((request_id, kwargs))
        self.in_flight += 1

    async def collect_results(self, request_id: str):
        self.in_flight_at_collect.append(self.in_flight)
        mk = self._by_id[request_id]["model_kwargs"]
        try:
            if mk.get("stage") == "warmup_text":
                await asyncio.sleep(0.01)
                return [SimpleNamespace(modality="text", data=b'{"ok": true}')]
            if mk.get("stage") == "warmup_tensor":
                await asyncio.sleep(0.01)
                return [SimpleNamespace(modality="tensor", data=b"\x01\x02\x03")]
            if mk.get("hang"):
                await asyncio.sleep(10.0)
            await asyncio.sleep(0)
            idx = mk["idx"]
            payload = json.dumps({"value": idx}).encode()
            return [SimpleNamespace(modality="text", data=payload)]
        finally:
            self.in_flight -= 1

    def abort_request(self, request_id: str):
        self.aborted.append(request_id)


def _make_bridge(server: _FakeServer) -> tuple[RustFrontendBridge, list[dict]]:
    sent: list[dict] = []
    bridge = RustFrontendBridge.__new__(RustFrontendBridge)
    bridge.server = server
    bridge._keys = {}
    bridge._fanout_tasks = {}
    bridge._send = sent.append
    return bridge, sent


def test_fanout_warmup_build_items_derived_ids_and_gather():
    """Warmups run before build_items -> items, sub-request ids derive from rid, and replies gather."""

    def _plan(prompt, in_m, out_m, mk):
        del prompt, in_m, out_m, mk
        return RequestFanout(
            warmup=[
                {"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                 "model_kwargs": {"stage": "warmup_text"}},
                {"text": "", "input_modalities": ["text"], "output_modalities": ["tensor"],
                 "model_kwargs": {"stage": "warmup_tensor"}},
            ],
            items=[],
            build_items=lambda w_replies: [
                {"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                 "model_kwargs": {"idx": i, "tag": w_replies[1]}}
                for i in range(len(w_replies[1]))
            ],
            gather=lambda replies: json.dumps([json.loads(r)["value"] for r in replies]).encode(),
        )

    server = _FakeServer(_plan)
    bridge, sent = _make_bridge(server)

    asyncio.run(
        bridge._run_fanout("client-req-42", 1, {"rid": "client-req-42", "sub": 1, "output_modalities": ["text"]})
    )

    rids = [rid for rid, _ in server.submitted]
    assert len(rids) == 5
    assert all(rid.startswith("client-req-42:") for rid in rids)
    assert rids[0].endswith(":w0") and rids[1].endswith(":w1")
    assert [r.rsplit(":", 1)[-1] for r in rids[2:]] == ["r0", "r1", "r2"]
    assert len(sent) == 2 and sent[0]["t"] == "chunk" and sent[1]["t"] == "done"
    assert json.loads(sent[0]["data"].decode()) == [0, 1, 2]
    assert server.fanout_share.active == 0


def test_fanout_sub_ids_stay_within_max_request_id_len():
    """A max-length client rid still yields valid derived sub-request ids."""
    long_rid = "r" * MAX_REQUEST_ID_LEN

    def _plan(prompt, in_m, out_m, mk):
        del prompt, in_m, out_m, mk
        return RequestFanout(
            warmup=[{"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                     "model_kwargs": {"stage": "warmup_text"}}],
            items=[{"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                    "model_kwargs": {"idx": 0}}],
            gather=lambda replies: replies[0],
        )

    server = _FakeServer(_plan)
    bridge, sent = _make_bridge(server)

    asyncio.run(bridge._run_fanout(long_rid, 1, {"rid": long_rid, "sub": 1, "output_modalities": ["text"]}))
    assert len(server.submitted) == 2
    for sub_rid, _ in server.submitted:
        assert len(sub_rid) <= MAX_REQUEST_ID_LEN
        assert sub_rid.startswith("r" * 100)
        check_request_id(sub_rid)
    assert sent[-1]["t"] == "done"


def test_fanout_rechecks_fanout_share_dynamically():
    """When another fan-out joins mid-flight, the running table shrinks its in-flight window to its share."""

    def _plan(prompt, in_m, out_m, mk):
        del prompt, in_m, out_m, mk
        return RequestFanout(
            items=[
                {"text": "", "input_modalities": ["text"], "output_modalities": ["text"], "model_kwargs": {"idx": i}}
                for i in range(6)
            ],
            gather=lambda replies: json.dumps([json.loads(r)["value"] for r in replies]).encode(),
        )

    async def _run():
        gates = [asyncio.Event() for _ in range(6)]
        server = _FakeServer(_plan, max_concurrent_requests=4)
        share = server.fanout_share = FanoutShare(cap=4)

        async def _gated_collect(request_id: str):
            idx = server._by_id[request_id]["model_kwargs"]["idx"]
            try:
                await gates[idx].wait()
                return [SimpleNamespace(modality="text", data=json.dumps({"value": idx}).encode())]
            finally:
                server.in_flight -= 1

        server.collect_results = _gated_collect
        bridge, sent = _make_bridge(server)
        task = asyncio.create_task(
            bridge._run_fanout("tbl-1", 1, {"rid": "tbl-1", "sub": 1, "output_modalities": ["text"]})
        )

        # Wait for the initial 4 items to launch under share=4.
        for _ in range(20):
            if len(server.submitted) == 4:
                break
            await asyncio.sleep(0.005)
        assert len(server.submitted) == 4 and server.in_flight == 4

        # A second fan-out joins -> share drops from 4 to 2.
        share.join()
        assert share.per_request() == 2

        # Finishing item 0 (in_flight -> 3) and item 1 (in_flight -> 2) must not launch item 4 yet.
        gates[0].set()
        await asyncio.sleep(0.01)
        assert len(server.submitted) == 4 and server.in_flight == 3
        gates[1].set()
        await asyncio.sleep(0.01)
        assert len(server.submitted) == 4 and server.in_flight == 2

        # Finishing item 2 (in_flight -> 1 < 2) launches item 4; finishing item 3 launches item 5.
        gates[2].set()
        await asyncio.sleep(0.01)
        assert len(server.submitted) == 5 and server.in_flight == 2
        gates[3].set()
        await asyncio.sleep(0.01)
        assert len(server.submitted) == 6 and server.in_flight == 2

        gates[4].set()
        gates[5].set()
        await task
        assert json.loads(sent[0]["data"].decode()) == [0, 1, 2, 3, 4, 5]
        assert share.active == 1  # our request left; only the simulated second fan-out remains

    asyncio.run(_run())


def test_fanout_refusal_and_abort_cleanup():
    """ValueError returns HTTP 400; client abort cancels the task, aborts sub-requests, and leaves FanoutShare."""
    server_err = _FakeServer(lambda *_: (_ for _ in ()).throw(ValueError("too many rows")))
    bridge_err, sent_err = _make_bridge(server_err)
    asyncio.run(bridge_err._run_fanout("req-bad", 2, {"rid": "req-bad", "sub": 2, "output_modalities": ["text"]}))
    assert len(sent_err) == 1
    assert sent_err[0]["modality"] == "error" and sent_err[0]["metadata"]["status"] == 400

    server_abort = _FakeServer(lambda *_: RequestFanout(
        items=[{"text": "", "input_modalities": ["text"], "output_modalities": ["text"],
                "model_kwargs": {"hang": True, "idx": i}} for i in range(2)],
        gather=lambda r: b"{}",
    ))
    bridge_abort, _ = _make_bridge(server_abort)

    async def _cancel():
        task = asyncio.create_task(bridge_abort._run_fanout("req-abort", 3, {"rid": "req-abort", "sub": 3}))
        bridge_abort._fanout_tasks[3] = task
        await asyncio.sleep(0.02)
        assert server_abort.fanout_share.active == 1
        bridge_abort._abort({"rid": "req-abort", "sub": 3})
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_cancel())
    assert len(server_abort.aborted) == 2
    assert all(rid.startswith("req-abort:") for rid in server_abort.aborted)
    assert server_abort.fanout_share.active == 0
    assert 3 not in bridge_abort._fanout_tasks
