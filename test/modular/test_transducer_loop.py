"""The transducer's decode loop through the engine's recurrent state pool,
driven by hand the way the engine drives a node: prepare_inputs ->
declare_step -> admit -> plan -> preprocess -> forward_batched -> commit ->
check_stop, per step.

Requests of 1, 5, 17 and 30 frames join and leave at different iterations, in
both frame buckets (small ones here), in eager steps and in steps padded to a
capture bucket as a replay is. A stopped request rides along in one more
iteration, and emits nothing. Each request's tokens must equal the one-request
reference loop's. On CUDA a captured graph, replayed through the engine's runner,
must emit what the eager steps do.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.accelerator_graph_runner import dummy_rid_handle
from mstar.engine.fp32_precision import fp32_precision_scope, node_fp32_precision
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.recurrent import RecurrentStatePool
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.engine.state.adapters import node_handles, node_resources
from mstar.model.components.fastconformer import FastConformerConfig
from mstar.model.components.transducer import CHUNK, TransducerConfig, TransducerHead
from mstar.model.parakeet.config import (
    DECODE_LOOP,
    NUM_FRAMES,
    PROMPT_ID,
    TRANSDUCER_STATE,
    WALK,
    ParakeetModelConfig,
)
from mstar.model.parakeet.parakeet_model import ParakeetModel
from mstar.model.parakeet.submodules import TransducerSubmodule, _batch_sizes
from mstar.model.submodule_base import BatchedModelOutput, HostRows, ModelInputsFromEngine, engine_step

BUCKETS = (8, 32)
# steps an iteration, fewer than the node's CHUNK, so that requests span several iterations
TEST_CHUNK = 16
# (iteration the request joins at, its frames): 1 and 5 in the narrow bucket, 17 and 30 in the wide one
ARRIVALS = ((0, 17), (0, 1), (1, 30), (2, 5), (2, 30), (3, 1), (3, 17), (5, 5), (6, 30), (8, 1))
# 5 usable, fewer than the requests: slots are freed and handed out again
MAX_SLOTS = 6


@pytest.fixture(autouse=True)
def _one_thread():
    # token lists compare exactly, and CPU GEMMs can round differently with
    # the intra-op thread count
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# -- heads and clips -------------------------------------------------------------

def _head(durations, num_prompts=0, seed=0) -> TransducerHead:
    torch.manual_seed(seed)
    config = TransducerConfig(
        encoder_hidden_size=24, hidden_size=16, num_layers=2, vocab_size=11, blank_token_id=10,
        start_token_id=10, durations=durations, max_symbols_per_step=3,
        num_prompts=num_prompts, prompt_intermediate_size=20 if num_prompts else 0,
    )
    head = TransducerHead(config).eval()
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.5)
        # make blank likely enough that sequences end with a mix of both
        head.joint.head.bias[config.blank_token_id] += 1.0
    return head


def _reference(head: TransducerHead, states: torch.Tensor, prompt_id=None) -> list[int]:
    """One request, written as the papers state it."""
    cfg = head.config
    frames = head.project_frames(states[None], None if prompt_id is None else torch.tensor([prompt_id]))[0]
    h = c = torch.zeros(1, cfg.num_layers, cfg.hidden_size)
    out, h, c = head.decoder(torch.tensor([cfg.start_token_id]), h, c)
    t, tokens, at_frame = 0, [], 0
    while t < frames.shape[0]:
        logits = head.joint.head(F.relu(frames[t] + out[0]))
        token = int(logits[:cfg.vocab_size].argmax())
        if cfg.durations:
            step = cfg.durations[int(logits[cfg.vocab_size:].argmax())]
            if token == cfg.blank_token_id and step == 0:
                step = 1
        else:
            step = 1 if token == cfg.blank_token_id else 0
        # NeMo: a frame takes max_symbols tokens, then the cursor moves on
        at_frame = at_frame + 1 if token != cfg.blank_token_id and step == 0 else 0
        if at_frame >= cfg.max_symbols_per_step:
            step, at_frame = 1, 0
        if token != cfg.blank_token_id:
            tokens.append(token)
            out, h, c = head.decoder(torch.tensor([token]), h, c)
        t += step
    return tokens


def _random(durations, arrivals=ARRIVALS):
    head = _head(durations, seed=6)
    generator = torch.Generator().manual_seed(7)
    return head, [torch.randn(n, 24, generator=generator) for _, n in arrivals]


def _never_blank(durations):
    """Every frame emits until NeMo's guard moves the cursor on: max_symbols
    tokens per frame, through TDT's duration 0 as well as RNN-T."""
    head, clips = _random(durations)
    cfg = head.config
    with torch.no_grad():
        head.joint.head.bias[cfg.blank_token_id] = -1e4
        if cfg.durations:
            head.joint.head.bias[cfg.vocab_size] = 1e4  # duration 0
    return head, clips


def _blank_runs(durations):
    """Blank (TDT: for one frame) wherever hidden unit 0 is quiet and token 4
    (TDT: for zero frames) where it is loud: emissions at a window's edges,
    after blank runs longer than a window, and at a clip's last frame."""
    head = _head(durations, seed=9)
    cfg = head.config
    with torch.no_grad():
        head.joint.head.bias[:cfg.vocab_size] = -1e4
        head.joint.head.bias[cfg.blank_token_id] = 0.0
        head.joint.head.weight[4, 0] = 1e3
        if cfg.durations:
            head.joint.head.bias[cfg.vocab_size + 1] = 50.0
            head.joint.head.weight[cfg.vocab_size, 0] = 1e3
        head.encoder_projector.weight.zero_()
        head.encoder_projector.bias.zero_()
        head.encoder_projector.weight[0, 0] = 1.0
    loud = {1: [], 5: [4], 17: [7, 8, 9, 10, 16], 30: [0, 3, 4, 11, 22, 29]}
    clips = []
    for _, n in ARRIVALS:
        clip = torch.zeros(n, 24)
        clip[loud[n], 0] = 100.0
        clips.append(clip)
    return head, clips


SCENARIOS = {"random": _random, "never_blank": _never_blank, "blank_runs": _blank_runs}


# -- the node, its pool and a step runner ------------------------------------------

def _info(rid: int, num_frames: int, iterations: int = 0, prompt_id: int | None = None) -> CurrentForwardPassInfo:
    return CurrentForwardPassInfo(
        request_id=f"r{rid}", graph_walk=WALK, fwd_index=0, random_seed=0, max_tokens=2048, rid_handle=rid,
        step_metadata={NUM_FRAMES: num_frames, PROMPT_ID: prompt_id},
        dynamic_loop_iter_counts={DECODE_LOOP: iterations},
    )


class Harness:
    """What the engine does for one node: the model's pool declaration with
    a YAML's max_slots, a step runner over it, and the submodule."""

    def __init__(self, head, device: str = "cpu", compile_step: bool = False, max_slots: int = MAX_SLOTS):
        model = object.__new__(ParakeetModel)
        model.config = ParakeetModelConfig("parakeet_tdt", FastConformerConfig(), head.config)
        (spec,) = node_resources(model)
        spec.apply_yaml_overrides(max_slots=max_slots)
        self.device = torch.device(device)
        self.pool = RecurrentStatePool.build(spec, EngineResourceInfo(device=self.device))
        self.resources = {TRANSDUCER_STATE: self.pool}
        self.runner = StepRunner(self.resources, node_resources={"transducer": [TRANSDUCER_STATE]})
        self.node = TransducerSubmodule(head, compile_step=compile_step, frame_buckets=BUCKETS, chunk=TEST_CHUNK)
        # as the engine does at load
        self.node.requires_grad_(False)
        self.node.bind_node_resources(self.resources)
        self.node.bind_node_state(node_handles(model, "transducer", self.resources))
        self.configs = {
            cfg.additional_key_info: cfg for cfg in self.node.get_accelerator_graph_configs(self.device)
        }
        self.precision = node_fp32_precision("transducer", self.node)
        # each request's encoder output, which the loop re-injects every iteration
        self.states: dict[int, torch.Tensor] = {}
        self.prompts: dict[int, int | None] = {}
        self.iterations: dict[int, int] = {}
        # the replay slot the next step leases, rotated as the engine does
        self.slot = 0

    def _drive(self, walk, inputs, infos, ctx: StepContext, forward=None) -> BatchedModelOutput:
        rids = list(ctx.padded_request_ids)
        step = engine_step(self.node, walk, rids, inputs, slot_lease=ctx.slot_lease, per_request_info=infos)
        step.set_ctx(ctx)
        assert self.runner.admit(step).ok
        self.runner.plan(step)
        engine_inputs = ModelInputsFromEngine(
            request_ids=rids, per_request_info=infos, resources=self.resources,
            captured=ctx.slot_lease is not None, step=step,
        )
        preprocessed = self.node.preprocess(walk, engine_inputs, inputs)
        step.begin_calls()
        with fp32_precision_scope(self.precision):
            if forward is None:
                out = self.node.forward_batched(walk, engine_inputs=engine_inputs, **preprocessed)
            else:
                out = forward(preprocessed)
        if forward is None:
            step.check_calls()
        step.end_calls()
        self.runner.commit(step)
        return BatchedModelOutput.coerce(out)

    def join(self, rids: list[int], clips: list[torch.Tensor], prompts: list[int | None]) -> None:
        """Open the requests, each with its encoder output."""
        for rid, clip, prompt in zip(rids, clips, prompts, strict=True):
            self.runner.ingest_request(rid)
            self.states[rid], self.prompts[rid], self.iterations[rid] = clip.to(self.device), prompt, 0

    def _decode_inputs(self, rids):
        infos = {
            rid: _info(rid, self.states[rid].shape[0], self.iterations[rid], self.prompts[rid]) for rid in rids
        }
        inputs = [self.node.prepare_inputs(WALK, infos[rid], {"encoder_states": [self.states[rid]]}) for rid in rids]
        return infos, inputs

    def iterate(self, rids: list[int], padded_to: int | None = None, runner=None) -> tuple[dict, set]:
        """One decode iteration of one capture group: eager, padded to a
        capture's ``padded_to`` rows as a replay is (``forward_batched`` run
        directly), or replayed by ``runner``. -> each request's tokens, and the
        requests check_stop ends."""
        infos, inputs = self._decode_inputs(rids)
        bucket = self.node.cg_key_info(WALK, infos)
        assert bucket == inputs[0].resource_step_info
        if runner is not None:
            out = self._replay(runner, rids, infos, inputs, bucket)
        elif padded_to is not None:
            lease = SlotLease(slot=0, bucket=BucketKey(WALK, padded_to, padded_to, bucket))
            padding = [dummy_rid_handle(f"__cg_transducer_{bucket}_slot0_{i}__") for i in range(len(rids), padded_to)]
            inputs = [*inputs, *self.configs[bucket].get_node_inputs(len(padding), 0)]
            ctx = StepContext(request_ids=list(rids), graph_walk=WALK, slot=0, capture=False, slot_lease=lease)
            ctx.set_padded_rids([*rids, *padding])
            out = self._drive(WALK, inputs, infos, ctx)
        else:
            ctx = StepContext(request_ids=list(rids), graph_walk=WALK, slot=0, capture=False)
            out = self._drive(WALK, inputs, infos, ctx)
        tokens = out.row_outputs["tokens"][:len(rids)].cpu()
        # one tensor: the engine clones it once, and the client's copy is the stop check's host copy
        assert out.check_stop_buffers["tokens"] is out.row_outputs["tokens"]
        host = HostRows(request_ids=tuple(rids), buffers={"active": out.check_stop_buffers["active"].cpu()})
        stops = self.node.check_stop_batched(rids, infos, host)
        assert all(loops == {DECODE_LOOP} for loops in stops.values())
        for rid in rids:
            self.iterations[rid] += 1
        return dict(zip(rids, tokens.tolist(), strict=True)), set(stops)

    def _replay(self, cg, rids, infos, inputs, bucket):
        """The engine's ``_exec_single`` under a lease: pad, declare, admit, plan,
        preprocess, stage and replay, commit, release."""
        lease = cg.lease_slot(WALK, bs=len(rids), slot=self.slot, num_tokens=len(rids), cg_key_info=bucket)
        self.slot += 1
        assert lease is not None, f"no capture for {len(rids)} rows of bucket {bucket}"
        padded = cg.pad_inputs(lease, inputs)
        ctx = StepContext(request_ids=list(rids), graph_walk=WALK, slot=lease.slot, capture=False,
                          slot_lease=lease)
        ctx.set_padded_rids(cg.step_ids(lease, list(rids)))
        try:
            return self._drive(
                WALK, padded, cg.step_metadata(lease, list(rids), infos), ctx,
                forward=lambda preprocessed: cg.run_forward(lease, preprocessed),
            )
        finally:
            cg.release(lease, len(rids))

    def leave(self, rid: int) -> None:
        self.runner.remove_request(rid)
        self.node.cleanup_request(rid)
        del self.states[rid], self.prompts[rid], self.iterations[rid]


def _run(harness: Harness, clips, mode, runner=None, arrivals=ARRIVALS, prompts=None) -> dict[int, list[int]]:
    """Every request of ``arrivals`` through its decode loop. A request joins
    when a slot is free (the conductor's queue), each iteration runs one step
    per frame bucket, and a request check_stop ends runs one more iteration
    whose tokens are dropped."""
    prompts = prompts or [None] * len(arrivals)
    out: dict[int, list[int]] = {}
    waiting = list(range(len(arrivals)))
    live: list[int] = []
    stopped: set[int] = set()
    for iteration in range(200):
        joining = []
        for rid in list(waiting):
            if arrivals[rid][0] <= iteration and len(live) + len(joining) < harness.pool.config.usable_slots:
                waiting.remove(rid)
                joining.append(rid)
        if joining:
            harness.join(joining, [clips[rid] for rid in joining], [prompts[rid] for rid in joining])
            live += joining
            out.update({rid: [] for rid in joining})
        if not live and not waiting:
            break
        groups: dict[int | None, list[int]] = {}
        for rid in live:
            groups.setdefault(harness.node._bucket(harness.states[rid].shape[0]), []).append(rid)
        newly_stopped = set()
        for group, (bucket, rids) in enumerate(sorted(groups.items())):
            padded_to = None
            if mode == "replay" or (mode == "mixed" and (iteration + group) % 2 == 0):
                padded_to = next(bs for bs in _batch_sizes(bucket) if bs >= len(rids))
            tokens, stops = harness.iterate(rids, padded_to=padded_to, runner=runner)
            for rid in rids:
                if rid in stopped:
                    # an iteration after the stop: dropped, and it emits nothing
                    assert all(token == -1 for token in tokens[rid])
                else:
                    out[rid] += [token for token in tokens[rid] if token >= 0]
            newly_stopped |= stops - stopped
        for rid in stopped:
            live.remove(rid)
            harness.leave(rid)
        stopped = newly_stopped
    assert not live and not waiting, "the loop did not finish"
    assert harness.pool.num_free_slots == harness.pool.config.usable_slots
    return out


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
@pytest.mark.parametrize("durations", [[0, 1, 2, 3, 4], []], ids=["tdt", "rnnt"])
@pytest.mark.parametrize("mode", ["eager", "replay", "mixed"])
def test_loop_matches_the_reference(scenario, durations, mode):
    head, clips = SCENARIOS[scenario](durations)
    with torch.no_grad():
        got = _run(Harness(head), clips, mode)
        lengths = [clip.shape[0] for clip in clips]
        expected = [_reference(head, clip) for clip in clips]
    for rid in range(len(clips)):
        assert got[rid] == expected[rid], (rid, lengths[rid])
    assert sum(map(len, expected)) > len(clips), "the head emitted almost nothing; the test would be vacuous"
    if scenario == "never_blank":
        assert [len(tokens) for tokens in expected] == [head.config.max_symbols_per_step * n for n in lengths]


def test_each_request_decodes_under_its_own_prompt():
    """Nemotron's language prompt reaches every step from the step metadata:
    requests with different prompts in one batch each get the reference's
    tokens for theirs."""
    head = _head([], num_prompts=4, seed=3)
    _, clips = _random([])
    prompts = [rid % 4 for rid in range(len(clips))]
    with torch.no_grad():
        got = _run(Harness(head), clips, "mixed", prompts=prompts)
        expected = [_reference(head, clip, prompt) for clip, prompt in zip(clips, prompts, strict=True)]
        unprompted = [_reference(head, clip, 0) for clip in clips]
    assert [got[rid] for rid in range(len(clips))] == expected
    assert expected != unprompted, "the prompt changed nothing; the test would be vacuous"


def test_a_step_run_row_by_row_feeds_the_stop_check():
    """``forward``, which the engine runs for a step it doesn't batch, hands
    the per-request stop check the active flag beside the tokens."""
    head, clips = _never_blank([])
    harness = Harness(head)
    # one frame: max_symbols tokens, then the cursor moves past it
    harness.join([0], [clips[1]], [None])
    infos, inputs = harness._decode_inputs([0])
    step = engine_step(harness.node, WALK, [0], inputs, per_request_info=infos)
    step.set_ctx(StepContext(request_ids=[0], graph_walk=WALK, slot=0, capture=False))
    assert harness.runner.admit(step).ok
    harness.runner.plan(step)
    engine_inputs = ModelInputsFromEngine(
        request_ids=[0], per_request_info=infos, resources=harness.resources, captured=False, step=step,
    )
    step.begin_calls()
    with torch.no_grad(), fp32_precision_scope(harness.precision):
        out = harness.node.forward(WALK, engine_inputs, **harness.node.preprocess(WALK, engine_inputs, inputs))
    step.check_calls()
    step.end_calls()
    harness.runner.commit(step)
    assert out.keys() == {"tokens", "active"}
    assert [token for token in out["tokens"][0][0].tolist() if token >= 0] == _reference(head, clips[1])
    assert harness.node.check_stop(0, infos[0], out) == {DECODE_LOOP}


def test_the_loop_cap_covers_the_most_steps_a_clip_takes():
    """The runtime ends a request's loop at its cap: past the most steps a clip
    can take, so active ends it first; the stop check reads only active."""
    head, clips = _never_blank([])
    cfg = head.config
    for n in (1, 5, 17, 30):
        steps = cfg.max_symbols_per_step * n  # every frame at the guard, the most it takes
        assert (cfg.decode_iterations(n) - 1) * CHUNK < steps <= cfg.decode_iterations(n) * CHUNK
    model = object.__new__(ParakeetModel)
    model.config = ParakeetModelConfig("parakeet_rnnt", FastConformerConfig(), cfg)
    assert model.get_loop_caps(**{NUM_FRAMES: 30}) == {DECODE_LOOP: cfg.decode_iterations(30)}
    assert model.get_loop_caps() == {}
    node = TransducerSubmodule(head, compile_step=False, frame_buckets=BUCKETS)
    info = _info(0, 30, iterations=cfg.decode_iterations(30) - 1)
    assert node.check_stop(0, info, {"active": [torch.tensor([True])]}) == set()
    assert node.check_stop(0, info, {"active": [torch.tensor([False])]}) == {DECODE_LOOP}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captures CUDA graphs")
@pytest.mark.parametrize("durations", [[0, 1, 2, 3, 4], []], ids=["tdt", "rnnt"])
@pytest.mark.parametrize("bs", [1, 3, 64])
def test_captured_iterations_match_eager(durations, bs):
    """The engine's runner captures one graph per frame bucket and batch size
    over the pool's capture addressing and replays it for batches of
    different requests: the same tokens as eager steps of the compiled step.
    ``bs`` requests of the wide bucket start together; two narrow ones join
    later."""
    import gc

    from mstar.distributed.communication import CommGroup, JointGroups
    from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner

    arrivals = tuple((0, 9 + 7 * i % 22) for i in range(bs)) + ((2, 5), (3, 1))
    head, clips = _random(durations, arrivals)
    head = head.cuda()
    # an earlier test's graphs freed by the collector mid-capture would void it
    gc.collect()
    with torch.no_grad():
        eager = _run(Harness(head, "cuda", compile_step=True, max_slots=bs + 3), clips, "eager", arrivals=arrivals)
        harness = Harness(head, "cuda", compile_step=True, max_slots=bs + 3)
        assert harness.node._step is not head.step, "the captures should replay the compiled step"
        cg = AcceleratorGraphRunner(
            submodule_name="transducer", submodule=harness.node, resources=harness.resources,
            step_runner=harness.runner, device=torch.device("cuda", 0), autocast_dtype=None,
            joint_comm_group=JointGroups(CommGroup.trivial(), CommGroup.trivial(), CommGroup.trivial()),
            num_slots=2, head_shards=1,
        )
        with fp32_precision_scope(harness.precision):
            cg.warmup_and_capture(None)
        assert not cg.dropped_buckets
        captured = _run(harness, clips, "replay", runner=cg, arrivals=arrivals)
    assert captured == eager
    assert sum(map(len, eager.values())) > len(eager), "the random head emitted nothing; the test would be vacuous"


def test_a_fresh_row_starts_from_the_prediction_network_after_the_start_token(monkeypatch):
    """The start state comes from the weights, so a zero start would decode from the wrong LSTM state with no error."""
    head, clips = _never_blank([])
    harness = Harness(head)
    harness.join([0], [clips[1]], [None])
    seen = {}
    advance = head.advance

    def spy(states, lengths, state, *args):
        seen.update({name: value.clone() for name, value in state.items()})
        return advance(states, lengths, state, *args)

    monkeypatch.setattr(head, "advance", spy)
    infos, inputs = harness._decode_inputs([0])
    ctx = StepContext(request_ids=[0], graph_walk=WALK, slot=0, capture=False)
    with torch.no_grad():
        harness._drive(WALK, inputs, infos, ctx)
    start = harness.node._start
    assert torch.equal(seen["dec_out"][0], start["dec_out"]) and torch.equal(seen["h"][0], start["h"])
    assert seen["dec_out"].abs().sum() > 0, "the prediction network's output should not be zeros, or this tests nothing"


def test_written_out_lstm_matches_nn_lstm():
    head = _head([], seed=4)
    torch.manual_seed(5)
    tokens = torch.randint(0, 10, (3,))
    h, c = torch.randn(3, 2, 16), torch.randn(3, 2, 16)
    with torch.no_grad():
        out, h1, c1 = head.decoder(tokens, h, c)
        lstm = torch.nn.LSTM(16, 16, num_layers=2, batch_first=True)
        lstm.load_state_dict(head.decoder.lstm.state_dict())
        ref, (h2, c2) = lstm(
            head.decoder.embedding(tokens)[:, None], (h.transpose(0, 1).contiguous(), c.transpose(0, 1).contiguous()),
        )
    assert torch.allclose(out, head.decoder.decoder_projector(ref[:, 0]), atol=1e-6)
    assert torch.allclose(h1, h2.transpose(0, 1), atol=1e-6) and torch.allclose(c1, c2.transpose(0, 1), atol=1e-6)


def test_the_node_decodes_in_full_fp32(monkeypatch):
    """The engine runs fp32 GEMMs in TF32. The transducer node asks it for full
    fp32 around its forward and capture, and computes its start state in full
    fp32 too, then puts the setting back."""
    head = _head([0, 1, 2, 3, 4])
    seen = []
    decoder = head.decoder.forward

    def spy(*args):
        seen.append(torch.get_float32_matmul_precision())
        return decoder(*args)

    monkeypatch.setattr(head.decoder, "forward", spy)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        node = TransducerSubmodule(head, compile_step=False)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)
    assert seen == ["highest"]
    assert node_fp32_precision("transducer", node).matmul == "highest"
