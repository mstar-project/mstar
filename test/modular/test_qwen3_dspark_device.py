"""Qwen3 with a DSpark drafter on CUDA: a tiny random target and drafter on the real `Engine` with the device's own
kernels (FlashInfer's paged attention and its draft block, the fused q/k-norm RoPE K/V writes, the sampler's
verify), eager and captured, in bfloat16 under autocast. What a served 8B model would otherwise be the first to run:
the capture of a verify step (propose, target, verify, settle and observe in one graph) and the settle under it.

Two models. Random weights, whose greedy tokens and drafts must match the dense float64 recomputation on the same
weights up to the margin rule: where the two first differ, the oracle's top-2 gap is a near tie a bfloat16 step may
flip; with the oracle's own continuation forced as drafts, blocks are accepted whole and the same rule checks what
each settle kept. And a chain, whose target's next token is a fixed function of the current one and whose drafter
proposes the token plus one, right except where the chain skips: its tokens and every step's accepted count are exact,
so every accepted count runs inside the graphs.

`test_qwen3_dspark.py` covers the same on the CPU.
"""
from __future__ import annotations

import collections
import gc
import sys

import pytest
import torch

sys.path.insert(0, ".")

from qwen3_dspark_cpu import (  # noqa: E402
    STOP,
    Driver,
    build_node,
    copy_weights,
    dense_target,
    engine,
    make_model,
    patch_cpu,
    reference_drafts,
    reference_greedy,
    write_checkpoints,
)

VOCAB = 512
# head size 128, which FlashInfer runs
SHAPES = dict(hidden_size=256, num_attention_heads=2, num_key_value_heads=1, head_dim=128, intermediate_size=512,
              vocab_size=VOCAB)
PROMPTS = {1: [5, 9, 2, 7, 11, 3], 2: [17], 3: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 4: [88, 90]}
MAX = 24
K = 3
# the top-2 gap below which a bfloat16 step may pick the other token
MARGIN = 0.1


def _cuda_reason() -> str | None:
    if not torch.cuda.is_available():
        return "needs CUDA"
    try:
        import flashinfer  # noqa: F401
    except ImportError:
        return "needs flashinfer"
    return None


pytestmark = pytest.mark.skipif(_cuda_reason() is not None, reason=str(_cuda_reason()))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from mstar.model.qwen3.submodules import Qwen3LMSubmodule

    patch_cpu(monkeypatch, flashinfer=False)
    # a few captures, not the production ladders
    monkeypatch.setattr(Qwen3LMSubmodule, "DECODE_CAPTURE_BATCH_SIZES", [1, 2, 4, 8])
    monkeypatch.setattr(Qwen3LMSubmodule, "PREFILL_CAPTURE_BATCH_SIZES", [1, 2, 4, 8])
    monkeypatch.setattr(Qwen3LMSubmodule, "PREFILL_TOKEN_BUCKETS", [64, 128])
    monkeypatch.setattr(Qwen3LMSubmodule, "MIXED_CAPTURE_BATCH_SIZES", [4, 8])


def _checkpoints(tmp_path, **dspark):
    return write_checkpoints(tmp_path, target={**SHAPES, "torch_dtype": "bfloat16"},
                             dspark={**SHAPES, "dtype": "bfloat16", **dspark})


class _Probe:
    """Each verify step's real drafts, copied into a buffer by the drafter's ``propose``: a copy a captured graph
    records and replays, so a replayed step's drafts are read as an eager one's."""

    def __init__(self, rows: int = 8):
        self.buf = torch.zeros(rows, K, dtype=torch.long, device="cuda")

    def __call__(self, sub) -> None:
        drafter, buf = sub.drafter, self.buf
        real = drafter.propose

        def propose(anchor):
            drafts = real(anchor)
            buf[: drafts.shape[0]].copy_(drafts)
            return drafts

        drafter.propose = propose


class _Force:
    """Drafts the oracle's own greedy continuation from a buffer the driver fills before each step, which a replayed
    step reads as an eager one does. Most blocks are then accepted whole, so a settle that kept a wrong count changes
    the context the next tokens see."""

    def __init__(self, model, rows: int = 8):
        self.model, self.want = model, {}
        self.buf = torch.zeros(rows, K, dtype=torch.long, device="cuda")

    def __call__(self, sub) -> None:
        self.ref = _oracle(self.model, sub).model
        self.want = {rid: reference_greedy(self.ref, prompt, MAX + K) for rid, prompt in PROMPTS.items()}
        drafter, buf = sub.drafter, self.buf
        real = drafter.propose

        def propose(anchor):
            drafts = real(anchor)
            return drafts.copy_(buf[: drafts.shape[0]])

        drafter.propose = propose

    def fill(self, rids, out) -> None:
        for rid in rids:
            at = len(out[rid])
            if out[rid] != self.want[rid][:at]:
                # a near tie went the other way: from here on, the oracle's continuation of this reply
                self.want[rid] = out[rid] + reference_greedy(self.ref, PROMPTS[rid] + out[rid], MAX + K - at)
        rows = [(self.want[rid][len(out[rid]):] + [0] * K)[:K] for rid in rids]
        self.buf[: len(rids)].copy_(torch.tensor(rows))


class _ProbedDriver(Driver):
    """Keeps each verify row's anchor position and drafts, and whether each decode step replayed a capture."""

    def __init__(self, eng, model, probe: _Probe | None, force: _Force | None = None):
        super().__init__(eng, model)
        self.probe, self.force, self.drafts, self.replayed = probe, force, [], []
        real = eng.reserve_replay_slot

        def reserve(batch):
            lease = real(batch)
            if batch.step_context.graph_walk == "decode":
                self._leased = lease is not None
            return lease

        eng.reserve_replay_slot = reserve

    def step(self, rids):
        anchors = {rid: self.anchor_at(rid) for rid in rids}
        if self.force is not None:
            self.force.fill(rids, self.out)
        self._leased = False
        stopped = super().step(rids)
        self.replayed.append(self._leased)
        if self.probe is not None:
            drafts = self.probe.buf[: len(rids)].cpu()
            self.drafts += [(rid, anchors[rid], drafts[i].tolist()) for i, rid in enumerate(rids)]
        return stopped


def _run(model, prompts, captured: bool, prepare=None, batched: bool = True, force: _Force | None = None,
         ahead: bool | None = None):
    """``model``'s replies, driven a step at a time. An asynchronous node's captured steps read each anchor on the
    device and settle two commits late, as when planned ahead; `Driver` plans each once the last is cut, which the
    lag allows. ``ahead``: whether the engine plans the node ahead, if not every captured asynchronous node."""
    probe = _Probe() if model.drafter is not None else None
    # the rows of each step whose anchors were read off the sampler's slot masters
    device_reads: list[int] = []

    def edit(sub):
        if prepare is not None:
            prepare(sub)
        if force is not None:
            force(sub)
        if probe is not None:
            probe(sub)
        real = sub.loopback_tokens

        def loopback_tokens(engine_inputs):
            device_reads.append(len(engine_inputs.request_ids))
            return real(engine_inputs)

        sub.loopback_tokens = loopback_tokens

    eng, sub = engine(model, device="cuda", dtype=torch.bfloat16, prepare=edit, warmup=captured)
    if ahead is None:
        from mstar.engine.resources.attn.fa3_paged import fa3_paged_unavailable_reason

        # auto plans ahead where FA3's paged verify runs, as on Hopper
        fa3 = fa3_paged_unavailable_reason(torch.device("cuda"), SHAPES["head_dim"], torch.bfloat16) is None
        ahead = captured and getattr(model, "asynchronous", False) and (fa3 or not getattr(model, "auto", False))
    cut = eng._verify_cuts.get("LLM")
    assert [run.lag for run in (cut.runs if cut else ())] == ([2] if ahead else [1] if model.drafter else [])
    if captured:
        assert (cut.ahead if cut else False) == ahead
    driver = _ProbedDriver(eng, model, probe, force)
    driver.device_reads = device_reads
    for rid, prompt in prompts.items():
        driver.add(rid, prompt, MAX)
    for group in ([list(prompts)] if batched else [[rid] for rid in prompts]):
        driver.prefill(group)
        driver.run(group)
    if captured:
        assert driver.replayed and all(driver.replayed), "a decode step ran eager"
    return driver, sub


def _oracle(model, sub):
    """The node's weights in float64 on the CPU."""
    ref = build_node(model)
    copy_weights(ref.model, sub.model)
    if sub.drafter is not None:
        copy_weights(ref.drafter, sub.drafter)
    return ref


def _first_divergence(a: list[int], b: list[int]) -> int | None:
    n = min(len(a), len(b))
    at = next((j for j in range(n) if a[j] != b[j]), None)
    return n if at is None and len(a) != len(b) else at


def _check_tokens(ref, prompts, out) -> None:
    """Each reply ends where greedy decoding would, at its first stop id or at the budget, and every token is the
    oracle's pick given the tokens emitted before it, or within MARGIN of it: a near tie a bfloat16 step may flip."""
    lm = ref.model
    for rid, prompt in prompts.items():
        got = out[rid]
        assert got and STOP not in got[:-1] and (got[-1] == STOP or len(got) == MAX), (rid, got)
        for j, token in enumerate(got):
            with torch.no_grad():
                hidden, _ = dense_target(lm, prompt + got[:j])
                logp = lm.logits(hidden[-1:].to(lm.lm_head.weight.dtype)).double().log_softmax(-1)[0]
            assert float(logp.max() - logp[token]) <= MARGIN, (rid, j, token, int(logp.argmax()), got)


MODES = [
    pytest.param(False, "synchronous", id="eager"),
    pytest.param(True, "synchronous", id="captured"),
    pytest.param(True, "asynchronous", id="captured-async"),
    # planned ahead as asynchronous where FA3's paged verify runs, each step once the last is cut elsewhere
    pytest.param(True, "auto", id="captured-auto"),
]


def _check_device_reads(driver, mode: str, prompts=PROMPTS) -> None:
    """An asynchronous node's verify rows read their anchor on the device from their second step on; a synchronous
    node's read it routed."""
    if mode != "synchronous":
        assert sum(driver.device_reads) >= len(driver.accepted) - len(prompts) - 1, driver.device_reads
    else:
        assert not driver.device_reads


@pytest.mark.parametrize("captured, mode", MODES)
def test_greedy_tokens_and_drafts_match_a_dense_recomputation(tmp_path, captured, mode):
    target, dspark = _checkpoints(tmp_path)
    model = make_model(target, dspark, K, mode)
    driver, sub = _run(model, PROMPTS, captured)
    _check_device_reads(driver, mode)
    ref = _oracle(model, sub)
    _check_tokens(ref, PROMPTS, driver.out)
    checked = 0
    for rid, at, drafts in driver.drafts:
        seq = PROMPTS[rid] + driver.out[rid]
        margins: list[float] = []
        want = reference_drafts(ref.model, ref.drafter, seq, at, margins)
        j = _first_divergence(want, drafts)
        # past the first difference the Markov head drafts from another token
        assert j is None or margins[j] <= MARGIN, (rid, at, want, drafts)
        checked += 1
    assert checked >= 2 * len(PROMPTS)


@pytest.mark.parametrize("captured, mode", MODES)
def test_accepted_blocks_keep_what_the_next_steps_attend(tmp_path, captured, mode):
    """The oracle's continuation as drafts: blocks are mostly accepted whole, and the tokens still follow the margin
    rule, so each settle kept the entries the next steps attend, at their positions."""
    target, dspark = _checkpoints(tmp_path)
    model = make_model(target, dspark, K, mode)
    force = _Force(model)
    driver, sub = _run(model, PROMPTS, captured, force=force)
    _check_device_reads(driver, mode)
    _check_tokens(_oracle(model, sub), PROMPTS, driver.out)
    assert sum(driver.accepted) >= K * len(driver.accepted) // 2, driver.accepted


class _EventCycle:
    """A reference cycle owning a recorded event, which its finalizer queries: a free that touches CUDA."""

    def __init__(self):
        self.event, self.me = torch.cuda.Event(), self
        self.event.record()

    def __del__(self):
        self.event.query()


@pytest.mark.parametrize("mode", ["synchronous", "asynchronous"])
def test_a_collection_due_inside_a_capture_waits_for_it_to_end(tmp_path, monkeypatch, mode):
    """Every capture starts with a collection due on each allocation and an `_EventCycle` it just dropped. Collected
    there, the cycle's query fails the capture, and the decode steps would run eager. What was garbage before is
    collected first: an engine an earlier test dropped is freed by the collector, and its pinned count tables' frees
    abort the process mid-capture."""
    from mstar.engine import accelerator_graph_runner as runner

    capture, entered = runner.capture_into_graph, []

    def capture_with_garbage(run, *args, **kwargs):
        gc.collect()
        cycle = [_EventCycle()]

        def run_with_garbage():
            threshold = gc.get_threshold()
            gc.set_threshold(1, 1)
            cycle.clear()
            try:
                return run()
            finally:
                gc.set_threshold(*threshold)

        entered.append(True)
        return capture(run_with_garbage, *args, **kwargs)

    monkeypatch.setattr(runner, "capture_into_graph", capture_with_garbage)
    target, dspark = _checkpoints(tmp_path)
    model = make_model(target, dspark, K, mode)
    driver, sub = _run(model, PROMPTS, True)
    assert entered
    _check_tokens(_oracle(model, sub), PROMPTS, driver.out)


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
def test_plain_decode_on_the_device_matches_the_recomputation(tmp_path, captured):
    target, _ = _checkpoints(tmp_path)
    model = make_model(target)
    driver, sub = _run(model, PROMPTS, captured)
    _check_tokens(_oracle(model, sub), PROMPTS, driver.out)


# [4]'s first anchor, 5, is a multiple of 5, so its first block accepts nothing
CHAIN_PROMPTS = {**PROMPTS, 5: [4]}


@pytest.mark.parametrize("captured, mode", MODES)
def test_a_chain_exercises_every_accepted_count(tmp_path, captured, mode):
    """The target's next token is u + 1, or u + 2 after a multiple of 5; the drafter proposes u + 1, so a block is
    accepted up to its first skip. The tokens and every step's accepted counts are the pure-Python chain's."""
    target, dspark = _checkpoints(tmp_path, markov_rank=VOCAB)
    model = make_model(target, dspark, K, mode)
    driver, _ = _run(model, CHAIN_PROMPTS, captured, prepare=_chain)
    want_out, want_accepted = _chain_run(CHAIN_PROMPTS)
    assert driver.out == want_out
    assert driver.accepted == want_accepted
    assert {0, 1, K} <= set(want_accepted), collections.Counter(want_accepted)


def test_auto_where_fa3_verify_can_t_run_plans_each_step_once_the_last_is_cut(tmp_path, monkeypatch):
    """``mode: auto`` where FA3's paged kernel can't run (as off Hopper): verify steps run on FlashInfer's host plan,
    so the walk isn't resident and the engine plans each step once the last is cut, at lag 1. Its captures were built
    asynchronous, so its rows still read each anchor on the device; the chain's tokens and accepted counts are exact."""
    from mstar.engine.resources.attn import fa3_paged

    monkeypatch.setattr(fa3_paged, "fa3_paged_unavailable_reason",
                        lambda *args, **kwargs: "paged FA3 runs on SM90, not compute capability (8, 0)")
    target, dspark = _checkpoints(tmp_path, markov_rank=VOCAB)
    driver, _ = _run(make_model(target, dspark, K, "auto"), CHAIN_PROMPTS, True, prepare=_chain, ahead=False)
    want_out, want_accepted = _chain_run(CHAIN_PROMPTS)
    assert driver.out == want_out
    assert driver.accepted == want_accepted
    _check_device_reads(driver, "auto", CHAIN_PROMPTS)


def _next(u: int) -> int:
    return (u + 2) % VOCAB if u % 5 == 0 else (u + 1) % VOCAB


def _chain_run(prompts: dict[int, list[int]]) -> tuple[dict[int, list[int]], list[int]]:
    """The driver's run of the chain in Python: per step, each live row's accepted count in row order, and every
    row's reply, cut at its budget."""
    out = {rid: [_next(prompt[-1])] for rid, prompt in prompts.items()}
    accepted = []
    live = [rid for rid in prompts if out[rid][-1] != STOP and len(out[rid]) < MAX]
    while live:
        for rid in live:
            prev = out[rid][-1]
            drafts = [(prev + 1 + j) % VOCAB for j in range(K)]
            kept = 0
            for draft in drafts:
                if draft != _next(prev):
                    break
                kept, prev = kept + 1, draft
            accepted.append(kept)
            run = [*drafts[:kept], _next(prev)]
            if STOP in run:
                run = run[: run.index(STOP) + 1]
            out[rid] += run[: MAX - len(out[rid])]
        live = [rid for rid in live if out[rid][-1] != STOP and len(out[rid]) < MAX]
    return out, accepted


@torch.no_grad()
def _chain(sub) -> None:
    """Weights whose greedy continuation is `_next`, and a drafter that drafts u + 1: every layer's output projections
    zeroed, so each stream is its token's embedding."""
    for layer in [*sub.model.layers, *sub.drafter.backbone.layers]:
        layer.self_attn.o_proj.weight.zero_()
        layer.mlp.down_proj.weight.zero_()
    embed = sub.model.embed_tokens.weight.float()
    unit = embed / embed.norm(dim=-1, keepdim=True)
    head = torch.zeros_like(unit)
    for u in range(VOCAB):
        head[_next(u)] += 10 * unit[u]
    sub.model.lm_head.weight.copy_(head)
    drafter = sub.drafter
    drafter.backbone.lm_head.weight.zero_()
    assert drafter.markov_head.markov_w1.weight.shape[1] == VOCAB, "the chain's Markov head needs rank = vocabulary"
    drafter.markov_head.markov_w1.weight.copy_(torch.eye(VOCAB))
    shift = torch.zeros(VOCAB, VOCAB)
    shift[(torch.arange(VOCAB) + 1) % VOCAB, torch.arange(VOCAB)] = 10.0
    drafter.markov_head.markov_w2.weight.copy_(shift)
