"""GLM-5.2 MTP on the resource-pools engine, CPU, reduced config."""
from __future__ import annotations

import logging
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _cpu_rmsnorm(x, weight, eps=1e-6):
    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def _cpu_flashinfer() -> types.ModuleType:
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(rmsnorm=_cpu_rmsnorm)
    return fi


@pytest.fixture(autouse=True)
def _force_cpu_flashinfer(monkeypatch):
    # forced per test: on a box with real flashinfer an earlier import would
    # otherwise route CPU tensors into GPU kernels
    monkeypatch.setitem(sys.modules, "flashinfer", _cpu_flashinfer())
    install_cpu_rope(monkeypatch)


from request_walks import run_walks  # noqa: E402

from mstar.engine.resources import AllocationFailed, StepContext  # noqa: E402
from mstar.engine.state import position  # noqa: E402
from mstar.model.glm52.components.causal_lm import Glm52ForCausalLM  # noqa: E402
from mstar.model.glm52.config import (  # noqa: E402
    KV,
    PROMPT_LEN,
    SAMPLER,
    Glm52ModelConfig,
)
from mstar.model.glm52.glm52_model import Glm52Model  # noqa: E402
from mstar.model.glm52.submodules import Glm52LLMSubmodule  # noqa: E402
from mstar.model.glm52.tests.testing import (  # noqa: E402
    GreedySampler,
    bind_cpu_state,
    build_cpu_resources,
    close_step,
    install_cpu_rope,
    open_step,
    per_request_outputs,
)
from mstar.model.submodule_base import ModelInputsFromEngine, engine_step  # noqa: E402
from mstar.model.utils import process_weights_after_loading  # noqa: E402

# small enough that two requests run it out mid-decode, big enough for one
POOL_PAGES = 10


def _cfg(k: int, mla_absorb: bool) -> Glm52ModelConfig:
    cfg = Glm52ModelConfig.reduced()
    cfg.num_hidden_layers = 4  # the MTP position lands FULL (4 = offset-1 + freq)
    cfg.mtp_num_draft_tokens = k
    cfg.mla_absorb = mla_absorb
    return cfg


def _fwd_info(rid, max_tokens: int, ignore_eos: bool, wire: str | None = None, prompt_len: int = 5) -> SimpleNamespace:
    # the worker keys a request by its handle; request_id is the wire id
    return SimpleNamespace(
        request_id=rid if wire is None else wire,
        rid_handle=rid,
        max_tokens=max_tokens,
        resource_configs={SAMPLER: SimpleNamespace(
            ignore_eos=ignore_eos, temperature=0.0, repetition_penalty=1,
        )},
        dynamic_loop_iter_counts={},
        step_metadata={PROMPT_LEN: prompt_len},
    )


def _next(out: dict) -> dict:
    """The signals a decode step takes from the step before it: its next input, or under MTP the count alone."""
    return {name: out[name] for name in ("text_inputs", "count") if name in out}


class _Driver:
    """The engine's per-step cycle for one node, over real resources and the node's handles: declare,
    admit, plan, open, preprocess, forward, commit, close, the host's cut of packed outputs, postprocess."""

    def __init__(self, sub: Glm52LLMSubmodule, cfg: Glm52ModelConfig, rids: list[str], **pool):
        self.sub = sub
        self.resources, self.runner = build_cpu_resources(cfg, rids, **pool)
        bind_cpu_state(sub, cfg, self.resources)

    def step(self, walk: str, batch: dict[str, tuple[SimpleNamespace, dict]], refusable: bool = False):
        """``batch``: each request's info and signals. ``refusable``: a refused admit comes back as its
        outcome, as the engine hands it to the worker, and the forward never runs."""
        rids = list(batch)
        for info, _ in batch.values():
            info.graph_walk = walk
        inputs = [self.sub.prepare_inputs(walk, info, signals) for info, signals in batch.values()]
        step = engine_step(self.sub, graph_walk=walk, request_ids=rids, inputs=inputs)
        ctx = StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False)
        outcome = open_step(self.runner, step, ctx)
        if refusable and not outcome.ok:
            return outcome
        assert outcome.ok
        infos = {rid: info for rid, (info, _) in batch.items()}
        engine_inputs = ModelInputsFromEngine(
            request_ids=rids, per_request_info=infos, resources=self.resources, step=step,
        )
        kw = self.sub.preprocess(walk, engine_inputs, inputs)
        raw = self.sub.forward_batched(walk, engine_inputs, **kw)
        close_step(self.runner, step)
        outs = per_request_outputs(raw, rids)
        unpacked = self.sub.unpack_packed_outputs(
            static_output=raw, request_ids=rids,
            real_seq_lens=[inp.input_seq_len for inp in inputs], inputs=inputs,
            per_request_info=infos,
        )
        for rid, rid_out in unpacked.items():
            outs[rid].update(rid_out)
        for rid, (info, _) in batch.items():
            self.sub.postprocess(rid, info, outs[rid])
        return outs


def _drive(driver: _Driver, prompt: torch.Tensor, info, max_steps=64) -> torch.Tensor:
    """The tokens the request sends the client, its stops going through the graph runtime."""
    rid = info.rid_handle

    def step(walk, inputs, iteration):
        info.dynamic_loop_iter_counts = {"decode_loop": iteration} if walk == "decode" else {}
        out = driver.step(walk, {rid: (info, inputs)})[rid]
        return out, driver.sub.check_stop(rid, info, out)

    # the walks this submodule's k serves, and the prompt length its process_prompt would return
    model = Glm52Model(model_path_hf="", tokenizer_mode="byte")
    model.config.mtp_num_draft_tokens = driver.sub.mtp_k
    info.step_metadata = {PROMPT_LEN: prompt.numel()}
    return torch.tensor(run_walks(model, step, prompt, info.max_tokens, max_steps,
                                  model_kwargs={PROMPT_LEN: prompt.numel()}))


def _model(cfg: Glm52ModelConfig, seed: int = 0) -> Glm52ForCausalLM:
    """Every parameter randomized: the expert containers are ``torch.empty`` until a load, and
    a NaN model's all-zero argmax stream would make every stream comparison vacuous."""
    torch.manual_seed(seed)
    model = Glm52ForCausalLM(cfg)
    for name, p in model.named_parameters():
        if "norm" in name:
            p.data.normal_(1.0, 0.02)
        elif name.endswith("gate.weight") or "e_score_correction_bias" in name:
            p.data.normal_(0, 1.0)
        else:
            p.data.normal_(0, 0.05)
    process_weights_after_loading(model, torch.device("cpu"))
    return model.eval()


def _run_pair(k, max_tokens, ignore_eos, mla_absorb, seed=0, eos_ids=None, oracle=None):
    """One model, two runs: MTP off, then on. Same weights by construction. ``oracle``:
    the MTP run drafts from the plain run's stream, wrong at every ``oracle``-th draft
    (0: never)."""
    cfg = _cfg(k, mla_absorb)
    if eos_ids is not None:
        cfg.eos_token_ids = eos_ids
    model = _model(cfg, seed)
    prompt = torch.arange(5, dtype=torch.long) + 3
    streams, drivers = [], []
    for mode_k in (0, k):
        cfg.mtp_num_draft_tokens = mode_k
        sub = Glm52LLMSubmodule(model, cfg)
        if mode_k and oracle is not None:
            _oracle(sub, {"r0": streams[0].tolist()}, oracle)
        driver = _Driver(sub, cfg, ["r0"])
        streams.append(_drive(driver, prompt, _fwd_info("r0", max_tokens, ignore_eos)))
        drivers.append(driver)
    cfg.mtp_num_draft_tokens = k
    return streams, drivers


def _oracle(sub: Glm52LLMSubmodule, reference: dict, wrong_every: int):
    """Drafts from the reference continuation at each request's position, wrong at every
    ``wrong_every``-th call when nonzero. A step drafts d2..dk in its draft loop, then the
    next step's d1 once its verdict is in (the prefill: the first d1); wrapping the two
    passes tells the oracle which call is which and how far each request is."""
    calls = {"n": 0}
    where: dict = {}
    given: dict = {}  # each request's drafts for its current step, d1 first
    emitted: dict = {}  # each request's count, as its decode step's inputs carry it
    real_prepare, real_prefill, real_decode = sub.prepare_inputs, sub._mtp_prefill, sub._mtp_decode

    def at(rid, pos):
        seq = reference[rid]
        return seq[pos] if pos < len(seq) else 0

    def emit(rids, tokens, fresh):
        calls["n"] += 1
        if wrong_every and calls["n"] % wrong_every == 0:
            tokens = [(t + 1) % 256 for t in tokens]
        for rid, t in zip(rids, tokens, strict=True):
            given[rid] = [t] if fresh else [*given[rid], t]
        return torch.tensor(tokens, dtype=torch.long)

    def prepare(walk, info, inputs, **kwargs):
        if walk == "decode":
            emitted[info.rid_handle] = int(inputs["count"][0][0])
        return real_prepare(walk, info, inputs, **kwargs)

    def prefill(engine_inputs, *args):
        where.update(rids=list(engine_inputs.request_ids), row=None)
        return real_prefill(engine_inputs, *args)

    def decode(engine_inputs, *args):
        rids = list(engine_inputs.request_ids)
        # tokens emitted before this step: its first draft is the one at that position
        where.update(rids=rids, row=0, done={rid: emitted[rid] for rid in rids})
        return real_decode(engine_inputs, *args)

    def draft(h_head, prev):
        rids = where["rids"]
        if where["row"] is None:
            return emit(rids, [at(rid, 1) for rid in rids], fresh=True)
        done = where["done"]
        if where["row"] < sub.mtp_k - 1:
            where["row"] += 1
            return emit(rids, [at(rid, done[rid] + where["row"]) for rid in rids], fresh=False)
        # the verdict is in: the next step's d1 follows the accepted drafts and the bonus
        nxt = []
        for rid in rids:
            accepted = 0
            while accepted < sub.mtp_k and given[rid][accepted] == at(rid, done[rid] + accepted):
                accepted += 1
            nxt.append(at(rid, done[rid] + accepted + 1))
        return emit(rids, nxt, fresh=True)

    sub.prepare_inputs, sub._mtp_prefill, sub._mtp_decode, sub._draft_tokens = prepare, prefill, decode, draft


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("mla_absorb", [True, False], ids=["absorbed", "naive"])
def test_mtp_stream_matches_baseline_bitwise(mla_absorb, k):
    (base, spec), _ = _run_pair(k=k, max_tokens=20, ignore_eos=True, mla_absorb=mla_absorb)
    assert torch.equal(base, spec), f"{base.tolist()} vs {spec.tolist()}"
    assert base.numel() == 20
    # a real stream, not a degenerate one (an uninitialized model emits 0s)
    assert torch.isfinite(base.float()).all() and len(set(base.tolist())) > 3


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("wrong_every", [0, 3], ids=["oracle", "oracle_partial"])
def test_accepted_drafts_keep_the_stream(k, wrong_every):
    """Accepted drafts (all, or all but every third) emit the plain stream; random weights
    reject nearly every draft, so only an oracle reaches the accepted rows."""
    (base, spec), _ = _run_pair(k=k, max_tokens=20, ignore_eos=True, mla_absorb=True,
                                oracle=wrong_every)
    assert torch.equal(base, spec), f"{base.tolist()} vs {spec.tolist()}"


def test_oracle_drafts_are_all_accepted():
    """With always-right drafts every decode step emits k + 1 tokens."""
    k = 3
    (base, _), _ = _run_pair(k=k, max_tokens=16, ignore_eos=True, mla_absorb=True)
    cfg = _cfg(k, True)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    _oracle(sub, {"r0": base.tolist()}, 0)
    driver = _Driver(sub, cfg, ["r0"])
    info = _fwd_info("r0", 16, True)
    out = driver.step("prefill", {"r0": (info, {"text_inputs": [torch.arange(5, dtype=torch.long) + 3]})})["r0"]
    got = out["new_token"][0].tolist()
    for _ in range(2):
        out = driver.step("decode", {"r0": (info, _next(out))})["r0"]
        emitted = out["new_token"][0].tolist()
        assert len(emitted) == k + 1
        got += emitted
        assert got == base.tolist()[:len(got)]
    # counted on the sampler's handle, which the worker's spec metrics read
    spec = sub.sampler.spec
    assert (spec.drafted, spec.accepted, spec.verify_rows) == (2 * k, 2 * k, 2)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("max_tokens", [1, 2, 3, 11])
def test_mtp_stops_exactly_at_max_tokens(max_tokens, k, caplog):
    """Short budgets too: the cut is exact, and no stop names a loop the walk lacks."""
    (base, spec), _ = _run_pair(k=k, max_tokens=max_tokens, ignore_eos=True, mla_absorb=True)
    assert spec.numel() == max_tokens and torch.equal(base, spec)
    assert _errors(caplog) == []


def test_mtp_eos_truncation_matches_baseline():
    # make an eos id likely: the greedy stream over random weights repeats
    cfg = _cfg(2, True)
    model = _model(cfg)
    prompt = torch.arange(5, dtype=torch.long) + 3
    cfg.mtp_num_draft_tokens = 0
    sub = Glm52LLMSubmodule(model, cfg)
    base = _drive(_Driver(sub, cfg, ["r0"]), prompt, _fwd_info("r0", 12, True))
    eos = int(base[6])
    cfg.eos_token_ids = (eos,)
    streams = []
    for mode_k in (0, 2):
        cfg.mtp_num_draft_tokens = mode_k
        sub = Glm52LLMSubmodule(model, cfg)
        streams.append(_drive(_Driver(sub, cfg, ["r0"]), prompt, _fwd_info("r0", 12, False)))
    assert torch.equal(streams[0], streams[1])
    assert int(streams[1][-1]) == eos and streams[1].numel() <= 7


@pytest.mark.parametrize("wrong_every", [None, 0], ids=["mtp", "oracle"])
def test_kv_length_tracks_the_verified_stream(wrong_every):
    """A verify step writes its whole block, and the next step's admit takes the rejected rows back from
    the KV length and the position, so each step starts at the prompt plus the emitted tokens but the last."""
    k = 2
    (base, _), _ = _run_pair(k=k, max_tokens=20, ignore_eos=True, mla_absorb=True)
    cfg = _cfg(k, True)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    if wrong_every is not None:
        _oracle(sub, {"r0": base.tolist()}, wrong_every)
    driver = _Driver(sub, cfg, ["r0"])
    info = _fwd_info("r0", 20, True)
    kv = driver.resources[KV]

    def length():
        return kv._streams["r0"]["main"].stored_len

    starts = []
    preprocess = sub.preprocess

    def started(walk, engine_inputs, inputs):
        starts.append((length(), position(sub.kv, "r0", "main")))
        return preprocess(walk, engine_inputs, inputs)

    sub.preprocess = started
    prompt = torch.arange(5, dtype=torch.long) + 3
    out = driver.step("prefill", {"r0": (info, {"text_inputs": [prompt]})})["r0"]
    total = prompt.numel() + 1
    assert length() == prompt.numel()
    for _ in range(4):
        out = driver.step("decode", {"r0": (info, _next(out))})["r0"]
        assert starts[-1] == (total - 1, total - 1)
        assert length() == total - 1 + k + 1
        accepted = out["new_token"][0].numel() - 1
        assert int(out["count"][0][0]) == total + accepted + 1 - prompt.numel()
        assert "text_inputs" not in out, "the next input token rides the seed"
        total += accepted + 1


def test_every_rank_keeps_rank_0s_verdict(monkeypatch):
    """Every rank trims, emits and seeds by the verdict the sampler hands back, rank 0's on
    every rank: here rank 0 accepts none while this rank's drafts were all right."""
    k = 2
    (base, _), _ = _run_pair(k=k, max_tokens=12, ignore_eos=True, mla_absorb=True)
    calls = []
    greedy = GreedySampler.verify

    def rank0(self, request_ids, logits, drafts):
        tokens, accepted = greedy(self, request_ids, logits, drafts)
        calls.append(tokens.shape)
        # a row's first token is the target's after its input token, whatever it accepted
        return tokens, torch.zeros_like(accepted)

    monkeypatch.setattr(GreedySampler, "verify", rank0)
    cfg = _cfg(k, True)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    _oracle(sub, {"r0": base.tolist()}, 0)
    spec = _drive(_Driver(sub, cfg, ["r0"]), torch.arange(5, dtype=torch.long) + 3,
                  _fwd_info("r0", 12, True))
    assert torch.equal(spec, base)
    # one token from the prefill, then one per verify step
    assert calls == [(1, k + 1)] * (base.numel() - 1)


def test_batch_of_two_matches_single_streams():
    """Two requests in one batch (different prompts, different accepted
    counts per step) emit what each emits alone."""
    cfg = _cfg(2, True)
    model = _model(cfg)
    prompts = {"a": torch.arange(5, dtype=torch.long) + 3, "b": torch.arange(3, dtype=torch.long) + 9}
    singles = {}
    for rid, prompt in prompts.items():
        sub = Glm52LLMSubmodule(model, cfg)
        singles[rid] = _drive(_Driver(sub, cfg, [rid]), prompt, _fwd_info(rid, 14, True))

    sub = Glm52LLMSubmodule(model, cfg)
    driver = _Driver(sub, cfg, list(prompts))
    infos = {rid: _fwd_info(rid, 14, True, prompt_len=prompts[rid].numel()) for rid in prompts}
    emitted = {rid: [] for rid in prompts}
    texts = {}
    for rid, prompt in prompts.items():
        out = driver.step("prefill", {rid: (infos[rid], {"text_inputs": [prompt]})})[rid]
        emitted[rid].append(out["new_token"][0])
        assert not sub.check_stop(rid, infos[rid], out)
        texts[rid] = _next(out)
    live = set(prompts)
    for _ in range(20):
        if not live:
            break
        outs = driver.step("decode", {rid: (infos[rid], texts[rid]) for rid in sorted(live)})
        for rid in sorted(live):
            emitted[rid].append(outs[rid]["new_token"][0])
            texts[rid] = _next(outs[rid])
            if sub.check_stop(rid, infos[rid], outs[rid]):
                live.discard(rid)
    for rid in prompts:
        got = torch.cat(emitted[rid])
        assert torch.equal(got, singles[rid]), f"{rid}: {got.tolist()} vs {singles[rid].tolist()}"


# ── the context limit ────────────────────────────────────────────────────


def _window_cfg(k: int, limit: int) -> Glm52ModelConfig:
    """Reduced config whose context limit (index_topk, DSA off) is ``limit``
    rows: two CPU pages of 8, so a row past the limit needs a third page."""
    cfg = _cfg(k, mla_absorb=True)
    cfg.index_topk = limit
    return cfg


def _window_stream(model, cfg, mode_k: int, prompt_len: int, max_tokens: int):
    """One arm at the window: the stream, and the KV stream's final length and page high-water mark."""
    k = cfg.mtp_num_draft_tokens
    cfg.mtp_num_draft_tokens = mode_k
    try:
        sub = Glm52LLMSubmodule(model, cfg)
        driver = _Driver(sub, cfg, ["r0"])
        prompt = torch.arange(prompt_len, dtype=torch.long) + 3
        stream = _drive(driver, prompt, _fwd_info("r0", max_tokens, True, prompt_len=prompt_len))
        kv = driver.resources[KV]
        pages = len(kv._streams["r0"]["main"].page_indices)
        return stream, kv._streams["r0"]["main"].stored_len, pages
    finally:
        cfg.mtp_num_draft_tokens = k


@pytest.mark.parametrize("k", [2, 3])
def test_stream_stops_cleanly_at_the_context_limit(k):
    """A request sized to the window: MTP's count stops it two verify blocks short, so no step writes
    past the limit, and the stream is plain decode's cut there."""
    limit, prompt_len = 24, 5
    fits = limit - prompt_len + 1
    cfg = _window_cfg(k, limit)
    model = _model(cfg)
    baseline, stored, pages = _window_stream(model, cfg, 0, prompt_len, fits)
    assert baseline.numel() == fits, "without MTP the conductor sizes the request; nothing caps it"
    assert stored == limit and pages == limit // 8
    stream, stored, pages = _window_stream(model, cfg, k, prompt_len, fits)
    budget = limit - prompt_len - 2 * (k + 1)
    assert torch.equal(stream, baseline[:budget]), (stream.tolist(), baseline.tolist())
    assert stored <= limit and pages <= limit // 8, (stored, pages)


# ── KV exhaustion ────────────────────────────────────────────────────────


def test_the_forward_allocates_no_pages():
    """Every page an MTP step writes is admitted with the step: with the arena refusing every
    allocation inside the forward, the stream is unchanged."""
    k = 2
    (base, _), _ = _run_pair(k=k, max_tokens=16, ignore_eos=True, mla_absorb=True)
    cfg = _cfg(k, True)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    driver = _Driver(sub, cfg, ["r0"])
    kv = driver.resources[KV]
    arena = kv._arena
    forward = sub.forward_batched

    class _NoPages:
        """The arena, refusing every allocation (main's is a Rust object, read-only)."""

        def acquire(self, n):
            return None

        def __getattr__(self, name):
            return getattr(arena, name)

    def no_pages_inside(*args, **kwargs):
        kv._arena = _NoPages()
        try:
            return forward(*args, **kwargs)
        finally:
            kv._arena = arena

    sub.forward_batched = no_pages_inside
    spec = _drive(driver, torch.arange(5, dtype=torch.long) + 3, _fwd_info("r0", 16, True))
    assert torch.equal(base, spec)


def test_exhaustion_refuses_the_step_and_the_pool_recovers():
    """A pool too small for two: admission refuses with ``AllocationFailed`` and moves nothing past the
    rewind of the last verdicts; with the second request removed, the first completes as alone and the
    pool recovers."""
    k, max_tokens = 2, 14
    cfg = _cfg(k, True)
    model = _model(cfg)
    prompts = {"a": torch.arange(5, dtype=torch.long) + 3, "b": torch.arange(3, dtype=torch.long) + 9}
    singles = {
        rid: _drive(_Driver(Glm52LLMSubmodule(model, cfg), cfg, [rid]), p,
                    _fwd_info(rid, max_tokens, True, prompt_len=p.numel()))
        for rid, p in prompts.items()
    }

    sub = Glm52LLMSubmodule(model, cfg)
    driver = _Driver(sub, cfg, list(prompts), max_num_pages=POOL_PAGES, page_size=4)
    kv = driver.resources[KV]
    free = kv._arena.num_free
    infos = {rid: _fwd_info(rid, max_tokens, True, prompt_len=p.numel()) for rid, p in prompts.items()}
    emitted = {rid: [] for rid in prompts}
    signals = {}
    for rid, prompt in prompts.items():
        out = driver.step("prefill", {rid: (infos[rid], {"text_inputs": [prompt]})})[rid]
        emitted[rid].append(out["new_token"][0])
        assert not sub.check_stop(rid, infos[rid], out)
        signals[rid] = _next(out)
    live, refused = set(prompts), 0
    for _ in range(64):
        if not live:
            break
        # a refused admit still takes each request's rejected rows back, and only once
        rewound = {rid: prompts[rid].numel() + int(signals[rid]["count"][0][0]) - 1 for rid in live}
        outs = driver.step("decode", {rid: (infos[rid], signals[rid]) for rid in sorted(live)},
                           refusable=True)
        if not isinstance(outs, dict):
            assert isinstance(outs.reason, AllocationFailed), outs
            assert {rid: kv._streams[rid]["main"].stored_len for rid in live} == rewound
            assert live == set(prompts)
            refused += 1
            live.discard("b")
            driver.runner.remove_request("b")
            continue
        for rid in sorted(live):
            emitted[rid].append(outs[rid]["new_token"][0])
            signals[rid] = _next(outs[rid])
            if sub.check_stop(rid, infos[rid], outs[rid]):
                live.discard(rid)
                driver.runner.remove_request(rid)
    assert refused == 1
    assert torch.equal(torch.cat(emitted["a"]), singles["a"])
    assert kv._arena.num_free == free

    driver.runner.ingest_request("c")
    again = _drive(driver, prompts["b"], _fwd_info("c", max_tokens, True, prompt_len=prompts["b"].numel()))
    assert torch.equal(again, singles["b"])
    driver.runner.remove_request("c")
    assert kv._arena.num_free == free


def test_stop_counts_what_the_checked_steps_delivered():
    # async scheduling runs step N+1 before check_stop(N); the stop must count through N
    cfg = _cfg(3, True)
    model = _model(cfg)
    for budget in range(4, 12):
        sub = Glm52LLMSubmodule(model, cfg)
        driver = _Driver(sub, cfg, [7])
        info = _fwd_info(7, budget, True)
        out = driver.step("prefill", {7: (info, {"text_inputs": [torch.arange(5, dtype=torch.long) + 3]})})[7]
        delivered = out["new_token"][0].numel()
        assert not sub.check_stop(7, info, out)
        cur = driver.step("decode", {7: (info, _next(out))})[7]
        for _ in range(40):
            nxt = driver.step("decode", {7: (info, _next(cur))})[7]
            delivered += cur["new_token"][0].numel()
            if sub.check_stop(7, info, cur):
                break
            cur = nxt
        assert delivered == budget, (budget, delivered)


# ── a stop on the prefill walk ──────────────────────────────────────────


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("k", [1, 3])
def test_a_stop_token_from_the_prefill_ends_the_reply(k, caplog):
    # the prefill walk has no decode_loop: the runtime drops a stop named there
    cfg = _cfg(k, True)
    eos = cfg.eos_token_ids[0]
    driver = _Driver(Glm52LLMSubmodule(_model(cfg), cfg), cfg, ["r0"])
    sampler = driver.resources[SAMPLER]
    greedy = sampler.sample

    def eos_once(rids, logits, **kw):
        sampler.sample = greedy
        return torch.full((logits.shape[0],), eos)

    sampler.sample = eos_once
    stream = _drive(driver, torch.arange(5, dtype=torch.long) + 3, _fwd_info("r0", 10, False))
    assert stream.tolist() == [eos]
    assert _errors(caplog) == []


# ── a verdict that never lands ──────────────────────────────────────────


def _verdict_reader(monkeypatch):
    """A submodule whose eager mailbox flag is never set, as after a device fault past the launch."""
    from mstar.model.glm52 import submodules

    monkeypatch.setattr(submodules, "_VERDICT_DEADLINE_S", 0.2)
    sub = Glm52LLMSubmodule.__new__(Glm52LLMSubmodule)
    sub.__dict__.update(
        config=SimpleNamespace(mtp_num_draft_tokens=3), _verdicts=(None, {"a": 0}),
        _mailboxes={None: (torch.zeros(4, 5, dtype=torch.long), torch.zeros(1, dtype=torch.long))})
    return sub


def _raised(fn, seconds=20.0):
    """What ``fn`` raised, on a thread bounded at ``seconds``: a wait with no deadline fails here."""
    out = {}

    def run():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - SystemExit is the point
            out["exc"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the verdict read is still waiting"
    return out.get("exc")


def test_a_verdict_that_never_lands_exits_the_process(monkeypatch):
    """A verify step whose graph never set its flag: the read exits the process at its deadline instead of
    holding the worker forever."""
    sub = _verdict_reader(monkeypatch)
    exc = _raised(lambda: sub._read_verdicts(["a"]))
    assert isinstance(exc, SystemExit) and "never staged" in str(exc)
