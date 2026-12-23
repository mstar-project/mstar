"""GLM-5.2 MTP on the resource-pools engine, CPU, reduced config."""
from __future__ import annotations

import dataclasses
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

    def step(self, walk: str, batch: dict[str, tuple[SimpleNamespace, dict]], refusable: bool = False,
             postprocess: bool = True):
        """``batch``: each request's info and signals. ``refusable``: a refused admit comes back as its
        outcome, as the engine hands it to the worker, and the forward never runs. ``postprocess``
        False: the engine drops the step's tokens, as a prefill chunk short of its prompt's end's."""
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
            if postprocess:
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
    # the prefill's token, then tokens while two more blocks fit
    budget = limit - 2 * (k + 1) + 1 - prompt_len
    assert torch.equal(stream, baseline[:budget]), (stream.tolist(), baseline.tolist())
    assert stored <= limit and pages <= limit // 8, (stored, pages)


@pytest.mark.parametrize("prompt_len", [4, 5, 6, 7])
def test_the_step_built_before_the_stop_fits_the_window_with_every_draft_accepted(prompt_len):
    """The furthest a request writes: every draft accepted, so each verify step keeps its whole block, the last
    one too, whose tokens the budget cuts on the host, and the step the worker built before that stop landed writes
    a block more. Over prompts of every length mod the block, one of which starts its last step a token short of
    the budget, that step fits the window."""
    k, limit = 3, 24
    cfg = _window_cfg(k, limit)
    model = _model(cfg)
    baseline, _, _ = _window_stream(model, cfg, 0, prompt_len, limit - prompt_len + 1)
    sub = Glm52LLMSubmodule(model, cfg)
    _oracle(sub, {"r0": baseline.tolist()}, 0)
    driver = _Driver(sub, cfg, ["r0"])
    info = _fwd_info("r0", limit, True, prompt_len=prompt_len)
    prompt = torch.arange(prompt_len, dtype=torch.long) + 3
    out = driver.step("prefill", {"r0": (info, {"text_inputs": [prompt]})})["r0"]
    stream = out["new_token"][0].tolist()
    while not sub.check_stop("r0", info, out):
        out = driver.step("decode", {"r0": (info, _next(out))})["r0"]
        stream += out["new_token"][0].tolist()
    assert stream == baseline.tolist()[: limit - 2 * (k + 1) + 1 - prompt_len]
    driver.step("decode", {"r0": (info, _next(out))})
    assert driver.resources[KV]._streams["r0"]["main"].stored_len <= limit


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


# ── MTP past index_topk, on the paged DSA ────────────────────────────────

_DSA_PROMPT = torch.tensor([5, 9, 2, 7, 1, 8, 3])  # 7 > index_topk: the prefill selects too


def _dsa_cfg(k: int) -> Glm52ModelConfig:
    cfg = _cfg(k, mla_absorb=True)
    cfg.dsa_long_context, cfg.index_topk, cfg.max_seq_len = True, 4, 64
    return cfg


def _dsa_pair(k: int, wrong_every=None, seed: int = 0):
    """Plain decode, then MTP, on one model past index_topk: the two streams."""
    cfg = _dsa_cfg(k)
    model = _model(cfg, seed)
    streams = []
    for mode_k in (0, k):
        cfg.mtp_num_draft_tokens = mode_k
        sub = Glm52LLMSubmodule(model, cfg)
        if mode_k and wrong_every is not None:
            _oracle(sub, {"r0": streams[0].tolist()}, wrong_every)
        driver = _Driver(sub, cfg, ["r0"])
        streams.append(_drive(driver, _DSA_PROMPT, _fwd_info("r0", 20, True, prompt_len=_DSA_PROMPT.numel())))
    cfg.mtp_num_draft_tokens = k
    return streams


@pytest.mark.parametrize("k, wrong_every", [(2, None), (2, 3), (3, 0)], ids=["mtp", "oracle_partial", "oracle"])
def test_mtp_past_index_topk_emits_plain_decode_s_stream(k, wrong_every):
    """Each verify row selects over the keys up to its own position, which the rewind left as plain decode's: the
    stream is plain decode's, drafts rejected (random weights), some accepted or all accepted (the oracle)."""
    base, spec = _dsa_pair(k, wrong_every)
    assert base.numel() == 20 and len(set(base.tolist())) > 3
    assert torch.equal(base, spec), f"{base.tolist()} vs {spec.tolist()}"


def test_a_rejected_block_s_index_keys_are_never_in_reach(monkeypatch):
    """A verify step writes its block's keys, then keeps a prefix: the next admit takes the rest back, and the next
    step writes its own keys over them before its first pick. Every select sees each rejected row's slot either
    written again this step or past every row's position, so no pick can name a rejected key."""
    from mstar.engine.resources.dsa.manager import DSAManager

    k = 2
    cfg = _dsa_cfg(k)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    driver = _Driver(sub, cfg, ["r0"])
    dsa = driver.resources["index_keys"]
    page = dsa._need_kv().config.tokens_per_page
    state = {"stale": set(), "written": set(), "block": None, "checked": 0}
    plan, write_index, select = DSAManager.plan, DSAManager.write_index, DSAManager.select

    def slots(resource, label):
        pages, offsets = resource._need_kv().write_slots(label)
        return (pages.long() * page + offsets.long()).tolist()

    def planned(self, step, ctx):
        state["written"], state["block"] = set(), None
        return plan(self, step, ctx)

    def wrote(self, plane, k_rows, gate=None, ape=None, label=None):
        written = slots(self, label)
        state["written"].update(written)
        if state["block"] is None:
            state["block"] = written  # the step's rows in order, the same slots on every plane
        return write_index(self, plane, k_rows, gate, ape, label)

    def picked(self, plane, q, w, label=None):
        ctx = self.current(label)
        table = ctx.pages.tolist()
        reach = max(ctx.host.pos)
        for slot in state["stale"] - state["written"]:
            position = table.index(slot // page) * page + slot % page
            assert position > reach, f"rejected row at {position} within reach of a row at {reach}"
        state["checked"] += 1
        return select(self, plane, q, w, label)

    monkeypatch.setattr(DSAManager, "plan", planned)
    monkeypatch.setattr(DSAManager, "write_index", wrote)
    monkeypatch.setattr(DSAManager, "select", picked)
    info = _fwd_info("r0", 20, True, prompt_len=_DSA_PROMPT.numel())
    out = driver.step("prefill", {"r0": (info, {"text_inputs": [_DSA_PROMPT]})})["r0"]
    rejected = 0
    for _ in range(6):
        out = driver.step("decode", {"r0": (info, _next(out))})["r0"]
        kept = out["new_token"][0].numel()
        state["stale"] = (state["stale"] - state["written"]) | set(state["block"][kept:])
        rejected += k + 1 - kept
    assert rejected, "random weights reject drafts; with none rejected the test would show nothing"
    assert state["checked"], "no step selected"


def test_under_mtp_a_chunk_short_of_its_prompt_s_end_runs_eager():
    """Such a chunk's split carries the next chunk's first token, an input no prefill capture holds, so its step takes
    a key no capture has; a prompt in one chunk keeps every capture's."""
    from mstar.model.components.mtp_prefill import EAGER_PREFILL_KEY
    from mstar.model.glm52.submodules import MTP_NEXT
    from mstar.model.submodule_base import EMPTY_INPUT_METADATA, ARNodeInputs

    cfg = _dsa_cfg(2)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    whole = ARNodeInputs(input_ids=torch.arange(20), input_seq_len=20)
    info = SimpleNamespace(rid_handle=7)
    assert torch.equal(sub.split_inputs("prefill", info, whole, 0, 8).kwargs[MTP_NEXT], torch.tensor([8]))
    first = EMPTY_INPUT_METADATA._replace(is_final_chunk=False)
    assert sub.cg_key_info("prefill", {7: None}, {7: first}) == EAGER_PREFILL_KEY
    last = EMPTY_INPUT_METADATA._replace(chunk_start=8)
    assert sub.cg_key_info("prefill", {7: None}, {7: last}) is None
    assert sub.split_inputs("prefill", info, whole, 0, 20).kwargs == {}
    assert sub.cg_key_info("prefill", {7: None}, {7: EMPTY_INPUT_METADATA}) is None


def test_the_seed_holds_the_mtp_state_in_its_pool_s_dtype(monkeypatch):
    """``fp32_modules: [lm_head]`` keeps the head's weight in fp32 while the seed's pool holds the node's dtype, and
    the pool refuses a write in any other: the prefill writes the MTP state in the pool's dtype, not the head's.
    Here the trunk and the head run fp32 and the pool holds bf16, the same split."""
    from mstar.engine.resources.recurrent import pool as pool_mod

    base = pool_mod.RecurrentStatePool
    monkeypatch.setattr(pool_mod, "RecurrentStatePool", lambda *, info, **kwargs: base(
        info=dataclasses.replace(info, compute_dtype=torch.bfloat16), **kwargs))
    cfg = _cfg(1, mla_absorb=True)
    sub = Glm52LLMSubmodule(_model(cfg), cfg)
    driver = _Driver(sub, cfg, ["r0"])
    assert (sub.lm_head.weight.dtype, sub.seed.block("hidden", 0).dtype) == (torch.float32, torch.bfloat16)
    prompt = torch.arange(5, dtype=torch.long) + 3
    out = driver.step("prefill", {"r0": (_fwd_info("r0", 8, True), {"text_inputs": [prompt]})})["r0"]
    assert out["new_token"][0].numel() == 1


def test_a_chunked_mtp_prefill_seeds_as_a_whole_one():
    """A chunk short of its prompt's end pairs its last MTP row with the next chunk's first token, which its split
    carries: prefilled in chunks, the prompt seeds the first verify step as prefilled whole, so both emit one stream.
    The seed is compared too: verify emits greedy's tokens whatever the drafts, so a mispaired row shows only there."""
    k = 2
    cfg = _dsa_cfg(k)
    model = _model(cfg, seed=3)

    def stream(chunks):
        sub = Glm52LLMSubmodule(model, cfg)
        seeds, write_seed = [], sub._write_seed

        def record(h_head, token):
            seeds.append(h_head.clone())
            write_seed(h_head, token)

        sub._write_seed = record
        driver = _Driver(sub, cfg, ["r0"])
        info = _fwd_info("r0", 20, True, prompt_len=_DSA_PROMPT.numel())
        whole = sub.prepare_inputs("prefill", info, {"text_inputs": [_DSA_PROMPT]})
        prepare = sub.prepare_inputs
        for start, end in chunks:
            cut = sub.split_inputs("prefill", info, whole, start, end)
            cut.chunk_start, cut.chunk_total = start, _DSA_PROMPT.numel()
            assert ("mtp_next" in cut.kwargs) == (end < _DSA_PROMPT.numel())
            sub.prepare_inputs = lambda walk, fwd, signals, cut=cut, **kwargs: cut
            out = driver.step("prefill", {"r0": (info, {})}, postprocess=end == _DSA_PROMPT.numel())["r0"]
        sub.prepare_inputs = prepare
        seed = seeds[-1]  # the chunk that ends the prompt writes it last
        got = out["new_token"][0].tolist()
        for _ in range(4):
            out = driver.step("decode", {"r0": (info, _next(out))})["r0"]
            got += out["new_token"][0].tolist()
        return got, seed

    whole, whole_seed = stream([(0, _DSA_PROMPT.numel())])
    chunked, chunked_seed = stream([(0, 3), (3, 5), (5, _DSA_PROMPT.numel())])
    assert chunked == whole
    torch.testing.assert_close(chunked_seed, whole_seed, atol=1e-5, rtol=0)
