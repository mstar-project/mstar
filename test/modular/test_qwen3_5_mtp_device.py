"""Qwen3.5 speculative decoding with its MTP layer, on a tiny random Qwen3.5 over the real engine and device kernels.

A greedy verify step emits the target's own tokens, whatever the drafts, so a drafting node's greedy stream is a plain
node's: with drafts all accepted, some accepted and none accepted (an oracle in place of the MTP layer), and with the
layer's own drafts, eagerly and captured. A sampled request verifies on the sampler and keeps its budget, and the step
that spends a budget keeps its block within the request's pages and the context.
"""
from __future__ import annotations

import json
import zlib
from types import SimpleNamespace

import pytest
import torch
from test_qwen3_5_decode_rope import _TEXT, _cuda_reason, _replays, _StubTransfer, _Tokenizer

from mstar.engine.precision import NodePrecision, apply_precision
from mstar.engine.verify_cut import VERIFY_ACCEPTED, VERIFY_TOKENS
from mstar.model.qwen3_5.config import KV_CACHE

pytestmark = pytest.mark.skipif(_cuda_reason() is not None, reason=str(_cuda_reason()))

NODE = "LLM"
K = 3
# the margin rule's near tie, as a log-probability gap: four bfloat16 steps of the peaked logits (0.25 apart between 32
# and 64), where the median top-2 gap of a long prompt's reply is 3 to 5
MARGIN = 1.0


def _engine(monkeypatch, root, k: int, captured: bool, oracle: _Oracle | None = None):
    """A tiny random Qwen3.5, drafting ``k`` tokens a step with its MTP layer (0: a plain node), its weights the same
    for every ``k``, and its KV spec. ``oracle`` drafts in the MTP layer's place, eagerly: it drafts for the step's
    requests, and a capture runs dummy rows."""
    assert oracle is None or not captured, "an oracle drafts eagerly"
    from mstar.distributed.communication import WorkerParallelGroups
    from mstar.engine.engine import Engine
    from mstar.engine.resources.kv import manager as manager_mod
    from mstar.engine.resources.kv.config import KVSpec
    from mstar.engine.state.adapters import node_resources
    from mstar.model.qwen3_5 import qwen3_5_model
    from mstar.model.qwen3_5.components.language_model import Qwen3_5ForCausalLM
    from mstar.model.qwen3_5.submodules import LLMSubmodule

    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    monkeypatch.setattr(qwen3_5_model, "AutoTokenizer", _Tokenizer)
    monkeypatch.setattr(LLMSubmodule, "DECODE_CAPTURE_BATCH_SIZES", [8])
    # one prompt capture, 4 rows of 128 tokens: the tests' prompt steps fit it
    monkeypatch.setattr(LLMSubmodule, "PREFILL_TOKEN_BUCKETS", [128])
    monkeypatch.setattr(LLMSubmodule, "PREFILL_CAPTURE_BATCH_SIZES", [4])
    root.mkdir(exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
        "text_config": {**_TEXT, "mtp_num_hidden_layers": 1},
    }))
    model = qwen3_5_model.Qwen3_5DenseModel(model_path_hf=str(root), mtp_num_draft_tokens=k)
    lm = model._build(lambda: Qwen3_5ForCausalLM(model.config, None), NodePrecision(torch.float32), "cpu", "model")
    with torch.no_grad():
        for name, p in lm.named_parameters():
            # by name, so a drafting node's stack is a plain node's
            gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float64) / max(p.shape[-1], 1) ** 0.5)
            if name.endswith(("A_log", "dt_bias")):
                p.mul_(0.3)
        # peaked logits: an argmax near a tie could read apart between a verify block's kernels and a decode row's
        lm.lm_head.weight.mul_(8.0)
    precision = model.get_node_precision(NODE)
    lm = apply_precision(lm, precision).eval().to(device="cuda")
    cls = LLMSubmodule if oracle is None else _oracle_submodule(oracle)
    sub = cls(lm, model.config, model.vision_config, model.encoders, mtp_k=k)
    if not captured:
        sub.get_accelerator_graph_configs = lambda *args, **kwargs: []
    specs = node_resources(model)
    (kv,) = (spec for spec in specs if isinstance(spec, KVSpec))
    kv.config.page_size = 16
    kv.config.prefix_cache = False  # GDN states sit every 64 tokens
    kv.config.max_num_pages = 512
    eng = Engine(graph_runtime=None)
    eng.load_model(
        {NODE: sub}, specs, WorkerParallelGroups(num_workers=1, global_rank=0),
        torch.device("cuda", torch.cuda.current_device()),
        transfer_engine_info=None, model=model, node_precisions={NODE: precision},
    )
    eng.warmup()
    return eng, model, kv


@pytest.fixture(autouse=True)
def _pages_within_footprints(caplog):
    """Every request's pages stay within its layout's footprint, which the KV pool admits it by and logs an error
    past: a verify step's block must fit beside the reply."""
    yield
    overruns = [
        record.getMessage() for phase in ("setup", "call") for record in caplog.get_records(phase)
        if "against a footprint" in record.getMessage()
    ]
    assert not overruns, overruns[0]


class _Oracle:
    """Drafts off a reference stream: each request's next ``k`` tokens, every ``wrong_every``-th draft of a step
    off by one (0: none), past the reference zeros. It follows each request by its verdicts."""

    def __init__(self, reference: dict[int, list[int]], wrong_every: int):
        self.reference, self.wrong_every = reference, wrong_every
        # each request's tokens its steps kept, the prompt step's one included: where its next drafts start
        self.kept = dict.fromkeys(reference, 1)
        # the requests of the step running, by row
        self.rows: list[int] = []

    def drafts(self, k: int, device) -> torch.Tensor:
        out = []
        for rid in self.rows:
            at = self.kept[rid]
            ahead = (self.reference[rid] + [0] * (at + k))[at:at + k]
            out.append([
                (t + 1) % 512 if self.wrong_every and (j + 1) % self.wrong_every == 0 else t
                for j, t in enumerate(ahead)
            ])
        return torch.tensor(out, dtype=torch.long, device=device)


def _oracle_submodule(oracle: _Oracle):
    from mstar.model.qwen3_5.submodules import LLMSubmodule

    class OracleDrafts(LLMSubmodule):
        def _verify(self, engine_inputs, input_ids, **tensors):
            oracle.rows = list(engine_inputs.request_ids)
            tokens, accepted = super()._verify(engine_inputs, input_ids, **tensors)
            for rid, kept in zip(oracle.rows, accepted.tolist(), strict=True):
                oracle.kept[rid] += kept + 1
            return tokens, accepted

        def _propose(self, seed, cos, sin):
            return oracle.drafts(self._drafts, cos.device)

    return OracleDrafts


def _fitted(model, kv, prompt_len: int, budget: int) -> tuple[int, dict[str, int]]:
    """The budget and loop caps the conductor fits a text prompt of ``prompt_len`` tokens asking for ``budget`` to,
    within the pool's context (`Conductor._fit_loop_caps`)."""
    from mstar.conductor.conductor import Conductor
    from mstar.engine.resources.kv.config import KVReqConfig

    cfg = KVReqConfig()
    cfg.apply_conductor_config(
        kv_layout={"main": model.kv_layout({}, prompt_len)[KV_CACHE]["main"].row()},
        loop_caps=model.get_loop_caps(max_output_tokens=budget),
    )
    conductor = SimpleNamespace(
        _resource_specs=lambda: [{KV_CACHE: kv}], _loop_caps=lambda kwargs: model.get_loop_caps(**kwargs),
    )
    return Conductor._fit_loop_caps(conductor, {}, {KV_CACHE: cfg}, budget)


class _Driver:
    """Plays the conductor and the worker, synchronously: each request fitted to the context, a text prompt step,
    then decode steps, each built after the last was post-processed. A drafting node's decode step is cut
    (`Engine.cut_verify_step`), its input the last token of the row's last run."""

    def __init__(self, eng, model, kv):
        self.eng, self.model, self.kv, self.k = eng, model, kv, model.mtp_k
        self.out: dict[int, list[int]] = {}
        self.runs: dict[int, list[int]] = {}
        self.max: dict[int, int] = {}
        self.sampling: dict = {}
        self.steps = 0

    def add(self, rid: int, prompt: list[int], max_tokens: int, temperature: float = 0.0) -> None:
        from mstar.engine.resources.kv.config import KVReqConfig
        from mstar.engine.resources.sampler.config import SamplingReqConfig

        max_tokens, caps = _fitted(self.model, self.kv, len(prompt), max_tokens)
        kv = KVReqConfig()
        kv.apply_conductor_config(
            # the layout the model's `process_prompt` gives a text prompt
            kv_layout={"main": self.model.kv_layout({}, len(prompt))[KV_CACHE]["main"].row()}, loop_caps=caps,
        )
        sampling = SamplingReqConfig(temperature=temperature, top_k=0, top_p=1.0, ignore_eos=True)
        sampling.apply_conductor_config(seed=rid)
        self.sampling[rid] = sampling
        self.eng.add_request(rid, {"kv_cache": kv, "sampler": sampling})
        sampler = self.eng._resources["sampler"]
        if sampler.ask(rid, NODE, "prefill_text") is not None:
            sampler.reserve(rid, NODE, "prefill_text", None)
        self.out[rid], self.max[rid] = [], max_tokens

    def _run(self, walk: str, rows: dict[int, list[int]], metadata: dict):
        from mstar.engine.engine import ExecutingBatch
        from mstar.engine.resources.step import StepContext
        from mstar.model.submodule_base import HostRows

        device = self.eng._device
        rids = list(rows)
        batch = ExecutingBatch(
            node_name=NODE,
            per_request_info={rid: SimpleNamespace(
                rid=rid, request_id=rid, rid_handle=rid, graph_walk=walk, max_tokens=self.max[rid],
                step_metadata=metadata, resource_configs={"sampler": self.sampling[rid]},
                update_publish_info=lambda published: None, dynamic_loop_iter_counts={},
            ) for rid in rids},
            step_context=StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False),
            per_request_input_tensors={
                rid: {"text_inputs": [torch.tensor(row, dtype=torch.long, device=device)]} for rid, row in rows.items()
            },
        )
        self.eng.prepare_inputs(batch)
        out = self.eng.exec_and_postprocess(batch)
        assert batch.admit_error is None, batch.admit_error
        # what the worker's postprocess does after the forward: the host rows, then a verify step's token cut
        host = None
        if out.check_stop_buffers is not None:
            host = HostRows(tuple(out.row_request_ids or rids), {
                name: t.cpu() for name, t in out.check_stop_buffers.items()
            })
        if VERIFY_TOKENS in (out.check_stop_buffers or ()):
            self.eng.cut_verify_step(batch, out, host)
        return batch, out, host

    def prefill(self, prompts: dict[int, list[int]]) -> None:
        _, out, _ = self._run("prefill_text", prompts, {"is_prefill": True, "final_prefill": True})
        for rid in prompts:
            token = int(out.per_rid_outputs[rid]["new_token"][0].reshape(-1)[0])
            self.out[rid].append(token)
            self.runs[rid] = [token]

    def step(self, rids: list[int]) -> list[int]:
        """One decode step over ``rids``; returns the rows that stopped."""
        self.steps += 1
        batch, out, host = self._run("decode", {rid: self.runs[rid] for rid in rids}, {})
        if not self.k:
            tokens = out.check_stop_buffers["new_token"].reshape(-1).tolist()
            for i, rid in enumerate(rids):
                self.out[rid].append(int(tokens[i]))
                self.runs[rid] = [int(tokens[i])]
            return [rid for rid in rids if len(self.out[rid]) >= self.max[rid]]
        stops = self.eng.check_stop_for_batch(batch, out.per_rid_outputs, host)
        assert VERIFY_ACCEPTED in host.buffers
        for rid in rids:
            run = out.per_rid_outputs[rid]["new_token"][0].reshape(-1).tolist()
            self.out[rid] += run
            self.runs[rid] = run
        return [rid for rid in rids if stops.get(rid)]


def _decode(driver: _Driver, prompts: dict[int, list[int]], max_tokens: int,
            temperature: float = 0.0) -> dict[int, list[int]]:
    for rid, prompt in prompts.items():
        driver.add(rid, prompt, max_tokens, temperature)
    driver.prefill(prompts)
    going = list(prompts)
    for _ in range(4 * max_tokens):
        if not going:
            break
        stopped = driver.step(going)
        going = [rid for rid in going if rid not in stopped]
    assert not going, "every request stops at its budget"
    return driver.out


def _recorded_logits(driver: _Driver) -> list[torch.Tensor]:
    """The logits a plain node's steps sample from, one row a call, in order from the next call on: the prompt step's
    last row, then each decode step's row (one request)."""
    lm = driver.eng._submodules[NODE].submodule.model
    logits, rows = lm.logits, []

    def recorded(hidden: torch.Tensor) -> torch.Tensor:
        out = logits(hidden)
        rows.append(out.detach().float().clone())
        return out

    lm.logits = recorded
    return rows


def _assert_plain_picks(plain: _Driver, prompts: dict[int, list[int]], got: dict[int, list[int]], max_tokens: int):
    """Each token of ``got`` is the plain node's pick within MARGIN, the plain node fed ``got`` itself, so every token
    after a near tie is still checked against the same history."""
    logits = _recorded_logits(plain)
    for rid, prompt in prompts.items():
        logits.clear()
        plain.add(rid, prompt, max_tokens)
        plain.prefill({rid: prompt})
        for token in got[rid][:-1]:
            plain.runs[rid] = [token]
            plain.step([rid])
        assert len(logits) == len(got[rid])
        for j, (row, token) in enumerate(zip(logits, got[rid], strict=True)):
            logp = row.reshape(-1).log_softmax(-1)
            assert float(logp.max() - logp[token]) <= MARGIN, (rid, j, got[rid])


def _prompts() -> dict[int, list[int]]:
    gen = torch.Generator().manual_seed(0)
    return {rid: torch.randint(1, 400, (12 + 5 * rid,), generator=gen).tolist() for rid in range(1, 5)}


MAX_TOKENS = 25


@pytest.fixture(scope="module")
def plain_stream(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _decode(_Driver(*_engine(monkeypatch, tmp_path_factory.mktemp("plain"), 0, captured=False)),
                       _prompts(), MAX_TOKENS)


def _seed(eng, rid: int) -> tuple[torch.Tensor, int]:
    """Request ``rid``'s seed: the MTP layer's output it drafts its next step from, and that step's first draft."""
    from mstar.model.qwen3_5.config import MTP_SEED

    pool = eng._resources[MTP_SEED]
    slot = pool._slots[rid]["main"].index

    def field(name: str) -> torch.Tensor:
        return (pool.block(name, 0) if pool.config.blocks[name].per_layer else pool.block(name))[slot]

    return field("hidden").float(), int(field("draft").reshape(-1)[0])


@pytest.mark.parametrize("wrong_every", [0, 2, 1])
def test_a_greedy_stream_is_the_plain_nodes_whatever_the_drafts(plain_stream, tmp_path, monkeypatch, wrong_every):
    """Drafts all accepted (0), every second one wrong (2) and every one wrong (1): the stream is the plain node's,
    and the steps it took are what the accepted drafts allow. No step's run is cut (24 tokens after the prompt's
    are whole runs of 4, 2 and 1), so the seed the last step left is the one a prompt of the reply but its last token
    writes, which samples that token: the MTP layer's output at the last kept row."""
    oracle = _Oracle(plain_stream, wrong_every)
    driver = _Driver(*_engine(monkeypatch, tmp_path, K, captured=False, oracle=oracle))
    prompts = _prompts()

    got = _decode(driver, prompts, MAX_TOKENS)

    assert got == plain_stream
    per_step = {0: K + 1, 2: 2, 1: 1}[wrong_every]
    assert driver.steps == -(-(MAX_TOKENS - 1) // per_step), "each step keeps what its accepted drafts allow"
    for rid, prompt in prompts.items():
        history = prompt + got[rid][:-1]
        driver.add(100 + rid, history, 2)
        driver.prefill({100 + rid: history})
        assert driver.out[100 + rid] == got[rid][-1:]
        (decoded, draft), (fresh, fresh_draft) = _seed(driver.eng, rid), _seed(driver.eng, 100 + rid)
        rel = float((decoded - fresh).norm() / fresh.norm())
        assert rel < 0.05 and draft == fresh_draft, f"request {rid}: its seed is {rel:.3f} off a prompt's"


@pytest.mark.parametrize("captured", [False, True])
def test_the_mtp_layers_own_drafts_keep_the_plain_picks(tmp_path, monkeypatch, captured):
    driver = _Driver(*_engine(monkeypatch, tmp_path / "mtp", K, captured=captured))
    replays = _replays(monkeypatch)

    got = _decode(driver, _prompts(), MAX_TOKENS)
    # the prompt step replays the 4-row capture, and each decode step the bs=8 one
    assert len(replays) == (driver.steps + 1 if captured else 0)
    assert {rid: len(reply) for rid, reply in got.items()} == dict.fromkeys(_prompts(), MAX_TOKENS)
    plain = _Driver(*_engine(monkeypatch, tmp_path / "plain", 0, captured=False))
    _assert_plain_picks(plain, _prompts(), got, MAX_TOKENS)


def test_a_captured_prompt_step_seeds_as_an_eager_one(tmp_path, monkeypatch):
    """Three prompts replay the 4-row prompt capture with a padding row: each request's seed, the MTP layer's output
    at its prompt's last row and its first draft, is the one an eager prompt step leaves."""
    prompts = {rid: prompt for rid, prompt in _prompts().items() if rid < 4}
    seeds = {}
    for captured in (False, True):
        driver = _Driver(*_engine(monkeypatch, tmp_path / f"captured{captured}", K, captured=captured))
        replays = _replays(monkeypatch)
        for rid, prompt in prompts.items():
            driver.add(rid, prompt, 4)
        driver.prefill(prompts)
        assert len(replays) == int(captured)
        seeds[captured] = {rid: _seed(driver.eng, rid) for rid in prompts}
    for rid in prompts:
        (eager, draft), (replayed, replayed_draft) = seeds[False][rid], seeds[True][rid]
        rel = float((replayed - eager).norm() / eager.norm())
        assert rel < 0.05 and replayed_draft == draft, f"request {rid}: its seed is {rel:.3f} off an eager step's"


def test_the_step_that_spends_the_budget_keeps_its_block_within_the_pages(tmp_path, monkeypatch):
    """A 23-token prompt with a budget of 26 and its drafts all accepted spends its budget on the step from its 25th
    token, which emits 1 but keeps its block of 4: the cache ends at 51, three entries onto a page that only the loop
    cap's k reserve (the fixture checks no request passes its footprint)."""
    gen = torch.Generator().manual_seed(2)
    prompt = {1: torch.randint(1, 400, (23,), generator=gen).tolist()}
    # the drafts' reference runs a block past the budget, so the last step accepts all its drafts too
    reference = _decode(_Driver(*_engine(monkeypatch, tmp_path / "plain", 0, captured=False)), prompt, 26 + K + 1)
    driver = _Driver(*_engine(monkeypatch, tmp_path / "mtp", K, captured=False, oracle=_Oracle(reference, 0)))

    got = _decode(driver, prompt, 26)[1]

    assert got == reference[1][:26]
    assert int(driver.eng._resources["kv_cache"]._streams[1]["main"].stored_len) == 23 + 24 + K + 1


def test_the_mtp_layers_entries_over_a_reply_are_a_prompts(tmp_path, monkeypatch):
    """After decoding, each kept row of the MTP layer's KV layer is what a prompt of the same history writes: the
    stack's output at the row and the token after it, at the row's own position. Its last kept row read the token the
    request decodes next, which the prompt samples, so it is left out."""
    eng, model, kv_spec = _engine(monkeypatch, tmp_path, K, captured=True)
    driver = _Driver(eng, model, kv_spec)
    prompts = _prompts()
    out = _decode(driver, prompts, MAX_TOKENS)
    config = model.config
    pool_layer = sorted({*config.full_layer_indices, config.mtp_layer}).index(config.mtp_layer)
    kv = eng._resources["kv_cache"]
    tensor = kv.kv_cache.tensor

    def entries(rid: int, n: int) -> torch.Tensor:
        pages = [int(x) for x in kv._streams[rid]["main"].page_indices]
        return tensor[pool_layer, pages].float().transpose(0, 1).reshape(2, -1, *tensor.shape[4:])[:, :n]

    for rid, prompt in prompts.items():
        n = min(int(kv._streams[rid]["main"].stored_len), len(prompt) + len(out[rid]))
        history = (prompt + out[rid])[:n]
        driver.add(100 + rid, history, 2)
        driver.prefill({100 + rid: history})
        decoded, fresh = entries(rid, n)[:, len(prompt):n - 1], entries(100 + rid, n)[:, len(prompt):n - 1]
        rel = float((decoded - fresh).norm() / fresh.norm())
        assert rel < 0.05, f"request {rid}: its MTP entries over the reply are {rel:.3f} off a prompt's"


def test_a_request_at_the_contexts_end_gets_k_fewer_tokens(tmp_path, monkeypatch):
    """A 480-token prompt in the 512-token context asking for 64: the conductor fits a plain node's reply to the 33
    tokens of room and a drafting node's to k fewer, whose last step keeps its block inside the context. Each of its
    tokens is the plain node's pick within MARGIN, the plain node fed the drafting node's reply: over 480 random
    tokens the logits flatten, and a verify block's kernels and a decode row's read a near tie apart on some prompts
    of this length (the plain node's captured steps against its eager ones too), so the replies may part, and every
    token after that is still checked against the same history."""
    gen = torch.Generator().manual_seed(1)
    prompt = {1: torch.randint(1, 400, (480,), generator=gen).tolist()}

    driver = _Driver(*_engine(monkeypatch, tmp_path / "mtp", K, captured=True))
    emitted, step = [], driver.step

    def counted(rids):
        emitted.append(len(driver.out[1]))
        return step(rids)

    driver.step = counted
    got = _decode(driver, prompt, 64)[1]
    assert len(got) == 33 - K
    # the last step's block, from its input token's position on, inside the context
    assert len(prompt[1]) + emitted[-1] - 1 + K < 512, emitted

    plain = _Driver(*_engine(monkeypatch, tmp_path / "plain", 0, captured=False))
    assert _fitted(plain.model, plain.kv, len(prompt[1]), 64)[0] == 33
    _assert_plain_picks(plain, prompt, {1: got}, 64)


def test_a_sampled_request_verifies_on_the_sampler_and_keeps_its_budget(tmp_path, monkeypatch):
    runs = []
    for i in range(2):
        driver = _Driver(*_engine(monkeypatch, tmp_path / str(i), K, captured=True))
        runs.append(_decode(driver, _prompts(), MAX_TOKENS, temperature=1.0))

    assert all(len(tokens) == MAX_TOKENS for tokens in runs[0].values())
    assert runs[0] == runs[1], "a seeded request draws the same verdicts in any run"
