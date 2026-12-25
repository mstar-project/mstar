"""Speculative sampling on the sampler (`sampler.verify`).

Greedy rows accept drafts while they are the argmax. Sampled rows emit a run distributed as sampling the target one
token at a time, whatever the drafts. Every rank keeps rank 0's verdict, and a row's offset moves past the numbers
its verify drew.
"""
from __future__ import annotations

import math
import sys

import pytest
import torch

sys.path.insert(0, ".")

from mstar.engine.resources.sampler.config import SamplerStep, SamplingReqConfig  # noqa: E402
from mstar.engine.resources.sampler.resource import SamplerResource  # noqa: E402
from mstar.engine.resources.sampler.utils import SamplerBuffers, SamplingConfig  # noqa: E402
from mstar.engine.resources.sampler.verify import (  # noqa: E402
    _uniforms,
    chain_verify,
    filtered_probs,
    greedy_verify,
)
from mstar.engine.resources.step import StepContext  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="sampling runs on CUDA")


def _one_hot(logits: torch.Tensor) -> torch.Tensor:
    """A greedy row's distribution: a one-hot at its argmax."""
    return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()


def _same_run(got: tuple[torch.Tensor, torch.Tensor], want: tuple[torch.Tensor, torch.Tensor]) -> bool:
    """The same counts, and the same tokens up to each row's last emitted one."""
    keep = torch.arange(want[0].shape[1], device=want[0].device)[None, :] <= want[1][:, None]
    return torch.equal(got[1], want[1]) and torch.equal(got[0][keep], want[0][keep])


# ---- the math ----


def test_greedy_verify_accepts_drafts_while_they_are_the_argmax():
    torch.manual_seed(0)
    n, k, vocab = 6, 4, 11
    logits = torch.randn(n * (k + 1), vocab)
    top = logits.argmax(-1).view(n, k + 1)
    drafts = top[:, :k].clone()
    # row i's first wrong draft at position i; rows k and on are all right
    for i in range(min(n, k)):
        drafts[i, i] = (drafts[i, i] + 1) % vocab
    tokens, accepted = greedy_verify(logits, drafts)
    for i in range(n):
        want = min(i, k)
        assert accepted[i] == want
        # the accepted drafts, then the target's own token at the first wrong one (or after the last draft)
        assert tokens[i, : want + 1].tolist() == top[i, : want + 1].tolist()


def test_greedy_verify_is_the_sampled_verify_of_a_one_hot():
    """The greedy fast path gives the full path's tokens and counts on a greedy row, at any seed."""
    torch.manual_seed(1)
    n, k, vocab = 64, 3, 7
    logits = torch.randn(n * (k + 1), vocab)
    top = logits.argmax(-1).view(n, k + 1)
    # about half the drafts right
    drafts = torch.where(torch.rand(n, k) < 0.5, top[:, :k], torch.randint(vocab, (n, k)))
    full = chain_verify(_one_hot(logits), drafts, torch.arange(n) * 7919, torch.arange(n) * 13)
    assert _same_run(full, greedy_verify(logits, drafts))


def _run_distribution(p: torch.Tensor, drafts: list[int], rows: int) -> dict[tuple[int, ...], float]:
    """The emitted runs' frequencies over ``rows`` rows of one request's drafts at independent positions."""
    k = len(drafts)
    probs = p.expand(rows, k + 1, p.shape[-1]).reshape(rows * (k + 1), -1)
    tokens, accepted = chain_verify(probs, torch.tensor(drafts).expand(rows, k), torch.full((rows,), 7),
                                    torch.arange(rows) * (k + 1))
    runs: dict[tuple[int, ...], int] = {}
    for row, a in zip(tokens.tolist(), accepted.tolist(), strict=True):
        runs[tuple(row[: a + 1])] = runs.get(tuple(row[: a + 1]), 0) + 1
    return {run: count / rows for run, count in runs.items()}


@pytest.mark.parametrize("drafts", [[0, 0], [2, 1], [1, 2]])
def test_a_sampled_run_is_distributed_as_the_target_token_by_token(drafts):
    # the target's distribution at each of k + 1 positions, independent of the tokens before
    p = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.25, 0.25, 0.5]])
    k = len(drafts)
    observed = _run_distribution(p, drafts, rows=60000)
    # every run a verify can emit: drafts d_0..d_{j-1} accepted, then one token that isn't d_j
    expected: dict[tuple[int, ...], float] = {}
    for j in range(k + 1):
        mass = 1.0
        for i in range(j):
            mass *= float(p[i, drafts[i]])
        for token in range(3):
            if j < k and token == drafts[j]:
                continue
            expected[(*drafts[:j], token)] = mass * float(p[j, token])
    assert set(observed) <= set(expected)
    for run, mass in expected.items():
        # about 4.5 standard errors at 60000 rows
        assert abs(observed.get(run, 0.0) - mass) < 0.009, (run, observed.get(run), mass)


def test_a_draft_the_target_holds_all_of_is_always_kept_and_one_it_holds_none_of_never_is():
    """The closed forms at the ends. Draft = target (p = 1 at every draft, as for a greedy row drafting its own argmax):
    every draft is kept at any number, and the token after them follows p_{k+1}. A draft p holds none of is refused at
    every number, and the token in its place follows p itself, from which removing the draft removes nothing."""
    rows, k, vocab = 4096, 3, 5
    drafts = torch.randint(vocab - 1, (rows, k), generator=torch.Generator().manual_seed(0))
    seed, offset = torch.arange(rows) * 7919, torch.arange(rows) * 13
    after = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0])
    p = torch.zeros(rows, k + 1, vocab)
    p[:, :k].scatter_(2, drafts[..., None], 1.0)
    p[:, k] = after
    tokens, accepted = chain_verify(p.view(-1, vocab), drafts, seed, offset)
    assert (accepted == k).all() and torch.equal(tokens[:, :k], drafts)
    # about 4 standard errors at 4096 rows
    assert (torch.bincount(tokens[:, k], minlength=vocab) / rows - after).abs().max() < 0.03

    p[:, 0] = after
    tokens, accepted = chain_verify(p.view(-1, vocab), torch.full((rows, k), vocab - 1), seed, offset)
    assert (accepted == 0).all()
    assert (torch.bincount(tokens[:, 0], minlength=vocab) / rows - after).abs().max() < 0.03


# A toy target over 4 tokens whose next token depends on the last one, so each of a verify row's k + 1 distributions
# follows the drafts before it, as a model's do. Its argmax goes 0 -> 1 -> 2 -> 3 -> 0, so no two rows of an argmax
# draft chain share a distribution, and a draw from the wrong row shows. A reply is _LENGTH tokens after _START.
_LOGITS = torch.tensor([[0.5, 2.5, -1.0, 0.0], [0.0, -0.5, 2.0, 1.0], [-1.0, 0.0, 0.5, 2.5], [2.0, 1.0, -2.0, 0.5]])
_START, _LENGTH, _REPLIES = 0, 4, 1 << 15


def _reply_index(replies: torch.Tensor) -> torch.Tensor:
    """Each reply ``[n, _LENGTH]``'s index among the vocab ** _LENGTH replies."""
    return (replies * _LOGITS.shape[-1] ** torch.arange(replies.shape[1])).sum(1)


def _frequencies(replies: torch.Tensor) -> torch.Tensor:
    return torch.bincount(_reply_index(replies), minlength=_LOGITS.shape[-1] ** _LENGTH).double() / len(replies)


def _speculative_replies(p: torch.Tensor, draft_after: torch.Tensor, k: int) -> tuple[torch.Tensor, float]:
    """_REPLIES replies decoded k drafts a verify step, each step's drafts the drafter's greedy chain from the reply's
    last token (``draft_after[token]``), verified against ``p`` at the reply's own seed and an offset that moves by
    ``k + 1`` a step, as the sampler moves it. Also the drafts accepted a verify row."""
    n, arange = _REPLIES, torch.arange(k + 1)
    out = torch.zeros(n, _LENGTH + k + 1, dtype=torch.long)
    emitted, last = torch.zeros(n, dtype=torch.long), torch.full((n,), _START)
    seed, offset = torch.arange(n) * 7919 + 1, torch.zeros(n, dtype=torch.long)
    verified = kept = 0
    while (live := (emitted < _LENGTH).nonzero().squeeze(1)).numel():
        drafts = [draft_after[last[live]]]
        for _ in range(k - 1):
            drafts.append(draft_after[drafts[-1]])
        drafts = torch.stack(drafts, 1)
        # row j of the block follows the anchor and the j drafts after it
        follows = torch.cat([last[live, None], drafts], 1)
        tokens, accepted = chain_verify(p[follows].reshape(-1, p.shape[-1]), drafts, seed[live], offset[live])
        offset[live] += k + 1
        run = arange[None, :] <= accepted[:, None]
        cols = emitted[live, None] + arange
        out[live[:, None].expand_as(cols)[run], cols[run]] = tokens[run]
        emitted[live] += accepted + 1
        last[live] = tokens.gather(1, accepted[:, None]).squeeze(1)
        verified, kept = verified + live.numel(), kept + int(accepted.sum())
    return out[:, :_LENGTH], kept / verified


def _plain_replies(p: torch.Tensor) -> torch.Tensor:
    """_REPLIES replies sampled one token a step, from ``p`` after the last token."""
    generator, last, out = torch.Generator().manual_seed(0), torch.full((_REPLIES,), _START), []
    for _ in range(_LENGTH):
        last = torch.multinomial(p[last], 1, generator=generator).squeeze(1)
        out.append(last)
    return torch.stack(out, 1)


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("drafter", ["argmax", "mismatched"])
def test_speculative_decoding_samples_the_replies_plain_sampling_does(k, drafter):
    """Over whole replies of several verify steps, decoding with drafts (spec on) and sampling one token a step (spec
    off) draw from one distribution, the product of the target's p(next | last) along the reply: the distance between
    the two samples, and from each to that law, stays within sampling noise. A drafter that drafts the target's argmax
    has most drafts kept; one that drafts another token has most refused, so the token drawn in a refused draft's place
    decides most replies."""
    p = torch.softmax(_LOGITS, -1)
    top = p.argmax(-1)
    spec, kept = _speculative_replies(p, top if drafter == "argmax" else (top + 1) % len(top), k)
    assert (kept > 0.4 * k) if drafter == "argmax" else (0 < kept < 0.25 * k), kept

    grid = torch.cartesian_prod(*[torch.arange(len(top))] * _LENGTH)
    before = torch.cat([torch.full((len(grid), 1), _START), grid[:, :-1]], 1)
    law = torch.zeros(len(grid), dtype=torch.float64)
    law[_reply_index(grid)] = p.double()[before, grid].prod(1)
    # The mean distance of a sample of n replies from the law: each reply's frequency is off by
    # sqrt(2 / pi) sqrt(q (1 - q) / n) on average. Two samples are sqrt(2) times as far apart.
    noise = 0.5 * math.sqrt(2 / math.pi / _REPLIES) * (law * (1 - law)).sqrt().sum().item()
    on, off = _frequencies(spec), _frequencies(_plain_replies(p))

    def distance(a, b):
        return 0.5 * (a - b).abs().sum().item()

    assert distance(off, law) < 1.5 * noise, "the plain sampler this test compares with doesn't sample the law"
    assert distance(on, law) < 1.5 * noise, (distance(on, law), noise)
    assert distance(on, off) < 1.5 * math.sqrt(2) * noise, (distance(on, off), noise)


def test_draws_depend_on_seed_and_offset_alone():
    seed, offset = torch.tensor([5, 5, 9]), torch.tensor([0, 3, 0])
    a = _uniforms(seed, offset, 4, torch.float32)
    # the same request alone in a batch, at the offset it reaches later
    b = _uniforms(seed[:1], torch.tensor([3]), 4, torch.float32)
    assert torch.equal(a[1], b[0]) and torch.equal(a[0, 3], b[0, 0])
    assert not torch.equal(a[0], a[2])
    assert ((a >= 0) & (a < 1)).all()


def test_seeds_one_32_bit_key_would_merge_draw_apart():
    """Two seeds a 32-bit key folds together, low ^ hash(high ^ salt) equal: the full seed keys the stream."""
    from mstar.engine.resources.sampler.verify import _VERIFY_SALT, _hash32

    hi = torch.tensor([1, 2])
    low = torch.tensor([7, 7]) ^ _hash32(hi ^ _VERIFY_SALT)
    seed = (hi << 32) | low
    assert _hash32(low[0:1] ^ _hash32(hi[0:1] ^ _VERIFY_SALT)) == _hash32(low[1:] ^ _hash32(hi[1:] ^ _VERIFY_SALT))
    a = _uniforms(seed, torch.zeros(2, dtype=torch.long), 8, torch.float64)
    assert not torch.equal(a[0], a[1])


def test_consecutive_steps_never_share_a_number():
    k, seed = 3, torch.tensor([11])
    values = torch.cat([_uniforms(seed, torch.tensor([s * (k + 1)]), k + 1, torch.float64)[0] for s in range(50)])
    assert len(set(values.tolist())) == values.numel()


# ---- the resource ----

VOCAB, K = 16, 3


def _block(n: int, device="cpu", seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(n * (K + 1), VOCAB, generator=generator)
    return logits.to(device), torch.randint(VOCAB, (n, K), generator=generator).to(device)


def _eager_greedy(rids=(1, 2), kept=None) -> SamplerResource:
    """An eager greedy step over ``rids`` on a sampler verifying ``K`` drafts."""
    resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=torch.device("cpu"),
                               verify_draft_tokens=K)
    resource.resource_key = "sampler"
    for rid in rids:
        resource.ingest_request(rid, SamplingReqConfig(temperature=0.0))
    resource.plan(SamplerStep(kept_rids=kept), StepContext(
        request_ids=list(rids), graph_walk="decode", slot=0, capture=False, lean=frozenset({"sampler"}),
    ))
    return resource


def test_a_lean_verify_with_no_filters_refuses_a_row_that_filters():
    resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=torch.device("cpu"),
                               verify_draft_tokens=K, unfiltered_lean=True)
    resource.resource_key = "sampler"
    for rid, config in (("greedy", dict(temperature=0.0, top_p=0.5)), ("plain", dict(temperature=1.0)),
                        ("top_p", dict(temperature=1.0, top_p=0.9))):
        resource.ingest_request(rid, SamplingReqConfig(**config))
    # a greedy row's filters are off
    assert resource.lean_for(["greedy", "plain"]) and not resource.lean_for(["plain", "top_p"])
    ctx = StepContext(request_ids=["plain", "top_p"], graph_walk="decode", slot=0, capture=False,
                      lean=frozenset({"sampler"}))
    with pytest.raises(RuntimeError, match=r"an unfiltered step \(eager\) has rows that filter: \['top_p'\]"):
        resource.plan(SamplerStep(), ctx)


@requires_cuda
def test_a_lean_verify_with_no_filters_draws_what_the_full_one_draws():
    """Rows at temperature 0, 0.7 and 1 that filter nothing: the step without the filter kernels keeps the same drafts
    and emits the same tokens."""
    device = torch.device("cuda")
    n, temperatures = 48, (0.0, 0.7, 1.0)
    logits, drafts = _block(n, device=device)

    def run(lean: bool) -> tuple[torch.Tensor, torch.Tensor]:
        resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=device,
                                   verify_draft_tokens=K, unfiltered_lean=True)
        resource.resource_key = "sampler"
        for rid in range(n):
            resource.ingest_request(rid, SamplingReqConfig(temperature=temperatures[rid % 3], _seed=rid))
        resource.plan(SamplerStep(), StepContext(request_ids=list(range(n)), graph_walk="decode", slot=0,
                                                 capture=False, lean=frozenset({"sampler"} if lean else ())))
        assert resource._unfiltered_this_step is lean and not resource._greedy_this_step
        return resource.verify(list(range(n)), logits, drafts)

    assert _same_run(run(True), run(False))


def test_an_eager_verify_moves_each_kept_rows_offset_past_its_draws():
    """As `sample` does: a dropped row still draws, but its offset stays."""
    resource = _eager_greedy(kept=frozenset({1}))
    logits, drafts = _block(2)
    assert _same_run(resource.verify([1, 2], logits, drafts), greedy_verify(logits, drafts))
    assert resource._sampler._step_offset == {1: K + 1, 2: 0}


def test_every_rank_keeps_rank_0s_verdict():
    """Each rank verifies, then keeps the one verdict rank 0 broadcasts: here rank 0 accepted nothing and emitted
    another token. The step's tokens and counts, which each rank trims its KV and seeds by, are rank 0's."""
    resource = _eager_greedy()
    broadcasts = []

    def rank0(verdict):
        broadcasts.append(verdict.shape)
        theirs = torch.zeros_like(verdict)
        theirs[:, 0] = 5
        return theirs

    resource._sampler._broadcast_tokens = rank0
    tokens, accepted = resource.verify([1, 2], *_block(2))
    assert broadcasts == [(2, K + 2)], "one broadcast carries the tokens and the counts"
    assert accepted.tolist() == [0, 0] and tokens[:, 0].tolist() == [5, 5]


def test_a_verify_of_another_draft_count_is_refused():
    logits, drafts = _block(2)
    with pytest.raises(ValueError, match="verifies 3 drafts a row of the step's 2, and got 2 drafts over 2 rows"):
        _eager_greedy().verify([1, 2], logits[: 2 * K], drafts[:, :2])
    # a verdict for fewer rows than the step's would move every row's offset
    with pytest.raises(ValueError, match="of the step's 2, and got 3 drafts over 1 rows"):
        _eager_greedy().verify([1, 2], logits[: K + 1], drafts[:1])


def test_a_batch_of_one_hands_the_filters_a_stored_setting_per_row(monkeypatch):
    """The filter kernels index each setting by row of logits: a request's k + 1 rows each need a stored value, which
    a stride-0 view of its one setting is not."""
    from mstar.engine.resources.sampler import resource as resource_module

    seen = []

    def record(logits, *settings):
        seen.extend(s for s in settings if s is not None)
        return _one_hot(logits)

    monkeypatch.setattr(resource_module, "filtered_probs", record)
    resource = _eager_greedy(rids=(1,))
    resource._greedy_this_step = False
    resource.verify([1], *_block(1))
    assert seen and all(s.shape == (K + 1,) and s.stride() == (1,) for s in seen)


def _configs(top_k: int) -> dict[str, SamplingConfig]:
    """Rows a and c sample at ``top_k``, b greedily; each with its own seed."""
    configs = {
        "a": SamplingConfig(temperature=0.9, top_k=top_k, top_p=1.0),
        "b": SamplingConfig(temperature=0.0),
        "c": SamplingConfig(temperature=1.2, top_k=top_k, top_p=0.8),
    }
    for seed, config in enumerate(configs.values(), start=7):
        config.set_seed(seed)
    return configs


OFFSETS = [3, 5, 11, 0]


def _captured(device: str, greedy: bool, configs: dict[str, SamplingConfig]) -> SamplerResource:
    """A resource on a leased step over the rows of ``configs`` padded to 4, its offsets at ``OFFSETS``."""
    bufs = SamplerBuffers.allocate(4, torch.device(device), cg_slots=1)
    for rid, config in configs.items():
        bufs.register_request(rid, config)
    bufs.gather_static(list(configs), 4, 0)
    bufs.gather_dynamic(list(configs), 4, 0)
    resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=torch.device(device),
                               verify_draft_tokens=K)
    resource._cg_sampler = bufs.sampler_for(4, 0)
    resource._cg_sampler.offset_buf.add_(torch.tensor(OFFSETS, device=device))
    resource._greedy_this_step, resource._apply_filters_this_step = greedy, True
    return resource


def test_a_captured_greedy_verify_moves_the_graph_samplers_offsets_past_its_draws():
    resource = _captured("cpu", greedy=True, configs=_configs(top_k=0))
    logits, drafts = _block(4)
    assert _same_run(resource.verify(["a", "b", "c", "pad"], logits, drafts), greedy_verify(logits, drafts))
    assert resource._cg_sampler.offset_buf.tolist() == [offset + K + 1 for offset in OFFSETS]


# ---- the CUDA filters ----


@requires_cuda
def test_a_captured_sampled_verify_at_top_k_1_is_greedy():
    """Top-k 1 leaves each row its argmax: the sampled path through `sample`'s filters accepts and emits as greedy."""
    resource = _captured("cuda", greedy=False, configs=_configs(top_k=1))
    logits, drafts = _block(4, "cuda")
    tokens, accepted = resource.verify(["a", "b", "c", "pad"], logits, drafts)
    want = greedy_verify(logits, drafts)
    # the padding row samples at the defaults
    assert _same_run((tokens[:3], accepted[:3]), (want[0][:3], want[1][:3]))


@requires_cuda
def test_an_eager_sampled_verify_draws_what_the_captured_one_draws():
    """The eager step reads the same settings and offsets as the captured one, so it emits the same tokens."""
    # top-k 0: draws that depend on the numbers, not only the argmax
    captured = _captured("cuda", greedy=False, configs=_configs(top_k=0))
    eager = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=torch.device("cuda"),
                            verify_draft_tokens=K)
    eager._sampler._sampling_config = _configs(top_k=0)
    eager._sampler._step_offset = dict(zip("abc", OFFSETS, strict=False))
    eager._apply_filters_this_step = True
    logits, drafts = _block(4, "cuda", seed=3)
    want = captured.verify(["a", "b", "c", "pad"], logits, drafts)
    got = eager.verify(["a", "b", "c"], logits[: 3 * (K + 1)], drafts[:3])
    assert _same_run(got, (want[0][:3], want[1][:3]))
    assert eager._sampler._step_offset == {rid: offset + K + 1 for rid, offset in zip("abc", OFFSETS, strict=False)}


@requires_cuda
@pytest.mark.parametrize("greedy", [True, False], ids=["lean", "sampled"])
@pytest.mark.parametrize("vocab", [VOCAB, 154880], ids=["fused-filter", "renorm-filter"])
def test_a_verify_replays_in_a_cuda_graph_as_it_runs_eagerly(greedy, vocab):
    """A model's verify step replays as one captured graph (GLM-5.2's MTP step does): the replay draws what a call at
    the same offsets draws, and moves the offsets past its draws."""
    rids = ["a", "b", "c", "pad"]
    generator = torch.Generator().manual_seed(5)
    logits = torch.randn(4 * (K + 1), vocab, generator=generator).cuda()
    drafts = torch.randint(vocab, (4, K), generator=generator).cuda()
    want = _captured("cuda", greedy, _configs(top_k=0)).verify(rids, logits, drafts)
    graphed = _captured("cuda", greedy, _configs(top_k=0))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        graphed.verify(rids, logits, drafts)  # compiles the kernels outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = graphed.verify(rids, logits, drafts)
    graphed._cg_sampler.offset_buf.copy_(torch.tensor(OFFSETS, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert _same_run(got, want)
    assert graphed._cg_sampler.offset_buf.tolist() == [offset + K + 1 for offset in OFFSETS]


@requires_cuda
def test_top_k_filters_what_a_sampled_row_can_emit():
    rows = 4000
    logits = torch.tensor([3.0, 2.9, 2.8, 0.0, 0.0, 0.0], device="cuda").repeat(rows * 2, 1)
    ones = torch.ones(rows * 2, device="cuda")
    probs = filtered_probs(logits, ones, torch.full((rows * 2,), 2, device="cuda", dtype=torch.int32), ones)
    # a draft outside the top 2 is never accepted
    tokens, accepted = chain_verify(probs, torch.full((rows, 1), 4, device="cuda"), torch.arange(rows, device="cuda"),
                                    torch.zeros(rows, device="cuda", dtype=torch.long))
    assert accepted.sum() == 0 and set(tokens[:, 0].tolist()) == {0, 1}


@requires_cuda
def test_a_rows_numbers_are_the_same_on_cuda_and_cpu():
    """A counter hash in integer ops: every rank, on any device, draws a request's numbers alike."""
    seed, offset = torch.tensor([5, 2**40 + 3, 9]), torch.tensor([0, 7, 2**33])
    assert torch.equal(_uniforms(seed, offset, K + 1, torch.float32),
                       _uniforms(seed.cuda(), offset.cuda(), K + 1, torch.float32).cpu())
