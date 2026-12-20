"""Speculative sampling on the sampler (`sampler.verify`).

Greedy rows accept drafts while they are the argmax. Sampled rows emit a run distributed as sampling the target one
token at a time, whatever the drafts. Every rank keeps rank 0's verdict, and a row's offset moves past the numbers
its verify drew. Sampled drafts and verifies run vLLM's kernels (`gumbel`, `rejection`), on CUDA.
"""
from __future__ import annotations

import math
import sys

import pytest
import torch

sys.path.insert(0, ".")

from mstar.engine.resources.sampler.config import SamplerStep, SamplingReqConfig  # noqa: E402
from mstar.engine.resources.sampler.gumbel import gumbel_sample  # noqa: E402
from mstar.engine.resources.sampler.resource import SamplerResource  # noqa: E402
from mstar.engine.resources.sampler.utils import SamplerBuffers, SamplingConfig  # noqa: E402
from mstar.engine.resources.sampler.verify import (  # noqa: E402
    draft_tokens,
    filtered_probs,
    greedy_verify,
    sampled_verify,
    verify_rows,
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


def _verify(
    target: torch.Tensor, drafts: torch.Tensor, seed: torch.Tensor, offset: torch.Tensor,
    draft_logits: torch.Tensor | None = None, temperature: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`sampled_verify` of ``drafts`` ``[n, k]`` against the target's logits ``target`` ``[n * (k + 1), V]``, each
    row at its ``seed`` and ``offset``, at temperature 1 unless given."""
    n, k = drafts.shape
    if temperature is None:
        temperature = torch.ones(n, device=target.device)
    return sampled_verify(target, drafts, verify_rows(n, k, offset), temperature, seed, draft_logits)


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


@requires_cuda
@pytest.mark.parametrize("vocab, tied", [(7, False), (154880, True)], ids=["one-block", "ties-across-blocks"])
def test_greedy_verify_is_the_sampled_verify_of_rows_at_temperature_0(vocab, tied):
    """The greedy fast path gives the kernels' tokens and counts on rows at temperature 0, at any seed; with the
    maximum tied in two vocabulary blocks, both take the lower index, as torch.argmax does, so a draft of the
    higher one is refused."""
    torch.manual_seed(1)
    n, k = 64, 3
    logits = torch.randn(n * (k + 1), vocab)
    if tied:
        rows = torch.arange(n * (k + 1))
        low, high = torch.randint(0, vocab // 2, rows.shape), torch.randint(vocab // 2, vocab, rows.shape)
        logits[rows, low] = logits[rows, high] = logits.max() + 1
    top = logits.argmax(-1).view(n, k + 1)
    # about half the drafts right; when tied, the others are the tied higher index
    wrong = high.view(n, k + 1)[:, :k] if tied else torch.randint(vocab, (n, k))
    drafts = torch.where(torch.rand(n, k) < 0.5, top[:, :k], wrong)
    logits, drafts, index = logits.cuda(), drafts.cuda(), torch.arange(n, device="cuda")
    full = _verify(logits, drafts, index * 7919, index * 13, temperature=torch.zeros(n, device="cuda"))
    assert _same_run(full, greedy_verify(logits, drafts))


def _run_distribution(p: torch.Tensor, drafts: list[int], rows: int) -> dict[tuple[int, ...], float]:
    """The emitted runs' frequencies over ``rows`` rows of one request's drafts at independent positions."""
    k = len(drafts)
    target = p.log().cuda().expand(rows, k + 1, p.shape[-1]).reshape(rows * (k + 1), -1)
    tokens, accepted = _verify(target, torch.tensor(drafts, device="cuda").expand(rows, k),
                               torch.full((rows,), 7, device="cuda"), torch.arange(rows, device="cuda") * (k + 1))
    runs: dict[tuple[int, ...], int] = {}
    for row, a in zip(tokens.tolist(), accepted.tolist(), strict=True):
        runs[tuple(row[: a + 1])] = runs.get(tuple(row[: a + 1]), 0) + 1
    return {run: count / rows for run, count in runs.items()}


@requires_cuda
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


@requires_cuda
def test_a_draft_the_target_holds_all_of_is_always_kept_and_one_it_holds_none_of_never_is():
    """The closed forms at the ends. Draft = target (p = 1 at every draft, as for a greedy row drafting its own argmax):
    every draft is kept at any number, and the token after them follows p_{k+1}. A draft p holds none of is refused at
    every number, and the token in its place follows p itself, from which removing the draft removes nothing."""
    rows, k, vocab = 4096, 3, 5
    drafts = torch.randint(vocab - 1, (rows, k), generator=torch.Generator().manual_seed(0)).cuda()
    index = torch.arange(rows, device="cuda")
    seed, offset = index * 7919, index * 13
    after = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0], device="cuda")
    p = torch.zeros(rows, k + 1, vocab, device="cuda")
    p[:, :k].scatter_(2, drafts[..., None], 1.0)
    p[:, k] = after
    tokens, accepted = _verify(p.view(-1, vocab).log(), drafts, seed, offset)
    assert (accepted == k).all() and torch.equal(tokens[:, :k], drafts)
    # about 4 standard errors at 4096 rows
    assert (torch.bincount(tokens[:, k], minlength=vocab) / rows - after).abs().max() < 0.03

    p[:, 0] = after
    tokens, accepted = _verify(p.view(-1, vocab).log(), torch.full((rows, k), vocab - 1, device="cuda"), seed, offset)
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


def _speculative_replies(
    p: torch.Tensor, draft_after: torch.Tensor | None, k: int, q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """_REPLIES replies decoded k drafts a verify step, each step's drafts the drafter's greedy chain from the reply's
    last token (``draft_after[token]``), or with ``q`` its chain sampled from ``q[last]`` (`draft_tokens`, at the
    step's offset plus the draft's position), verified against ``p`` at the reply's own seed and an offset that moves
    by ``k + 1`` a step, as the sampler moves it. Also the drafts accepted a verify row."""
    dev = "cuda"
    log_p = p.to(dev).log()
    log_q = None if q is None else q.to(dev).log()
    draft_after = None if draft_after is None else draft_after.to(dev)
    n, arange = _REPLIES, torch.arange(k + 1, device=dev)
    out = torch.zeros(n, _LENGTH + k + 1, dtype=torch.long, device=dev)
    emitted, last = torch.zeros(n, dtype=torch.long, device=dev), torch.full((n,), _START, device=dev)
    seed, offset = torch.arange(n, device=dev) * 7919 + 1, torch.zeros(n, dtype=torch.long, device=dev)
    verified = kept = 0
    while (live := (emitted < _LENGTH).nonzero().squeeze(1)).numel():
        draft_logits = None
        if log_q is None:
            drafts = [draft_after[last[live]]]
            for _ in range(k - 1):
                drafts.append(draft_after[drafts[-1]])
            drafts = torch.stack(drafts, 1)
        else:
            drafts, logits = [], []
            ones = torch.ones(len(live), device=dev)
            for position in range(k):
                row = log_q[drafts[-1] if drafts else last[live]]
                drafts.append(draft_tokens(row, ones, seed[live], offset[live] + position))
                logits.append(row)
            drafts, draft_logits = torch.stack(drafts, 1), torch.stack(logits, 1)
        # row j of the block follows the anchor and the j drafts after it
        follows = torch.cat([last[live, None], drafts], 1)
        tokens, accepted = _verify(log_p[follows].reshape(-1, log_p.shape[-1]), drafts, seed[live], offset[live],
                                   draft_logits)
        offset[live] += k + 1
        run = arange[None, :] <= accepted[:, None]
        cols = emitted[live, None] + arange
        out[live[:, None].expand_as(cols)[run], cols[run]] = tokens[run]
        emitted[live] += accepted + 1
        last[live] = tokens.gather(1, accepted[:, None]).squeeze(1)
        verified, kept = verified + live.numel(), kept + int(accepted.sum())
    return out[:, :_LENGTH].cpu(), kept / verified


def _plain_replies(p: torch.Tensor) -> torch.Tensor:
    """_REPLIES replies sampled one token a step, from ``p`` after the last token."""
    generator, last, out = torch.Generator().manual_seed(0), torch.full((_REPLIES,), _START), []
    for _ in range(_LENGTH):
        last = torch.multinomial(p[last], 1, generator=generator).squeeze(1)
        out.append(last)
    return torch.stack(out, 1)


@requires_cuda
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

    law, noise = _law(p)
    on, off = _frequencies(spec), _frequencies(_plain_replies(p))

    def distance(a, b):
        return 0.5 * (a - b).abs().sum().item()

    assert distance(off, law) < 1.5 * noise, "the plain sampler this test compares with doesn't sample the law"
    assert distance(on, law) < 1.5 * noise, (distance(on, law), noise)
    assert distance(on, off) < 1.5 * math.sqrt(2) * noise, (distance(on, off), noise)


def _law(p: torch.Tensor) -> tuple[torch.Tensor, float]:
    """The reply law, the product of ``p(next | last)`` along a reply, and the mean distance from it of _REPLIES
    replies' frequencies: each reply's frequency is off by sqrt(2 / pi) sqrt(q (1 - q) / n) on average, and two
    samples are sqrt(2) times as far apart."""
    vocab = p.shape[-1]
    grid = torch.cartesian_prod(*[torch.arange(vocab)] * _LENGTH)
    before = torch.cat([torch.full((len(grid), 1), _START), grid[:, :-1]], 1)
    law = torch.zeros(len(grid), dtype=torch.float64)
    law[_reply_index(grid)] = p.double()[before, grid].prod(1)
    return law, 0.5 * math.sqrt(2 / math.pi / _REPLIES) * (law * (1 - law)).sqrt().sum().item()


@requires_cuda
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("drafter", ["near", "permuted", "flat"])
def test_sampled_drafts_decode_the_replies_plain_sampling_does(k, drafter):
    """Drafts sampled from a drafter's own distribution q, each fed to the next draft, as DSpark drafts: a draft is
    kept with probability min(1, p / q) and a refused one's place is drawn from (p - q)+, so the replies follow the
    target's law whatever q is. A q near p keeps most drafts; one with the target's tokens permuted keeps few."""
    p = torch.softmax(_LOGITS, -1)
    noise = torch.randn(_LOGITS.shape, generator=torch.Generator().manual_seed(2))
    q = torch.softmax({"near": _LOGITS * 0.8 + 0.1 * noise, "permuted": _LOGITS.roll(1, -1),
                       "flat": torch.zeros_like(_LOGITS)}[drafter], -1)
    spec, kept = _speculative_replies(p, None, k, q=q)
    # each draft is kept with probability sum(min(p, q)) at its row: the walk mixes rows, so bound by them
    overlap = torch.minimum(p, q).sum(-1)
    assert overlap.min() ** k * 0.9 < kept / k < 1.1 * overlap.max(), (kept, overlap)
    law, noise = _law(p)
    on = _frequencies(spec)
    assert 0.5 * (on - law).abs().sum().item() < 1.5 * noise, (0.5 * (on - law).abs().sum().item(), noise)


@requires_cuda
def test_a_draft_sampled_from_the_target_itself_is_always_kept():
    """q = p: log p(d) > log u + log q(d) at every number u in (0, 1), so every draft is kept, and the token after them
    follows p_{k+1}. Speculative sampling's best case: what a drafter that matches the target reaches. (In fp32 the
    sum rounds back to log q for u within about |log q| 2^-24 of 1, a refusal about once in ten million drafts.)"""
    p = torch.softmax(_LOGITS, -1)
    _, kept = _speculative_replies(p, None, 3, q=p)
    assert kept == 3


@requires_cuda
def test_the_drafting_stream_is_not_the_verify_stream():
    """A draft and a verify's replacement token at the same seed and position draw noise of their own: from flat
    logits, where the noise alone picks the token, they agree about once in V rows, as independent draws do."""
    rows, vocab = 8192, 64
    flat = torch.zeros(rows, vocab, device="cuda")
    index, ones = torch.arange(rows, device="cuda"), torch.ones(rows, device="cuda")
    seed, pos = index * 31 + 5, index * 4
    drafting = gumbel_sample(flat, index, ones, seed, pos, apply_temperature=True, is_drafting=True)
    verifying = gumbel_sample(flat, index, ones, seed, pos, apply_temperature=False, is_drafting=False)
    assert (drafting == verifying).float().mean().item() < 2 / vocab
    for tokens in (drafting, verifying):
        # each stream uniform on its own: about 6 standard errors at 8192 rows
        assert (torch.bincount(tokens, minlength=vocab) / rows - 1 / vocab).abs().max() < 0.008


@requires_cuda
def test_draws_depend_on_seed_and_offset_alone():
    """A request's run is the same alone in a batch, at the offset it reaches later, as in a batch."""
    k, vocab = 3, 4096
    generator = torch.Generator().manual_seed(6)
    logits = torch.randn(3 * (k + 1), vocab, generator=generator).cuda()
    drafts = torch.randint(vocab, (3, k), generator=generator).cuda()
    seed, offset = torch.tensor([5, 5, 9], device="cuda"), torch.tensor([0, 3, 0], device="cuda")
    tokens, accepted = _verify(logits, drafts, seed, offset)
    alone = _verify(logits[k + 1: 2 * (k + 1)], drafts[1:2], seed[1:2], offset[1:2])
    assert _same_run((tokens[1:2], accepted[1:2]), alone)
    # from flat logits: the same seed and position draw alike, another seed or position apart
    flat = torch.zeros(4, 1 << 16, device="cuda")
    drawn = gumbel_sample(flat, torch.arange(4, device="cuda"), torch.ones(4, device="cuda"),
                          torch.tensor([5, 5, 9, 5], device="cuda"), torch.tensor([0, 3, 0, 0], device="cuda"),
                          apply_temperature=True, is_drafting=False).tolist()
    assert drawn[0] == drawn[3] and len(set(drawn[:3])) == 3


@requires_cuda
def test_both_halves_of_the_seed_key_the_stream():
    """Seeds alike in their low 32 bits draw apart: both halves of the 64-bit seed enter the hash on their own."""
    n, vocab = 32, 1 << 16
    flat = torch.zeros(2 * n, vocab, device="cuda")
    seed = torch.tensor([(1 << 32) | 7] * n + [(2 << 32) | 7] * n, device="cuda")
    drawn = gumbel_sample(flat, torch.arange(2 * n, device="cuda"), torch.ones(2 * n, device="cuda"), seed,
                          torch.arange(n, device="cuda").repeat(2), apply_temperature=True, is_drafting=False)
    assert (drawn[:n] != drawn[n:]).float().mean().item() > 0.9


@requires_cuda
@pytest.mark.parametrize("vocab", [512, 2500])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_a_row_of_nan_or_minus_inf_logits_draws_a_token_in_the_vocabulary(vocab, temperature):
    """A captured step's padding rows can hold garbage logits, and a draw over them still names a token in the
    vocabulary, never a lane past it that the kernels' last block masks: the next forward embeds it, and a penalty
    counts it. At temperature 0 it is the token torch.argmax picks, the first NaN. A verify block's tokens too."""
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(4, vocab, generator=generator)
    logits[0] = math.nan
    logits[1, 300] = math.nan
    logits[2] = -math.inf
    logits = logits.cuda()
    rows = torch.arange(4, device="cuda")
    drawn = gumbel_sample(logits, rows, torch.full((4,), temperature, device="cuda"), rows + 5, rows,
                          apply_temperature=True, is_drafting=False)
    assert ((drawn >= 0) & (drawn < vocab)).all(), drawn
    if temperature == 0:
        assert drawn.tolist() == logits.argmax(-1).tolist()
    tokens, _ = _verify(logits, torch.zeros(1, 3, dtype=torch.long, device="cuda"), rows[:1], rows[:1],
                        temperature=torch.full((1,), temperature, device="cuda"))
    assert ((tokens >= 0) & (tokens < vocab)).all(), tokens


@requires_cuda
@pytest.mark.parametrize("case", ["draft", "argmax drafts, lean", "argmax drafts, filtered", "sampled drafts, lean"])
def test_a_tie_draws_and_verifies_at_a_tiny_temperature_as_at_temperature_1(case):
    """Four tied logits of 16, the rest far below, in two vocabulary blocks: at temperature 2^-16 every draft, verdict
    and emitted token is the one at temperature 1, on a lean step as on one that filters, as the kernels subtract the
    row's max before the temperature. Scaled first, the tie sits at 2^20, where fp32 steps by 0.125: the log-sum's
    log 4 rounds (a draft kept 25.3% of the time, not 25%) and so does the Gumbel noise (the lower token id wins a
    near tie), and a neighbour that filters, sending the step through the probabilities, changed a row's verdicts."""
    rows, vocab, tied = 4096, 9216, [0, 1, 9000, 9001]
    logits = torch.full((vocab,), -1000.0, device="cuda")
    logits[tied] = 16.0
    rids = list(range(rows))

    def run(temperature: float) -> tuple[torch.Tensor, ...]:
        if case == "draft":
            index = torch.arange(rows, device="cuda")
            t = torch.full((rows,), temperature, device="cuda")
            return (draft_tokens(logits.expand(rows, vocab).contiguous(), t, index * 7919 + 3, index * 2),)
        resource = SamplerResource(vocab_size=vocab, enable_repetition_penalty=False, device=torch.device("cuda"),
                                   verify_draft_tokens=1)
        resource.resource_key = "sampler"
        for rid in rids:
            config = SamplingConfig(temperature=temperature, top_k=0, top_p=1.0)
            config.set_seed(1000 + rid)
            resource._sampler._sampling_config[rid] = config
        lean = case.endswith("lean")
        resource._unfiltered_this_step, resource._apply_filters_this_step = lean, not lean
        drafts, draft_logits = torch.full((rows, 1), 1, device="cuda"), None
        if case.startswith("sampled"):
            q = torch.full((vocab,), -1000.0, device="cuda")
            q[[0, 9000]] = 16.0  # half on each of two tied tokens
            draft_logits = q.expand(rows, 1, vocab).contiguous()
            drafts = _drafted(resource, rids, draft_logits)
        # one draft, then the tie again for the token after it
        return resource.verify(rids, logits.expand(rows * 2, vocab).contiguous(), drafts, draft_logits)

    tiny, one = run(2.0 ** -16), run(1.0)
    for got, want in zip(tiny, one, strict=True):
        assert torch.equal(got, want)
    # and what they emit first is the target's distribution, uniform on the tie: about 4.4 standard errors
    first = one[0] if case == "draft" else one[0][:, 0]
    assert (torch.bincount(first, minlength=vocab)[tied] / rows - 0.25).abs().max() < 0.03


# ---- the resource ----

VOCAB, K = 16, 3


def _block(n: int, device="cpu", seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(n * (K + 1), VOCAB, generator=generator)
    return logits.to(device), torch.randint(VOCAB, (n, K), generator=generator).to(device)


def _eager_greedy(rids=(1, 2), kept=None, device="cpu", lean=True) -> SamplerResource:
    """An eager step over greedy ``rids`` on a sampler verifying ``K`` drafts, lean (greedy, as an eager lean step
    over greedy rows alone is) unless not ``lean``."""
    resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=torch.device(device),
                               verify_draft_tokens=K)
    resource.resource_key = "sampler"
    for rid in rids:
        resource.ingest_request(rid, SamplingReqConfig(temperature=0.0))
    resource.plan(SamplerStep(kept_rids=kept), StepContext(
        request_ids=list(rids), graph_walk="decode", slot=0, capture=False,
        lean=frozenset({"sampler"} if lean else ()),
    ))
    return resource


@pytest.mark.parametrize("unfiltered_lean", [False, True])
def test_a_verifying_samplers_lean_step_is_greedy_or_leaves_the_filters_out(unfiltered_lean):
    """A verifying sampler's lean step takes each row's argmax where its rows all sample greedily, captured or not
    (`greedy_verify`). With ``unfiltered_lean`` it runs where its rows filter nothing, greedy or not: its verify reads
    each row's temperature softmax, and the filters would be most of its time, nor a penalty. An eager one over greedy
    rows alone is then a greedy step too, while a captured one replays the lean twin's kernels, whatever rows it later
    replays for."""
    resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=True, device=torch.device("cpu"),
                               verify_draft_tokens=K, unfiltered_lean=unfiltered_lean)
    resource.resource_key = "sampler"
    resource.ingest_request("greedy", SamplingReqConfig(temperature=0.0, top_p=0.5))  # a greedy row's filters are off
    resource.ingest_request("plain", SamplingReqConfig(temperature=1.0))
    resource.ingest_request("top_p", SamplingReqConfig(temperature=1.0, top_p=0.9))
    resource.ingest_request("penalized", SamplingReqConfig(temperature=1.0, repetition_penalty=1.2))
    assert resource.lean_for(["greedy", "plain"]) is unfiltered_lean
    assert not resource.lean_for(["plain", "top_p"]) and not resource.lean_for(["plain", "penalized"])

    def lean_step(rids, capture=False):
        ctx = StepContext(request_ids=rids, graph_walk="decode", slot=0, capture=capture, lean=frozenset({"sampler"}))
        resource._set_penalty_flags(SamplerStep(), ctx)
        resource._set_lean_flags(ctx)
        return resource._unfiltered_this_step, resource._greedy_this_step, resource._apply_filters_this_step

    if unfiltered_lean:
        assert lean_step(["greedy", "plain"]) == (True, False, False) and not resource._apply_penalty_this_step
        assert lean_step(["greedy"]) == (True, True, False)
        assert lean_step(["greedy"], capture=True) == (True, False, False)
        refusal = r"an unfiltered step \(eager\) has rows that don't leave their filters off: \['top_p'\]"
    else:
        assert lean_step(["greedy"])[:2] == lean_step(["greedy"], capture=True)[:2] == (False, True)
        refusal = r"a greedy step \(eager\) has rows that don't sample greedily: \['plain', 'top_p'\]"
    with pytest.raises(RuntimeError, match=refusal):
        lean_step(["plain", "top_p"])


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


@requires_cuda
def test_a_batch_of_one_hands_the_filters_a_stored_setting_per_row(monkeypatch):
    """The filter kernels index each setting by row of logits: a request's k + 1 rows each need a stored value, which
    a stride-0 view of its one setting is not."""
    from mstar.engine.resources.sampler import resource as resource_module

    seen = []

    def record(logits, *settings):
        seen.extend(s for s in settings if s is not None)
        return _one_hot(logits)

    monkeypatch.setattr(resource_module, "filtered_probs", record)
    resource = _eager_greedy(rids=(1,), device="cuda", lean=False)
    resource.verify([1], *_block(1, "cuda"))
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


def _captured(device: str, lean: bool, configs: dict[str, SamplingConfig]) -> SamplerResource:
    """A resource on a leased step over the rows of ``configs`` padded to 4, its offsets at ``OFFSETS``: the lean
    twin's, without the filters, or the plain bucket's, through them."""
    bufs = SamplerBuffers.allocate(4, torch.device(device), cg_slots=1)
    for rid, config in configs.items():
        bufs.register_request(rid, config)
    bufs.gather_static(list(configs), 4, 0)
    bufs.gather_dynamic(list(configs), 4, 0)
    resource = SamplerResource(vocab_size=VOCAB, enable_repetition_penalty=False, device=torch.device(device),
                               verify_draft_tokens=K)
    resource._cg_sampler = bufs.sampler_for(4, 0)
    resource._cg_sampler.offset_buf.add_(torch.tensor(OFFSETS, device=device))
    resource._unfiltered_this_step, resource._apply_filters_this_step = lean, not lean
    return resource


# ---- the CUDA filters ----


@requires_cuda
def test_a_captured_sampled_verify_at_top_k_1_is_greedy():
    """Top-k 1 leaves each row its argmax: the sampled path through `sample`'s filters accepts and emits as greedy."""
    resource = _captured("cuda", lean=False, configs=_configs(top_k=1))
    logits, drafts = _block(4, "cuda")
    tokens, accepted = resource.verify(["a", "b", "c", "pad"], logits, drafts)
    want = greedy_verify(logits, drafts)
    # the padding row samples at the defaults
    assert _same_run((tokens[:3], accepted[:3]), (want[0][:3], want[1][:3]))


@requires_cuda
def test_an_eager_sampled_verify_draws_what_the_captured_one_draws():
    """The eager step reads the same settings and offsets as the captured one, so it emits the same tokens."""
    # top-k 0: draws that depend on the numbers, not only the argmax
    captured = _captured("cuda", lean=False, configs=_configs(top_k=0))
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
@pytest.mark.parametrize("top_k", [0, 5], ids=["unfiltered", "top-k"])
def test_a_verifying_samplers_sample_draws_a_requests_token_in_any_batch(top_k):
    """A drafting model's prompt token comes from `sample`: a verifying sampler draws it as its verify draws, at the
    request's own seed and offset, so a request draws the same token wherever it sits in the batch, past the
    one-kernel vocabulary too (where `sample`'s FlashInfer draw reads row 0's seed and offset). A top-k request draws
    from its top k."""
    rows, vocab = 64, 8192
    logits = torch.randn(rows, vocab, generator=torch.Generator().manual_seed(4)).cuda()

    def draw(order: list[int]) -> torch.Tensor:
        resource = SamplerResource(vocab_size=vocab, enable_repetition_penalty=False, device=torch.device("cuda"),
                                   verify_draft_tokens=K)
        resource.resource_key = "sampler"
        for rid in order:
            config = SamplingReqConfig(temperature=1.0, top_k=top_k)
            config.apply_conductor_config(seed=1000 + rid)
            resource.ingest_request(rid, config)
        resource.plan(SamplerStep(), StepContext(request_ids=order, graph_walk="prefill", slot=0, capture=False))
        return resource.sample(order, logits[order])

    order = list(range(rows))
    tokens = draw(order)
    assert torch.equal(draw(order[::-1]), tokens.flip(0))
    if top_k:
        assert (logits.topk(top_k, -1).indices == tokens[:, None]).any(-1).all()


@requires_cuda
@pytest.mark.parametrize("lean, vocab, drafted", [
    (True, VOCAB, False), (False, VOCAB, False), (True, 154880, False), (False, 154880, False), (True, VOCAB, True),
], ids=["lean-fused-filter", "filtered-fused-filter", "lean-renorm-filter", "filtered-renorm-filter", "drafted"])
def test_a_verify_replays_in_a_cuda_graph_as_it_runs_eagerly(lean, vocab, drafted):
    """A model's verify step replays as one captured graph (GLM-5.2's MTP step does, and a DSpark step drafts in it
    too): the replay draws the drafts and the verdict a call at the same offsets draws, and moves the offsets past the
    verify's draws alone."""
    rids = ["a", "b", "c", "pad"]
    generator = torch.Generator().manual_seed(5)
    logits = torch.randn(4 * (K + 1), vocab, generator=generator).cuda()
    fixed = torch.randint(vocab, (4, K), generator=generator).cuda()
    draft_logits = (logits.view(4, K + 1, vocab)[:, :K] + 0.3 * torch.randn(4, K, vocab, generator=generator).cuda()
                    if drafted else None)

    def step(resource):
        drafts = fixed if draft_logits is None else _drafted(resource, rids, draft_logits)
        return drafts, resource.verify(rids, logits, drafts, draft_logits)

    want_drafts, want = step(_captured("cuda", lean, _configs(top_k=0)))
    graphed = _captured("cuda", lean, _configs(top_k=0))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        step(graphed)  # compiles the kernels outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got_drafts, got = step(graphed)
    graphed._cg_sampler.offset_buf.copy_(torch.tensor(OFFSETS, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got_drafts, want_drafts) and _same_run(got, want)
    assert graphed._cg_sampler.offset_buf.tolist() == [offset + K + 1 for offset in OFFSETS]


@requires_cuda
def test_under_a_repetition_penalty_speculative_decoding_samples_the_replies_plain_sampling_does():
    """A repetition penalty with drafts: each row of a verify block is penalized by what its request emitted and the
    drafts before it, and a step counts only the tokens it emits, so the replies follow the law of sampling one token
    a step from the penalized target, as `sample` does: the product along a reply of softmax(logits) after the
    penalty on every token the prompt and the reply so far hold. Both through the resource on its graph sampler's
    rows, the drafts sampled from a q near p; the penalty moves the law far past the noise."""
    rows, vocab, k, penalty = _REPLIES, _LOGITS.shape[-1], 3, 3.0
    logits, rids, dev = _LOGITS.cuda(), list(range(_REPLIES)), "cuda"

    def resource() -> tuple[SamplerResource, torch.Tensor]:
        bufs = SamplerBuffers.allocate(rows, torch.device(dev), vocab_size=vocab, cg_slots=1)
        res = SamplerResource(vocab_size=vocab, enable_repetition_penalty=True, device=torch.device(dev),
                              verify_draft_tokens=k)
        res.resource_key = "sampler"
        cg = res._cg_sampler = bufs.sampler_for(rows, 0)
        # each row a request at temperature 1 with its own seed, the prompt's token seen
        cg.temperature_buf.fill_(1.0), cg.top_k_buf.zero_(), cg.top_p_buf.fill_(1.0), cg.offset_buf.zero_()
        cg.rep_penalty_buf.fill_(penalty)
        cg.seed_buf.copy_(torch.arange(rows, device=dev) * 7919 + 1)
        cg.seen_tokens_buf.zero_()[:, _START] = True
        res._apply_penalty_this_step = res._apply_filters_this_step = True
        return res, torch.full((rows,), _START, device=dev)

    res, last = resource()
    plain = []
    for _ in range(_LENGTH):
        last = res.sample(rids, logits[last])
        plain.append(last)

    res, last = resource()
    q = torch.softmax(_LOGITS * 0.8 + 0.1 * torch.randn(_LOGITS.shape, generator=torch.Generator().manual_seed(2)),
                      -1).log().cuda()
    width, arange = _LENGTH + k + 1, torch.arange(k + 1, device=dev)
    spec, emitted = torch.zeros(rows, width, dtype=torch.long, device=dev), torch.zeros(rows, dtype=torch.long,
                                                                                         device=dev)
    while (emitted < _LENGTH).any():
        args, drafts = res.draft_args(rids), [last]
        for i in range(k):
            drafts.append(args.draw(q[drafts[-1]], i))
        drafts = torch.stack(drafts[1:], 1)
        follows = torch.cat([last[:, None], drafts], 1)
        tokens, accepted = res.verify(rids, logits[follows].view(-1, vocab), drafts, q[follows[:, :k]])
        cols = emitted[:, None] + arange
        run = (arange <= accepted[:, None]) & (cols < width)
        spec[torch.arange(rows, device=dev)[:, None].expand_as(cols)[run], cols[run]] = tokens[run]
        emitted += accepted + 1
        last = tokens.gather(1, accepted[:, None]).squeeze(1)

    # the law: a reply's tokens, each from the softmax of the logits after its last token, penalized on the seen ones
    grid = torch.cartesian_prod(*[torch.arange(vocab)] * _LENGTH)
    seen = torch.zeros(len(grid), vocab, dtype=torch.bool)
    seen[:, _START] = True
    prob, before = torch.ones(len(grid), dtype=torch.float64), torch.full((len(grid),), _START)
    plain_law = prob.clone()
    for t in range(_LENGTH):
        row = _LOGITS.double()[before]
        penalized = torch.where(seen, torch.where(row > 0, row / penalty, row * penalty), row)
        prob *= torch.softmax(penalized, -1).gather(1, grid[:, t, None]).squeeze(1)
        plain_law *= torch.softmax(row, -1).gather(1, grid[:, t, None]).squeeze(1)
        seen[torch.arange(len(grid)), grid[:, t]] = True
        before = grid[:, t]
    law, unpenalized = torch.zeros_like(prob), torch.zeros_like(prob)
    law[_reply_index(grid)], unpenalized[_reply_index(grid)] = prob, plain_law
    noise = 0.5 * math.sqrt(2 / math.pi / rows) * (law * (1 - law)).sqrt().sum().item()

    def distance(a, b):
        return 0.5 * (a - b).abs().sum().item()

    assert distance(law, unpenalized) > 5 * noise, "the penalty moves the law"
    assert distance(_frequencies(torch.stack(plain, 1).cpu()), law) < 1.5 * noise
    assert distance(_frequencies(spec[:, :_LENGTH].cpu()), law) < 1.5 * noise


def test_a_verify_refuses_draft_logits_of_another_shape():
    logits, drafts = _block(2)
    for wrong in (torch.zeros(2, K - 1, VOCAB), torch.zeros(2, K, VOCAB + 1)):
        with pytest.raises(ValueError, match=r"come with the logits they were drawn from, \[2, 3, V\] with V at most "
                                             r"the target's 16, and got \(2, "):
            _eager_greedy().verify([1, 2], logits, drafts, wrong)


def _drafted(resource: SamplerResource, rids: list[str], draft_logits: torch.Tensor) -> torch.Tensor:
    """Each row's k drafts drawn with the step's `draft_args` from ``draft_logits`` ``[n, k, V]``, as a drafter draws
    them."""
    args = resource.draft_args(rids)
    return torch.stack([args.draw(draft_logits[:, i], i) for i in range(draft_logits.shape[1])], 1)


@requires_cuda
def test_a_draft_is_drawn_from_the_requests_temperature_softmax():
    """The resource's draft parameters draw each row's draft with `draft_tokens` at the row's temperature and seed, at
    its offset plus the draft's position, the argmax on a greedy row (`draft_tokens` draws from softmax(logits / T):
    `test_sampled_drafts_through_the_resource_keep_the_targets_distribution`)."""
    rids = ["a", "b", "c", "pad"]
    resource = _captured("cuda", lean=True, configs=_configs(top_k=0))
    logits = torch.randn(4, K, VOCAB, generator=torch.Generator().manual_seed(8)).cuda()
    drafts = _drafted(resource, rids, logits)
    cg = resource._cg_sampler
    temperature, seed, offset = cg.temperature_buf[:4], cg.seed_buf[:4], torch.tensor(OFFSETS, device="cuda")
    for i in range(K):
        assert torch.equal(drafts[:, i], draft_tokens(logits[:, i].contiguous(), temperature, seed, offset + i))
    assert torch.equal(drafts[1], logits[1].argmax(-1))
    # drafting moves no offset; the verify does
    assert cg.offset_buf.tolist() == OFFSETS


@requires_cuda
@pytest.mark.parametrize("draft_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("filters", ["lean", "off", "top-k-top-p"])
def test_sampled_drafts_through_the_resource_keep_the_targets_distribution(filters, draft_dtype):
    """End to end on the kernels: rows drafting from softmax(draft_logits / T) with the step's `draft_args` and
    verified through `verify` with their drafts' logits emit a first token distributed as the target's at that
    temperature, after its filters, and keep a draft about as often as sum(min(p, q)) says, and never one p holds none
    of: on a lean step, on one through `sample`'s filters with them off, and on one where top-k and top-p cut p. The
    drafts' logits are fp32 or BF16, as a drafter's are."""
    rows, vocab, temperature = 8192, 6, 0.8
    top_k, top_p = (4, 0.8) if filters == "top-k-top-p" else (0, 1.0)
    rids = list(range(rows))
    resource = SamplerResource(vocab_size=vocab, enable_repetition_penalty=False, device=torch.device("cuda"),
                               verify_draft_tokens=1)
    resource.resource_key = "sampler"
    for rid in rids:
        config = SamplingConfig(temperature=temperature, top_k=top_k, top_p=top_p)
        config.set_seed(1000 + rid)
        resource._sampler._sampling_config[rid] = config
    resource._unfiltered_this_step = filters == "lean"
    resource._apply_filters_this_step = filters != "lean"
    target = torch.tensor([2.0, 1.5, 1.0, 0.0, -1.0, -math.inf], device="cuda")
    drafter = torch.tensor([0.5, 1.8, 1.2, 0.8, 0.0, -1.0], device="cuda").to(draft_dtype)
    logits = torch.stack([target, torch.zeros_like(target)]).repeat(rows, 1)
    draft_logits = drafter.expand(rows, 1, vocab).contiguous()
    drafts = _drafted(resource, rids, draft_logits)
    tokens, accepted = resource.verify(rids, logits, drafts, draft_logits)
    one = torch.ones(1, device="cuda")
    p = filtered_probs(target[None], one * temperature, (one * top_k).int(), one * top_p)[0]
    q = torch.softmax(drafter.float() / temperature, -1)
    if filters == "top-k-top-p":
        assert (p == 0).sum() >= 2, "the filters cut p"
    assert (torch.bincount(drafts[:, 0], minlength=vocab) / rows - q).abs().max() < 0.025
    assert abs(accepted.float().mean().item() - torch.minimum(p, q).sum().item()) < 0.025
    assert (torch.bincount(tokens[:, 0], minlength=vocab) / rows - p).abs().max() < 0.025
    assert (drafts[:, 0] == vocab - 1).any() and not accepted[drafts[:, 0] == vocab - 1].any()


@requires_cuda
def test_top_k_filters_what_a_sampled_row_can_emit():
    rows = 4000
    logits = torch.tensor([3.0, 2.9, 2.8, 0.0, 0.0, 0.0], device="cuda").repeat(rows * 2, 1)
    ones = torch.ones(rows * 2, device="cuda")
    target = filtered_probs(logits, ones, torch.full((rows * 2,), 2, device="cuda", dtype=torch.int32), ones).log()
    # a draft outside the top 2 is never accepted
    tokens, accepted = sampled_verify(
        target, torch.full((rows, 1), 4, device="cuda"), verify_rows(rows, 1, torch.zeros(rows, device="cuda").long()),
        torch.ones(rows, device="cuda"), torch.arange(rows, device="cuda"), filtered=True,
    )
    assert accepted.sum() == 0 and set(tokens[:, 0].tolist()) == {0, 1}


@requires_cuda
def test_multiblock_k7_strided_draft_logits_preserves_target_law():
    """Verify k=7 across 3 vocabulary blocks (vocab=3072 > 1024 block size) with strided
    draft_logits (padded trailing dim poisoned with +50.0 so any OOB stride read fails):
    mean accepted count and target distribution across all 3 blocks match theory, while
    active ratios include q/p < 0.25 to exercise `_log1p_neg_stable`'s polynomial branch."""
    rows, k, vocab, pad = 4096, 7, 3072, 64
    active = [3, 1027, 2051, 3069]  # spread across 3 separate vocabulary blocks
    t_row = torch.full((vocab,), -40.0, device="cuda")
    d_row = torch.full((vocab + pad,), -40.0, device="cuda")
    d_row[vocab:] = 50.0  # poison stride padding so any OOB read breaks softmax
    # Equal target mass across blocks 0, 1, 2 (tokens 3, 1027, 3069) with q/p < 0.25 on tokens 3 & 3069
    t_row[active] = torch.tensor([2.0, 2.0, 0.5, 2.0], device="cuda")
    d_row[active] = torch.tensor([0.0, 2.0, 2.2, 0.0], device="cuda")
    p = torch.softmax(t_row, -1)
    q = torch.softmax(d_row[:vocab], -1)
    assert (q[3] / p[3]).item() < 0.25 and (q[3069] / p[3069]).item() < 0.25

    target = t_row.expand(rows * (k + 1), vocab).contiguous()
    draft_logits = d_row.expand(rows, k, vocab + pad).contiguous()[:, :, :vocab]
    assert draft_logits.stride(1) == vocab + pad

    ones = torch.ones(rows, device="cuda")
    seed = torch.arange(rows, device="cuda") * 997 + 13
    offset = torch.zeros(rows, dtype=torch.long, device="cuda")
    drafts = torch.stack(
        [draft_tokens(draft_logits[:, pos, :], ones, seed, offset + pos) for pos in range(k)], dim=1,
    )
    tokens, accepted = _verify(target, drafts, seed, offset, draft_logits=draft_logits)

    overlap = torch.minimum(p, q).sum().item()
    want_acc = sum(overlap ** j for j in range(1, k + 1))
    assert abs(accepted.float().mean().item() - want_acc) < 0.06
    counts = torch.bincount(tokens[:, 0], minlength=vocab).float() / rows
    assert (counts[active] - p[active]).abs().max().item() < 0.025
