"""Inkling 2's short convolutions, vLLM's kernels over each row's ring of inputs by position (`ShortConvAddress`):
each row gives what its whole history gives, a verify step's rejected drafts leave a row as if it never ran them, and a
prompt restored from a prefix snapshot runs as its cold run. The attention prologue that runs the key and value
convolutions also writes the clipped q and the distance bias, sheared where the read takes it."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.attn.rel_bias_reference import bias_columns
from mstar.engine.resources.base import CachedPrefix
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.prefix_cache import PrefixCache
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.recurrent.short_conv import address as conv_slots
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Causal,
    Entry,
    KVEntry,
    Read,
    ShortConv,
    TensorType,
    Value,
    settle,
    short_conv_address,
)
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs, state_steps
from mstar.engine.state.calls import short_conv as conv_block
from mstar.model.inkling2.components import language_model
from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
from mstar.model.inkling2.ops.sconv import attention_prologue, shift_rel_proj, short_conv

# a toy SCONV entry: per KV head, its key and value head and its share of one hidden stream
HEADS, HEAD_DIM, STREAM, KERNEL = 2, 16, 24, 4
KV, HID, WIDTH = HEADS * HEAD_DIM, HEADS * STREAM, 2 * HEAD_DIM + STREAM
SLOTS, SINK, CLIP, EPS = 8, 0, 2.0, 1e-6
# the attention's query heads, the rank and distances of its bias, and r's clip
Q_HEADS, D_REL, EXTENT, REL_CLIP = 4, 16, 32, 3.0
_HAS_CUDA = torch.cuda.is_available()
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _HAS_CUDA, reason="needs CUDA"))]
# ring, then each row's slot, the position the step starts it at and its tokens; a padding row on the sink
CASES = {
    "decode": (4, [(3, 0, 1), (1, 5, 1), (5, 40, 1), (SINK, 0, 1)]),
    "verify": (16, [(3, 0, 8), (1, 5, 8), (5, 40, 8), (SINK, 0, 8)]),
    "prompt": (16, [(3, 0, 1), (1, 2, 6), (5, 100, 9), (SINK, 0, 0)]),
    # past the 256 tokens from which the kernel takes its prefill tiles, and the 2,048 from which q and the bias
    # leave the prologue for `_qr_rel_kernel`
    "long_prompt": (16, [(3, 0, 1), (1, 2, 6), (5, 100, 2100), (SINK, 0, 0)]),
}


def _bf16(g: torch.Generator, *shape: int, device: str) -> torch.Tensor:
    return (torch.randn(*shape, generator=g) * 0.5).bfloat16().to(device)


def _layer(dynamic: bool, device: str) -> tuple[torch.Tensor, ...]:
    """The key and value taps, static (channels, kernel) or the dynamic ones' static part (kernel, channels), and the
    stream's static taps."""
    g = torch.Generator().manual_seed(0)
    kv = (KERNEL, KV) if dynamic else (KV, KERNEL)
    return _bf16(g, *kv, device=device), _bf16(g, *kv, device=device), _bf16(g, HID, KERNEL, device=device)


def _extras(g: torch.Generator, tokens: int, dynamic: bool, device: str) -> tuple:
    """A step's per-token key and value taps (None for static ones), and the stream's addend and residual."""
    dyn = tuple(_bf16(g, tokens, HEADS * KERNEL, device=device) for _ in range(2)) if dynamic else None
    return dyn, _bf16(g, tokens, HID, device=device), _bf16(g, tokens, HID, device=device)


def _by_head(x: torch.Tensor) -> torch.Tensor:
    """(n, key + value + stream) inputs as a ring holds them, (n, heads, width)."""
    n = x.shape[0]
    k, v, h = x.split((KV, KV, HID), -1)
    return torch.cat([k.view(n, HEADS, HEAD_DIM), v.view(n, HEADS, HEAD_DIM), h.view(n, HEADS, STREAM)], -1)


def _attention_inputs(g: torch.Generator, tokens: int, full: bool, device: str) -> tuple[tuple, torch.Tensor]:
    """A step's q and r, their scales, a full-attention layer's log scale (None in a window layer) and the bias
    table the prologue reads; then the bias weights that table shifts (`shift_rel_proj`), distance d in column d."""
    q, r = _bf16(g, tokens, Q_HEADS, HEAD_DIM, device=device) * 4, _bf16(g, tokens, Q_HEADS, D_REL, device=device) * 4
    scales = _bf16(g, Q_HEADS, HEAD_DIM, device=device) + 1, _bf16(g, Q_HEADS, D_REL, device=device) + 1
    tau = (1 + torch.rand(tokens, generator=g)).to(device) if full else None
    rel_proj = _bf16(g, D_REL, EXTENT, device=device)
    return (q, r, *scales, tau, shift_rel_proj(rel_proj, not full)), rel_proj


def _run(layer, cache, s, x, dyn, addend, residual, attention=None, rows=None) -> tuple[torch.Tensor, ...]:
    """One step of a visit's convolutions, the key and value ones then the stream's, as the decoder layer runs them:
    their outputs, then the prologue's q and bias, of ``attention`` (`_attention_inputs`) over the read's ``rows``, or
    of zeros over rows of no tokens, made on the device so a CUDA graph can capture them."""
    k_w, v_w, w = layer
    k, v, h = x.split((KV, KV, HID), -1)
    dk, dv = (None, None) if dyn is None else dyn
    if attention is None:
        t, zeros = x.shape[0], partial(torch.zeros, dtype=x.dtype, device=x.device)
        attention = (zeros(t, Q_HEADS, HEAD_DIM), zeros(t, Q_HEADS, D_REL), zeros(Q_HEADS, HEAD_DIM),
                     zeros(Q_HEADS, D_REL), None, shift_rel_proj(zeros(D_REL, EXTENT), False))
        rows = s.block_table.new_zeros(s.block_table.shape[0] + 1), s.block_table.new_zeros(s.block_table.shape[0])
    kv_rows = torch.arange(x.shape[0], device=x.device)
    q_out, k_out, v_out, rel = attention_prologue(
        *attention[:2], k, v, *attention[2:], k_w, v_w, dk, dv, cache, s.pos, s.block_table, s.seq_idx,
        s.slot_mapping, s.query_start, s.tail, kv_rows, *rows, CLIP, REL_CLIP, EPS,
    )
    # the output lands in the residual's place, as in the layer loop's stack
    y = residual.clone()
    short_conv(h, w, cache, s.pos, s.block_table, s.seq_idx, s.slot_mapping, s.query_start, s.tail,
               2 * HEAD_DIM, STREAM, y, addend, y)
    return k_out, v_out, y, q_out, rel


def _clipped(x: torch.Tensor, scale: torch.Tensor, threshold: float, tau: torch.Tensor | None) -> torch.Tensor:
    """The reference's ``ScaledL2Clip``, then a full-attention layer's log scale, each rounded as it rounds them."""
    y = x.float().cpu() * scale.float().cpu()
    y = (y * (threshold / (torch.linalg.vector_norm(y, dim=-1, keepdim=True) + EPS)).clamp(max=1.0)).bfloat16()
    return y if tau is None else (y.float() * tau.cpu()[:, None, None]).bfloat16()


def _reference(layer, seq, start, dyn, addend, residual) -> tuple[torch.Tensor, ...]:
    """A row's outputs from its whole history, ``seq``, its inputs at each position up to the step's last, with zeros
    before position 0: the decoder's convolutions as the reference model writes them, in fp32 rounded where it
    rounds."""
    k_w, v_w, w = (t.float().cpu() for t in layer)
    seq = seq.float().cpu()
    n = seq.shape[0] - start
    padded = torch.cat([seq.new_zeros(KERNEL - 1, seq.shape[1]), seq])
    # taps[i, l]: the input l back from the step's token i
    taps = torch.stack([padded[KERNEL - 1 + start - lag : KERNEL - 1 + start - lag + n] for lag in range(KERNEL)], 1)
    (k_t, v_t, h_t), (k_x, v_x, h_x) = taps.split((KV, KV, HID), -1), seq[start:].split((KV, KV, HID), -1)

    def static(t, x, weight):  # tap k multiplies the input kernel - 1 - k back
        return (((t * weight.flip(1).T).sum(1) + x) * (KERNEL + 1) ** -0.5).bfloat16().float()

    def dynamic(t, x, weight, d):  # tap l multiplies the input l back, plus the token's tap l for the channel's head
        deltas = d.float().cpu().view(n, HEADS, KERNEL).transpose(1, 2).repeat_interleave(HEAD_DIM, 2)
        return (((t * (weight + deltas)).sum(1) + x) * (2 * KERNEL + 1) ** -0.5).bfloat16().float()

    if dyn is None:
        k, v = static(k_t, k_x, k_w), static(v_t, v_x, v_w)
    else:
        k, v = dynamic(k_t, k_x, k_w, dyn[0]), dynamic(v_t, v_x, v_w, dyn[1])
    k, v = k.view(n, HEADS, HEAD_DIM), v.view(n, HEADS, HEAD_DIM)
    k = k * (CLIP / (torch.linalg.vector_norm(k, dim=-1, keepdim=True) + EPS)).clamp(max=1.0)
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + EPS)
    y = (residual.float().cpu() + addend.float().cpu()) + static(h_t, h_x, w)
    return k.bfloat16(), v.bfloat16(), y.bfloat16()


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("kind", list(CASES))
@pytest.mark.parametrize("device", DEVICES)
def test_each_row_convolves_its_whole_history(device, kind, dynamic):
    """Each row of a decode, verify or prompt step (one continuing a prompt from position 2, one past the prefill
    tiles), over a ring a previous request left full, gives what its whole history gives and leaves its last
    ``kernel - 1`` inputs in its ring: on the kernels on CUDA, else on the eager path, to bf16 rounding (fp32 sums in
    another order). The padding row and a bucket's padding write no other slot's ring. Each token's clipped q, and its
    bias of each distance where the read takes it (`bias_columns`), are the reference's."""
    ring, rows = CASES[kind]
    g = torch.Generator().manual_seed(1)
    layer = _layer(dynamic, device)
    cache = _bf16(g, SLOTS, HEADS, ring, WIDTH, device=device)
    seqs = [_bf16(g, start + n, 2 * KV + HID, device=device) for _, start, n in rows]
    for (slot, start, _), seq in zip(rows, seqs, strict=True):
        for q in range(max(start - KERNEL + 1, 0), start):
            cache[slot, :, q % ring] = _by_head(seq[q : q + 1])[0]
    pad = 3 if kind.endswith("prompt") else 0
    x = torch.cat([*(seq[start:] for (_, start, _), seq in zip(rows, seqs, strict=True)),
                   _bf16(g, pad, 2 * KV + HID, device=device)])
    pos = torch.cat([*(torch.arange(start, start + n) for _, start, n in rows), torch.zeros(pad, dtype=torch.long)])
    slots = torch.tensor([slot for slot, _, _ in rows], dtype=torch.int32, device=device)
    if pad:
        last = torch.tensor([n for _, _, n in rows]).cumsum(0) - 1
        s = conv_slots(pos.to(device), slots, SINK, ring, KERNEL, last=last.to(device))
    else:
        s = conv_slots(pos.to(device), slots, SINK, ring, KERNEL, span=rows[0][2])
    dyn, addend, residual = _extras(g, x.shape[0], dynamic, device)
    # a full-attention layer's convolutions are the dynamic ones
    attention, rel_proj = _attention_inputs(g, x.shape[0], dynamic, device)
    cu = torch.tensor([0, *(n for _, _, n in rows)]).cumsum(0)
    keys = torch.tensor([start + n for _, start, n in rows])
    before = cache.clone()
    got = _run(layer, cache, s, x, dyn, addend, residual, attention, (cu.int().to(device), keys.int().to(device)))
    q, r, q_scale, r_scale, tau, _ = attention
    want_q = _clipped(q, q_scale, CLIP, tau)
    want_rel = (_clipped(r, r_scale, REL_CLIP, tau).float() @ rel_proj.float().cpu()).bfloat16()
    diag = bias_columns(cu, keys, EXTENT)
    rel = got[4][torch.arange(int(cu[-1]))[:, None, None], torch.arange(Q_HEADS)[:, None],
                 diag[:, None, None] - torch.arange(EXTENT)].cpu()
    first = 0
    for (slot, start, n), seq in zip(rows, seqs, strict=True):
        if slot != SINK:
            span = slice(first, first + n)
            want = _reference(layer, seq, start, dyn and tuple(d[span] for d in dyn), addend[span], residual[span])
            for out, ref in zip(got[:4], (*want, want_q[span]), strict=True):
                torch.testing.assert_close(out[span].cpu().float(), ref.float(), atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(rel[span].float(), want_rel[span].float(), atol=3e-2, rtol=1e-2)
            for q in range(max(start + n - KERNEL + 1, 0), start + n):
                assert torch.equal(cache[slot, :, q % ring], _by_head(seq[q : q + 1])[0])
        first += n
    others = [i for i in range(SLOTS) if i not in (*slots.tolist(), SINK)]
    assert torch.equal(cache[others], before[others])


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("ring", [16, 4])
def test_rejected_drafts_leave_a_row_as_if_never_run(ring, replay):
    """Nothing settles a verify step: after one in DSpark's ring of 16, with each row's first ``accepted + 1`` tokens
    kept, the rows' last inputs and the next step's outputs are, bit for bit, those of decoding the kept tokens one a
    step in a ring of ``ring``, with the verify step eager or replayed from a CUDA graph captured over padding rows.
    On the kernels where there is CUDA, else on the eager path."""
    if replay and not _HAS_CUDA:
        pytest.skip("needs CUDA")
    device = "cuda" if _HAS_CUDA else "cpu"
    g = torch.Generator().manual_seed(2)
    layer = _layer(True, device)
    slots, lengths, span = [3, 1, 5], torch.tensor([2, 7, 20]), 8
    # each row's accepted drafts as the sampler serves them: the last column of its verdict, a strided view
    verdict = torch.tensor([[0] * span + [n] for n in (0, 3, 7)])
    accepted = verdict[:, span]
    rows = torch.tensor(slots, dtype=torch.int32, device=device)
    prompt = _bf16(g, int(lengths.sum()), 2 * KV + HID, device=device), _extras(g, int(lengths.sum()), True, device)
    prompt_pos = torch.cat([torch.arange(n) for n in lengths.tolist()]).to(device)

    def prefilled(r: int) -> torch.Tensor:
        cache = _bf16(torch.Generator().manual_seed(r), SLOTS, HEADS, r, WIDTH, device=device)
        _run(layer, cache, conv_slots(prompt_pos, rows, SINK, r, KERNEL, last=(lengths.cumsum(0) - 1).to(device)),
             prompt[0], *prompt[1])
        return cache

    # one verify step over each row's block: its kept tokens, then the rejected drafts
    tokens = len(slots) * span
    block, extras = _bf16(g, tokens, 2 * KV + HID, device=device), _extras(g, tokens, True, device)
    block_pos = (lengths[:, None] + torch.arange(span)).flatten().to(device)
    verified = prefilled(16)
    if not replay:
        _run(layer, verified, conv_slots(block_pos, rows, SINK, 16, KERNEL, span=span), block, *extras)
    else:
        pos, held = torch.zeros_like(block_pos), torch.full_like(rows, SINK)
        graph = torch.cuda.CUDAGraph()
        # warmed up and captured over padding rows, which read and write nothing, then replayed over the real ones
        for capture in (False, True):
            with torch.cuda.graph(graph) if capture else torch.no_grad():
                _run(layer, verified, conv_slots(pos, held, SINK, 16, KERNEL, span=span), block, *extras)
        pos.copy_(block_pos)
        held.copy_(rows)
        graph.replay()
    # the kept tokens decoded one a step, each row its own count
    direct = prefilled(ring)
    for j in range(int(accepted.max()) + 1):
        kept = [r for r in range(len(slots)) if j <= accepted[r]]

        def pick(t: torch.Tensor) -> torch.Tensor:
            return t.view(len(slots), span, -1)[kept, j]  # noqa: B023

        s = conv_slots((lengths[kept] + j).to(device), rows[kept], SINK, ring, KERNEL, span=1)
        _run(layer, direct, s, pick(block), tuple(map(pick, extras[0])), pick(extras[1]), pick(extras[2]))
    ends = lengths + accepted + 1
    for slot, end in zip(slots, ends.tolist(), strict=True):
        for q in range(end - KERNEL + 1, end):
            assert torch.equal(verified[slot, :, q % 16], direct[slot, :, q % ring])
    probe = _bf16(g, len(slots), 2 * KV + HID, device=device), _extras(g, len(slots), True, device)
    got = _run(layer, verified, conv_slots(ends.to(device), rows, SINK, 16, KERNEL, span=1), probe[0], *probe[1])
    want = _run(layer, direct, conv_slots(ends.to(device), rows, SINK, ring, KERNEL, span=1), probe[0], *probe[1])
    for a, b in zip(got[:3], want[:3], strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("ring, length", [(16, 18), (4, 21)], ids=["dspark", "nospec"])
def test_a_prompt_restored_from_its_snapshot_runs_as_its_cold_run(ring, length):
    """A prompt step keeps a prefix snapshot 16 tokens into a row (`ShortConvAddress`): the snapshot slot's ring takes
    the ``kernel - 1`` inputs before it, and a padding target writes only the sink. A later prompt restored from it into
    a fresh slot, as a prefix hit is, runs the rest of the prompt (under DSpark 2 tokens, fewer than the taps) and then
    a step past it, a verify block in DSpark's ring of 16 or a decode step in a ring of 4: its ring and that step's
    outputs are bit for bit those of the cold run, which ran the whole prompt in one step beside another row's."""
    device = "cuda" if _HAS_CUDA else "cpu"
    g = torch.Generator().manual_seed(3)
    layer = _layer(True, device)
    other, cold, snap, hit, boundary = 5, 3, 6, 1, 16
    tokens = 9 + length
    x, extras = _bf16(g, tokens, 2 * KV + HID, device=device), _extras(g, tokens, True, device)
    pos = torch.cat([torch.arange(9), torch.arange(length)]).to(device)
    targets = torch.tensor([[1, boundary, snap], [0, 0, SINK]], dtype=torch.int32, device=device)
    cache = _bf16(g, SLOTS, HEADS, ring, WIDTH, device=device)
    before = cache.clone()
    s = conv_slots(pos, torch.tensor([other, cold], dtype=torch.int32, device=device), SINK, ring, KERNEL,
                   last=torch.tensor([8, tokens - 1], device=device), snapshots=targets)
    _run(layer, cache, s, x, *extras)
    for q in range(boundary - KERNEL + 1, boundary):
        assert torch.equal(cache[snap, :, q % ring], _by_head(x[9 + q : 10 + q])[0])
    untouched = [i for i in range(SLOTS) if i not in (other, cold, snap, SINK)]
    assert torch.equal(cache[untouched], before[untouched])

    cache[hit] = cache[snap]
    rest = slice(9 + boundary, tokens)
    s = conv_slots(pos[rest], torch.tensor([hit], dtype=torch.int32, device=device), SINK, ring, KERNEL,
                   last=torch.tensor([length - boundary - 1], device=device))
    _run(layer, cache, s, x[rest], tuple(d[rest] for d in extras[0]), extras[1][rest], extras[2][rest])
    span = 8 if ring == 16 else 1
    step = _bf16(g, span, 2 * KV + HID, device=device), _extras(g, span, True, device)
    got = [
        _run(layer, cache, conv_slots(torch.arange(length, length + span, device=device),
                                      torch.tensor([slot], dtype=torch.int32, device=device), SINK, ring, KERNEL,
                                      span=span), step[0], *step[1])
        for slot in (cold, hit)
    ]
    for a, b in zip(got[0][:3], got[1][:3], strict=True):
        assert torch.equal(a, b)
    for q in range(length + span - KERNEL + 1, length + span):
        assert torch.equal(cache[hit, :, q % ring], cache[cold, :, q % ring])


class _Keys(PrefixCache):
    """Answers for the prompts given to `_Chains.add`."""

    def keyed_label(self, rid, node_name, graph_walk):
        return "main" if rid in self._kv.keys else None

    def chain_key(self, rid, label, pages):
        keys = self._kv.keys.get(rid, [])
        return keys[pages - 1] if 0 < pages <= len(keys) else None

    def chain_keys(self, rid, label, pages):
        return self._kv.keys.get(rid, [])[:pages]

    def keyed_walks(self, label):
        return frozenset({"prefill"})


class _Chains(KVManager):
    """A KV cache that holds every whole page of each prompt given to `add`, and saves the pool's states beside them."""

    def __init__(self, page: int, device: str):
        super().__init__(
            cfg=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=64, max_seq_len=4 * page, page_size=page,
                              max_num_pages=256),
            name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device(device),
            dtype=torch.float32,
        )
        self.prefix_cache = _Keys(self)
        self.enable_prefix_cache(b"root")
        self.keys: dict[str, list[bytes]] = {}

    def add(self, rid: str, ids: list[int]) -> None:
        page, parent = self.config.tokens_per_page, None
        self.keys[rid] = chain([ids[at:at + page] for at in range(0, len(ids) // page * page, page)])
        for key in self.keys[rid]:
            if self._index.page_for(key) is None:
                self._index.insert(key, *self._arena.acquire(1), parent)
            parent = self._index.page_for(key)


class _Served:
    """Inkling 2's SCONV as the engine serves it: the Value's pool built from its spec, keyed by ``page``-token
    chains, its handle, and a step through the pool's admit, plan and commit that convolves through
    `Inkling2ForCausalLM.step_inputs`. Only the KV side is stood in for: each token's position, each row's last token,
    and the reads' rows, which the convolutions don't take."""

    def __init__(
        self, monkeypatch, device: str, ring: int, span: int, page: int, writes_snapshots: bool = True,
    ):
        holder = Array("kv", nodes={"LLM"}, layers=frozenset({0}), entry=KVEntry(heads=1, head_dim=8), max_len=64,
                       reads={"attn": Read(mask=Causal(), op=Attend(q_heads=1))})
        array = Value("sconv", nodes={"LLM"}, layers=frozenset({0}),
                      entry=Entry({"conv": TensorType((HEADS, ring, WIDTH), dtype=torch.bfloat16)}),
                      updates={"short": ShortConv(kernel=KERNEL, writes_snapshots=writes_snapshots)},
                      verify_span=span)
        spec = next(s for s in build_specs([holder, array]) if s.resource_key == "sconv")
        self.pool = RecurrentStatePool(torch.device(device), replace(spec.config, max_slots=SLOTS), name="sconv")
        monkeypatch.setattr(manager_mod, "KVTransferManager", lambda *args, **kwargs: None)
        self.chains = _Chains(page, device)
        self.pool.bind_kv(self.chains)
        self.handle = build_handle(array, {"sconv": self.pool}, _resolve([holder, array], StateSetup()))
        self.kv = SimpleNamespace(pos=None, last=None)
        monkeypatch.setattr(language_model, "positions", lambda kv: kv.pos)
        monkeypatch.setattr(language_model, "at_last_token", lambda kv, tokens: kv.last)
        monkeypatch.setattr(language_model, "read_rows", lambda kv, read: None)
        config = SimpleNamespace(conv_kernel_size=KERNEL, log_scaling_alpha=0.1, log_scaling_n_floor=1)
        self.model = SimpleNamespace(config=config, kv=self.kv, sconv=self.handle)
        self.layer, self.device = _layer(True, device), device

    def prompt(self, rid: str, ids: list[int], hit: int = 0) -> int:
        """Ingest and key ``rid``'s prompt, and restore what a KV hit of ``hit`` tokens agrees on."""
        self.pool.ingest_request(rid)
        self.chains.add(rid, ids)
        self.pool.resolve_cached_prefix(rid, "LLM", "prefill", None)
        if not hit:
            return 0
        prefix = self.pool.cap_cached_prefix(rid, "LLM", "prefill", CachedPrefix("main", hit, hit))
        self.pool.apply_cached_prefix(rid, "LLM", "prefill", None, prefix)
        return prefix.tokens

    def _declare(self, rows: dict[str, int], walk: str, ctx: StepContext, verify: bool = False):
        """The step of ``rows`` (rid -> tokens) under ``ctx``, and the pool's part of it."""
        step = state_steps(SubmoduleStep(segments=[Segment(rid, "main", n) for rid, n in rows.items()],
                                         state={"sconv": ArrayStep(verify=verify)}),
                           {"sconv": self.handle}, graph_walk=walk)
        step.set_ctx(ctx)
        return step, step.steps["sconv"]

    def capture(self, rows: int, tokens: int) -> None:
        """Capture a prompt step of ``rows`` rows and ``tokens`` tokens over padding rows after a warm-up pass, as the
        engine captures a prompt bucket: the step's positions, row ends and inputs are buffers each `replay` fills, and
        its slots and snapshot targets the pool's captured buffers, which each replay's plan refills."""
        h, pool, device = self.handle, self.pool, self.device
        self.lease = SlotLease(slot=0, bucket=BucketKey("prefill", rows, tokens))
        g = torch.Generator().manual_seed(9)
        self.static = (torch.zeros(tokens, dtype=torch.long, device=device),
                       torch.zeros(rows, dtype=torch.long, device=device),
                       _bf16(g, tokens, 2 * KV + HID, device=device), _extras(g, tokens, True, device))
        self.kv.pos, self.kv.last = self.static[:2]
        self.graph = torch.cuda.CUDAGraph()
        pads = {f"capture{i}": tokens // rows for i in range(rows)}
        for capture in (False, True):
            ctx = StepContext(request_ids=list(pads), graph_walk="prefill", slot=0, capture=True,
                              slot_lease=self.lease)
            step, rstep = self._declare(pads, "prefill", ctx)
            assert pool.admit(rstep, ctx).ok
            ctx.plan_results["sconv"] = pool.plan(rstep, ctx)
            h.begin_step(step)
            with torch.cuda.graph(self.graph) if capture else torch.no_grad():
                inputs = Inkling2ForCausalLM.step_inputs(self.model, False, tokens)
                self.captured = _run(self.layer, conv_block(h, 0), inputs.conv, self.static[2], *self.static[3])
            h.check_step(step)
            h.end_step(step)
            pool.commit(rstep, ctx)

    def replay(self, rows: dict[str, int], pos, x, extras) -> tuple[torch.Tensor, ...]:
        """`step` for a prompt step of ``rows`` (rid -> tokens) through the captured graph (`capture`), its rows
        padded to the bucket's with rows of no tokens and its tokens with tokens of no row; its outputs."""
        h, pool = self.handle, self.pool
        bucket = self.lease.bucket
        rows = {**rows, **{f"pad{i}": 0 for i in range(bucket.bs - len(rows))}}
        ctx = StepContext(request_ids=list(rows), graph_walk="prefill", slot=0, capture=False, slot_lease=self.lease)
        step, rstep = self._declare(rows, "prefill", ctx)
        assert pool.admit(rstep, ctx).ok
        ctx.plan_results["sconv"] = pool.plan(rstep, ctx)
        h.begin_step(step)
        n = x.shape[0]
        static_pos, static_last, static_x, (static_dyn, static_addend, static_residual) = self.static
        static_pos.zero_()[:n].copy_(pos)
        # a padding row, empty, ends where the row before it does
        static_last.copy_(torch.tensor(list(rows.values())).cumsum(0) - 1)
        static_x.zero_()[:n].copy_(x)
        for buf, value in zip((*static_dyn, static_addend, static_residual), (*extras[0], *extras[1:]), strict=True):
            buf.zero_()[:n].copy_(value)
        self.graph.replay()
        h.check_step(step)
        h.end_step(step)
        pool.commit(rstep, ctx)
        return tuple(t[:n].clone() for t in self.captured[:3])

    def step(self, rows: dict[str, int], walk: str, pos, x, extras, decode=False, kept=None, body=None):
        """One step of ``rows`` (rid -> tokens) at positions ``pos``, ``kept`` a verify step's counts; its outputs."""
        h, pool = self.handle, self.pool
        ctx = StepContext(request_ids=list(rows), graph_walk=walk, slot=0, capture=False)
        step, rstep = self._declare(rows, walk, ctx, verify=kept is not None)
        assert pool.admit(rstep, ctx).ok
        ctx.plan_results["sconv"] = pool.plan(rstep, ctx)
        h.begin_step(step)
        self.kv.pos = pos
        self.kv.last = (torch.tensor(list(rows.values())).cumsum(0) - 1).to(self.device)
        if body is not None:
            return body()
        span = next(iter(rows.values())) if kept is not None else 1
        inputs = Inkling2ForCausalLM.step_inputs(self.model, decode, x.shape[0], verify_span=span)
        out = _run(self.layer, conv_block(h, 0), inputs.conv, x, *extras)
        if kept is not None:
            settle(h, kept)
        h.check_step(step)
        h.end_step(step)
        pool.commit(rstep, ctx)
        return out


def test_a_hit_served_through_the_step_inputs_runs_as_its_cold_run(monkeypatch):
    """The served handoff end to end: the cold prompt step's kernels write the snapshot ring at the slot the pool's
    plan gives `Inkling2ForCausalLM.step_inputs` (`short_conv_address`), for the second of its rows, and commit files
    it; a resend's hit restores it into a fresh slot, and its suffix step's outputs are bit for bit the cold step's for
    those tokens. After a verify block on both rows that keeps 3 of its 8 tokens, the next step's outputs and both
    rings are the same too. Without the snapshot targets in the step inputs the restored ring is the slot's stale
    one."""
    device = "cuda" if _HAS_CUDA else "cpu"
    ring, span, length, page = 16, 8, 18, 16
    served = _Served(monkeypatch, device, ring, span, page)
    g = torch.Generator().manual_seed(4)
    ids = list(range(length))
    served.prompt("o", list(range(100, 109)))
    served.prompt("a", ids)
    n = 9 + length
    x, extras = _bf16(g, n, 2 * KV + HID, device=device), _extras(g, n, True, device)
    pos = torch.cat([torch.arange(9), torch.arange(length)]).to(device)
    cold = served.step({"o": 9, "a": length}, "prefill", pos, x, extras)
    assert served.pool._states.find(served.chains.prefix_cache.chain_key("a", "main", 1)) is not None

    assert served.prompt("b", ids, hit=length - 1) == page
    rest = slice(9 + page, n)
    hit = served.step({"b": length - page}, "prefill", pos[rest], x[rest],
                      (tuple(d[rest] for d in extras[0]), extras[1][rest], extras[2][rest]))
    for a, b in zip(cold[:3], hit[:3], strict=True):
        assert torch.equal(a[rest], b), "the hit's suffix differs from the cold run's"

    def both(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t, t])

    block, more = _bf16(g, span, 2 * KV + HID, device=device), _extras(g, span, True, device)
    served.step({"a": span, "b": span}, "verify", torch.arange(length, length + span, device=device).repeat(2),
                both(block), (tuple(map(both, more[0])), both(more[1]), both(more[2])),
                kept=torch.tensor([3, 3], device=device))
    probe, more = _bf16(g, 1, 2 * KV + HID, device=device), _extras(g, 1, True, device)
    at = torch.tensor([length + 3], device=device)
    got = [served.step({rid: 1}, "decode", at, probe, more, decode=True) for rid in ("a", "b")]
    for a, b in zip(got[0][:3], got[1][:3], strict=True):
        assert torch.equal(a, b), "the step after a verify block differs between the cold row and the hit"
    conv, slots = served.pool.block("conv", 0), served.pool._slots
    for q in range(length + 4 - KERNEL + 1, length + 4):
        assert torch.equal(conv[slots["a"]["main"].index, :, q % ring], conv[slots["b"]["main"].index, :, q % ring])


@pytest.mark.skipif(not _HAS_CUDA, reason="needs CUDA")
def test_hits_on_the_snapshots_captured_prompt_steps_keep_run_as_their_cold_runs(monkeypatch):
    """The engine captures prompt steps too (`LLMSubmodule`), so a replay reads the slots and snapshot targets its plan
    refills into the capture's buffers. Four replays of one captured prompt step, whose targets differ: a cold row's
    snapshot 32 tokens into the second row; a hit's restore and suffix, which keep none; two cold rows' snapshots, 16
    tokens into the first row and 32 into the second; and two hits' restores and suffixes. Each hit's suffix runs bit
    for bit as its cold row did, and so do a verify block on every row that keeps 3 of its 8 tokens and the decode
    step after it. A replay that kept the capture's targets, or an earlier replay's, would file a ring nothing wrote, or
    write over one a later hit restores."""
    device, ring, span, page = "cuda", 16, 8, 16
    served = _Served(monkeypatch, device, ring, span, page)
    served.capture(2, 64)
    g = torch.Generator().manual_seed(5)

    def drawn(n: int) -> tuple[torch.Tensor, ...]:
        """``n`` tokens' inputs: x, the key and value taps, the addend and the residual."""
        (dk, dv), addend, residual = _extras(g, n, True, device)
        return _bf16(g, n, 2 * KV + HID, device=device), dk, dv, addend, residual

    lengths = {"o": 9, "a": 39, "c": 20, "e": 44}
    ids = {rid: [ord(rid) * 1000 + t for t in range(n)] for rid, n in lengths.items()}
    inputs = {rid: drawn(n) for rid, n in lengths.items()}

    def prompt_step(rows: dict[str, tuple[str, int]]) -> dict[str, tuple[torch.Tensor, ...]]:
        """Replay ``rows``, each rid running a prompt from a token on; each row's outputs."""
        parts = [(src, slice(at, lengths[src])) for src, at in rows.values()]
        x, dk, dv, addend, residual = (torch.cat([inputs[src][i][s] for src, s in parts]) for i in range(5))
        pos = torch.cat([torch.arange(s.start, s.stop) for _, s in parts]).to(device)
        spans = [s.stop - s.start for _, s in parts]
        out = served.replay(dict(zip(rows, spans, strict=True)), pos, x, ((dk, dv), addend, residual))
        ends = torch.tensor([0, *spans]).cumsum(0).tolist()
        return {rid: tuple(t[ends[i]:ends[i + 1]] for t in out) for i, rid in enumerate(rows)}

    for rid in lengths:
        served.prompt(rid, ids[rid])
    hits = {"b": ("a", 32), "d": ("c", 16), "f": ("e", 32)}
    cold = prompt_step({"o": ("o", 0), "a": ("a", 0)})
    assert served.prompt("b", ids["a"], hit=lengths["a"] - 1) == 32
    got = prompt_step({"b": hits["b"]})
    cold |= prompt_step({"c": ("c", 0), "e": ("e", 0)})
    for hit in ("d", "f"):
        src, at = hits[hit]
        assert served.prompt(hit, ids[src], hit=lengths[src] - 1) == at
    got |= prompt_step({hit: hits[hit] for hit in ("d", "f")})
    for hit, (src, at) in hits.items():
        for a, b in zip(cold[src], got[hit], strict=True):
            assert torch.equal(a[at:], b), f"{hit}'s suffix differs from {src}'s cold run"

    # a verify block on every row, each hit's alike its cold row's, then a decode step on each
    pairs = [(src, hit) for hit, (src, _) in hits.items()]
    blocks = {src: drawn(span) for src, _ in pairs}
    x, dk, dv, addend, residual = (torch.cat([blocks[src][i] for src, _ in pairs for _ in range(2)]) for i in range(5))
    pos = torch.cat([torch.arange(lengths[src], lengths[src] + span) for src, _ in pairs for _ in range(2)])
    rows = {rid: span for pair in pairs for rid in pair}
    served.step(rows, "verify", pos.to(device), x, ((dk, dv), addend, residual),
                kept=torch.full((len(rows),), 3, device=device))
    conv, slots = served.pool.block("conv", 0), served.pool._slots
    for src, hit in pairs:
        probe, pdk, pdv, padd, pres = drawn(1)
        at = torch.tensor([lengths[src] + 3], device=device)
        out = [served.step({rid: 1}, "decode", at, probe, ((pdk, pdv), padd, pres), decode=True) for rid in (src, hit)]
        for a, b in zip(out[0][:3], out[1][:3], strict=True):
            assert torch.equal(a, b), f"the step after a verify block differs between {src} and its hit {hit}"
        for q in range(lengths[src] + 4 - KERNEL + 1, lengths[src] + 4):
            assert torch.equal(conv[slots[src]["main"].index, :, q % ring], conv[slots[hit]["main"].index, :, q % ring])


def test_a_short_conv_whose_caller_writes_no_snapshots_has_no_targets_to_give(monkeypatch):
    """`short_conv_address` appends snapshot tail targets only when the declared `ShortConv` sets
    ``writes_snapshots``."""
    served = _Served(monkeypatch, "cpu", 16, 8, 16, writes_snapshots=False)
    served.prompt("a", list(range(20)))
    pos = torch.arange(20)
    addr = served.step(
        {"a": 20}, "prefill", pos, None, None,
        body=lambda: short_conv_address(served.handle, pos, last=torch.tensor([19])),
    )
    assert addr.tail is not None
    # Only the row's own (KERNEL - 1) tail entries, with no snapshot entries appended.
    assert addr.tail.shape == (3, KERNEL - 1)
