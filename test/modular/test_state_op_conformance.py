"""Each state op's fused kernel writes what its reference writes, on a real pool, on every format it lists (GPU only).

A fused kernel addresses the cache by raw page and slot, so a wrong stride or a tensor passed in the wrong place writes
another request's entries, or attends entries no step wrote, with no error. The reference goes through the contract's
own ``add``, so holding the kernel to it holds it to the engine's addressing: the mutated arguments and the step's slots
within tolerance, and every other byte of the array unchanged.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVLayout, KVReqConfig, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Causal,
    KVEntry,
    LatentAttend,
    LatentEntry,
    Positions,
    Read,
    Rope,
)
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle
from mstar.engine.state.calls import ArrayHandle
from mstar.engine.state.state_op import STATE_OPS, bind_state_ops, conformance_problems
from mstar.model.components import mla, qwen3_lm
from mstar.model.qwen3_omni.components import attention as omni_attention
from mstar.model.qwen3_omni.components.rope import compute_3d_cos_sin, compute_rope_freqs

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels are CUDA's")

HQ, HKV, D, LAYERS, PAGE = 8, 2, 128, 3, 16
EPS, THETA = 1e-6, 1e6
# GLM-5.2's latent at one TP8 rank: q_lora, rank, rope_dim and the nope head dim
Q_LORA, RANK, ROPE, NOPE = 2048, 512, 64, 192
# bf16 rounding, which both the kernel and the reference carry: what the kernel's own tests allow
TOLERANCE = 2e-2


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", lambda *args, **kwargs: None, raising=False)


def _manager() -> KVManager:
    return KVManager(
        cfg=PagedKVConfig(
            num_layers=LAYERS, num_kv_heads=HKV, num_qo_heads=HQ, head_dim=D, max_seq_len=256, max_num_pages=64,
            page_size=PAGE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device("cuda"), dtype=torch.bfloat16,
    )


def _array() -> Array:
    return Array(
        "kv", nodes={"llm"}, layers=frozenset(range(LAYERS)), entry=KVEntry(heads=HKV, head_dim=D), max_len=256,
        reads={"attn": Read(mask=Causal(), op=Attend(q_heads=HQ))},
    )


def _opened_step(kv: KVManager, lengths: dict[int, int], array: Array | None = None, **resources) -> ArrayHandle:
    """A handle on real pages with a planned step over ``lengths`` tokens per request, and some history before it."""
    for rid in lengths:
        kv.ingest_request(rid, KVReqConfig())
    history = KVStep(segments=tuple(Segment(rid, "main", 5) for rid in lengths))
    ctx = StepContext(request_ids=tuple(lengths), graph_walk="prefill", slot=0, capture=False)
    assert kv.admit(history, ctx).ok
    kv.plan(history, ctx)
    kv.commit(history, ctx)
    kv.kv_cache.tensor.copy_(torch.randn_like(kv.kv_cache.tensor.float()).to(kv.kv_cache.tensor.dtype))
    segments = tuple(Segment(rid, "main", n) for rid, n in lengths.items())
    step = KVStep(segments=segments)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    # the read hands back its q, so conformance compares what an op that reads passes to its read
    array = array or _array()
    resources = {
        "kv": kv,
        "attn": SimpleNamespace(
            requires_kv_write=True, reads_step_kv=lambda label=None: False, run=lambda q, **kwargs: q.clone()
        ),
        **resources,
    }
    handle = build_handle(array, resources, _resolve([array], StateSetup()))
    bind_state_ops({"kv": handle})
    contract_step = SubmoduleStep(segments=segments, state={"kv": ArrayStep()})
    contract_step.set_ctx(ctx)
    handle.begin_step(contract_step)
    return handle


def _thinker_args(handle: ArrayHandle, layer: int, tokens: int) -> tuple:
    gen = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen).to(torch.bfloat16)

    t = torch.arange(tokens, device="cuda", dtype=torch.float)
    grids = torch.stack([torch.full_like(t, 700.0), t % 5 + 700, t % 3 + 700])
    cos, sin = compute_3d_cos_sin(
        grids, compute_rope_freqs(D, THETA, device="cuda"), (24, 20, 20), target_dtype=torch.bfloat16,
    )
    return (
        handle, layer, randn(tokens, HQ, D), randn(tokens, HKV, D), randn(tokens, HKV, D), randn(D), randn(D), cos, sin,
        EPS, EPS,
    )


def _plain_rope_args(handle: ArrayHandle, layer: int, tokens: int) -> tuple:
    gen = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen).to(torch.bfloat16)

    # the positions run past the step's tokens, as a bucket's buffer does
    pos_ids = torch.arange(700, 700 + tokens + 3, device="cuda", dtype=torch.int32)
    return (
        handle, layer, randn(tokens, HQ, D), randn(tokens, HKV, D), randn(tokens, HKV, D), randn(D), randn(D), pos_ids,
        THETA, EPS, EPS,
    )


def _plain_rope_add_args(handle: ArrayHandle, layer: int, tokens: int) -> tuple:
    _, _, _, k, v, _, k_weight, pos_ids, theta, _, k_eps = _plain_rope_args(handle, layer, tokens)
    return handle, layer, k, v, k_weight, pos_ids, theta, k_eps


def _opened_latent_step(lengths: dict[int, int]) -> ArrayHandle:
    """A latent handle on real MLA pages, over the position resource whose fp32 table the fused prep rotates with."""
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=LAYERS, num_kv_heads=1, num_qo_heads=HQ, head_dim=RANK + ROPE, max_seq_len=256,
            max_num_pages=64, page_size=PAGE, layout=KVLayout.MLA, kv_lora_rank=RANK, qk_rope_head_dim=ROPE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device("cuda"), dtype=torch.bfloat16,
    )
    array = Array(
        "kv", nodes={"llm"}, layers=frozenset(range(LAYERS)), entry=LatentEntry(rank=RANK, rope_dim=ROPE),
        max_len=256, reads={"attn": Read(mask=Causal(), op=LatentAttend(q_heads=HQ, scale=0.1))},
        positions=Positions(rope=Rope(theta=THETA, rotary_dim=ROPE, interleave=True, table_dtype=torch.float32)),
    )
    config = PositionConfig(
        kv_cache="kv", rotary_dim=ROPE, interleave=True, rope_theta=THETA, rope_table_dtype=torch.float32,
    )
    positions = RopeManager(config, torch.device("cuda"), max_seq_len=1024)
    # the read hands back q and q_pe, the rotated query the fused prep makes
    attn = SimpleNamespace(
        requires_kv_write=True, run=lambda q, q_pe=None, **kwargs: torch.cat([q, q_pe], -1),
    )
    return _opened_step(kv, lengths, array, attn=attn, rope=positions)


def _latent_args(handle: ArrayHandle, layer: int, tokens: int) -> tuple:
    gen = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen).to(torch.bfloat16)

    return (
        handle, layer, randn(tokens, Q_LORA + RANK + ROPE), randn(tokens, HQ, NOPE + ROPE), randn(tokens, HQ, RANK),
        randn(RANK), EPS, torch.arange(700, 700 + tokens, device="cuda"),
    )


# How to open a handle for each op, and how to call the op on it.
ARGUMENTS = {
    omni_attention.qk_norm_rope_table_attend: (lambda lengths: _opened_step(_manager(), lengths), _thinker_args),
    qwen3_lm.qk_norm_rope_attend: (lambda lengths: _opened_step(_manager(), lengths), _plain_rope_args),
    qwen3_lm.qk_norm_rope_add: (lambda lengths: _opened_step(_manager(), lengths), _plain_rope_add_args),
    mla.mla_prep_attend: (_opened_latent_step, _latent_args),
}


def test_every_op_in_the_tree_has_a_conformance_case():
    """Read from the source, since `STATE_OPS` holds only what this process imported, and runs on CPU, where the cases
    themselves are skipped."""
    decorated = {
        node.name
        for path in Path("mstar").rglob("*.py") for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "state_op"
            for d in node.decorator_list
        )
    }
    assert decorated == {call.op.name for call in ARGUMENTS} == set(STATE_OPS) & decorated


@needs_cuda
@pytest.mark.parametrize("call", list(ARGUMENTS), ids=lambda call: call.op.name)
@pytest.mark.parametrize("layer", [0, LAYERS - 1])
@pytest.mark.parametrize("lengths", [{1: 1}, {1: 7}, {1: 3, 2: 21}, {1: 40, 2: 1, 3: 9}], ids=str)
# a scratch add (a drafter's) writes the slots a kept one does
@pytest.mark.parametrize("keep", [None, False], ids=["kept", "scratch"])
def test_a_fused_kernel_conforms_to_its_reference(call, layer, lengths, keep):
    for fmt in call.op.formats:
        assert fmt.devices is None or "cuda" in fmt.devices, "this test runs on CUDA, so it couldn't cover that format"
    opened, arguments = ARGUMENTS[call]
    handle = opened(lengths)
    assert call.op.name in handle.fused_ops, "a listed format should run the kernel"
    args = arguments(handle, layer, sum(lengths.values()))
    assert conformance_problems(call, args, TOLERANCE, keep=keep) == []


# a toy attention and Qwen3-8B's: query heads, KV heads, head dim
_TOY, _QWEN3_8B = (4, 2, 128), (32, 8, 128)


@needs_cuda
@pytest.mark.parametrize("heads, kv_heads, head_dim", [_TOY, _QWEN3_8B], ids=["toy", "qwen3_8b"])
@pytest.mark.parametrize("tokens", [8, 64, 512])
def test_the_adds_only_kernel_writes_the_pages_the_attending_one_writes(heads, kv_heads, head_dim, tokens):
    """Bit for bit, as both run one kernel, the adds-only op over no query heads: a drafter's context K/V, written
    with ``qk_norm_rope_add``, is what the target's attention would write for the same k and v."""
    gen = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen).to(torch.bfloat16)

    q, k, v = randn(tokens, heads, head_dim), randn(tokens, kv_heads, head_dim), randn(tokens, kv_heads, head_dim)
    q_weight, k_weight = randn(head_dim), randn(head_dim)
    pos_ids = torch.randint(0, 4000, (tokens + 3,), device="cuda", generator=gen, dtype=torch.int32)
    lengths = {1: tokens // 2, 2: tokens - tokens // 2}
    array = Array(
        "kv", nodes={"llm"}, layers=frozenset({0}), entry=KVEntry(heads=kv_heads, head_dim=head_dim), max_len=1024,
        reads={"attn": Read(mask=Causal(), op=Attend(q_heads=heads))},
    )
    pages = {}
    for op in (qwen3_lm.qk_norm_rope_attend, qwen3_lm.qk_norm_rope_add):
        kv = KVManager(
            cfg=PagedKVConfig(
                num_layers=1, num_kv_heads=kv_heads, num_qo_heads=heads, head_dim=head_dim, max_seq_len=1024,
                max_num_pages=128, page_size=PAGE,
            ),
            name="kv", joint_comm_group=None, transfer_engine_info=None, device=torch.device("cuda"),
            dtype=torch.bfloat16,
        )
        torch.manual_seed(0)  # the same history in both pools
        handle = _opened_step(kv, lengths, array)
        assert op.op.name in handle.fused_ops, "a listed format should run the kernel"
        if op is qwen3_lm.qk_norm_rope_attend:
            op(handle, 0, q.clone(), k, v, q_weight, k_weight, pos_ids, THETA, EPS, EPS)
        else:
            op(handle, 0, k, v, k_weight, pos_ids, THETA, EPS)
        pages[op.op.name] = kv.kv_cache.tensor
    assert torch.equal(pages["qk_norm_rope_add"], pages["qk_norm_rope_attend"])


@needs_cuda
def test_the_debug_check_passes_the_thinkers_kernel_on_real_pages(monkeypatch):
    monkeypatch.setattr(sys.modules["mstar.engine.state.state_op"], "_DEBUG_ASSERTS", True)
    handle = _opened_step(_manager(), {1: 3, 2: 4})
    omni_attention.qk_norm_rope_table_attend(*_thinker_args(handle, 1, 7))


@needs_cuda
def test_the_debug_check_passes_the_plain_rope_kernel_on_real_pages(monkeypatch):
    monkeypatch.setattr(sys.modules["mstar.engine.state.state_op"], "_DEBUG_ASSERTS", True)
    handle = _opened_step(_manager(), {1: 3, 2: 4})
    qwen3_lm.qk_norm_rope_attend(*_plain_rope_args(handle, 1, 7))
