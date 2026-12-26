"""Fused MoE on an AMD GPU against torch references.

Covers the hipified align op (vs the torch version), and the Triton fused
MoE with default tiles and with every tuned config shipped for this GPU,
each vs an fp32 torch MoE at Qwen3-Omni's expert sizes (E=128, Thinker
hidden 2048 / inter 768 / top-8, Talker 1024 / 384 / top-6) and, where the
MI300X's table has them, Qwen3.5-35B-A3B's (E=256, hidden 2048 / inter 512 /
top-8). Eager and graph replay. The table checks fail on an AMD GPU other than the MI300X
and the MI325X, the two Qwen3-Omni's tables ship for.

    pytest test/rocm/test_fused_moe.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm kernels run on AMD GPUs")

DEV = torch.device("cuda")
THINKER = (128, 768, 2048, 8)  # E, inter, hidden, top_k
TALKER = (128, 384, 1024, 6)
QWEN35_35B = (256, 512, 2048, 8)  # Qwen3.5-35B-A3B's experts, tabled for the MI300X only


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _inputs(dims, num_tokens, seed=0):
    e, inter, hidden, top_k = dims
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(num_tokens, hidden, device=DEV, dtype=torch.bfloat16, generator=g)
    w1 = torch.randn(e, 2 * inter, hidden, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
    w2 = torch.randn(e, hidden, inter, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
    logits = torch.randn(num_tokens, e, device=DEV, generator=g)
    weights, ids = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)  # fp32, as TopKRouter returns
    return x, w1, w2, weights, ids


def _reference(x, w1, w2, weights, ids):
    """fp32 reference MoE, per expert silu(x W_gate) * (x W_up) W_down, weighted and summed."""
    out = torch.zeros(x.shape[0], w2.shape[1], device=x.device, dtype=torch.float32)
    x32 = x.float()
    for e in ids.unique().tolist():
        rows, slots = torch.where(ids == e)
        gate, up = (x32[rows] @ w1[e].float().T).chunk(2, dim=-1)
        y = (F.silu(gate) * up) @ w2[e].float().T
        out.index_add_(0, rows, y * weights[rows, slots, None].float())
    return out


def _assert_matches(out, ref):
    assert out.shape == ref.shape and torch.isfinite(out).all()
    # bf16 intermediates against an fp32 reference
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0)
    assert cos > 0.9999, cos


# ---------------------------------------------------------------------------
# Align op
# ---------------------------------------------------------------------------


def _align_buffers(numel, num_experts, block_size):
    max_padded = numel + num_experts * (block_size - 1)
    return (
        torch.full((max_padded,), -1, dtype=torch.int32, device=DEV),
        torch.full((-(-max_padded // block_size),), -1, dtype=torch.int32, device=DEV),
        torch.empty(1, dtype=torch.int32, device=DEV),
    )


@pytest.mark.parametrize("num_tokens,top_k,num_experts", [
    # E=128: the single-block kernel below 4096 slots, the two-kernel path above
    (1, 8, 128), (7, 8, 128), (64, 8, 128), (128, 8, 128), (1000, 8, 128), (4096, 8, 128),
    (1, 6, 128), (33, 6, 128), (2048, 6, 128),
    (4, 8, 64), (100, 8, 64),  # small-batch kernel (E <= 64, numel < 1024)
])
@pytest.mark.parametrize("block_size", [16, 32, 64])
@pytest.mark.parametrize("sentinels", [False, True])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_align_op_matches_torch(num_tokens, top_k, num_experts, block_size, sentinels, id_dtype):
    from mstar.utils.fused_moe import align

    assert align._cuda_op_available(), "the align op did not build on ROCm"
    ids = torch.randint(0, num_experts, (num_tokens, top_k), device=DEV, dtype=id_dtype)
    if sentinels:  # ids outside [0, num_experts) are skipped slots (EP sentinel and -1 pad)
        r = torch.rand(ids.shape, device=DEV)
        ids = torch.where(r < 0.15, num_experts, ids)
        ids = torch.where((r >= 0.15) & (r < 0.3), -1, ids)
    numel = ids.numel()

    hip = _align_buffers(numel, num_experts, block_size)
    torch.ops._mstar_moe_C.moe_align_block_size(ids, num_experts, block_size, *hip)
    ref = _align_buffers(numel, num_experts, block_size)
    align._moe_align_block_size_torch(ids, block_size, num_experts, *ref)

    total = int(ref[2].item())
    assert int(hip[2].item()) == total
    nblocks = total // block_size
    assert torch.equal(hip[1][:nblocks], ref[1][:nblocks])
    # Order within an expert's span is unspecified (atomics), so compare each
    # expert's slots as a set keyed by (expert, slot).
    def keyed(sorted_ids):
        expert = hip[1][:nblocks].long().repeat_interleave(block_size)
        return (expert * (numel + 1) + sorted_ids[:total].long()).sort().values

    assert torch.equal(keyed(hip[0]), keyed(ref[0]))
    assert (hip[0][total:] == numel).all()


def test_align_op_uses_torchs_hip_runtime():
    from mstar.utils.fused_moe import align

    assert align._cuda_op_available()
    with open("/proc/self/maps") as f:
        libs = {line.rsplit(None, 1)[-1] for line in f if "libamdhip64" in line}
    assert len(libs) == 1, libs


# ---------------------------------------------------------------------------
# Triton fused MoE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dims", [THINKER, TALKER], ids=["thinker", "talker"])
@pytest.mark.parametrize("num_tokens", [1, 3, 16, 64, 256, 1024])
def test_fused_experts_matches_reference(dims, num_tokens, monkeypatch):
    from mstar.utils.fused_moe import runner
    from mstar.utils.fused_moe.kernels import get_default_config

    x, w1, w2, weights, ids = _inputs(dims, num_tokens)
    ref = _reference(x, w1, w2, weights, ids)
    _assert_matches(runner.fused_experts(x, w1, w2, weights, ids), ref)  # this GPU's table, if any
    e, inter, hidden, top_k = dims
    default = get_default_config(M=num_tokens, E=e, N=2 * inter, K=hidden, top_k=top_k)
    monkeypatch.setattr(runner, "get_config", lambda **_: (default, default))
    _assert_matches(runner.fused_experts(x, w1, w2, weights, ids), ref)


@pytest.mark.parametrize("dims", [THINKER, TALKER], ids=["thinker", "talker"])
@pytest.mark.parametrize("num_tokens", [1, 32, 512])
def test_fused_experts_is_bitwise_reproducible(dims, num_tokens):
    """Greedy decoding only repeats if identical calls match bitwise."""
    from mstar.utils.fused_moe import fused_experts

    x, w1, w2, weights, ids = _inputs(dims, num_tokens)
    first = fused_experts(x, w1, w2, weights, ids).clone()
    for _ in range(10):
        assert torch.equal(fused_experts(x, w1, w2, weights, ids), first)


def _table_entry(dims):
    """This GPU's moe_gemm table entry at ``dims``, or None."""
    from mstar.utils.fused_moe.kernels import MOE_GEMM

    e, inter, hidden, top_k = dims
    return MOE_GEMM.lookup(torch.bfloat16, {"E": e, "N": 2 * inter, "K": hidden, "top_k": top_k})


def _shipped_tables():
    """(dims, M, get_config's pick) for each row of this GPU's tables at Qwen3-Omni's and
    Qwen3.5-35B-A3B's sizes: M is the row's upper bound (the last row is read at twice the
    bound before it)."""
    from mstar.utils.fused_moe import kernels

    out = []
    for dims in (THINKER, TALKER, QWEN35_35B):
        entry = _table_entry(dims)
        if entry is None:
            continue
        e, inter, hidden, top_k = dims
        bounds = [m for m, _ in entry.rows if m is not None]
        for m in [*bounds, 2 * bounds[-1] if bounds else 1]:
            out.append((dims, m, kernels.get_config(M=m, E=e, N=2 * inter, K=hidden, top_k=top_k)))
    return out


TABLE_GPUS = ("AMD Instinct MI300X", "AMD Instinct MI325X")  # the AMD GPUs Qwen3-Omni's tables ship for


def _this_gpu() -> str:
    """This GPU as torch names it, and its PCI device id, which device_key falls back on."""
    from mstar.kernels import table

    pci = table._amd_pci_device_id(None)
    pci_id = "unreadable" if pci is None else f"{pci:#06x}"
    return f"torch calls it {torch.cuda.get_device_name()!r}, PCI device id {pci_id}"


def test_qwen3_omni_tables_load_here():
    """By the name the loader keys tables on, which drops a virtual function's " VF" and names a
    GPU that libdrm can't by its PCI id. The tables ship for the MI300X and the MI325X only, so on
    another AMD GPU this fails rather than skips: a mis-named MI300X or MI325X looks the same."""
    from mstar.kernels import table

    name = table.device_key().name
    assert name in TABLE_GPUS, (
        f"device_key names this GPU {name!r} ({_this_gpu()}), and Qwen3-Omni's moe_gemm tables ship "
        f"only for {' and '.join(TABLE_GPUS)}: either device_key mis-named one of them, or this GPU has none"
    )
    for dims in (THINKER, TALKER):
        assert _table_entry(dims) is not None, f"no {name} table entry at E, inter, hidden, top_k = {dims}"


def test_every_shipped_config_matches_reference(monkeypatch):
    """A tuned entry with a bad compiler-option combination compiles and runs
    but computes garbage (kpack=2 with 16-wide K tiles did on gfx942). With no
    table loaded there is nothing to check, so that fails too."""
    from mstar.utils.fused_moe import runner

    entries = _shipped_tables()
    assert entries, (
        f"no moe_gemm table entry at Qwen3-Omni's sizes loads for this GPU ({_this_gpu()}); "
        f"they ship for {' and '.join(TABLE_GPUS)}"
    )
    for dims, m, cfg in entries:
        x, w1, w2, weights, ids = _inputs(dims, m)
        monkeypatch.setattr(runner, "get_config", lambda *, cfg=cfg, **_: cfg)
        out = runner.fused_experts(x, w1, w2, weights, ids)
        try:
            _assert_matches(out, _reference(x, w1, w2, weights, ids))
        except AssertionError as e:
            raise AssertionError(f"dims {dims} M={m} config {cfg}: {e}") from e


# ---------------------------------------------------------------------------
# Capture and replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dims", [THINKER, TALKER], ids=["thinker", "talker"])
@pytest.mark.parametrize("num_tokens", [1, 8, 32, 512])
def test_fused_experts_capture_replay(dims, num_tokens):
    """A graph captured with one routing should replay another one, since the
    align op and kernels read routing from device buffers."""
    from mstar.utils.fused_moe import fused_experts

    x, w1, w2, weights, ids = _inputs(dims, num_tokens, seed=0)
    sx, sw, si = x.clone(), weights.clone(), ids.clone()
    fused_experts(sx, w1, w2, sw, si)  # warm up so compile/JIT happens outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_experts(sx, w1, w2, sw, si)
    for seed in (1, 2):
        nx, _, _, nw, ni = _inputs(dims, num_tokens, seed=seed)
        sx.copy_(nx), sw.copy_(nw), si.copy_(ni)
        graph.replay()
        torch.cuda.synchronize()
        _assert_matches(out, _reference(nx, w1, w2, nw, ni))
    del graph
