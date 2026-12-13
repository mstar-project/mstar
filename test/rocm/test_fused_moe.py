"""Fused MoE on an AMD GPU against torch references.

Covers the hipified align op (vs the torch version), and the Triton fused
MoE with default tiles and with every tuned config shipped for this GPU,
each vs an fp32 torch MoE at Qwen3-Omni's expert sizes (E=128, Thinker
hidden 2048 / inter 768 / top-8, Talker 1024 / 384 / top-6) and
Qwen3.5-35B-A3B's (E=256, hidden 2048 / inter 512 / top-8). Eager and graph
replay, and a row's HIP options in the kernels it compiles to, eagerly and
under torch.compile. The table checks skip on an AMD GPU other than the
MI300X, the one these tables ship for.

    pytest test/rocm/test_fused_moe.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm kernels run on AMD GPUs")

DEV = torch.device("cuda")
THINKER = (128, 768, 2048, 8)  # E, inter, hidden, top_k
TALKER = (128, 384, 1024, 6)
QWEN35_35B = (256, 512, 2048, 8)  # Qwen3.5-35B-A3B's experts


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
    if sentinels:  # ids >= num_experts are skipped slots
        ids = torch.where(torch.rand(ids.shape, device=DEV) < 0.3, num_experts, ids)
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


TABLE_GPUS = ("AMD Instinct MI300X",)  # the AMD GPUs the moe_gemm tables ship for


def _pci_id() -> int | None:
    """This GPU's PCI device id, read at the address the platform gives it."""
    from mstar.platforms import current_platform, interface

    return interface._pci_device_id(current_platform.pci_address(torch.cuda.current_device()))


def _this_gpu() -> str:
    """This GPU as torch names it, and its PCI device id, by which the platform names a GPU libdrm
    can't."""
    pci = _pci_id()
    pci_id = "unreadable" if pci is None else f"{pci:#06x}"
    return f"torch calls it {torch.cuda.get_device_name()!r}, PCI device id {pci_id}"


def _require_a_table_gpu() -> str:
    """The name device_key gives this GPU, which must be one the tables ship for. Any other AMD GPU
    skips, told apart by its PCI id. The platform names an MI300X or MI325X by that id when libdrm
    can't, so one it mis-named fails here, as does a GPU whose PCI id sysfs doesn't give."""
    from mstar.kernels import table
    from mstar.platforms import interface

    name = table.device_key().name
    if name not in TABLE_GPUS:
        pci = _pci_id()
        assert pci is not None, (
            f"device_key names this GPU {name!r}, and sysfs gives no PCI id to tell whether it is "
            f"a GPU the moe_gemm tables ship for ({', '.join(TABLE_GPUS)})")
        listed = interface._AMD_PCI_NAMES.get(pci)
        assert listed is None or listed.removesuffix(" VF") == name, f"the platform mis-named this {listed} {name!r}"
        pytest.skip(f"no moe_gemm table ships for this GPU ({_this_gpu()})")
    return name


def test_qwen3_omni_tables_load_here():
    """By the name the loader keys tables on: the platform's, which names a GPU that libdrm can't
    by its PCI id, less a virtual function's " VF"."""
    name = _require_a_table_gpu()
    for dims in (THINKER, TALKER):
        assert _table_entry(dims) is not None, f"no {name} table entry at E, inter, hidden, top_k = {dims}"


def test_the_pci_id_at_the_address_hip_gives_names_this_gpu():
    """The platform's address for this GPU is HIP's, function included, in this GPU's slot
    (torch's address, which has no function), and sysfs lists it, as CPU placement reads it. The
    platform names a GPU that libdrm can't by the PCI id there; where libdrm names the GPU and the
    PCI-id map lists the id, the two names agree, a VF's suffix included: a PF's id read for its
    VF fails. (An id the map doesn't list, such as an MI300X's 0x74a2 at revision a1, is one
    libdrm names.)"""
    from mstar.platforms import current_platform, interface

    _require_a_table_gpu()
    device = torch.cuda.current_device()
    address, slot = current_platform.pci_address(device), interface._torch_pci_address(device)
    assert address is not None, f"HIP gave no PCI address for this GPU ({_this_gpu()})"
    assert address.rpartition(".")[0] == slot.rpartition(".")[0], f"HIP gives {address}, torch {slot}"
    assert (interface._PCI_DEVICES / address / "numa_node").is_file(), f"sysfs lists no device at {address}"
    pci = interface._pci_device_id(address)
    assert pci is not None, f"sysfs gives no PCI device id at {address}"
    libdrm, listed = torch.cuda.get_device_name(device), interface._AMD_PCI_NAMES.get(pci)
    if libdrm != interface.AMD_UNNAMED and listed is not None:
        assert listed == libdrm, f"{address} holds a {listed} ({pci:#06x}), but libdrm names this GPU {libdrm!r}"
    named = listed if libdrm == interface.AMD_UNNAMED and listed is not None else libdrm
    assert current_platform.device_name(device) == named


def test_every_shipped_config_matches_reference(monkeypatch):
    """A tuned entry with a bad compiler-option combination compiles and runs
    but computes garbage (kpack=2 with 16-wide K tiles did on gfx942). With no
    table loaded there is nothing to check, so that fails too. A row with kpack
    is checked without it too, as every launch runs it before torch 2.12."""
    from mstar.utils.fused_moe import runner

    _require_a_table_gpu()
    entries = _shipped_tables()
    assert entries, (
        f"no moe_gemm table entry at Qwen3-Omni's sizes loads for this GPU ({_this_gpu()}); "
        f"they ship for {', '.join(TABLE_GPUS)}"
    )
    for dims, m, written in entries:
        without_kpack = tuple({name: v for name, v in c.items() if name != "kpack"} for c in written)
        for cfg in (written, without_kpack) if without_kpack != written else (written,):
            x, w1, w2, weights, ids = _inputs(dims, m)
            monkeypatch.setattr(runner, "get_config", lambda *, cfg=cfg, **_: cfg)
            out = runner.fused_experts(x, w1, w2, weights, ids)
            try:
                _assert_matches(out, _reference(x, w1, w2, weights, ids))
            except AssertionError as e:
                raise AssertionError(f"dims {dims} M={m} config {cfg}: {e}") from e


# Triton's HIP backend's defaults, which a launch that lost a row's option compiles with
_HIP_DEFAULTS = {"waves_per_eu": 0, "matrix_instr_nonkdim": 0, "kpack": 1}
_LAUNCH_NAMES = ("num_warps", "num_stages", *_HIP_DEFAULTS)


def _shows(configs) -> set[str]:
    """What a row's (gate/up, down) launch options would show lost: each HIP option off its
    default, and a down GEMM whose HIP options differ from its gate/up's."""
    shown = {name for name, default in _HIP_DEFAULTS.items() if any(c.get(name, default) != default for c in configs)}
    if any(configs[0].get(name) != configs[1].get(name) for name in _HIP_DEFAULTS):
        shown.add("down's own options")
    return shown


def _hip_rows():
    """(dims, M, get_config's pick) for each row of this GPU's tables with HIP options, the ones that
    show the most first."""
    from mstar.utils.fused_moe import kernels

    assert set(_HIP_DEFAULTS) == set(kernels.HIP_OPTIONS)
    _require_a_table_gpu()
    return sorted((row for row in _shipped_tables() if any(name in row[2][0] for name in _HIP_DEFAULTS)),
                  key=lambda row: -len(_shows(row[2])))


def _rows_with_hip_options():
    """Rows of :func:`_hip_rows` that together show any option lost and, where a row gives its down
    GEMM options of its own, a down given its gate/up's. The rows #711's tuner wrote give both GEMMs
    one set."""
    picked, shown = [], set()
    for row in _hip_rows():
        if _shows(row[2]) - shown:
            picked.append(row)
            shown |= _shows(row[2])
    missing = set(_HIP_DEFAULTS) - shown
    assert not missing, f"no row with HIP options in this GPU's tables shows {sorted(missing)} ({_this_gpu()})"
    return picked


# What a compiled launch shows for an option its row doesn't give or that every launch drops:
# the HIP backend's default
_COMPILED_DEFAULTS = {"num_warps": 4, "num_stages": 2, **_HIP_DEFAULTS}


def _per_gemm(configs, default) -> list[tuple]:
    """A row's (gate/up, down) configs as their launches would show them: (down GEMM, its launch
    options) each, so options swapped between the GEMMs show. An option the row doesn't give, or
    one every launch drops (``kernels.DROPPED_HIP_OPTIONS``), shows as ``default(name)``."""
    from mstar.utils.fused_moe import kernels

    return sorted((bool(down), *(config[name] if name in config and name not in kernels.DROPPED_HIP_OPTIONS
                                 else default(name) for name in _LAUNCH_NAMES))
                  for down, config in enumerate(configs))


# Runs fused_experts at each [E, inter, hidden, top_k, M] of argv 1 (JSON), eagerly or compiled
# (argv 2), and prints each fused_moe_kernel Triton compiles as (down GEMM, its launch options of
# argv 3), the GEMM read off its MUL_ROUTED_WEIGHT. Triton's compilation listener sees each compile
# in this process, Inductor's too when they run here (TORCHINDUCTOR_COMPILE_THREADS=1).
_LAUNCH_OPTIONS_SEEN = """
import json, sys
import torch
import triton
from mstar.utils.fused_moe import fused_experts

names, seen = sys.argv[3].split(","), set()


def listener(*, src, metadata, **_):
    if src.name == "fused_moe_kernel":
        down = src.constants[(src.fn.arg_names.index("MUL_ROUTED_WEIGHT"),)]
        seen.add((bool(down), *(metadata[name] for name in names)))


triton.knobs.compilation.listener = listener
run = fused_experts if sys.argv[2] == "eager" else torch.compile(fused_experts, dynamic=False, fullgraph=True)
for e, inter, hidden, top_k, m in json.loads(sys.argv[1]):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16, generator=g)
    w1 = torch.randn(e, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    w2 = torch.randn(e, hidden, inter, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    weights, ids = torch.softmax(torch.randn(m, e, device="cuda", generator=g), -1).topk(top_k, dim=-1)
    run(x, w1, w2, weights.bfloat16(), ids)
torch.cuda.synchronize()
print(json.dumps(sorted(seen)))
"""


@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_a_rows_hip_options_reach_the_compiled_kernel(mode, tmp_path):
    """Each grouped GEMM compiles with its own row's launch options, HIP options included, both
    in an eager launch, which the sweep times, and under torch.compile, which the engine serves.
    HIP options passed at a traced launch never reached triton.compile. Each mode runs in a
    fresh process with empty caches, so every kernel it launches is compiled there."""
    rows = _rows_with_hip_options()
    env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path / "triton"),
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "inductor"), "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    shapes = json.dumps([[*dims, m] for dims, m, _ in rows])
    run = subprocess.run([sys.executable, "-c", _LAUNCH_OPTIONS_SEEN, shapes, mode, ",".join(_LAUNCH_NAMES)],
                         env=env, capture_output=True, text=True, timeout=900, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    seen = [tuple(launch) for launch in json.loads(run.stdout.splitlines()[-1])]
    want = sorted({launch for _, _, configs in rows for launch in _per_gemm(configs, _COMPILED_DEFAULTS.get)})
    assert seen == want, f"(down, *{_LAUNCH_NAMES}): compiled {seen}, the rows at {shapes} {want}"


def _moe_gemm_launch_options(graph) -> list[tuple]:
    """Each fused_moe_kernel launch in a dynamo graph as (down GEMM, its launch options): its
    MUL_ROUTED_WEIGHT, and its kernel's one config, as kernel_side_table holds them, which is what
    Inductor compiles from."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
    from triton.runtime.autotuner import Autotuner

    from mstar.utils.fused_moe import kernels

    out = []
    for node in graph.graph.nodes:
        if node.op != "call_function" or "triton_kernel_wrapper" not in str(node.target):
            continue
        kernel = kernel_side_table.get_kernel(node.kwargs["kernel_idx"])
        if (kernel.fn if isinstance(kernel, Autotuner) else kernel) is not kernels.fused_moe_kernel:
            continue
        options = {}
        if isinstance(kernel, Autotuner):
            assert len(kernel.configs) == 1, kernel.configs
            config = kernel.configs[0]
            options = {**config.kwargs, "num_warps": config.num_warps, "num_stages": config.num_stages}
        down = kernel_side_table.get_constant_args(node.kwargs["constant_args_idx"])["MUL_ROUTED_WEIGHT"]
        out.append((bool(down), *(options.get(name) for name in _LAUNCH_NAMES)))
    return sorted(out)


def test_a_rows_hip_options_reach_the_traced_launch():
    """Traced as the engine compiles (dynamic=None: the batch static, then symbolic from its
    second size), each GEMM launches with its own row's options in the config Inductor compiles
    from, in one graph per compile. Dynamo gives a plain launch's warps and stages a config of its
    own, with no kwargs; HIP options passed at the launch stay among the launch's arguments, which
    Inductor's code drops."""
    from mstar.utils.fused_moe import align, fused_experts, kernels

    assert align._cuda_op_available(), "the align op did not build, so fused_experts takes the default tiles"

    def spans_two_sizes(row):  # M and M - 1 read the row, and dynamo keeps a batch of 0 or 1 static
        (e, inter, hidden, top_k), m, configs = row
        return m >= 3 and kernels.get_config(M=m - 1, E=e, N=2 * inter, K=hidden, top_k=top_k) == configs
    rows = [row for row in _hip_rows() if spans_two_sizes(row)]
    assert rows, "no row with HIP options takes two batch sizes of 2 tokens or more"
    # one whose down GEMM has options of its own first, so options swapped between the GEMMs show
    dims, m, configs = min(rows, key=lambda row: "down's own options" not in _shows(row[2]))
    # a launch under a config always has its warps and stages, the HIP backend's if the row gives none
    want = _per_gemm(configs, lambda name: _COMPILED_DEFAULTS[name] if name in ("num_warps", "num_stages") else None)
    graphs = []

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    run = torch.compile(lambda *a: fused_experts(*a) * 2, backend=backend, dynamic=None)
    for compiles, num_tokens in enumerate((m, m - 1), start=1):
        x, w1, w2, weights, ids = _inputs(dims, num_tokens)
        run(x, w1, w2, weights.bfloat16(), ids)
        assert len(graphs) == compiles, f"M={num_tokens}: {len(graphs)} graphs in {compiles} compiles, a graph break"
        assert _moe_gemm_launch_options(graphs[-1]) == want, f"dims {dims} M={num_tokens}"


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
