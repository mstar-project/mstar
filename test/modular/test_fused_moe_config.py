"""Tuned-config lookup and precomputed alignment for the fused MoE."""

from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")

import pytest
import torch
import triton.language as tl

from mstar.kernels import DeviceKey, registry, table
from mstar.platforms import current_platform
from mstar.utils.fused_moe import kernels

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused MoE requires CUDA")


@pytest.fixture
def tuned_table(tmp_path, monkeypatch):
    """The moe_gemm table file of a fake GPU, the only one the lookup sees."""
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    monkeypatch.setattr(table, "TABLE_DIR", tmp_path / "package")
    monkeypatch.setattr(registry, "_device", lambda device: torch.device("cuda", 0))
    monkeypatch.setattr(registry, "device_key", lambda device: DeviceKey("Test GPU", "sm_00"))
    registry.reset_lookups()
    kernels._TILE_ROWS.clear()
    yield tmp_path / "moe_gemm" / "Test_GPU.json"
    registry.reset_lookups()
    kernels._TILE_ROWS.clear()


def _write(path, rows, top_k=2, shape=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": 2, "op": "moe_gemm", "entries": [{
        "dtype": "bfloat16", "shape": shape or {"E": 8, "N": 64, "K": 32, "top_k": top_k},
        "provenance": {"device": "Test GPU", "date": "2026-10-28", "harness": "test"},
        "rows": {key: {"impl": "triton", "config": config} for key, config in rows.items()}}]}))


def test_get_config_falls_back_to_default(tuned_table):
    _write(tuned_table, {"*": {"BLOCK_SIZE_M": 64}}, top_k=4)  # another shape's entry
    up, down = kernels.get_config(M=4, E=8, N=64, K=32, top_k=2)
    assert up == down == kernels.get_default_config(4, 8, 64, 32, 2)


def test_get_config_takes_the_row_up_to_m_and_down_overrides(tuned_table):
    tile = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
    _write(tuned_table, {
        "2": {**tile, "down": {"BLOCK_SIZE_K": 64, "BLOCK_SIZE_M": 64}},
        "*": {**tile, "BLOCK_SIZE_M": 64},
    })
    up, down = kernels.get_config(M=2, E=8, N=64, K=32, top_k=2)
    assert up == tile
    # The down GEMM shares the up GEMM's alignment, so BLOCK_SIZE_M is not overridable.
    assert down == {**tile, "BLOCK_SIZE_K": 64}
    assert [kernels.get_config(M=m, E=8, N=64, K=32, top_k=2)[0]["BLOCK_SIZE_M"] for m in (0, 1, 3, 5000)] == \
        [16, 16, 64, 64]
    # fp16 activations have no entry here
    assert kernels.get_config(M=2, E=8, N=64, K=32, top_k=2, dtype=torch.float16)[0] == \
        kernels.get_default_config(2, 8, 64, 32, 2)


def test_a_row_without_its_tiles_is_refused(tuned_table):
    """The default tiles depend on the token count, so a row can't defer to them."""
    _write(tuned_table, {"*": None})
    with pytest.raises(ValueError, match="needs its tiles"):
        kernels.get_config(M=4, E=8, N=64, K=32, top_k=2)


TILE = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1}


@pytest.mark.parametrize("dropped", [(), ("kpack",)], ids=["torch>=2.12", "torch<2.12"])
def test_a_rows_hip_options_launch_in_a_config_and_plain_rows_at_the_launch(dropped, monkeypatch):
    """HIP options passed at a traced launch never reach triton.compile, so a row with them
    launches fused_moe_kernel under a one-config autotune that carries them with the row's warps
    and stages, one per set of options; a plain row launches the kernel itself, warps and stages
    at the launch. A row with HIP options but no warps or stages compiles with the HIP backend's,
    as its eager launch does, not with triton.Config's three stages. An option Inductor would
    drop from a compiled launch reaches no launch."""
    monkeypatch.setattr(kernels, "DROPPED_HIP_OPTIONS", dropped)
    launches = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((self.name, kwargs))

    wrapped = []
    real = kernels._with_launch_options
    monkeypatch.setattr(kernels, "fused_moe_kernel", Kernel("kernel"))
    monkeypatch.setattr(kernels, "_with_launch_options", lambda options: (wrapped.append(options), Kernel("tuned"))[1])
    m, e, n, k, top_k = 4, 8, 64, 32, 2
    ids = torch.zeros(m, top_k, dtype=torch.int32)
    tensors = (torch.zeros(m, k), torch.zeros(e, n, k), torch.zeros(m * top_k, n), torch.zeros(m, top_k), ids,
               torch.zeros(64, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
    hip = {"num_warps": 8, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16, "kpack": 2}
    for options in (hip, {"num_warps": 4, "num_stages": 2}):
        kernels.invoke_fused_moe_kernel(*tensors, False, top_k, {**TILE, **options}, tl.bfloat16)

    assert wrapped == [tuple((name, value) for name, value in hip.items() if name not in dropped)]
    (tuned, tuned_kwargs), (plain, plain_kwargs) = launches
    assert (tuned, plain) == ("tuned", "kernel")
    assert tuned_kwargs.keys().isdisjoint(hip) and tuned_kwargs.items() >= TILE.items()
    assert plain_kwargs.items() >= {**TILE, "num_warps": 4, "num_stages": 2}.items()

    monkeypatch.undo()
    autotuner = real(tuple(hip.items()))
    assert real(tuple(hip.items())) is autotuner
    assert autotuner.fn is kernels.fused_moe_kernel and len(autotuner.configs) == 1
    config = autotuner.configs[0]
    assert (config.kwargs, config.num_warps, config.num_stages) == (
        {name: hip[name] for name in kernels.HIP_OPTIONS}, 8, 2)
    bare = real((("kpack", 2),)).configs[0]
    assert (bare.kwargs, bare.num_warps, bare.num_stages) == ({"kpack": 2}, 4, 2)


def test_every_launch_drops_just_the_hip_options_inductor_drops():
    """Asked of the installed torch: the options Inductor compiles a HIP config with (triton_heuristics'
    _create_compile_meta, then _create_compile_options) carry each HIP option of the config but the
    dropped ones, and none becomes a kernel constant. Were one dropped there but kept here, eager and
    compiled launches would run different kernels; kept there but dropped here, every launch would
    lose an option it could keep."""
    from types import SimpleNamespace

    import triton
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    hip = {"waves_per_eu": 2, "matrix_instr_nonkdim": 16, "kpack": 2}
    # Inductor uses the kernel signature to distinguish constexprs from backend options in torch 2.14.
    autotuner = SimpleNamespace(
        triton_meta={"signature": {"BLOCK_SIZE_M": "constexpr"}, "constants": {}},
        inductor_meta={},
        fn=SimpleNamespace(params=[], arg_names=["BLOCK_SIZE_M"]),
        device_props=SimpleNamespace(type="hip", cc="gfx942"),
    )
    cfg = triton.Config({"BLOCK_SIZE_M": 16, **hip}, num_warps=4, num_stages=2)
    meta = CachingAutotuner._create_compile_meta(autotuner, cfg)
    options = CachingAutotuner._create_compile_options(autotuner, cfg, meta)
    assert set(meta["constants"]) == {"BLOCK_SIZE_M"}
    assert {name for name in hip if options.get(name) == hip[name]} == set(hip) - set(kernels.DROPPED_HIP_OPTIONS)
    assert set(hip) == set(kernels.HIP_OPTIONS)


@pytest.mark.parametrize("gemm", ["gate/up", "down"])
def test_hip_options_in_a_table_off_rocm_are_refused(gemm, monkeypatch):
    """In either GEMM's launch, as from an sm_90.json in MSTAR_KERNEL_TABLES copied from an AMD
    table. On ROCm the same row loads."""
    from mstar import platforms

    config = {**TILE, "num_warps": 4}
    if gemm == "down":
        config["down"] = {"waves_per_eu": 2}
    else:
        config["waves_per_eu"] = 2
    (entry,) = table.parse_table({"format": 2, "op": "moe_gemm", "entries": [{
        "dtype": "bfloat16", "shape": {"E": 8, "N": 64, "K": 32, "top_k": 2},
        "provenance": {"device": "NVIDIA H100", "date": "2026-12-06", "harness": "test"},
        "rows": {"*": {"impl": "triton", "config": config}}}]}, "moe_gemm", "tables/moe_gemm/sm_90.json")
    monkeypatch.setattr(platforms, "resolve_platform", platforms.CudaPlatform)
    with pytest.raises(ValueError, match=rf"sm_90.json: row \*'s {gemm} GEMM carries HIP compiler options"):
        kernels._entry_tiles(entry)
    monkeypatch.setattr(platforms, "resolve_platform", platforms.RocmPlatform)
    assert kernels._entry_tiles(entry)


@CUDA
@pytest.mark.parametrize("cuda_align", [True, False], ids=["cuda_align", "torch_align"])
@pytest.mark.parametrize("dynamic", [False, None], ids=["captured", "eager_forward"])
def test_compiled_fused_experts_takes_the_tables_tiles(tuned_table, monkeypatch, dynamic, cuda_align):
    """Compiled as the engine compiles (dynamic=False for a captured bucket, dynamic=None for
    the eager forward, whose token count turns symbolic), fused_experts runs the table's row for
    M and matches the eager call; with the alignment's torch fallback, the default tiles."""
    import mstar.engine  # noqa: F401 - the engine's process-wide dynamo settings
    from mstar.utils.fused_moe import align, fused_experts

    if not cuda_align:
        monkeypatch.setattr(align, "_cuda_op_available", lambda: False)
    elif not align._cuda_op_available():
        pytest.skip("the CUDA moe_align_block_size op did not build here")
    torch._dynamo.reset()

    experts, hidden, inter, top_k = 8, 256, 128, 2
    _write(tuned_table, shape={"E": experts, "N": 2 * inter, "K": hidden, "top_k": top_k}, rows={
        "1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1,
              "num_warps": 4, "num_stages": 2, "down": {"BLOCK_SIZE_N": 32}},
        "*": {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1,
              "num_warps": 8, "num_stages": 3},
    })
    assert kernels.get_config(40, experts, 2 * inter, hidden, top_k)[0]["BLOCK_SIZE_M"] == 32

    class Experts(torch.nn.Module):
        """Router and experts as a model has them: the expert shapes and top_k are static under
        any compile, and only the token count can be symbolic."""

        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(hidden, experts, bias=False, device="cuda", dtype=torch.bfloat16)
            self.w1 = torch.nn.Parameter(
                torch.randn(experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02)
            self.w2 = torch.nn.Parameter(
                torch.randn(experts, hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.02)
            self.top_k = top_k

        def forward(self, x):
            weights, ids = torch.softmax(self.gate(x).float(), dim=-1).topk(self.top_k, dim=-1)
            return fused_experts(x, self.w1, self.w2, weights.to(x.dtype), ids) * 2

    torch.manual_seed(0)
    module = Experts()
    compiled = torch.compile(module, dynamic=dynamic)
    with torch.no_grad():
        for tokens in (3, 40, 50, 300, 1000):
            x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
            torch.testing.assert_close(compiled(x), module(x), atol=1e-2, rtol=1e-2)


_PAIR_ROW = {"impl": "triton", "config": {"path": "pair", "gate_up": {"bj": 4, "bk": 256, "warps": 4},
                                           "down": {"bn": 32, "bc": 128, "warps": 4}}}


@CUDA
@pytest.mark.parametrize("crossover", [2, 0], ids=["per_pair_to_2", "grouped_only"])
@pytest.mark.parametrize("dynamic", [False, None], ids=["captured", "eager_forward"])
def test_compiled_fused_experts_takes_the_per_pair_crossover_of_its_gpus_entry(tuned_table, monkeypatch, dynamic,
                                                                                crossover):
    """The bf16 per-pair path runs up to the moe_decode entry's crossover for these experts on
    this GPU, with its tiles, and the grouped GEMMs past it, compiled as the engine compiles
    (the token count symbolic in the eager forward) as eagerly. An entry of the ``"*"`` row
    alone (the H200's Thinker entry) runs grouped at every count."""
    import mstar.engine  # noqa: F401 - the engine's process-wide dynamo settings
    from mstar.utils.fused_moe import decode, fused_experts

    experts, hidden, inter, top_k = 8, 256, 128, 2
    path = tuned_table.parent.parent / "moe_decode" / "Test_GPU.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": 2, "op": "moe_decode", "entries": [{
        "dtype": "bfloat16", "shape": {"H": hidden, "E": experts, "I": inter, "K": top_k},
        "provenance": {"device": "Test GPU", "date": "2026-11-04", "harness": "test"},
        "rows": {**({str(crossover): _PAIR_ROW} if crossover else {}),
                 "*": {"impl": "triton", "config": {"path": "grouped"}}}}]}))
    registry.reset_lookups()
    pairs = []
    routed = decode.routed_experts

    def counted(x, *args, **kwargs):
        pairs.append(x.shape[0])
        return routed(x, *args, **kwargs)

    monkeypatch.setattr(decode, "routed_experts", counted)
    torch._dynamo.reset()
    torch.manual_seed(0)
    w1 = torch.randn(experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(experts, hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.02

    def run(x, logits):
        weights, ids = logits.topk(top_k, dim=-1)
        return fused_experts(x, w1, w2, weights.to(x.dtype), ids)

    compiled = torch.compile(run, dynamic=dynamic)
    with torch.no_grad():
        for tokens in (1, 2, 3, 5):
            x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
            logits = torch.rand(tokens, experts, device="cuda")
            pairs.clear()
            torch.testing.assert_close(compiled(x, logits), run(x, logits), atol=1e-2, rtol=1e-2)
            # the compiled call and the eager one each take the per-pair path, up to the crossover;
            # on ROCm `runs_per_pair` keeps every count on the grouped path (its per-pair tiles
            # target NVIDIA GPUs), whatever the entry says
            per_pair = tokens <= crossover and not current_platform.is_rocm()
            assert len(pairs) == (2 if per_pair else 0), (tokens, pairs)


@CUDA
def test_compiled_fused_experts_is_one_graph():
    """fused_experts compiles without a graph break: the tile lookup and the align op's build
    check are constants to dynamo, so a tuned config reaches the launch as a constant."""
    from mstar.utils.fused_moe import align, fused_experts

    if not align._cuda_op_available():
        pytest.skip("the CUDA moe_align_block_size op did not build here; its torch fallback breaks the graph")
    torch._dynamo.reset()

    experts, hidden, inter, top_k = 8, 256, 128, 2
    x = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(experts, hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.02
    weights, ids = torch.rand(4, experts, device="cuda").topk(top_k, dim=-1)
    explain = torch._dynamo.explain(lambda *a: fused_experts(*a) * 2)(x, w1, w2, weights.bfloat16(), ids)
    assert explain.graph_break_count == 0, [str(b.reason) for b in explain.break_reasons]
    assert explain.graph_count == 1


# Launch options only Triton's HIP backend takes. An eager CUDA launch raises on them
# ("Keyword argument ... was specified but unrecognised").
HIP_LAUNCH_OPTIONS = frozenset(kernels.HIP_OPTIONS)


def _tuned_on_amd(path) -> bool:
    """Whether a shipped table is for AMD GPUs: named for one (``AMD_Instinct_MI300X``) or for
    its architecture (``gfx942``)."""
    return path.stem.startswith(("AMD_", "gfx"))


def _shipped_entries():
    for path in sorted((table.TABLE_DIR / "moe_gemm").glob("*.json")):
        # A GPU only ever reads the tables named for it, so each table traces on its own
        # vendor's GPUs: an AMD row's HIP options mean nothing to a CUDA launch (an eager one
        # raises on them), and an NVIDIA row may not fit an AMD GPU's shared memory.
        own_vendor = pytest.mark.skipif(
            _tuned_on_amd(path) != current_platform.is_rocm(),
            reason=f"{path.stem} is tuned for {'AMD' if _tuned_on_amd(path) else 'NVIDIA'} GPUs")
        for i, _ in enumerate(json.loads(path.read_text())["entries"]):
            yield pytest.param(path, i, id=f"{path.stem}-{i}", marks=own_vendor)


@pytest.mark.parametrize("path", sorted((table.TABLE_DIR / "moe_gemm").glob("*.json")), ids=lambda p: p.stem)
def test_only_amd_tables_carry_hip_launch_options(path):
    """HIP options appear in AMD tables only, so every NVIDIA table's rows reach a CUDA launch
    the CUDA backend accepts. A CPU check of what the trace test below would hit on a GPU."""
    for entry in json.loads(path.read_text())["entries"]:
        for key, row in entry["rows"].items():
            config = row.get("config") or {}
            options = HIP_LAUNCH_OPTIONS & {*config, *config.get("down", {})}
            assert not options or _tuned_on_amd(path), f"{path.stem} row {key}: {sorted(options)}"


@CUDA
@pytest.mark.parametrize(("path", "index"), list(_shipped_entries()))
def test_fused_experts_traces_with_a_symbolic_batch_on_every_table(path, index, monkeypatch):
    """An uncaptured step compiles the forward with dynamic=None, so the batch turns symbolic
    from its second size, and every row of a shipped table must trace that way on the GPUs it is
    for, its launch options included. The lookup's keys must stay static: under dynamic=True top_k (read off
    topk_ids) is symbolic and the lookup breaks the graph."""
    from mstar.utils.fused_moe import fused_experts

    entry = json.loads(path.read_text())["entries"][index]
    shape = entry["shape"]
    experts, two_inter, hidden, top_k = shape["E"], shape["N"], shape["K"], shape["top_k"]
    monkeypatch.delenv(table.TABLES_ENV, raising=False)
    monkeypatch.setattr(registry, "device_key", lambda device: DeviceKey(path.stem))
    registry.reset_lookups()
    torch._dynamo.reset()
    assert kernels._tile_rows(experts, two_inter, hidden, top_k, torch.bfloat16, torch.device("cuda", 0))

    class Experts(torch.nn.Module):
        """As a model has them: expert shapes and top_k static, the token count symbolic."""

        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(
                torch.randn(experts, two_inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02)
            self.w2 = torch.nn.Parameter(
                torch.randn(experts, hidden, two_inter // 2, device="cuda", dtype=torch.bfloat16) * 0.02)

        def forward(self, x, logits):
            weights, ids = logits.topk(top_k, dim=-1)
            return fused_experts(x, self.w1, self.w2, weights.to(x.dtype), ids)

    run = torch.compile(Experts(), dynamic=None)
    # each row's largest batch and one past the last; 0 and 1 are specialized, never symbolic
    bounds = [int(key) for key in entry["rows"] if key != "*"]
    with torch.no_grad():
        for num_tokens in sorted({max(m, 2) for m in [*bounds, bounds[-1] + 1]}):
            x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
            run(x, torch.rand(num_tokens, experts, device="cuda"))
    registry.reset_lookups()


@CUDA
@pytest.mark.parametrize("num_tokens", [1, 3, 16, 64])
def test_fused_experts_matches_naive_and_precomputed_alignment(num_tokens):
    from mstar.model.components.moe import dispatch_experts_fused
    from mstar.utils.fused_moe import MoeAlignment, fused_experts, moe_block_m
    from mstar.utils.fused_moe.align import moe_align_block_size
    from mstar.utils.fused_moe.runner import runs_per_pair

    # The Command A+ expert shape, which has a tuned table on GB200.
    experts, hidden, inter, top_k = 128, 4096, 1024, 8
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(experts, hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.02
    weights, ids = torch.rand(num_tokens, experts, device="cuda").topk(top_k, dim=-1)
    weights = (weights / weights.sum(-1, keepdim=True)).to(torch.bfloat16)

    out = fused_experts(x, w1, w2, weights, ids)
    naive = dispatch_experts_fused(x, w1, w2, experts, ids, weights)
    torch.testing.assert_close(out, naive, atol=2e-2, rtol=2e-2)

    block_m = moe_block_m(num_tokens, w1, top_k)
    alignment = MoeAlignment(*moe_align_block_size(ids.to(torch.int32), block_m, experts), block_m)
    precomputed = fused_experts(x, w1, w2, weights, ids, alignment=alignment)
    if runs_per_pair(x, w1, top_k):
        # Without an alignment these few tokens took the per-pair path, a different kernel.
        torch.testing.assert_close(precomputed, naive, atol=2e-2, rtol=2e-2)
    else:
        torch.testing.assert_close(precomputed, out, atol=0, rtol=0)

    with pytest.raises(AssertionError, match="BLOCK_SIZE_M"):
        fused_experts(x, w1, w2, weights, ids, alignment=alignment._replace(block_m=block_m * 2))
