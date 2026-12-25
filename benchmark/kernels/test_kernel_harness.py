"""The kernel harness on fake kernels, on the CPU.

A fake op (scale a tensor) with candidates that are right, round by
truncation, raise, or fail to build, timed by a fake clock each candidate
advances by its own cost: the oracle keeps the right ones, the search ranks
them by cost, the store keeps and merges records under arch/product/stack and
seeds the next search with its winners, and promotion writes a format-v2 table
that ``mstar.kernels.table`` and ``KernelOp.lookup`` read. Then the knob-space
rules, roofline & hardware facts, ISA parsers and trace tools on synthetic inputs.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from benchmark.kernels import bench as bench_module
from benchmark.kernels import candidates as cands
from benchmark.kernels import isa, search
from benchmark.kernels import roofline as roofline_mod
from benchmark.kernels.bench import Bench, Timing
from benchmark.kernels.roofline import DeviceFacts, MiB, device_facts, facts_for, normalize_product, roofline
from benchmark.kernels.spec import KernelSpec, load_shapes, shape_product
from benchmark.kernels.store import ResultsStore, shape_key
from benchmark.kernels.trace import harvest, kseq, ktrace, kwindow
from mstar import platforms
from mstar.kernels.registry import Impl, KernelOp, Tolerance
from mstar.kernels.table import Choice, parse_table
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform, XpuPlatform

MI300X = facts_for("rocm", name="AMD Instinct MI300X", arch="gfx942", compute_units=304, warp_size=64)
MI355X = facts_for("rocm", name="AMD Instinct MI355X", arch="gfx950", compute_units=256, warp_size=64)
H100 = facts_for("cuda", name="NVIDIA H100 80GB HBM3", arch="sm_90", compute_units=132, warp_size=32)


class Clock:
    """Seconds that pass only when a fake kernel runs."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _inputs(shape, dtype, device, generator=None):
    x = torch.randn(shape["rows"], shape["hidden"], dtype=dtype, device=device, generator=generator)
    return x, 3.0


def _reference(x, scale):
    return x * scale


def _truncate(x: torch.Tensor) -> torch.Tensor:
    return (x.float().view(torch.int32) & -65536).view(torch.float32).to(torch.bfloat16)


def _fake_candidates(clock: Clock):
    def kernel(cost_us, truncating=False):
        def build():
            def run(x, scale):
                clock.now += cost_us * 1e-6
                y = x.float() * scale
                return _truncate(y) if truncating else y.to(x.dtype)

            return run

        return build

    def broken():
        def run(x, scale):
            raise RuntimeError("illegal memory access")

        return run

    def unbuildable():
        raise OSError("hipcc: not found")

    def make(facts, budget=None, seeds=None):
        found = [
            cands.Candidate("torch", {}, kernel(5.0)),
            cands.Candidate("truncating", {}, kernel(0.5, truncating=True)),
            cands.Candidate("broken", {}, broken),
            cands.Candidate("unbuildable", {}, unbuildable),
        ]
        points = cands.space({"num_warps": (1, 2, 4, 8), "waves_per_eu": (0, 2)}, facts)
        for knobs in cands.search_order(points, (seeds or {}).get("triton", ()), budget):
            cost = 1.0 + abs(knobs["num_warps"] - 4) + knobs["waves_per_eu"]
            found.append(cands.Candidate("triton", knobs, kernel(cost)))
        return found

    return make


def _spec(clock, shapes=None):
    return KernelSpec(
        name="scale",
        shapes=shapes or shape_product(rows=(1, 64), hidden=(256,)),
        dtypes=(torch.bfloat16,),
        inputs=_inputs,
        reference=_reference,
        tolerance=Tolerance.rounded_once(),
        bytes_moved=lambda s, d: 4.0 * s["rows"] * s["hidden"],
        flops=lambda s, d: 0.0,
        candidates=_fake_candidates(clock),
    )


@pytest.fixture
def clock():
    return Clock()


def _run(clock, tmp_path, budget=None, shapes=None):
    store = ResultsStore(tmp_path / "store", stack="torch-test-hip-test-triton-test")
    bench = Bench(torch.device("cpu"), calls=8, rounds=3, rotate_bytes=4096, timer=clock)
    records = search.run(
        _spec(clock, shapes), budget=budget, store=store, bench=bench, facts=MI300X,
        meta={"job": "test", "sha": "abc"},
    )
    return store, records


def test_the_oracle_keeps_the_right_candidates_and_the_search_ranks_them(clock, tmp_path):
    _, records = _run(clock, tmp_path)
    assert len(records) == 2
    for record in records:
        c = record["candidates"]
        assert c["truncating"]["oracle"]["ok"] is False and "us" not in c["truncating"]
        assert c["truncating"]["oracle"]["mismatched"] == 0, "within an ulp, wrong on the norm"
        assert "illegal memory access" in c["broken"]["oracle"]["error"]
        assert c["unbuildable"]["error"] == "build: OSError: hipcc: not found"
        assert record["best"] == "triton[num_warps=4,waves_per_eu=0]"
        assert c[record["best"]]["us"] == pytest.approx(1.0)
        assert c["torch"]["us"] == pytest.approx(5.0)
        assert c["torch"]["job"] == "test" and c["torch"]["sha"] == "abc"
        floor = 4.0 * record["shape"]["rows"] * 256 / 5300e3
        assert record["floor_us"] == pytest.approx(floor)
        assert c["torch"]["pct_of_floor"] == pytest.approx(100 * floor / 5.0)


def test_records_are_keyed_by_arch_product_stack_and_shape(clock, tmp_path):
    store, _ = _run(clock, tmp_path)
    shape = {"rows": 64, "hidden": 256}
    path = store.path(MI300X, "scale", shape, torch.bfloat16)
    assert path.relative_to(tmp_path / "store").parts == (
        "gfx942", "mi300x", "torch-test-hip-test-triton-test", "scale", "hidden256-rows64-bfloat16.json",
    )
    record = json.loads(path.read_text())
    assert record["kernel"] == "scale"
    assert store.read(MI300X, "scale", record["shape"], torch.bfloat16) == record
    assert store.read(MI355X, "scale", shape, torch.bfloat16) is None, "another product keeps its own"


def test_a_second_search_merges_and_is_seeded_by_the_winners(clock, tmp_path):
    store, _ = _run(clock, tmp_path)
    assert store.seeds(MI300X, "scale", "triton")[0] == {"num_warps": 4, "waves_per_eu": 0}
    # a budget of one tries the stored winner, and the record keeps every earlier candidate
    _, records = _run(clock, tmp_path, budget=1)
    assert [n for n in records[0]["candidates"] if n.startswith("triton")] == ["triton[num_warps=4,waves_per_eu=0]"]
    stored = store.read(MI300X, "scale", {"rows": 1, "hidden": 256}, torch.bfloat16)
    assert len([n for n in stored["candidates"] if n.startswith("triton")]) == 8
    assert stored["best"] == "triton[num_warps=4,waves_per_eu=0]"


def test_promotion_writes_a_format_v2_table_the_registry_reads(clock, tmp_path):
    store, _ = _run(clock, tmp_path)
    path = store.promote(
        MI300X, "scale", "triton", bucket="rows", root=tmp_path / "tables", provenance={"job": "test"},
    )
    assert path == tmp_path / "tables" / "scale" / "gfx942.json"
    (entry,) = parse_table(json.loads(path.read_text()), "scale", str(path))
    assert entry.dtype == "bfloat16" and dict(entry.shape) == {"hidden": 256}
    assert entry.rows == ((None, Choice("triton", {"num_warps": 4, "waves_per_eu": 0})),)
    assert entry.provenance["job"] == "test" and entry.provenance["arch"] == "gfx942"
    op = KernelOp(name="scale", shape=("hidden",), bucket="rows", impls=(Impl("triton"),))
    op.check_rows(entry.rows, entry.source)

    prod_path = store.promote(
        MI300X, "scale", "triton", bucket="rows", root=tmp_path / "tables", per_product=True,
    )
    assert prod_path == tmp_path / "tables" / "scale" / "AMD_Instinct_MI300X.json"

    vf_facts = facts_for("rocm", name="AMD Instinct MI300X VF", arch="gfx942", compute_units=304, warp_size=64)
    vf_path = store.promote(
        vf_facts, "scale", "triton", bucket="rows", root=tmp_path / "tables_vf", per_product=True,
    )
    assert vf_path == tmp_path / "tables_vf" / "scale" / "AMD_Instinct_MI300X.json"
    (vf_entry,) = parse_table(json.loads(vf_path.read_text()), "scale", str(vf_path))
    assert vf_entry.provenance["device"] == "AMD Instinct MI300X"

    with pytest.raises(ValueError, match="no passing broken results"):
        store.promote(MI300X, "scale", "broken", bucket="rows", root=tmp_path / "tables")


def test_offline_promote_with_unnamed_amd_gpu_does_not_probe_local_cuda(clock, tmp_path, monkeypatch):
    unnamed = facts_for("rocm", name="AMD Radeon Graphics", arch="gfx950", compute_units=256, warp_size=64)
    store = ResultsStore(tmp_path / "store", stack="torch-test-hip-test-triton-test")
    bench = Bench(torch.device("cpu"), calls=4, rounds=1, rotate_bytes=4096, timer=clock)
    search.run(_spec(clock), store=store, bench=bench, facts=unnamed, meta={"job": "test", "sha": "abc"})
    monkeypatch.setattr(
        torch.cuda, "current_device", lambda: (_ for _ in ()).throw(AssertionError("must not probe local GPU")),
    )
    with pytest.raises(ValueError, match="libdrm can't name this AMD GPU"):
        store.promote(unnamed, "scale", "triton", bucket="rows", root=tmp_path / "tables", per_product=True)
    path = store.promote(unnamed, "scale", "triton", bucket="rows", root=tmp_path / "tables")
    assert path == tmp_path / "tables" / "scale" / "gfx950.json"
    (entry,) = parse_table(json.loads(path.read_text()), "scale", str(path))
    assert entry.provenance["device"] == "AMD Radeon Graphics"


def test_the_table_compares_the_best_with_the_baseline(clock, tmp_path):
    _, records = _run(clock, tmp_path)
    rows = [search.summarize(r) for r in records]
    assert rows[0]["baseline"] == "torch" and rows[0]["speedup"] == pytest.approx(5.0)
    assert set(rows[0]["failed"]) == {"broken", "truncating", "unbuildable"}
    text = search.table(rows, "scale on a fake device")
    assert text.splitlines()[0] == "scale on a fake device"
    assert "| hidden256-rows1-bfloat16 |" in text and "| torch | 5.00 |" in text


# --- knob spaces ---------------------------------------------------------------


def test_knob_rules_follow_the_device():
    assert cands.valid_for({"num_stages": 3}, MI300X) == "more than two stages need 160 KB of LDS"
    assert cands.valid_for({"num_stages": 3}, MI355X) is None
    assert cands.valid_for({"kpack": 2}, MI355X) == "kpack is a gfx942 knob"
    assert cands.valid_for({"kpack": 2}, MI300X) is None
    assert cands.valid_for({"async_lds": True}, MI300X) == "direct-to-LDS loads are gfx950's"
    assert cands.valid_for({"waves_per_eu": 2}, H100) == "waves_per_eu is an AMD knob"
    assert cands.valid_for({"xcd_remap": True}, H100) == "xcd_remap is an AMD knob"
    assert cands.valid_for({"xcd_remap": False, "kpack": 1}, H100) is None
    assert cands.valid_for({"waves_per_wg": 32}, MI300X) == "more than 1024 threads in a workgroup"
    assert cands.valid_for({"num_warps": 32}, H100) is None
    stages = {p["num_stages"] for p in cands.space({"num_stages": (1, 2, 3, 4)}, MI300X)}
    assert stages == {1, 2}


def test_search_order_puts_known_winners_first_under_a_budget():
    points = cands.space({"a": (1, 2, 3, 4)}, MI300X)
    order = cands.search_order(points, seeds=[{"a": 3}, {"a": 3}, {"a": 9}], budget=2)
    assert order[0] == {"a": 3} and len(order) == 2 and order[1] != {"a": 3}
    assert cands.search_order(points, seed=1) == cands.search_order(points, seed=1)
    assert cands.label("triton", {"b": 2, "a": 1}) == "triton[a=1,b=2]"


# --- timing, roofline, device facts, ISA ---------------------------------------


def test_operand_copies_rotate_past_the_cache():
    assert bench_module.copies_needed(100 << 20, 512 << 20, max_copies=64, max_bytes=4 << 30) == 7
    assert bench_module.copies_needed(2 << 30, 512 << 20, max_copies=64, max_bytes=4 << 30) == 1
    assert bench_module.copies_needed(1 << 10, 512 << 20, max_copies=64, max_bytes=4 << 30) == 64
    assert bench_module.copies_needed(1 << 30, 512 << 20, max_copies=64, max_bytes=1 << 30) == 1


def test_the_cpu_bench_times_with_its_clock(clock):
    def cost(us):
        def run(x):
            clock.now += us * 1e-6

        return run

    bench = Bench(torch.device("cpu"), calls=10, rounds=3, timer=clock)
    timings = bench.time({"fast": cost(2.0), "slow": cost(7.0)}, [(torch.zeros(1),), (torch.zeros(1),)])
    assert isinstance(timings["fast"], Timing) and timings["fast"].us == pytest.approx(2.0)
    assert timings["slow"].us == pytest.approx(7.0) and timings["slow"].calls == 10
    assert bench.node_floor_us() is None


def test_mutating_bench_isolates_candidate_inputs(clock):
    seen = []

    def mutator(tag):
        def run(x):
            seen.append((tag, float(x.item())))
            x.add_(1.0)
            clock.now += 1e-6

        return run

    bench = Bench(torch.device("cpu"), calls=1, rounds=1, timer=clock)
    orig = torch.zeros(1)
    bench.time({"a": mutator("a"), "b": mutator("b")}, [(orig,)], mutates=True)
    assert orig.item() == 0.0
    first_b = next(v for tag, v in seen if tag == "b")
    assert first_b == 0.0


def test_captured_mutating_bench_keeps_cloned_arg_sets_alive_for_replay(monkeypatch):
    """A captured CUDA graph holds raw pointers into its operands, so ``_Runner``
    must retain strong references to the cloned ``arg_sets`` until replay finishes."""
    import contextlib
    import gc
    import weakref

    refs: list[weakref.ReferenceType] = []
    alive_at_replay: list[bool] = []

    class _FakeStream:
        def __init__(self, device=None):
            pass

        def wait_stream(self, other):
            pass

    class _FakeGraph:
        def __init__(self):
            self.replayed = 0

        def replay(self):
            self.replayed += 1
            gc.collect()
            if self.replayed > 1:
                alive_at_replay.extend(ref() is not None for ref in refs)

    entered_devices = []

    @contextlib.contextmanager
    def fake_device(dev):
        entered_devices.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda g: contextlib.nullcontext())

    bench = Bench(torch.device("cuda", 0), calls=1, rounds=2)
    monkeypatch.setattr(bench, "_elapsed_ms", lambda run: (run(), 0.001)[1])

    def capture_ref(x):
        refs.append(weakref.ref(x))

    orig = torch.zeros(4)
    timings = bench.time({"a": capture_ref, "b": capture_ref}, [(orig,)], capture=True, mutates=True)
    assert isinstance(timings["a"], Timing) and timings["a"].captured
    assert refs and alive_at_replay and all(alive_at_replay)
    assert entered_devices and all(d == torch.device("cuda", 0) for d in entered_devices)


def test_zero_duration_timing_does_not_divide_by_zero(tmp_path):
    zero_clock = Clock()
    bench = Bench(torch.device("cpu"), calls=4, rounds=1, rotate_bytes=4096, timer=zero_clock)
    spec = KernelSpec(
        name="noop",
        shapes=({"rows": 1, "hidden": 8},),
        dtypes=(torch.bfloat16,),
        inputs=_inputs,
        reference=_reference,
        tolerance=Tolerance.rounded_once(),
        bytes_moved=lambda s, d: 32.0,
        flops=lambda s, d: 64.0,
        candidates=lambda facts, budget=None, seeds=None: [
            cands.Candidate("torch", {}, lambda: lambda x, scale: (x.float() * scale).to(x.dtype)),
        ],
    )
    (record,) = search.run(spec, bench=bench, facts=MI300X)
    assert record["candidates"]["torch"]["us"] == 0.0
    assert record["candidates"]["torch"]["gbps"] is None
    assert record["candidates"]["torch"]["tflops"] is None


def test_the_roofline_bound():
    memory = roofline(5.3e9, 0.0, torch.bfloat16, MI300X)
    assert memory.floor_us == pytest.approx(1000.0) and memory.bound == "memory"
    assert memory.pct_of_floor(2000.0) == pytest.approx(50.0)
    compute = roofline(1e3, 2 * 1307.4e9, torch.bfloat16, MI300X)
    assert compute.bound == "compute" and compute.floor_us == pytest.approx(2000.0)
    unknown = roofline(1e9, 0.0, torch.bfloat16, DeviceFacts(platform="rocm"))
    assert unknown.floor_us is None and unknown.pct_of_floor(1.0) is None


@pytest.mark.parametrize(
    ("name", "product"),
    [
        ("AMD Instinct MI300X", "mi300x"),
        ("AMD Instinct MI300X VF", "mi300x"),
        ("AMD Instinct MI325X", "mi325x"),
        ("NVIDIA H100 80GB HBM3", "h100-80gb-hbm3"),
        ("NVIDIA A100-SXM4-80GB", "a100-sxm4-80gb"),
        ("", None),
        (None, None),
    ],
)
def test_product_names_are_normalized(name, product):
    assert normalize_product(name) == product


def test_device_reported_lds_and_l2_win_over_datasheet():
    facts = facts_for(
        "rocm", name="AMD Instinct MI300X", arch="gfx942",
        compute_units=228, lds_bytes=128 * 1024, l2_bytes=2 * MiB,
    )
    assert (facts.compute_units, facts.lds_bytes, facts.l2_bytes) == (228, 128 * 1024, 2 * MiB)
    # when the device omits lds_bytes / l2_bytes, the datasheet fills them in
    fallback = facts_for("rocm", name="AMD Instinct MI355X", arch="gfx950")
    assert (fallback.compute_units, fallback.lds_bytes, fallback.l2_bytes, fallback.hbm_gbps) == (
        256, 160 * 1024, 4 * MiB, 8000.0,
    )


def test_unknown_product_and_mismatched_arch_have_no_roofline():
    unknown = facts_for("cuda", name="NVIDIA Future GPU", arch="sm_130", compute_units=200, memory_bytes=1 << 40)
    assert unknown.hbm_gbps is None and unknown.floor_us(1e9) is None
    assert facts_for("rocm", name="AMD Instinct MI300X", arch="gfx950").hbm_gbps is None


@pytest.mark.parametrize("platform", [CpuPlatform(), XpuPlatform()], ids=repr)
def test_a_platform_without_gpu_facts_says_only_its_name(platform):
    assert device_facts(platform=platform) == DeviceFacts(platform=platform.name)


@pytest.fixture
def fake_gpu(monkeypatch):
    def use(platform, **props):
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: SimpleNamespace(**props))
        roofline_mod._gpu_facts.cache_clear()

    yield use
    roofline_mod._gpu_facts.cache_clear()


def test_device_facts_use_the_supplied_rocm_platform_on_a_cpu_host(fake_gpu):
    fake_gpu(CpuPlatform(), multi_processor_count=304, total_memory=192 * 1024 ** 3)
    platform = SimpleNamespace(
        name="rocm", is_cuda=lambda: False, is_rocm=lambda: True, arch=lambda device: "gfx942",
        device_name=lambda index: ("AMD Instinct MI300X", "AMD Instinct Mi325X VF")[index],
    )
    facts = device_facts(1, platform=platform)
    assert (facts.name, facts.product, facts.hbm_gbps) == ("AMD Instinct MI325X", "mi325x", 6000.0)
    assert device_facts(0, platform=platform).product == "mi300x"
    assert device_facts(1, platform=platform) is facts


def test_rocm_and_cuda_device_facts_read_properties_then_table(fake_gpu, monkeypatch):
    fake_gpu(
        RocmPlatform(), name="AMD Instinct MI300X", gcnArchName="gfx942:sramecc+:xnack-",
        multi_processor_count=304, total_memory=192 * 1024 ** 3, L2_cache_size=4 * MiB, warp_size=64,
    )
    facts = device_facts()
    assert (facts.platform, facts.arch, facts.product, facts.warp_size) == ("rocm", "gfx942", "mi300x", 64)
    assert (facts.memory_bytes, facts.l2_bytes, facts.hbm_gbps) == (192 * 1024 ** 3, 4 * MiB, 5300.0)
    assert device_facts(0) is facts, "cached per device"

    seen_devices = []
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: (seen_devices.append(device), (9, 0))[1],
    )
    fake_gpu(
        CudaPlatform(), name="NVIDIA H100 80GB HBM3", multi_processor_count=132,
        total_memory=80 * 1024 ** 3, shared_memory_per_multiprocessor=233472, warp_size=32,
    )
    # The platform normalizes the device to an ordinal before caching the capability.
    # Request a different GPU from current_device() to catch a lost explicit index.
    h100 = device_facts(1)
    assert seen_devices == [1]
    assert (h100.arch, h100.product, h100.lds_bytes, h100.l2_bytes) == ("sm_90", "h100-80gb-hbm3", 233472, 50 * MiB)


def test_isa_listing_and_metadata_parsers():
    listing = "; NumVgprs: 52\n; NumAgprs: 0\n; NumSgprs: 24\n; ScratchSize: 0\n; Occupancy: 8\n; LDSByteSize: 512"
    assert isa.parse_listing(listing) == {
        "vgprs": 52, "agprs": 0, "sgprs": 24, "scratch_bytes": 0, "occupancy": 8, "lds_bytes": 512,
    }
    notes = """  AMDGPU Metadata: ---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .name:           x
        .size:           8
    .group_segment_fixed_size: 1024
    .name:           _Z15rms_norm_kernelILi256ELi4EEvv
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .vgpr_count:     22
    .vgpr_spill_count: 0
amdhsa.target:   amdgcn-amd-amdhsa--gfx942
...
"""
    assert isa.parse_notes(notes) == {
        "_Z15rms_norm_kernelILi256ELi4EEvv": {
            "vgprs": 22, "agprs": 0, "sgprs": 18, "vgpr_spills": 0, "lds_bytes": 1024, "scratch_bytes": 0,
        },
    }
    assert isa.triton_stats(None) == {"error": "no compiled kernel"}


# --- served-step tools ------------------------------------------------------------


def _trace(steps=5):
    """A chrome trace of `steps` decode steps of embed, gemm, norm, launched by graph replay."""
    events, ts = [], 0.0
    for step in range(steps):
        events.append({"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": step}})
        for name, dur in (("embedding_kernel", 2.0), ("Cijk_gemm", 30.0), ("RMSNormKernel", 3.0)):
            events.append({"cat": "kernel", "name": name, "ts": ts, "dur": dur, "args": {"correlation": step}})
            ts += dur + 1.0
        events.append({"cat": "cpu_op", "name": "aten::mm", "ts": ts, "dur": 1.0,
                       "args": {"Input Dims": [[2, 4096], [4096, 12288]]}})
        events.append({"cat": "cpu_op", "name": "mstar::rms_norm", "ts": ts, "dur": 1.0,
                       "args": {"Input Dims": [[2, 4096], [4096], [], []]}})
        ts += 10.0
    return {"traceEvents": events}


def test_ktrace_cuts_steps_and_tabulates_categories(tmp_path):
    (tmp_path / "w.json").write_text(json.dumps(_trace()))
    text, result = ktrace.report(str(tmp_path), anchor="embedding")
    table = result["kinds"]["3"]
    assert table["steps"] == 4 and table["kernels"] == 3
    by_cat = {r["category"]: r for r in table["categories"]}
    assert by_cat["gemm"]["us"] == pytest.approx(30.0) and by_cat["add_norm"]["kernels"] == 1
    assert table["launches"] == {"graph": {"kernels": 3, "us": pytest.approx(35.0)}}
    assert table["wall_us"] == pytest.approx(48.0) and table["busy_us"] == pytest.approx(35.0)
    assert "== step kind: 3 kernels, 4 steps ==" in text
    path = tmp_path / "w.json"
    assert [name for _, name in kseq.sequence(str(path), "embedding")] == [
        "embedding_kernel", "Cijk_gemm", "RMSNormKernel",
    ]
    assert "graph" in kwindow.totals(str(path))


def test_harvest_from_a_config_a_server_log_and_a_trace(tmp_path):
    config = {"text_config": {
        "model_type": "qwen3_5_text", "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 248320,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256, "attn_output_gate": True,
        "linear_num_value_heads": 32, "linear_num_key_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    }}
    decode = harvest.qwen3_5_decode(config, rows=[1])
    linears = {dict(k)["n"]: c for k, c in decode["linear"].items()}
    assert linears == {12352: 3, 4096: 4, 10240: 1, 24576: 4, 248320: 1}
    log = harvest.from_server_log("x skinny GEMM: rows=2 k=4096 n=12352 bias=False\n" * 2)
    trace = harvest.from_trace(_trace(2)["traceEvents"])
    merged = harvest.merge(decode, log, trace)
    assert {"rows": 2, "n": 12352, "k": 4096, "count": 2} in merged["linear"]
    assert {"rows": 2, "n": 12288, "k": 4096, "count": 2} in merged["linear"]
    assert {"rows": 2, "hidden": 4096, "count": 2} in merged["rms_norm"]
    path = tmp_path / "shapes.json"
    path.write_text(json.dumps({"model": "m", "sources": [], "ops": merged}))
    assert load_shapes(path, "rms_norm")[0] == {"rows": 1, "hidden": 4096}
    assert harvest.describe("/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c2022362357621/config.json") == (
        "Qwen/Qwen3.5-9B@c20223623576"
    )


def test_the_built_in_specs_list_their_candidates(capsys, tmp_path):
    assert search.main(["--spec", "rms_norm", "--list", "--families", "registry,triton", "--budget", "2"]) == 0
    names = capsys.readouterr().out.split()
    assert names[0] == "registry" and len([n for n in names if n.startswith("triton[")]) == 2
    assert shape_key({"rows": 1, "n": 4096}, torch.bfloat16) == "n4096-rows1-bfloat16"
    assert shape_key({"n": 4096, "rows": 1}, torch.bfloat16) == "n4096-rows1-bfloat16"

    empty = tmp_path / "empty_shapes.json"
    empty.write_text(json.dumps({"model": "m", "sources": [], "ops": {}}))
    with pytest.raises(SystemExit) as excinfo:
        search.main(["--spec", "rms_norm", "--shapes", str(empty), "--list"])
    assert excinfo.value.code == 2


def test_proftrigger_default_target_exists():
    import ast
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    site = repo / "benchmark/kernels/trace/proftrigger/sitecustomize.py"
    tree = ast.parse(site.read_text())
    default_target = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "_TARGET" for t in node.targets):
            if isinstance(node.value, ast.Call) and len(node.value.args) >= 2:
                default_target = ast.literal_eval(node.value.args[1])
    assert default_target is not None
    mod_name, attr = default_target.split(":")
    cls_name, method_name = attr.split(".")
    mod_file = repo / Path(*mod_name.split(".")).with_suffix(".py")
    assert mod_file.is_file(), f"missing target module {mod_file}"
    mod_tree = ast.parse(mod_file.read_text())
    cls_node = next(
        (n for n in mod_tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name),
        None,
    )
    assert cls_node is not None, f"missing class {cls_name} in {mod_file}"
    methods = {n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert method_name in methods, f"missing method {cls_name}.{method_name} in {mod_file}"


def test_cpu_bench_on_cuda_host_does_not_call_empty_cache(clock, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_empty_cache():
        raise AssertionError("empty_cache must not be called for a CPU Bench")

    monkeypatch.setattr(torch.cuda, "empty_cache", fail_empty_cache)
    _run(clock, tmp_path, budget=1)


def test_rms_norm_torch_candidate_passes_oracle_and_wrong_dtype_fails():
    from benchmark.kernels.specs.rms_norm import _torch
    from benchmark.kernels.specs.rms_norm import spec as rms_norm_spec

    rms_spec = rms_norm_spec()
    args = rms_spec.inputs({"rows": 64, "hidden": 256}, torch.bfloat16, torch.device("cpu"),
                           torch.Generator().manual_seed(0))
    expected = search.references(rms_spec, args)
    assert search.check(rms_spec, _torch(), args, expected)["ok"]
    wrong_dtype = search.check(rms_spec, lambda x, w, eps, norm_dtype=None: _torch()(x, w, eps, norm_dtype).float(),
                               args, expected)
    assert not wrong_dtype["ok"] and "dtype" in wrong_dtype["error"]
