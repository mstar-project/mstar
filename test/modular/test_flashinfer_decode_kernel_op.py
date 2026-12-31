"""The ``flashinfer_decode`` kernel op: what it declares, which kernel one-token decode rows get from the GPU and the
head geometry, what keeps captured rows off trtllm-gen's fmha, what a ``MSTAR_KERNEL_TABLES`` entry and a deployment
override, and that every FlashInfer manager decodes on the one choice. CPU only: a stand-in GPU, recorded wrappers."""

import itertools
import json
import logging
import subprocess
import sys
from unittest import mock

import pytest
import torch

from mstar import platforms
from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.resources import attn
from mstar.engine.resources.attn.aiter import AiterPagedAttentionManager
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, CrossAttentionConfig, CrossAttentionSpec
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.kernels import FLASHINFER_DECODE, DecodeKernelChoice, select_decode_kernel
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.format import KVQuant
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.kernels import DeviceKey, get_op, load_all, op_names, registry
from mstar.kernels.table import TABLE_DIR, TABLES_ENV, file_stem

GPU, CPU, BF16, FP16, FP32 = torch.device("cuda", 0), torch.device("cpu"), torch.bfloat16, torch.float16, torch.float32
TC, CUDA = "paged_tc", "paged_cuda"  # FlashInfer's paged decode on tensor cores, and on CUDA cores
IMPLS = ["fmha", TC, CUDA]
ON = {paged: DecodeKernelChoice(paged, paged) for paged in (TC, CUDA)}  # the choices: every row on the paged kernel,
FMHA = {paged: DecodeKernelChoice("fmha", paged) for paged in (TC, CUDA)}  # or captured rows on trtllm-gen's fmha
H200, B300, MI300X, BLACKWELL = "sm_90", "sm_103", "gfx942", ("sm_100", "sm_103")
CUDA_GROUPS = ({1, 2, 3, 4, 6, 8, 16}, {1, 2, 3, 4, 8})  # GQA groups with a CUDA-core decode kernel: NVIDIA's, ROCm's
# stand-in GPUs by architecture: the name a table is found by, and an NVIDIA one's compute capability
GPUS = {"sm_80": ("NVIDIA A100-SXM4-80GB", (8, 0)), "sm_89": ("NVIDIA L40S", (8, 9)), H200: ("NVIDIA H200", (9, 0)),
        "sm_100": ("NVIDIA B200", (10, 0)), B300: ("NVIDIA B300 SXM6 AC", (10, 3)),
        "sm_120": ("NVIDIA GeForce RTX 5090", (12, 0)), MI300X: ("AMD Instinct MI300X", None)}
# (query heads, KV heads) -> its group's paged kernel on NVIDIA (tensor cores above 2) and ROCm (CUDA cores on 1-4, 8)
HEADS = {(2, 2): (CUDA, CUDA), (16, 8): (CUDA, CUDA), (6, 2): (TC, CUDA), (16, 4): (TC, CUDA), (16, 2): (TC, CUDA),
         (10, 2): (TC, TC), (12, 2): (TC, TC), (20, 2): (TC, TC), (28, 4): (TC, TC), (32, 2): (TC, TC)}
# what keeps captured rows off fmha on Blackwell: (the pool's config, the attention's arguments)
FMHA_GATES = {"fp16_queries": ({}, {"dtype": FP16}), "fp16_pages": ({"dtype": FP16}, {}),
              "fp16_pages_of_the_node": ({}, {"page_dtype": FP16}), "fp8_pool": ({"quant": "fp8_e4m3fn"}, {}),
              "sliding_window": ({}, {"sliding_window": 8}), "page_192": ({"page_size": 192}, {}),
              "group_page_640": ({}, {"page_size": 640}), "interleaved": ({"layout": KVLayout.INTERLEAVED}, {}),
              "cross_attention": ({}, {"allow_fmha": False}), "decode_fmha_off": ({}, {"decode_fmha": False})}
OWN = [(FlashInferManager, ("kv",)), (attn.cross.FlashInferCrossManager, ("kv", None, "text"))]
FLAGS = [{}, {"decode_tensor_cores": True}, {"decode_tensor_cores": False}, {"decode_tensor_cores": None}]
DECODE = SlotLease(slot=0, bucket=BucketKey(graph_walk="decode", bs=4, num_tokens=4))
MIXED = SlotLease(slot=0, bucket=BucketKey(graph_walk="mixed", bs=4, num_tokens=16))
PLACED = ("decodes on", "not on trtllm-gen's", "decodes on tensor cores")  # what binding a placement may log
CASES = [*itertools.product([None, *IMPLS], HEADS, [None, True, False], [True, False])]  # see `expected`
BUILT = []  # the wrappers the managers built since the last ``on``, in order

class _Wrapper:
    """Stands in for a wrapper class a manager builds: each call is a new wrapper in ``BUILT`` that keeps its kwargs."""
    kernel = True  # whether trtllm-gen has a kernel for the geometries an fmha wrapper's `has_kernel` is ``asked`` for
    def __init__(self, **kwargs):
        self.kwargs, self.asked = kwargs, []
        BUILT.append(self)
    def has_kernel(self, head_dim: int, num_qo_heads: int) -> bool:
        self.asked.append((head_dim, num_qo_heads))
        return self.kernel

@pytest.fixture
def on(monkeypatch, tmp_path):
    """``on(arch, *entries)`` runs on a stand-in GPU of ``GPUS`` (None: a host without one) whose ``flashinfer_decode``
    table is ``entries`` alone, by its name or ``by_arch`` (``beside`` keeps the last call's), with ``BUILT`` empty."""
    monkeypatch.setenv(TABLES_ENV, str(tmp_path))
    workspace = attn.workspace.Workspace  # a manager's is a few bytes on the CPU
    monkeypatch.setattr(workspace, "for_device", lambda *_, **__: workspace(torch.zeros(4, dtype=torch.uint8), "test"))
    for name in ("FlashInferDecodeWrapper", "FlashInferPrefillWrapper", "FlashInferMixedWrapper", "FmhaDecodeWrapper"):
        monkeypatch.setattr(attn.flashinfer, name, type(name, (_Wrapper,), {}))  # a recorder class per test
        monkeypatch.setattr(attn.cross, name, getattr(attn.flashinfer, name), raising=False)  # it builds the first two
    def use(arch, *entries, by_arch=False, beside=False):
        name, capability = GPUS.get(arch, (None, None))
        gpu = platforms.Platform() if arch else platforms.CpuPlatform()
        if arch:  # an NVIDIA GPU of a compute capability, or without one an AMD one, both of whose installs import
            gpu.is_cuda, gpu.is_rocm = (lambda: capability is not None), (lambda: capability is None)
            gpu.arch, gpu.cuda_capability = (lambda device=None: arch), (lambda device=None: capability)
            monkeypatch.setattr(attn.aiter, "aiter_paged_unavailable_reason", lambda: None)
            monkeypatch.setattr(attn.aiter, "flashinfer_rocm_unavailable_reason", lambda: None)
        monkeypatch.setattr(platforms, "resolve_platform", lambda: gpu)
        monkeypatch.setattr(registry, "device_key", lambda device=None: arch and DeviceKey(name, arch))
        for stale in [] if beside else [*tmp_path.glob("flashinfer_decode/*.json")]:  # entries are the whole table
            stale.unlink()
        if arch and (entries := [e for e in entries if e]):  # None: no entry
            path = tmp_path / "flashinfer_decode" / f"{file_stem(arch if by_arch else name)}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"format": 2, "op": "flashinfer_decode", "entries": entries}))
        BUILT.clear()
        registry.reset_lookups()
    yield use
    registry.reset_lookups()

def shape(heads=(16, 4), head_dim=128) -> dict[str, int]:
    return {"num_qo_heads": heads[0], "num_kv_heads": heads[1], "head_dim": head_dim}

def kv(heads=(16, 4), head_dim=128, quant=None, **config) -> PagedKVConfig:
    cfg = PagedKVConfig(**{"num_layers": 1, "max_seq_len": 1024, "max_num_pages": 8, **shape(heads, head_dim)} | config)
    cfg.quant = quant and KVQuant.from_yaml({"format": quant}, 1, heads[1])  # an fp8 pool's `dtype` is what it reads
    return cfg

def entry(impl: str, heads=(16, 4), head_dim=128, dtype="bfloat16") -> dict:
    return {"dtype": dtype, "shape": shape(heads, head_dim), "rows": {"*": {"impl": impl}},
            "provenance": {"device": "a stand-in", "date": "2026-12-31", "harness": "end to end"}}

def select(config=None, device=GPU, dtype=BF16, **kwargs) -> DecodeKernelChoice:
    return select_decode_kernel(device, dtype, config or kv(), **kwargs)

def chose(manager) -> DecodeKernelChoice:  # the choice it decodes on, which the flags it builds wrappers by agree with
    choice, flags = manager._decode_choice, (getattr(manager, "_decode_fmha", False), manager._decode_tensor_cores)
    assert flags == (choice.use_fmha, choice.use_tensor_cores)
    return choice

def runs(arch, impl, heads) -> bool:  # whether a bf16 entry naming `impl` can run on `arch`, by the constants above
    return {"fmha": arch in BLACKWELL, TC: True, CUDA: heads[0] // heads[1] in CUDA_GROUPS[arch == MI300X]}[impl]

def expected(arch, impl, heads, cores, fmha) -> DecodeKernelChoice:
    """One of ``CASES`` (a table entry's kernel or None for no entry, the heads, a deployment's ``decode_tensor_cores``
    and ``decode_fmha``) by the constants above alone: an entry's kernel where it is read and `runs`, else the rule."""
    rocm, top = arch == MI300X, FMHA if fmha and arch in BLACKWELL else ON
    if impl in ON and (rocm or cores is None) and runs(arch, impl, heads):
        return ON[impl]
    return top[HEADS[heads][rocm] if rocm or cores is None else TC if cores else CUDA]  # ROCm ignores the deployment's

def attention(config=None, cross=False, backend="flashinfer", info=None, **yaml):  # as the engine builds and binds it
    split = CombinedSplit(combined_walk="mixed", prefill_walks=("prefill",))
    spec = AttentionSpec(resource_key="attn", nodes={"n"}, config=AttentionConfig(kv_cache="kv", splits=(split,)))
    if cross:
        spec = CrossAttentionSpec(resource_key="attn", nodes={"n"}, config=CrossAttentionConfig(kv_cache="kv"))
    spec.apply_yaml_overrides(backend=backend, **yaml)
    pool = KVSpec(resource_key="kv", nodes={"n"}, config=config or kv())
    info = EngineResourceInfo(**{"device": GPU, "compute_dtype": BF16, "dependencies": {"kv": pool}, **(info or {})})
    manager = (attn.cross.CrossAttentionManager if cross else attn.base.AttentionManager).build(spec, info)
    if type(manager) is FlashInferManager and info.joint_comm_group is None:  # else its pool is placed, and binds it
        manager.bind_dependencies({"kv": mock.Mock(placement=None)})
    return manager

def test_the_op_is_a_table_op_the_cli_lists_and_a_choice_says_what_its_manager_builds():
    op, names = get_op("flashinfer_decode"), ("num_qo_heads", "num_kv_heads", "head_dim")
    assert op is FLASHINFER_DECODE and op in load_all(ignore_import_errors=True) and "flashinfer_decode" in op_names()
    assert registry._OP_MODULES["flashinfer_decode"] == attn.kernels.__name__
    assert (attn.kernels.FLASHINFER_CUDA_DECODE_GROUPS, attn.aiter.FLASHINFER_ROCM_DECODE_GROUPS) == CUDA_GROUPS
    assert (op.shape, op.bucket, op.schema, [impl.name for impl in op.impls]) == (names, None, None, IMPLS)
    assert op.shape_key(shape()) == (("head_dim", 128), ("num_kv_heads", 4), ("num_qo_heads", 16))
    assert [op.sweep_command(dtype, shape()) for dtype in (BF16, FP16)] == [None, None]
    assert not (TABLE_DIR / "flashinfer_decode").exists(), "the GPU and the geometry pick: no sweep, no shipped table"
    cli = [sys.executable, "-m", "mstar.kernels", "--json"]
    rows = json.loads(subprocess.run(cli, cwd=TABLE_DIR.parents[2], capture_output=True, check=True).stdout)
    (row,) = [row for row in rows if row["name"] == "flashinfer_decode"]
    assert (row["shape"], row["bucket"], row["schema"]) == ([*names], None, None)
    assert row["impls"] == row["table_impls"] == IMPLS
    choices = [FMHA[TC], FMHA[CUDA], ON[TC], ON[CUDA]]
    assert [(c.use_fmha, c.use_tensor_cores) for c in choices] == [*itertools.product([True, False], repeat=2)]
    assert [DecodeKernelChoice.from_tensor_cores(flag) for flag in (True, False)] == [ON[TC], ON[CUDA]]
    for pair in ((TC, CUDA), ("fmha", "fmha"), ("fmha", "cudnn")):
        with pytest.raises(ValueError, match="fmha or the paged kernel"):
            DecodeKernelChoice(*pair)
    assert [c.without_fmha() for c in choices] == [c.for_placement(16, 16) for c in choices] == [ON[TC], ON[CUDA]] * 2
    assert [c.for_placement(32, 16) for c in choices] == [ON[TC]] * 4, "TP placement attends every partner's heads"

@pytest.mark.parametrize("arch, dtype, heads, device, refused", [
    ("sm_80", BF16, (16, 4), GPU, {"fmha"}), (H200, BF16, (16, 4), GPU, {"fmha"}),
    ("sm_120", BF16, (16, 4), GPU, {"fmha"}), ("sm_100", BF16, (16, 4), GPU, set()), (B300, BF16, (12, 2), GPU, set()),
    (B300, FP16, (16, 4), GPU, {"fmha"}), (B300, FP32, (16, 4), GPU, {*IMPLS}), (MI300X, FP32, (16, 4), GPU, {*IMPLS}),
    (B300, BF16, (28, 4), GPU, {CUDA}), (H200, BF16, (40, 8), GPU, {"fmha", CUDA}),  # no CUDA-core kernel: groups 7, 5
    ("sm_89", BF16, (32, 2), GPU, {"fmha"}), (MI300X, BF16, (32, 2), GPU, {"fmha", CUDA}),  # one for 16 on NVIDIA alone
    (MI300X, BF16, (16, 4), GPU, {"fmha"}), (MI300X, BF16, (12, 2), GPU, {"fmha", CUDA}),  # nor AMD's build for 6
    (None, FP32, (16, 4), CPU, {"fmha"}), (H200, FP32, (28, 4), CPU, {"fmha"})])  # a CPU stand-in: fmha alone
def test_what_each_kernel_cant_run(on, arch, dtype, heads, device, refused):
    on(arch)
    assert set(FLASHINFER_DECODE.unavailable(FLASHINFER_DECODE.target(dtype, shape(heads), device))) == refused

@pytest.mark.parametrize("arch", [*GPUS, None])
def test_without_a_table_the_gpu_and_the_group_pick_as_the_managers_did_before_the_op(on, arch):
    """Captured rows decode on fmha where it reads the pages on Blackwell; the group or a deployment picks the rest."""
    on(arch)
    devices = [GPU] if arch else [CPU, torch.device("cuda")]  # a host without a GPU builds managers over ``cuda`` too
    rocm, applies = arch == MI300X, attn.kernels.fmha_decode_applies
    assert applies(GPU) is (arch in BLACKWELL) and not applies(CPU) and attn.wrappers.fmha_decode_applies is applies
    backends = [attn.base.flashinfer_platform_backend(name) for name in ("auto", "fa2", "fa3", "aiter")]
    assert backends == ["fa2" if rocm else "auto", "fa2", "fa3", "aiter"], "auto is fa2 on ROCm alone"
    for case in itertools.product(HEADS, devices, [BF16, FP16], [None, BF16, FP16], [64, 128, 192], [None, 8],
            [KVLayout.NHD, KVLayout.INTERLEAVED], [None, "fp8_e4m3fn"], [True, False], [None, True, False]):
        heads, device, dtype, pages, page_size, window, layout, quant, decode_fmha, tensor_cores = case
        config, group = kv(heads, quant=quant, layout=layout, dtype=pages, page_size=page_size), heads[0] // heads[1]
        # the group's paged kernel as `flashinfer_kwargs` worked it out before the op, and fmha as `FlashInferManager`
        assert HEADS[heads] == (TC if group > 2 else CUDA, CUDA if group in CUDA_GROUPS[1] else TC)
        fmha = (decode_fmha and dtype == (pages or dtype) == BF16 and config.quant is None and window is None
                and page_size.bit_count() == 1 and config.layout is KVLayout.NHD)
        picked = select(config, device, dtype, page_dtype=pages or dtype, page_size=page_size, sliding_window=window,
                        decode_fmha=decode_fmha, decode_tensor_cores=tensor_cores)
        assert picked == expected(arch, None, heads, tensor_cores, fmha), case
    top, paged = FMHA if arch in BLACKWELL else ON, HEADS[16, 4][rocm]
    for page_size in (16, 64, 128, 256):  # fmha reads a page of a power of two: the pool's, or the one the caller names
        assert select(kv(page_size=page_size)) == select(page_size=page_size) == top[paged]
    assert select(kv(dtype=FP16), page_dtype=BF16) == select(kv(dtype=BF16)) == top[paged]  # the pages' dtype is the
    assert select(kv(dtype=BF16), page_dtype=FP16) == ON[paged]  # caller's, then the pool's, then the attention's
    for named_by_a_table in (False, True):
        for (heads, picks), (gate, (config, kwargs)) in itertools.product(HEADS.items(), FMHA_GATES.items()):
            assert select(kv(heads, **config), **kwargs) == ON[picks[rocm]], (gate, heads, named_by_a_table)
        # an entry naming fmha for each dtype a gate plans in changes nothing: it leaves the paged kernel to the group
        on(arch, *(entry("fmha", heads, dtype=dtype) for heads in HEADS for dtype in ("bfloat16", "float16")))
        for device in devices:
            assert [select(kv(heads), device) for heads in HEADS] == [top[picks[rocm]] for picks in HEADS.values()]

@pytest.mark.parametrize("arch, by_arch", [(arch, by_arch) for arch in GPUS for by_arch in (False, True)])
def test_a_table_entry_picks_after_the_deployment_and_only_a_kernel_that_runs_here(on, caplog, arch, by_arch):
    """A deployment naming its paged kernel reads no table (``configs/cosmos3_edge.yaml``); ROCm ignores the name."""
    caplog.set_level(logging.INFO)
    for case in CASES:
        (impl, heads, cores, fmha), reads = case, arch == MI300X or case[2] is None
        on(arch, impl and entry(impl, heads), by_arch=by_arch)
        caplog.clear()
        assert select(kv(heads), decode_tensor_cores=cores, decode_fmha=fmha) == expected(arch, *case), case
        assert reads or not caplog.records, ("an entry that doesn't apply isn't logged as if it did", case)
        warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        due = "built for Blackwell" if impl == "fmha" else f"not {heads[0] // heads[1]}"
        refused = bool(reads and impl and not runs(arch, impl, heads))
        assert [f"names {impl}, which can't run here" in w and due in w for w in warns] == [True] * refused, case

@pytest.mark.parametrize("arch, impl, heads, kept, why", [
    (H200, "fmha", (16, 4), ON[TC], "built for Blackwell"), (MI300X, "fmha", (16, 4), ON[CUDA], "built for Blackwell"),
    ("sm_120", "fmha", (16, 8), ON[CUDA], "built for Blackwell"), (MI300X, CUDA, (12, 2), ON[TC], "not 6"),
    (H200, CUDA, (28, 4), ON[TC], "not 7"), (B300, CUDA, (28, 4), FMHA[TC], "not 7")])  # NVIDIA's has none for 7
def test_an_entry_naming_a_kernel_that_cant_run_is_ignored_with_a_warning(on, caplog, arch, impl, heads, kept, why):
    on(arch, entry(impl, heads))
    assert select(kv(heads)) == kept
    (warning,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert f"names {impl}, which can't run here" in warning and why in warning

@pytest.mark.parametrize("arch", GPUS)
def test_every_manager_decodes_on_the_choice_and_builds_its_wrappers_by_it(on, arch):
    backend, kwargs, fi = "fa2" if arch == MI300X else "auto", attn.base.flashinfer_kwargs, attn.flashinfer
    for case in CASES:
        (impl, heads, cores, fmha), picked = case, expected(arch, *case)
        on(arch, impl and entry(impl, heads))
        # the engine's builds (cross-attention never takes fmha), whose platform arguments read a table for a device
        manager = attention(kv(heads), decode_tensor_cores=cores, decode_fmha=fmha)
        cross, tc = attention(kv(heads), cross=True, decode_tensor_cores=cores), picked.use_tensor_cores
        assert (chose(manager), chose(cross)) == (picked, ON[picked.paged]), case
        untabled = dict(backend=backend, decode_tensor_cores=expected(arch, None, *case[1:]).use_tensor_cores)
        assert (manager._wrapper_kv_kwargs["backend"], kwargs(kv(heads), "auto", cores)) == (backend, untabled), case
        named = kwargs(kv(heads), "fa2", cores, device=GPU, dtype=BF16)  # a backend a deployment names is kept
        assert named == dict(backend="fa2", decode_tensor_cores=tc), case
        # a manager a caller builds decodes as its flag names, on ROCm too (tensor cores by default), or None as the op
        own = [chose(cls(*args, GPU, BF16, kv(heads), **flag)) for cls, args in OWN for flag in FLAGS]
        assert own == [ON[TC], ON[TC], ON[CUDA], expected(arch, impl, heads, None, False)] * 2, case
        # the eager wrapper, the captured one, a split walk's and a placed pool's, then cross-attention's two
        built = [manager._eager_wrapper("main", True, 0), manager._cg_wrapper(DECODE, "main", 4, False),
                 manager._cg_wrapper(MIXED, "main", 4, False), manager.paged_kernel(None, True, {}, None),
                 cross._wrapper_for("text", None, 4, 0, True)[1], cross._wrapper_for("text", DECODE, 4, 0, True)[1]]
        half = built[2].kwargs["decode_wrapper"]  # a split walk's decode half: an fmha wrapper of its own, or None
        assert BUILT == [*built[:2], *[half] * picked.use_fmha, *built[2:]] and (half is None) != picked.use_fmha, case
        # each one's class, the geometry an fmha one's kernel was asked for, and the cores a paged one decodes on
        p, f = (fi.FlashInferDecodeWrapper, [], tc), (fi.FmhaDecodeWrapper, [(128, heads[0])], None)
        kinds = [p, *([f, f] if picked.use_fmha else [p]), (fi.FlashInferMixedWrapper, [], tc), p, p, p]
        assert [(type(w), w.asked, w.kwargs.get("use_tensor_cores")) for w in BUILT] == kinds, case

@pytest.mark.parametrize("arch", GPUS)
def test_binding_a_placed_pool_moves_the_choice_off_fmha_and_logs_why(on, caplog, arch):
    caplog.set_level(logging.INFO)
    for case in itertools.product(CASES, [False, True]):  # SP placement keeps a rank's heads; TP attends each partner's
        ((impl, heads, cores, fmha), tp), picked = case, expected(arch, *case[0])
        on(arch, impl and entry(impl, heads))
        manager = attention(kv(heads), decode_tensor_cores=cores, decode_fmha=fmha)
        caplog.clear()
        manager._bind_placement({"num_qo_heads": heads[0] * (1 + tp), "page_size": 128})
        placed, moved = ON[TC if tp else picked.paged], tp and not picked.use_tensor_cores
        assert [phrase in caplog.text for phrase in PLACED] == [picked.use_fmha or moved, picked.use_fmha, moved], case
        wrapper = manager.paged_kernel(None, True, {}, None)
        assert (chose(manager), wrapper.kwargs["use_tensor_cores"]) == (placed, placed.use_tensor_cores), case
        assert BUILT == [wrapper] and type(wrapper) is attn.flashinfer.FlashInferDecodeWrapper, case

def test_a_table_is_read_for_its_gpu_dtype_and_geometry_alone_and_a_miss_is_logged_once(on, caplog, tmp_path):
    on(H200)
    with caplog.at_level(logging.INFO, logger=registry.logger.name):
        assert [select() for _ in range(3)] == [ON[TC]] * 3
    (miss,) = [r.getMessage() for r in caplog.records if "flashinfer_decode" in r.getMessage()]
    assert "no flashinfer_decode bfloat16 num_qo_heads=16,num_kv_heads=4,head_dim=128 entry" in miss
    assert "measure an entry end to end" in miss and "benchmark.kernels.sweep" not in miss
    on(H200, {**entry(TC), "rows": {"8": {"impl": CUDA}, "*": {"impl": TC}}})  # rows keyed by a count
    with pytest.raises(ValueError, match="no bucket"):
        select()
    on(B300, entry(CUDA), by_arch=True)
    assert [select(), select(kv((16, 8))), select(kv((24, 4))), select(kv(head_dim=64))] == [
        ON[CUDA], FMHA[CUDA], FMHA[TC], FMHA[TC]], "another group gets the rule's CUDA-core kernel"
    assert select(dtype=FP16) == select(device=CPU) == ON[TC], "and a table is read for a GPU alone"
    on(B300, entry(TC), beside=True)
    assert {p.name for p in (tmp_path / "flashinfer_decode").iterdir()} == {"sm_103.json", "NVIDIA_B300_SXM6_AC.json"}
    assert select() == ON[TC], "the GPU's table comes before its architecture's"

def test_a_manager_reads_the_pages_of_its_own_layers_and_moves_off_fmha_with_its_pool(on, monkeypatch):
    on(MI300X)
    for heads, paged in (((16, 8), CUDA), ((12, 2), TC)):  # AITER's non-causal fallback decodes as the group picks
        fallback = (aiter := attention(kv(heads), backend="aiter", info={"device": CPU}))._noncausal_fallback()
        assert (type(aiter), type(fallback)) == (AiterPagedAttentionManager, FlashInferManager)
        assert (fallback._wrapper_kv_kwargs["backend"], chose(fallback)) == ("fa2", ON[paged])
    monkeypatch.setattr(attn.aiter, "flashinfer_rocm_unavailable_reason", lambda: "ImportError: no flashinfer.rocm")
    with pytest.raises(RuntimeError, match="needs AMD's FlashInfer build.*'aiter' or 'auto'"):
        attn.base.flashinfer_platform_backend("auto")
    on(B300)
    for page_size, sliding, pages, full in ((128, (3,), [128, 384], FMHA[TC]), (192, (1, 2, 3), [192, 64], ON[TC])):
        config = kv(num_layers=4, max_seq_len=4096, max_num_pages=64, page_size=page_size)
        config.keep_window(256, sliding)
        assert [group.page_size for group in config.groups] == pages  # fmha reads the full layers', or neither group's
        assert chose(FlashInferManager("kv", GPU, BF16, config, decode_fmha=True, layers=(0,))) == full
        window = FlashInferManager("kv", GPU, BF16, config, decode_fmha=True, layers=sliding, sliding_window=256)
        assert chose(window) == ON[TC], "a window keeps the paged kernel"
    manager = attention(kv((16, 8)), flashinfer_backend="fa2")
    before, fi = chose(manager), attn.flashinfer  # a deployment's backend leaves the choice alone
    fi.FmhaDecodeWrapper.kernel = False
    captured = [manager._cg_wrapper(DECODE, label, 4, False) for label in ("main", "other")]
    assert (before, BUILT[1:], chose(manager)) == (FMHA[CUDA], captured, ON[CUDA])
    asked = [(fi.FmhaDecodeWrapper, [(128, 16)]), (fi.FlashInferDecodeWrapper, []), (fi.FlashInferDecodeWrapper, [])]
    assert [(type(w), w.asked) for w in BUILT] == asked, "a missing fmha kernel isn't asked for again"
    monkeypatch.setattr(attn.base, "eager_bytes", lambda *args, **kwargs: 0)
    ranks, one = CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1]), CommGroup.trivial()
    for over_sp, heads, paged in ((True, (2, 1), CUDA), (False, (4, 1), TC)):  # the engine's build over a placed pool
        joint = JointGroups(tp_group=one if over_sp else ranks, sp_group=ranks if over_sp else one, instance=ranks)
        config = kv(heads, 64, max_seq_len=64, max_num_pages=16, page_size=4, context_parallel=True)
        manager = attention(config, backend=None, info={"joint_comm_group": joint, "replicated_over_sp": over_sp})
        assert chose(manager) == FMHA[CUDA]
        manager.bind_dependencies({"kv": mock.Mock(placement=config.place(joint, "kv"))})
        assert chose(manager) == ON[paged]
    assert chose(FlashInferManager("kv", GPU, BF16, kv(), decode_fmha=True)) == FMHA[TC]
    monkeypatch.setattr(PagedKVConfig, "select_draft_layout", lambda c, *_: setattr(c, "layout", KVLayout.INTERLEAVED))
    assert chose(FlashInferManager("kv", GPU, BF16, kv(), decode_fmha=True)) == ON[TC], "fmha reads no interleaved page"
