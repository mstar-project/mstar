"""Which GDN kernels a linear-attention resource runs, decided once at build.

``AUTO`` (the default) resolves through ``current_platform``: FlashInfer's
kernels everywhere they ran before ``AUTO`` existed, AITER's on AMD GPUs. A
backend named in a spec or a deployment's YAML is built as named, and fails at
build where it cannot run. AITER's captured prefill runs the chunked kernel on
a schedule the bucket bounds, or a sequential one whose cost grows with the
row; the resource refuses prefill buckets past the bound of the kernel that
serves them (the graph runner then runs them eagerly; see
test_resource_graph_capability.py).

Everything here runs on the CPU: ``current_platform`` is pointed at a chosen
``Platform``, builds touch no device, and no kernel launches.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from mstar import platforms
from mstar.engine.accelerator_graph_config import BatchedAcceleratorGraphConfig, PackedAcceleratorGraphConfig
from mstar.engine.resources import BucketKey, apply_yaml_overrides
from mstar.engine.resources.base import CGSlotSpec, EngineResourceInfo
from mstar.engine.resources.linear_attn import (
    LinearAttnBackend,
    LinearAttnConfig,
    LinearAttnManager,
    LinearAttnSpec,
    LinearAttnVariant,
    gdn_kernels_aiter,
)
from mstar.engine.resources.linear_attn.base import resolve_linear_attn_backend
from mstar.engine.resources.linear_attn.config import LinearAttnStep
from mstar.engine.resources.linear_attn.gdn import GDNManager
from mstar.engine.resources.linear_attn.gdn_kernels import (
    FlashInferDecode,
    FlashInferGDNKernels,
    FlashInferPrefill,
    snapshot_refusal,
)
from mstar.engine.resources.linear_attn.gdn_kernels_aiter import (
    DEFAULT_MAX_CAPTURED_PREFILL_TOKENS,
    AiterCapturedChunkedPrefill,
    AiterChunkedPrefill,
    AiterGDNKernels,
    AiterSequentialDecode,
    AiterSequentialPrefill,
    FlyDSLDecode,
)
from mstar.engine.resources.linear_attn.mamba2 import Mamba2Manager
from mstar.engine.resources.linear_attn.wrappers import GDNMixedWrapper
from mstar.engine.resources.recurrent import (
    DeltaNetGeometry,
    Mamba2Geometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
)
from mstar.engine.resources.sequence_shard import SeqShardSpec, sequence_parallel_refusals
from mstar.engine.resources.spec import CombinedSplit, resolve_spec_dependencies
from mstar.engine.resources.step import SlotLease
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform, XpuPlatform
from mstar.utils import aiter as aiter_utils
from mstar.utils.aiter import UnknownAiterReleaseError

CPU = torch.device("cpu")
POOL, BACKEND = "gdn_state", "linear_attn"
QWEN35 = DeltaNetGeometry(num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)


class _Mi300x(RocmPlatform):
    """An AMD GPU whose architecture is known without a device call."""

    def arch(self, device=None) -> str:
        return "gfx942"


@pytest.fixture
def on_platform(monkeypatch):
    """Make ``current_platform`` resolve to the given instance."""

    def use(platform):
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
        return platform

    return use


# the release the captured chunked prefill was checked on, as its wheel's aiter/_version.py records it
AITER_WHEEL_RECORDS = "0.1.25+rocm7.2.manylinux_2_28"


@pytest.fixture
def aiter_installed(monkeypatch):
    """The AITER strategy probes for its packages at build; pretend both exist, AITER as the release the captured
    chunked prefill was checked on, whose own check lets FlyDSL's prepare serve and whose prepare module holds the
    v size that check stops at."""
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: True)
    monkeypatch.setattr(aiter_utils, "_import", lambda name: None)
    monkeypatch.setattr(aiter_utils, "_installed_dist", lambda: None)
    monkeypatch.setattr(aiter_utils, "_recorded_version", lambda: AITER_WHEEL_RECORDS)
    monkeypatch.setattr(gdn_kernels_aiter, "_flydsl_prepares", lambda device: True)
    prepare = ModuleType("aiter.ops.flydsl.linear_attention_prefill_kernels")
    prepare._MAX_FLAT_ELEMS = 2**31  # 0.1.25's
    monkeypatch.setitem(sys.modules, prepare.__name__, prepare)


def pool_spec(
    geometry=QWEN35, state_dtype=torch.float32, disable_sink=False, max_slots=8,
) -> RecurrentStateSpec:
    return RecurrentStateSpec(
        POOL, {"llm"},
        RecurrentStateConfig(
            num_layers=2, blocks=geometry.to_blocks(state_dtype=state_dtype),
            max_slots=max_slots, disable_sink_slot=disable_sink,
        ),
    )


def build(device=CPU, pool=None, compute_dtype=torch.bfloat16, max_rows_in_combined=None, **config):
    pool = pool or pool_spec()
    config.setdefault("variant", LinearAttnVariant.GDN)
    return LinearAttnManager.build(
        LinearAttnSpec(BACKEND, {"llm"}, LinearAttnConfig(recurrent_state=POOL, **config)),
        EngineResourceInfo(
            device=device, dependencies={POOL: pool}, compute_dtype=compute_dtype,
            max_rows_in_combined=max_rows_in_combined or {},
        ),
    )


def lease(walk: str, bs: int, num_tokens: int) -> SlotLease:
    return SlotLease(slot=0, bucket=BucketKey(graph_walk=walk, bs=bs, num_tokens=num_tokens))


def packed(bs: int, num_tokens: int, walk: str = "prefill_text", config_idx: int | None = None) -> CGSlotSpec:
    """A packed prefill bucket, whose one row may hold every token."""
    config = PackedAcceleratorGraphConfig(
        capture_graph_walk=walk, capture_token_lengths=[num_tokens],
        make_node_input=None,
    )
    return CGSlotSpec(BucketKey(graph_walk=walk, bs=bs, num_tokens=num_tokens), 0, config, config_idx)


def batched(bs: int, tokens_per_row: int = 1) -> CGSlotSpec:
    """A batched bucket: decode at one token a row."""
    config = BatchedAcceleratorGraphConfig(
        capture_graph_walk="decode",
        single_request_inputs=SimpleNamespace(input_seq_len=tokens_per_row),
    )
    return CGSlotSpec(
        BucketKey(graph_walk="decode", bs=bs, num_tokens=bs * tokens_per_row), 0, config,
    )


def captures(manager, spec: CGSlotSpec) -> bool:
    """What the graph runners ask the manager of one bucket; its answer reads the bucket, not the step."""
    return manager.can_capture_step(LinearAttnStep(), spec)


# --- resolution ----------------------------------------------------------------


def test_the_default_backend_is_auto():
    assert LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN).backend \
        is LinearAttnBackend.AUTO


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        (CudaPlatform(), LinearAttnBackend.FLASHINFER),
        (CpuPlatform(), LinearAttnBackend.FLASHINFER),
        (XpuPlatform(), LinearAttnBackend.FLASHINFER),
        (RocmPlatform(), LinearAttnBackend.AITER),
    ],
    ids=repr,
)
def test_auto_resolves_to_the_platforms_kernels(on_platform, platform, expected):
    on_platform(platform)
    assert resolve_linear_attn_backend(LinearAttnBackend.AUTO, torch.device("cuda")) is expected


@pytest.mark.parametrize("hip", [None, "6.4"])
def test_a_spec_resolves_auto_from_the_torch_build_not_the_gpus_it_sees(on_platform, monkeypatch, hip):
    """The conductor and data worker answer `restore_refusal` too, on a node that may see no GPU,
    and must agree with the engines."""
    on_platform(CpuPlatform())
    monkeypatch.setattr(torch.version, "hip", hip)
    expected = LinearAttnBackend.FLASHINFER if hip is None else LinearAttnBackend.AITER
    assert resolve_linear_attn_backend(LinearAttnBackend.AUTO) is expected
    assert (snapshot_refusal(LinearAttnBackend.AUTO) is None) is (hip is None)


@pytest.mark.parametrize(
    "platform", [CudaPlatform(), CpuPlatform(), XpuPlatform(), RocmPlatform()], ids=repr,
)
def test_auto_on_the_cpu_device_is_what_it_was(on_platform, platform):
    """A resource built on the CPU device (dummy mode, CPU tests) runs no
    kernel, so it resolves as it did before AUTO, on any machine."""
    on_platform(platform)
    assert resolve_linear_attn_backend(LinearAttnBackend.AUTO, CPU) is LinearAttnBackend.FLASHINFER


@pytest.mark.parametrize("platform", [CudaPlatform(), RocmPlatform()], ids=repr)
@pytest.mark.parametrize("backend", [LinearAttnBackend.FLASHINFER, LinearAttnBackend.AITER])
def test_an_explicit_backend_is_kept(on_platform, platform, backend):
    on_platform(platform)
    assert resolve_linear_attn_backend(backend, CPU) is backend


# --- builds --------------------------------------------------------------------


@pytest.mark.parametrize("platform", [CudaPlatform(), CpuPlatform()], ids=repr)
def test_auto_builds_flashinfer_where_it_did_before(on_platform, platform):
    on_platform(platform)
    manager = build()
    assert type(manager) is GDNManager
    assert type(manager._kernels) is FlashInferGDNKernels
    prefill = manager._get_wrapper("main", is_decode=False)
    decode = manager._get_wrapper("main", is_decode=True)
    assert type(prefill._kernel) is FlashInferPrefill
    assert type(decode._kernel) is FlashInferDecode


def test_auto_builds_aiter_on_an_amd_gpu(on_platform, aiter_installed):
    on_platform(_Mi300x())
    manager = build(device=torch.device("cuda"))
    kernels = manager._kernels
    assert type(kernels) is AiterGDNKernels
    assert type(manager._get_wrapper("main", is_decode=False)._kernel) is AiterChunkedPrefill
    assert type(manager._get_wrapper("main", is_decode=True)._kernel) is FlyDSLDecode
    captured = manager._get_wrapper("main", is_decode=False, lease=lease("prefill_text", 4, 256))
    assert type(captured._kernel) is AiterCapturedChunkedPrefill


def test_flashinfer_named_on_an_amd_gpu_fails_at_build(on_platform):
    on_platform(_Mi300x())
    with pytest.raises(ValueError, match="CUTLASS kernels for NVIDIA GPUs"):
        build(device=torch.device("cuda"), backend=LinearAttnBackend.FLASHINFER)


def test_the_flashinfer_prefill_state_dtype_follows_the_nvidia_arch(on_platform, monkeypatch):
    """SM100 reads a bf16 pool as is; SM90 round-trips it through fp32."""
    on_platform(CudaPlatform())
    monkeypatch.setattr(FlashInferGDNKernels, "_check_state_dtype", staticmethod(lambda *a: None))
    for capability, expected in (((9, 0), torch.float32), ((10, 0), torch.bfloat16)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        kernels = build(
            device=torch.device("cuda"), pool=pool_spec(state_dtype=torch.bfloat16),
        )._kernels
        assert kernels.prefill_dtype is expected


def test_the_flashinfer_state_dtype_table_ignores_an_amd_capability(on_platform, monkeypatch):
    """An MI300X reports capability (9, 4); the table must not read it as SM90,
    and on a CPU device it never asks at all."""
    on_platform(CpuPlatform())
    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: calls.append(1))
    assert build()._kernels.prefill_dtype is torch.float32
    assert calls == []


def test_aiter_needs_the_sink_slot(on_platform, aiter_installed):
    on_platform(_Mi300x())
    with pytest.raises(ValueError, match="need the pool's sink slot"):
        build(device=torch.device("cuda"), pool=pool_spec(disable_sink=True))


def test_aiter_refuses_a_state_dtype_its_kernels_do_not_keep(on_platform, aiter_installed):
    on_platform(_Mi300x())
    with pytest.raises(NotImplementedError, match="fp32 or bf16"):
        build(device=torch.device("cuda"), pool=pool_spec(state_dtype=torch.float16))
    bf16 = build(device=torch.device("cuda"), pool=pool_spec(state_dtype=torch.bfloat16))
    assert bf16._kernels.state_dtype is torch.bfloat16


def test_aiter_without_aiter_fails_at_build(on_platform, monkeypatch):
    on_platform(_Mi300x())
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: name != "aiter")
    with pytest.raises(ImportError, match="needs AMD's aiter package"):
        build(device=torch.device("cuda"))


def test_aiter_without_flydsl_fails_at_build(on_platform, monkeypatch):
    """The eager prefill asks AITER for FlyDSL's prepare, which imports flydsl
    in any AITER build (and a default amd-aiter build requires it), so without
    it the backend says so at load rather than on its first kernel."""
    on_platform(_Mi300x())
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: name != "flydsl")
    monkeypatch.setattr(aiter_utils, "_import", lambda name: None)
    with pytest.raises(ImportError, match="the 'aiter' linear attention backend .* needs FlyDSL"):
        build(device=torch.device("cuda"))


def test_aiter_with_broken_flydsl_import_fails_at_build(on_platform, monkeypatch):
    """A present flydsl package whose extension fails to load fails at build with the cause attached."""
    on_platform(_Mi300x())
    monkeypatch.setattr(aiter_utils, "_installed", lambda name: True)
    cause = OSError("libflydsl.so: cannot open shared object file")

    def fake_import(name):
        if name == "flydsl":
            raise cause

    monkeypatch.setattr(aiter_utils, "_import", fake_import)
    with pytest.raises(ImportError, match="needs FlyDSL .* failed to import") as exc_info:
        build(device=torch.device("cuda"))
    assert exc_info.value.__cause__ is cause


@pytest.mark.parametrize("version", ["0.1.23", "0.1.23+rocm7.2", "0.1.24.dev1"])
def test_aiter_older_than_minimum_release_fails_at_build(on_platform, aiter_installed, monkeypatch, version):
    """AITER releases older than 0.1.24 lack the GDN eager prefill metadata/in-place APIs; refuse them at build."""
    on_platform(_Mi300x())
    monkeypatch.setattr(aiter_utils, "_recorded_version", lambda: version)
    with pytest.raises(RuntimeError, match="requires AITER >= 0.1.24"):
        build(device=torch.device("cuda"))


# --- decode kernel choice --------------------------------------------------------


def test_flydsl_decode_is_refused_off_its_fixed_scale(on_platform, aiter_installed):
    """FlyDSL's decode bakes in 1/sqrt(K); any other scale takes the
    sequential kernel, decided at build rather than on the first call."""
    on_platform(_Mi300x())
    cuda = torch.device("cuda")
    assert build(device=cuda, sm_scale=128 ** -0.5)._kernels.flydsl_decode
    manager = build(device=cuda, sm_scale=0.1)
    assert not manager._kernels.flydsl_decode
    assert type(manager._get_wrapper("main", is_decode=True)._kernel) is AiterSequentialDecode


def test_flydsl_decode_needs_its_architectures(on_platform, aiter_installed):
    cuda = torch.device("cuda")
    on_platform(_Mi300x())
    assert build(device=cuda)._kernels.flydsl_decode

    class _Mi210(RocmPlatform):
        def arch(self, device=None):
            return "gfx90a"

    on_platform(_Mi210())
    assert not build(device=cuda)._kernels.flydsl_decode


# --- captured prefill bound ------------------------------------------------------


def test_aiter_refuses_prefill_buckets_past_its_bound(on_platform, aiter_installed, caplog):
    on_platform(_Mi300x())
    bound = 512
    manager = build(device=torch.device("cuda"), max_captured_prefill_tokens=bound)
    assert captures(manager, packed(16, bound))
    assert not captures(manager, packed(1, 2 * bound))
    assert "past the captured bound of 512 (linear_attn.max_captured_prefill_tokens)" in (
        manager._kernels.uncapturable_prefill(2 * bound, 1, None)
    )
    # a batched bucket's row holds only its share of the tokens
    assert captures(manager, batched(16, tokens_per_row=bound // 16))
    # decode is never refused, however wide its bucket
    assert captures(manager, batched(4 * bound))
    # asked about a step alone, with no bucket, it refuses nothing
    assert manager.can_capture_step(LinearAttnStep())
    # a refused bucket warms up on the eager kernel it runs on when serving, a captured one on the bucket's
    big, small = packed(1, 2 * bound), packed(8, bound)
    with caplog.at_level("INFO", logger="mstar.engine.resources.linear_attn.gdn"):
        manager.build_accelerator_graph_buffers([big, small], max_bs=8, max_seq_len=2 * bound)
    # the runner names the refused buckets; the reason, with the setting that moves the bound, is logged here once
    reasons = [r.getMessage() for r in caplog.records if r.name == "mstar.engine.resources.linear_attn.gdn"]
    assert len(reasons) == 1 and "runs 1 capture buckets eagerly" in reasons[0], reasons
    assert "max_captured_prefill_tokens" in reasons[0]
    assert type(manager._get_wrapper("main", False, lease=SlotLease(0, big.bucket))._kernel) is AiterChunkedPrefill
    small_kernel = manager._get_wrapper("main", False, lease=SlotLease(0, small.bucket))._kernel
    assert type(small_kernel) is AiterCapturedChunkedPrefill


def test_the_default_bound_follows_the_kernel_that_serves_the_bucket(on_platform, aiter_installed):
    """Unset, the bound is the kernel's. Where the chunked kernel serves a
    bucket, whose cost has no slope in the row's length, it is the longest
    bucket a step of a mixed step's walks replays (the next test), and with
    none known 512. Where the sequential one does, 512. A deployment's bound
    holds for both."""
    on_platform(_Mi300x())
    cuda = torch.device("cuda")
    seq = DEFAULT_MAX_CAPTURED_PREFILL_TOKENS
    assert seq == 512
    # the chunked kernel: bf16 on an 8-slot pool, so buckets of up to 8 rows; with no split walk known, 512
    chunked = build(device=cuda)
    assert chunked._kernels.chunked_capture
    assert captures(chunked, packed(8, seq)) and not captures(chunked, packed(1, seq + 1))
    assert "past the chunked kernel's captured bound of 512, which no mixed step's bucket raises" in (
        chunked._kernels.uncapturable_prefill(seq + 1, 8, None)
    )
    # a split walk's buckets set it (the next test), for the chunked kernel only: a bucket of more rows than the
    # pool's state takes the sequential kernel, and its bound
    assert chunked._kernels.uncapturable_prefill(2048, 8, 2048) is None
    assert "past the chunked kernel's captured bound of 2048" in chunked._kernels.uncapturable_prefill(2049, 8, 2048)
    assert captures(chunked, packed(16, seq)) and not captures(chunked, packed(16, seq + 1))
    assert "past the sequential kernel's captured bound of 512" in (
        chunked._kernels.uncapturable_prefill(seq + 1, 16, 2048)
    )

    # A mixed step's prefill half plans its prompt rows and the decode run. The refusal reads the kernel
    # the bucket's wrapper builds: an 8-row bucket is 9 rows, past an 8-slot pool and within a 16-slot one,
    # and with the walk's prompt rows capped at 4 a 16-row bucket is 5.
    def split_kernel(manager, bs):
        wrapper = manager._get_wrapper("main", False, lease=lease("mixed", bs, 2048), split=MIXED)
        return type(wrapper._prefill._kernel)

    for manager, bs, chunked_kernel in [
        (build(device=cuda, splits=(MIXED,)), 8, False),
        (build(device=cuda, pool=pool_spec(max_slots=16), splits=(MIXED,)), 8, True),
        (build(device=cuda, splits=(MIXED,), max_rows_in_combined={"prefill_text": 4}), 16, True),
    ]:
        manager.note_capture_buckets([packed(bs, 2048, walk="mixed")], lambda spec: 2048)
        assert captures(manager, packed(bs, 2048, walk="mixed")) is chunked_kernel
        assert split_kernel(manager, bs) is (AiterCapturedChunkedPrefill if chunked_kernel else AiterSequentialPrefill)
    # where the chunked stages don't serve (fp16), every bucket takes the sequential kernel's bound
    sequential = build(device=cuda, compute_dtype=torch.float16)
    assert not sequential._kernels.chunked_capture
    assert captures(sequential, packed(1, seq)) and not captures(sequential, packed(1, seq + 1))
    # a deployment's bound holds for both kernels
    assert captures(build(device=cuda, compute_dtype=torch.float16, max_captured_prefill_tokens=2048), packed(1, 2048))
    assert not captures(build(device=cuda, max_captured_prefill_tokens=64), packed(1, 128))


def test_a_bucket_too_long_for_flydsls_prepare_is_chosen_off_the_chunked_kernel(
    on_platform, aiter_installed, caplog,
):
    """AITER's own check declines FlyDSL's prepare for a v of 2**31 elements or
    more (524288 tokens at 32 value heads of 128 on a rank), and the captured
    chunked kernel refuses the Triton prepare AITER runs instead. The bucket
    choice keeps such a bucket off the chunked kernel, so it takes the
    sequential kernel and that kernel's bound rather than stopping warm-up."""
    on_platform(_Mi300x())
    cuda = torch.device("cuda")
    kernels = build(device=cuda)._kernels
    limit = kernels.chunked_tokens_limit()
    assert limit == 524288
    assert kernels.captures_chunked(1, limit - 1) and not kernels.captures_chunked(1, limit)
    assert type(kernels.captured_prefill(1, limit - 1)) is AiterCapturedChunkedPrefill
    assert type(kernels.captured_prefill(1, limit)) is AiterSequentialPrefill
    # a step budget that long bounds the chunked kernel's buckets past it, but not the sequential one's
    assert kernels.uncapturable_prefill(limit - 1, 1, limit) is None
    assert "the chunked kernel's prepare takes a bucket of fewer than 524288 tokens" in (
        kernels.uncapturable_prefill(limit, 1, limit)
    )
    # as the engine asks it: a mixed walk whose step budget fills the bucket runs it eagerly
    mixed = build(device=cuda, splits=(MIXED,))
    for tokens, captured in ((limit - 1, True), (limit, False)):
        mixed.note_capture_buckets([packed(1, tokens, walk="mixed")], lambda spec, tokens=tokens: tokens)
        assert captures(mixed, packed(1, tokens, walk="mixed")) is captured
    # a deployment's bound that high captures it, on the sequential kernel
    bounded = build(device=cuda, max_captured_prefill_tokens=limit)
    assert captures(bounded, packed(1, limit))
    assert type(bounded._get_wrapper("main", False, lease=lease("prefill_text", 1, limit))._kernel) is (
        AiterSequentialPrefill
    )
    # a batched bucket's rows share its tokens: 128 rows of 4096 fill the limit, and the walk's bound, its
    # 4096-token rows, is the chunked kernel's, not the sequential one's 512
    wide = build(device=cuda, pool=pool_spec(max_slots=129), splits=(MIXED,))
    config = BatchedAcceleratorGraphConfig(
        capture_graph_walk="prefill_text", single_request_inputs=SimpleNamespace(input_seq_len=4096),
    )
    bucket = CGSlotSpec(BucketKey(graph_walk="prefill_text", bs=128, num_tokens=128 * 4096), 0, config)
    assert (bucket.max_row_tokens, bucket.num_tokens) == (4096, limit)
    wide.note_capture_buckets([bucket], lambda spec: None)
    assert type(wide._kernels.captured_prefill(128, limit, rows=128)) is AiterSequentialPrefill
    assert not captures(wide, bucket)
    with caplog.at_level("INFO", logger="mstar.engine.resources.linear_attn.gdn"):
        wide.build_accelerator_graph_buffers([bucket], max_bs=128, max_seq_len=4096)
    assert "the chunked kernel's prepare takes a bucket of fewer than 524288 tokens" in caplog.text, caplog.text
    # the limit rounds up where the heads don't divide 2**31: 2**31 / (48 x 128) = 349525.3
    heads48 = DeltaNetGeometry(num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)
    kernels48 = build(device=cuda, pool=pool_spec(geometry=heads48))._kernels
    assert kernels48.chunked_tokens_limit() == 349526
    assert kernels48.captures_chunked(1, 349525) and not kernels48.captures_chunked(1, 349526)


# Qwen3.5's LLM captures, by walk: (config index, batch sizes, token ladder). The model's own, and
# configs/qwen3_5_9b.yaml's text ladders; test_the_qwen35_captures_here_are_the_models pins both. The LLM's step
# budget, 2048 tokens, bounds a step of either text walk: a mixed step's decode rows (128 at most) leave its prompts
# at least min_chunk_tokens (128) of it.
QWEN35_MODEL = {
    "prefill_text": (
        1, (1, 2, 4, 8, 16), [32, 64, 128, 256, 512, 1024, 1152, 1280, 1536, 1792, 2048, 2176, 4096, 8192],
    ),
    "mixed": (2, (4, 16, 64, 128), [32, 64, 128, 256, 512, 1024, 2048, 2176, 4096, 8192]),
    "prefill_vision": (3, (1, 2, 4), [64, 128, 256, 512, 1024, 2048, 4096]),
}
QWEN35_9B = {
    **QWEN35_MODEL,
    "prefill_text": (1, (1, 2, 4, 8, 16), [32, 64, 128, 256, 512, 1024, 1152, 1280, 1536, 1792, 2048]),
    "mixed": (2, (4, 16, 64, 128), [32, 64, 128, 256, 512, 1024, 2048]),
}
QWEN35_STEP_TOKENS = 2048


def qwen35_buckets(ladders) -> set[tuple[str, int, int]]:
    """(walk, bs, tokens) of every packed bucket, as `get_total_tokens` lists them: none of fewer tokens than rows."""
    return {
        (walk, bs, tokens) for walk, (_, batch_sizes, ladder) in ladders.items()
        for bs in batch_sizes for tokens in ladder if tokens >= bs
    }


def qwen35_refused(manager, ladders, step_tokens=QWEN35_STEP_TOKENS) -> set[tuple[str, int, int]]:
    """The buckets ``manager`` refuses once the runner gave it every one, with ``step_tokens`` the most tokens a step
    of any of them runs (a mapping by walk, or one for all; None for no bound), and three decode buckets."""
    by_walk = step_tokens if isinstance(step_tokens, dict) else dict.fromkeys(ladders, step_tokens)
    specs = [
        packed(bs, tokens, walk=walk, config_idx=ladders[walk][0]) for walk, bs, tokens in qwen35_buckets(ladders)
    ] + [batched(bs) for bs in (1, 32, 128)]
    manager.note_capture_buckets(specs, lambda spec: by_walk.get(spec.bucket.graph_walk, QWEN35_STEP_TOKENS))
    return {(s.bucket.graph_walk, s.bs, s.num_tokens) for s in specs if not captures(manager, s)}


def qwen35_manager(**config):
    """As Qwen3.5 builds it: its mixed split, a mixed step's 4 prompt rows, and qwen3_5_9b.yaml's 129 slots."""
    return build(
        device=torch.device("cuda"), pool=pool_spec(max_slots=129), splits=(MIXED,),
        max_rows_in_combined={"prefill_text": 4}, **config,
    )


def test_unset_the_chunked_kernel_captures_the_buckets_a_text_step_fills(on_platform, aiter_installed):
    """With no bound set, the chunked kernel's bound is the longest bucket a
    step of a mixed step's walks (``mixed`` and ``prefill_text``) replays: of
    each capture and batch size, the first that holds the step budget, as the
    graph runner reports them before asking (`note_capture_buckets`). Those
    buckets capture, and so does every vision bucket up to it. Longer ones run
    eagerly: the model's text rungs past 2048, which no step fills, and the
    4096-token vision buckets, a whole media prompt each, which lengthen a cold
    start when captured. A set bound replaces it."""
    on_platform(_Mi300x())
    vision_4096 = {("prefill_vision", bs, 4096) for bs in (1, 2, 4)}
    # on qwen3_5_9b.yaml's ladders, and on the model's own, every text bucket to 2048 and no 4096 vision bucket
    manager = qwen35_manager()
    assert manager._kernels.chunked_capture
    assert qwen35_refused(manager, QWEN35_9B) == vision_4096
    vision = packed(1, 4096, walk="prefill_vision", config_idx=3)
    assert manager._kernels.uncapturable_prefill(4096, 1, manager._split_walk_bound(vision)) == (
        "a 4096-token GDN prefill bucket is past the chunked kernel's captured bound of 2048, the longest bucket "
        "a mixed step's walks replay (linear_attn.max_captured_prefill_tokens)"
    )
    assert qwen35_refused(qwen35_manager(), QWEN35_MODEL) == {
        bucket for bucket in qwen35_buckets(QWEN35_MODEL) if bucket[2] > QWEN35_STEP_TOKENS
    }
    # chunking off, a prompt runs whole and fills every text bucket, so the longest bounds it
    assert qwen35_refused(qwen35_manager(), QWEN35_9B, step_tokens=None) == vision_4096
    assert qwen35_refused(qwen35_manager(), QWEN35_MODEL, step_tokens=None) == set()
    # each text walk's steps count: a text prefill longer than any mixed step
    assert qwen35_refused(
        qwen35_manager(), {**QWEN35_9B, "prefill_text": QWEN35_MODEL["prefill_text"]}, step_tokens=None,
    ) == set()
    assert qwen35_refused(qwen35_manager(), QWEN35_MODEL, step_tokens={"prefill_text": 4096}) == {
        bucket for bucket in qwen35_buckets(QWEN35_MODEL) if bucket[2] > 4096
    }
    # a budget under 512 leaves the bound at 512, which media prompts still fill
    assert qwen35_refused(qwen35_manager(), QWEN35_9B, step_tokens=256) == {
        bucket for bucket in qwen35_buckets(QWEN35_9B) if bucket[2] > DEFAULT_MAX_CAPTURED_PREFILL_TOKENS
    }
    # and each batch size's own ladder ({min bs: ladder}): steps of 2100 tokens pad to 2176 at 128 rows, and to
    # 4096 at 16, whose ladder has no 2176, so 4096 captures
    manager = qwen35_manager()
    ladder = [packed(16, n, walk="mixed", config_idx=2) for n in (1024, 2048, 4096)]
    ladder += [packed(128, n, walk="mixed", config_idx=2) for n in (1024, 2048, 2176)]
    manager.note_capture_buckets(ladder, lambda spec: 2100)
    assert all(captures(manager, spec) for spec in ladder)
    # what the warm-up builds agrees: a refused bucket on the eager kernel, a captured one on the bucket's
    manager = qwen35_manager()
    qwen35_refused(manager, QWEN35_9B)
    kept = packed(4, 2048, walk="prefill_vision", config_idx=3)
    eager = packed(4, 4096, walk="prefill_vision", config_idx=3)
    manager.build_accelerator_graph_buffers([eager, kept], max_bs=4, max_seq_len=4096)
    assert manager._eager_buckets == {eager.bucket}
    assert type(manager._get_wrapper("main", False, lease=SlotLease(0, eager.bucket))._kernel) is AiterChunkedPrefill
    kept_kernel = manager._get_wrapper("main", False, lease=SlotLease(0, kept.bucket))._kernel
    assert type(kept_kernel) is AiterCapturedChunkedPrefill
    # a set bound replaces it, both ways
    assert qwen35_refused(qwen35_manager(max_captured_prefill_tokens=4096), QWEN35_9B) == set()
    assert qwen35_refused(qwen35_manager(max_captured_prefill_tokens=1024), QWEN35_9B) == {
        bucket for bucket in qwen35_buckets(QWEN35_9B) if bucket[2] > 1024
    }


def test_the_chunked_bound_of_a_bucket_is_its_own_runners(on_platform, aiter_installed):
    """An answer about a bucket reads the bound of the runner that gave it, so it never depends on the order the
    runners give their buckets or ask: a runner with no split walk's bucket (a piecewise region's) keeps 512, and
    the whole-forward runner's text buckets 2048, either way round. A bucket no runner gave keeps 512."""
    on_platform(_Mi300x())
    text = [packed(16, n, walk="mixed", config_idx=2) for n in (1024, 2048, 4096)]
    region = [packed(1, n, walk="blocks", config_idx=None) for n in (512, 1024)]
    for first, second in ((text, region), (region, text)):
        manager = qwen35_manager()
        manager.note_capture_buckets(first, lambda spec: QWEN35_STEP_TOKENS)
        manager.note_capture_buckets(second, lambda spec: QWEN35_STEP_TOKENS)
        assert [captures(manager, spec) for spec in text] == [True, True, False]
        assert [captures(manager, spec) for spec in region] == [True, False]
    assert not captures(qwen35_manager(), packed(16, 1024, walk="mixed", config_idx=2))


def test_two_runners_that_capture_one_gdn_bucket_fail_at_load(on_platform, aiter_installed):
    """GDN keeps a bucket's answer, eager set and wrappers by bucket, not by runner, so two runners sharing the
    resource may not give the same bucket: under the whole-forward runner's bound a mixed bucket of 1024 tokens
    captures the chunked kernel, under a runner with no split walk's bucket it runs eagerly, and one set of wrappers
    can't serve both. No model has such a layout, so the second runner to give the bucket fails, in either order; a
    runner's own repeated bucket (one per slot) does not."""
    on_platform(_Mi300x())
    text = [packed(16, n, walk="mixed", config_idx=2) for n in (1024, 2048)]
    other = [packed(16, 1024, walk="mixed", config_idx=None)]
    for first, second in ((text, other), (other, text)):
        manager = qwen35_manager()
        manager.note_capture_buckets([*first, *first], lambda spec: QWEN35_STEP_TOKENS)
        with pytest.raises(ValueError, match=r"two capture runners share this GDN resource and both capture "
                           r"\['mixed\[bs=16,tokens=1024\]'\]"):
            manager.note_capture_buckets(second, lambda spec: QWEN35_STEP_TOKENS)


def test_a_split_walks_step_bound_counts_input_tokens(on_platform, aiter_installed):
    """A capture whose plan carries each input token several times (``total_tokens_multiplier``) keys its buckets
    by plan tokens, while the step bound counts input tokens, as its ladder does (`apply_token_ladders`): a step of
    2048 tokens replays the bucket of the 2048 rung, 4096 plan tokens at 2 a token, so that bucket captures."""
    on_platform(_Mi300x())
    config = PackedAcceleratorGraphConfig(
        capture_graph_walk="mixed", capture_token_lengths=[1024, 2048, 4096], make_node_input=None,
        total_tokens_multiplier=2,
    )
    ladder = [
        CGSlotSpec(BucketKey(graph_walk="mixed", bs=16, num_tokens=tokens), 0, config, 2)
        for tokens in config.get_total_tokens(16)
    ]
    assert [spec.num_tokens for spec in ladder] == [2048, 4096, 8192]
    manager = qwen35_manager()
    manager.note_capture_buckets(ladder, lambda spec: QWEN35_STEP_TOKENS)
    assert manager._split_walk_bound(ladder[0]) == 4096
    assert [captures(manager, spec) for spec in ladder] == [True, True, False]


def test_the_qwen35_captures_here_are_the_models():
    """The ladders and batch sizes above are Qwen3.5's and qwen3_5_9b.yaml's."""
    import yaml

    from mstar.model.qwen3_5.submodules import LLMSubmodule

    llm = LLMSubmodule
    assert QWEN35_MODEL == {
        "prefill_text": (1, tuple(llm.PREFILL_CAPTURE_BATCH_SIZES), llm.PREFILL_TOKEN_BUCKETS),
        "mixed": (2, tuple(llm.MIXED_CAPTURE_BATCH_SIZES), llm.MIXED_TOKEN_BUCKETS),
        "prefill_vision": (3, tuple(llm.PREFILL_MEDIA_CAPTURE_BATCH_SIZES), llm.PREFILL_MEDIA_TOKEN_BUCKETS),
    }
    with open(Path(__file__).resolve().parents[2] / "configs" / "qwen3_5_9b.yaml") as f:
        ladders = yaml.safe_load(f)["prefill_token_buckets"]["LLM"]
    assert {walk: QWEN35_9B[walk][2] for walk in ladders} == ladders


@pytest.mark.parametrize("serving", ["default", "chunking off"])
def test_qwen35s_own_step_budget_bounds_the_chunked_capture(on_platform, aiter_installed, serving):
    """The step bound the graph runner gives GDN (`replayed_step_tokens`), from Qwen3.5's own chunking policies
    and combined walk through the scheduler (`ChunkingManagement.max_step_tokens`): 2048 for either text walk, so
    the bound is 2048 on the model's ladders and qwen3_5_9b.yaml's. With chunking off (as under SP) a prompt runs
    whole, no step has a bound, and the longest text bucket bounds it."""
    from functools import partial

    from mstar.engine.accelerator_graph_config import replayed_step_tokens
    from mstar.engine.chunking import ChunkingManagement
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel

    on_platform(_Mi300x())
    model = object.__new__(Qwen3_5DenseModel)
    # non-drafting Qwen3.5; avoids declare_state() reading config/vision_config on the bare instance
    model.verify_draft_tokens = 0
    chunking = ChunkingManagement({"LLM": object()})
    chunking.set_policies({
        (node, walk): policy
        for node, policies in model.get_chunking_policies().items() for policy in policies for walk in policy.walks
    })
    combined = {
        (node, walk): name
        for node, walks in model.get_combined_graph_walks().items() for name, members in walks.items()
        for walk in members
    }
    chunking.set_budgets(
        {}, {walk for _, walk in combined} | {"prefill_vision"}, combined_walk_of=combined,
        no_chunking={"LLM"} if serving == "chunking off" else (),
    )
    steps = {
        walk: replayed_step_tokens(
            PackedAcceleratorGraphConfig(
                capture_graph_walk=walk, capture_token_lengths=ladder, make_node_input=None,
                capture_batch_sizes=list(batch_sizes),
            ),
            partial(chunking.max_step_tokens, "LLM"), lambda config: config.capture_batch_sizes,
        )
        for walk, (_, batch_sizes, ladder) in QWEN35_MODEL.items()
    }
    if serving == "chunking off":
        assert steps == dict.fromkeys(QWEN35_MODEL)
        assert qwen35_refused(qwen35_manager(), QWEN35_MODEL, steps) == set()
        assert qwen35_refused(qwen35_manager(), QWEN35_9B, steps) == {("prefill_vision", bs, 4096) for bs in (1, 2, 4)}
        return
    # media prompts are prefilled whole, under no budget
    assert steps == {"prefill_text": QWEN35_STEP_TOKENS, "mixed": QWEN35_STEP_TOKENS, "prefill_vision": None}
    for ladders in (QWEN35_MODEL, QWEN35_9B):
        manager = qwen35_manager()
        assert qwen35_refused(manager, ladders, steps) == {
            bucket for bucket in qwen35_buckets(ladders) if bucket[2] > QWEN35_STEP_TOKENS
        }
        assert set(manager._split_walk_tokens.values()) == {QWEN35_STEP_TOKENS}


def test_a_captured_bucket_of_more_rows_than_the_pools_state_takes_the_sequential_kernel(
    on_platform, aiter_installed,
):
    """AITER 0.1.25's hidden-state stage requires initial_state.size(0) >= rows,
    padding rows included, though they all address the sink. The pool's layer
    state here is 8 rows (max_slots 8, no prefix slots)."""
    on_platform(_Mi300x())
    manager = build(device=torch.device("cuda"))
    assert manager._kernels.chunked_capture and manager._kernels.pool_rows == 8
    fits, past = packed(8, 256), packed(16, 256)
    manager.build_accelerator_graph_buffers([fits, past], max_bs=16, max_seq_len=256)
    kernel = lambda spec: type(manager._get_wrapper("main", False, lease=SlotLease(0, spec.bucket))._kernel)  # noqa: E731
    assert kernel(fits) is AiterCapturedChunkedPrefill
    assert kernel(past) is AiterSequentialPrefill


@pytest.mark.parametrize("compute_dtype", [torch.float16, None], ids=["fp16", "unknown"])
def test_fp16_or_unknown_activations_capture_the_sequential_kernel(
    on_platform, aiter_installed, compute_dtype,
):
    """The chunked stages are checked against a bucket's schedule for bf16 only;
    fp16 (and nodes that disagree) keep the sequential kernel, which takes both."""
    on_platform(_Mi300x())
    manager = build(device=torch.device("cuda"), compute_dtype=compute_dtype)
    assert not manager._kernels.chunked_capture
    captured = manager._get_wrapper("main", False, lease=lease("prefill_text", 1, 64))
    assert type(captured._kernel) is AiterSequentialPrefill


def test_a_captured_bucket_takes_the_sequential_kernel_where_the_chunked_stages_dont_serve(
    on_platform, aiter_installed,
):
    """The bounded schedule is checked against FlyDSL's prepare and the HIP
    hidden-state stage: K = V = 128 on gfx942/gfx950."""
    cuda = torch.device("cuda")
    on_platform(_Mi300x())
    assert build(device=cuda)._kernels.chunked_capture
    small = DeltaNetGeometry(num_k_heads=4, num_v_heads=8, head_k_dim=64, head_v_dim=64, conv_kernel_size=4)
    manager = build(device=cuda, pool=pool_spec(geometry=small))
    assert not manager._kernels.chunked_capture
    captured = manager._get_wrapper("main", False, lease=lease("prefill_text", 1, 64))
    assert type(captured._kernel) is AiterSequentialPrefill

    class _Mi210(RocmPlatform):
        def arch(self, device=None):
            return "gfx90a"

    on_platform(_Mi210())
    assert not build(device=cuda)._kernels.chunked_capture


def test_where_aiters_own_check_declines_flydsls_prepare_a_captured_bucket_takes_the_sequential_kernel(
    on_platform, aiter_installed, monkeypatch, caplog,
):
    """AITER runs its Triton prepare pair wherever its own check declines FlyDSL's, which a failed rocminfo probe
    does on any GPU, and that pair reads v as contiguous rows where the model hands a column view. So the build asks
    the same check, keeps the sequential kernel where it declines, and says why."""
    on_platform(_Mi300x())
    monkeypatch.setattr(gdn_kernels_aiter, "_flydsl_prepares", lambda device: False)
    with caplog.at_level("INFO", logger=gdn_kernels_aiter.__name__):
        manager = build(device=torch.device("cuda"))
    assert not manager._kernels.chunked_capture
    captured = manager._get_wrapper("main", False, lease=lease("prefill_text", 1, 64))
    assert type(captured._kernel) is AiterSequentialPrefill
    assert "AITER's own check declines FlyDSL's prepare here" in caplog.text, caplog.text


@pytest.mark.parametrize("version", ["0.1.26", "0.1.25.post1+rocm7.2", "0.1.25.dev3+g1a2b3c4", "0.1.24+rocm7.2"])
def test_another_aiter_release_captures_the_sequential_kernel(
    on_platform, aiter_installed, monkeypatch, caplog, version,
):
    """The bucket schedule relies on how AITER 0.1.25's stages read its private
    schedule types, so another release, a pre-release of 0.1.25 among them,
    keeps the sequential kernel for every captured bucket, and the build says
    why. The wheel's local version part (``+rocm7.2...``) is the same release."""
    on_platform(_Mi300x())
    monkeypatch.setattr(aiter_utils, "_recorded_version", lambda: version)
    with caplog.at_level("INFO", logger=gdn_kernels_aiter.__name__):
        manager = build(device=torch.device("cuda"))
    assert not manager._kernels.chunked_capture
    captured = manager._get_wrapper("main", False, lease=lease("prefill_text", 1, 64))
    assert type(captured._kernel) is AiterSequentialPrefill
    assert f"checked against AITER 0.1.25's stages, and the AITER here is {version}" in caplog.text, caplog.text


def test_an_aiter_of_unknown_release_captures_the_sequential_kernel(on_platform, aiter_installed, monkeypatch, caplog):
    """Where the release of the aiter Python imports can't be trusted (a source tree ahead of the installed wheel,
    or a record that disagrees with it or is missing; `imported_aiter_release` tells them apart), the build keeps
    the sequential kernel and logs why."""
    on_platform(_Mi300x())

    def unknown():
        raise UnknownAiterReleaseError("the aiter Python imports (/src/aiter) is not the installed amd-aiter's copy")

    monkeypatch.setattr(gdn_kernels_aiter, "imported_aiter_release", unknown)
    with caplog.at_level("INFO", logger=gdn_kernels_aiter.__name__):
        manager = build(device=torch.device("cuda"))
    assert not manager._kernels.chunked_capture
    captured = manager._get_wrapper("main", False, lease=lease("prefill_text", 1, 64))
    assert type(captured._kernel) is AiterSequentialPrefill
    assert "not the chunked one (the aiter Python imports (/src/aiter) is not the installed" in caplog.text, (
        caplog.text
    )


def test_a_bound_of_zero_leaves_decode_captured(on_platform, aiter_installed):
    """``max_captured_prefill_tokens: 0`` sends every prefill bucket to eager;
    one-token rows take the decode kernel and stay captured. A packed bucket of
    one-token rows still runs the prefill kernel (the runner forces prefill
    there), as does a split walk's bucket, whose fresh one-token rows are
    prompts, so both run eagerly."""
    on_platform(_Mi300x())
    manager = build(device=torch.device("cuda"), max_captured_prefill_tokens=0, splits=(MIXED,))
    assert not captures(manager, packed(1, 32))
    assert captures(manager, batched(128))
    assert not captures(manager, packed(1, 1))
    mixed = CGSlotSpec(BucketKey(graph_walk="mixed", bs=8, num_tokens=8), 0, batched(8).config)
    assert not captures(manager, mixed)


def test_a_bound_of_zero_keeps_the_prefill_configs_warmed_up_and_eager(on_platform, aiter_installed, caplog):
    """Through the graph runner, a bound of 0 refuses every bucket of a text prefill config, one by one, while
    the step alone is capturable. The config stays: its buckets are built and warmed up on the eager kernel, so
    their eager peak is sized beside the graphs, and run eagerly, it still caps its walk's batch, and nothing is
    logged as an error for a setting the deployment chose. Decode still captures."""
    from unittest.mock import Mock

    from mstar.engine.accelerator_graph_runner import AcceleratorGraphRunner
    from mstar.model.submodule_base import NodeInputs

    on_platform(_Mi300x())
    manager = build(device=torch.device("cuda"), max_captured_prefill_tokens=0)
    configs = [
        BatchedAcceleratorGraphConfig(
            capture_graph_walk="decode", capture_batch_sizes=[1, 4],
            single_request_inputs=NodeInputs(tensor_inputs={}, input_seq_len=1),
        ),
        PackedAcceleratorGraphConfig(
            capture_graph_walk="prefill_text", capture_token_lengths=[64, 256], capture_batch_sizes=[1, 2],
            make_node_input=lambda n: NodeInputs(tensor_inputs={}, input_seq_len=n),
        ),
    ]
    submodule = SimpleNamespace(
        get_accelerator_graph_configs=lambda *args: configs, compiled_entries_per_shape=1,
        declare_step=Mock(return_value=SimpleNamespace(steps={BACKEND: LinearAttnStep()}, state={})),
    )
    step_runner = Mock()
    step_runner.build_accelerator_graph_buffers.side_effect = (
        lambda slots, max_bs, max_seq_len, node_name: manager.build_accelerator_graph_buffers(
            slots, max_bs, max_seq_len,
        )
    )
    runner = AcceleratorGraphRunner(
        submodule_name="llm", submodule=submodule, resources={BACKEND: manager}, step_runner=step_runner,
        device=torch.device("cpu"), autocast_dtype=None, joint_comm_group=SimpleNamespace(world_size=1),
        num_slots=2, head_shards=1,
    )
    with caplog.at_level("INFO"):
        specs = runner.prepare_for_capture()

    prefill = {(bs, n) for bs in (1, 2) for n in (64, 256)}
    assert {(spec.bs, spec.num_tokens) for spec in specs if spec.bucket.graph_walk == "prefill_text"} == prefill
    assert {(bucket.bs, bucket.num_tokens) for bucket in runner._refused} == prefill
    assert {(bucket.bs, bucket.num_tokens) for bucket in manager._eager_buckets} == prefill
    assert not runner.dropped_buckets
    assert runner.max_batch_size_for("prefill_text") == 2 and runner.max_batch_size_for("decode") == 4
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors
    assert any("runs 4 of its 4 buckets eagerly" in r.getMessage() for r in caplog.records), caplog.text


def test_the_bound_is_a_deployment_setting(on_platform, aiter_installed):
    on_platform(_Mi300x())
    pool = pool_spec()
    spec = LinearAttnSpec(
        BACKEND, {"llm"},
        LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN),
    )
    apply_yaml_overrides(
        [pool, spec],
        {"resources": {BACKEND: {"backend": "aiter", "max_captured_prefill_tokens": 64}}},
    )
    assert spec.config.backend is LinearAttnBackend.AITER
    manager = LinearAttnManager.build(
        spec, EngineResourceInfo(device=torch.device("cuda"), dependencies={POOL: pool}),
    )
    assert manager._kernels.uncapturable_prefill(64, 1, None) is None
    assert manager._kernels.uncapturable_prefill(128, 1, None) is not None
    with pytest.raises(ValueError, match=">= 0"):
        spec.apply_yaml_overrides(max_captured_prefill_tokens=-1)


def test_flashinfer_captures_every_prefill_bucket(on_platform):
    on_platform(CudaPlatform())
    manager = build()
    assert captures(manager, packed(1, 1 << 20))


def test_yaml_rejects_an_unknown_backend():
    spec = LinearAttnSpec(
        BACKEND, {"llm"},
        LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN),
    )
    with pytest.raises(ValueError, match="'cutlass' is not a valid LinearAttnBackend"):
        spec.apply_yaml_overrides(backend="cutlass")


# --- combined walks: a split walk's mixed step ----------------------------------

MIXED = CombinedSplit("mixed", prefill_walks=("prefill_text",))


def test_a_split_walk_runs_both_halves_on_aiters_kernels(on_platform, aiter_installed):
    """A mixed step's split takes its prefill and decode halves from the
    resource's kernels, eagerly and under capture. The caller normalises q and
    k for both halves, so neither does it again."""
    on_platform(_Mi300x())
    # the captured split's prefill half plans up to 9 rows (8 prompt rows and
    # the decode run's), which the pool's state must hold for the chunked kernel
    manager = build(device=torch.device("cuda"), pool=pool_spec(max_slots=16), splits=(MIXED,))
    eager = manager._get_wrapper("main", False, split=MIXED)
    assert type(eager) is GDNMixedWrapper
    assert type(eager._prefill._kernel) is AiterChunkedPrefill
    assert type(eager._decode._kernel) is FlyDSLDecode
    captured = manager._get_wrapper("main", False, lease=lease("mixed", 8, 64), split=MIXED)
    assert type(captured._prefill._kernel) is AiterCapturedChunkedPrefill
    assert type(captured._decode._kernel) is FlyDSLDecode
    for wrapper in (eager, captured):
        assert not wrapper.qk_l2norm_in_kernel
        for half in (wrapper._prefill, wrapper._decode):
            assert not half.qk_l2norm_in_kernel and not half._kernel._kernels.qk_l2norm
    # the resource's own decode still normalises in the kernel
    assert manager._kernels.qk_l2norm
    assert manager._get_wrapper("main", is_decode=True).qk_l2norm_in_kernel
    # on an 8-slot pool those 9 rows take the sequential kernel
    small = build(device=torch.device("cuda"), splits=(MIXED,))
    captured = small._get_wrapper("main", False, lease=lease("mixed", 8, 64), split=MIXED)
    assert type(captured._prefill._kernel) is AiterSequentialPrefill


def test_a_split_walk_on_flashinfer_skips_only_the_decode_halfs_norm(on_platform):
    """FlashInfer's chunked prefill never normalises, and the decode half is
    told not to, since the caller already did."""
    on_platform(CudaPlatform())
    manager = build(splits=(MIXED,), sm_scale=0.05)
    mixed = manager._get_wrapper("main", False, split=MIXED)
    assert type(mixed._prefill._kernel) is FlashInferPrefill
    assert type(mixed._decode._kernel) is FlashInferDecode
    twin = mixed._decode._kernel._kernels
    assert (twin.qk_l2norm, twin.sm_scale, twin.has_sink) == (False, 0.05, True)
    assert manager._kernels.qk_l2norm


# --- split steps over SP ranks ---------------------------------------------------


def _split_node(backend=LinearAttnBackend.AUTO) -> dict:
    """Qwen3.5's GDN pool and resource on ``llm``, behind a sequence shard of packed tokens."""
    return resolve_spec_dependencies([
        pool_spec(),
        LinearAttnSpec(
            BACKEND, {"llm"},
            LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN, backend=backend),
        ),
        SeqShardSpec("shard", {"llm"}, ("main",), 0),
    ])


@pytest.mark.parametrize(("sp", "exchange"), [(2, "ulysses"), (3, "state_passing")])
def test_aiter_refuses_every_split_step_at_startup(on_platform, monkeypatch, sp, exchange):
    """AITER's prefill updates the pool in place only where the state is contiguous, which a
    Ulysses block of heads isn't, and state passing needs FlashInfer's chunked kernel. So on a
    ROCm build the spec refuses both exchanges before anything is built, on a process that sees
    no GPU too."""
    on_platform(CpuPlatform())
    monkeypatch.setattr(torch.version, "hip", "6.4")
    specs = _split_node()
    linear = specs[BACKEND]
    assert linear.split_exchange(specs[POOL].config, 1, sp) == exchange
    (refusal,) = linear.split_step_refusals("llm", specs["shard"], 1, sp, specs)
    assert "runs AITER's GDN kernels" in refusal and "node 'llm' can't split its steps" in refusal
    # and names the way that keeps the node on AITER and its SP ranks: steps copied over KV placed by position
    assert "store its KV by position (context_parallel) with its sequence shard's exchange at auto" in refusal
    # the engine's and the validator's startup check
    assert refusal in sequence_parallel_refusals(specs.values(), "llm", 1, sp)


@pytest.mark.parametrize(("hip", "backend"), [
    (None, LinearAttnBackend.AUTO), (None, LinearAttnBackend.FLASHINFER), ("6.4", LinearAttnBackend.FLASHINFER),
], ids=["cuda-auto", "cuda-flashinfer", "rocm-flashinfer"])
@pytest.mark.parametrize("sp", [2, 3], ids=["ulysses", "state_passing"])
def test_gdn_on_flashinfer_takes_split_steps(on_platform, monkeypatch, hip, backend, sp):
    on_platform(CpuPlatform())
    monkeypatch.setattr(torch.version, "hip", hip)
    specs = _split_node(backend)
    assert specs[BACKEND].split_step_refusals("llm", specs["shard"], 1, sp, specs) == []
    assert sequence_parallel_refusals(specs.values(), "llm", 1, sp) == []


def test_a_striped_shard_with_unequal_head_dims_reports_only_the_stripe_refusal(on_platform, monkeypatch):
    """A shard that splits each row (axis 1) never uses state passing, so dk != dv does not add a
    second, misleading state-passing refusal."""
    on_platform(CpuPlatform())
    monkeypatch.setattr(torch.version, "hip", None)
    pool = RecurrentStateSpec(
        POOL, {"llm"},
        RecurrentStateConfig(
            num_layers=1,
            blocks=DeltaNetGeometry(
                num_k_heads=2, num_v_heads=4, head_k_dim=64, head_v_dim=128, conv_kernel_size=4,
            ).to_blocks(),
        ),
    )
    linear = LinearAttnSpec(
        BACKEND, {"llm"},
        LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN, backend=LinearAttnBackend.FLASHINFER),
    )
    shard = SeqShardSpec("shard", {"llm"}, ("main",), axis=1)
    specs = {POOL: pool, BACKEND: linear, "shard": shard}
    (refusal,) = linear.split_step_refusals("llm", shard, 1, 3, specs)
    assert "splits each row (axis 1)" in refusal
    assert "state_passing" not in refusal


def test_a_striped_shard_on_aiter_reports_both_stripe_and_aiter_refusals(on_platform, monkeypatch):
    """On ROCm/AITER, a striped shard does not hide the AITER refusal (and still suppresses state_passing)."""
    on_platform(CpuPlatform())
    monkeypatch.setattr(torch.version, "hip", "6.4")
    pool = RecurrentStateSpec(
        POOL, {"llm"},
        RecurrentStateConfig(
            num_layers=1,
            blocks=DeltaNetGeometry(
                num_k_heads=2, num_v_heads=4, head_k_dim=64, head_v_dim=128, conv_kernel_size=4,
            ).to_blocks(),
        ),
    )
    linear = LinearAttnSpec(
        BACKEND, {"llm"},
        LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN, backend=LinearAttnBackend.AUTO),
    )
    shard = SeqShardSpec("shard", {"llm"}, ("main",), axis=1)
    specs = {POOL: pool, BACKEND: linear, "shard": shard}
    refusals = linear.split_step_refusals("llm", shard, 1, 3, specs)
    assert len(refusals) == 2
    assert any("splits each row (axis 1)" in r for r in refusals)
    assert any("runs AITER's GDN kernels" in r for r in refusals)
    assert not any("state_passing" in r for r in refusals)


# --- Mamba-2 ---------------------------------------------------------------------


@pytest.mark.parametrize("platform", [CudaPlatform(), _Mi300x()], ids=repr)
@pytest.mark.parametrize("backend", list(LinearAttnBackend), ids=str)
def test_mamba2_runs_its_own_kernels_under_every_backend(on_platform, platform, backend):
    on_platform(platform)
    geometry = Mamba2Geometry(num_heads=4, head_dim=8, state_size=16, n_groups=2, conv_kernel_size=4)
    pool = RecurrentStateSpec(
        POOL, {"llm"}, RecurrentStateConfig(num_layers=1, blocks=geometry.to_blocks()),
    )
    manager = build(pool=pool, variant=LinearAttnVariant.MAMBA2, backend=backend)
    assert type(manager) is Mamba2Manager


# --- what the AITER prefill kernels stage per step (CPU tensors) ------------------


def _prefill_plan(real_spans, slots, has_state):
    from mstar.engine.resources.linear_attn.gdn_kernels import GDNPrefillPlan

    spans = tuple(s or 1 for s in real_spans)
    cu = [0]
    for s in spans:
        cu.append(cu[-1] + s)
    return GDNPrefillPlan(
        slots=torch.tensor(slots, dtype=torch.int32),
        cu_seqlens=torch.tensor(cu, dtype=torch.int64),
        has_state=torch.tensor(has_state),
        num_rows=len(spans),
        token_mask=torch.ones(cu[-1]),
        real_spans=tuple(real_spans),
        spans=spans,
        real_tokens=sum(real_spans),
        borrowed=sum(1 for s in real_spans if s == 0),
    )


def _aiter_kernels():
    return AiterGDNKernels(
        geometry=QWEN35, state_dtype=torch.float32, sm_scale=None, qk_l2norm=True,
        max_captured_prefill_tokens=DEFAULT_MAX_CAPTURED_PREFILL_TOKENS, flydsl_decode=False,
    )


def test_the_sequential_prefill_slot_map():
    """The kernel reads a row's state at column 0 and stores it after token t
    where column t is not -1: each row's slot sits at column 0 and at its last
    token, and a row on the sink (padding, nothing to extend) is all -1, so the
    kernel skips it."""
    kernel = _aiter_kernels().captured_prefill(bs=4, num_tokens=8)
    kernel.plan(_prefill_plan((3, 1, 0, 0), [5, 3, 0, 0], [True, False, False, False]))
    expected = torch.full((4, 8), -1, dtype=torch.int32)
    expected[0, 0] = expected[0, 2] = 5
    expected[1, 0] = 3
    assert torch.equal(kernel._map, expected)
    # a later, narrower layout leaves no stale cells behind
    kernel.plan(_prefill_plan((8, 0, 0, 0), [7, 0, 0, 0], [False] * 4))
    expected = torch.full((4, 8), -1, dtype=torch.int32)
    expected[0, 0] = expected[0, 7] = 7
    assert torch.equal(kernel._map, expected)
    # a row on the sink with a real span (a mixed step's decode run) is skipped too
    kernel.plan(_prefill_plan((3, 2, 0, 0), [5, 0, 0, 0], [False] * 4))
    expected = torch.full((4, 8), -1, dtype=torch.int32)
    expected[0, 0] = expected[0, 2] = 5
    assert torch.equal(kernel._map, expected)


def test_a_bucket_refuses_a_layout_it_cannot_hold():
    kernel = _aiter_kernels().captured_prefill(bs=2, num_tokens=8)
    with pytest.raises(ValueError, match="does not fit"):
        kernel.plan(_prefill_plan((9, 0), [1, 0], [False, False]))


def test_fresh_rows_read_zeros_and_carried_rows_keep_their_state():
    """Fresh rows' slots are zeroed before the kernel reads them; a carried
    row's index lands on the sink instead, leaving its own slot as it was."""
    from mstar.engine.resources.linear_attn.gdn_kernels_aiter import _FreshSlots

    fresh = _FreshSlots()
    fresh.plan(_prefill_plan((4, 2, 0), [5, 3, 0], [True, False, False]))
    state = torch.ones(8, 2, 2, 2)
    fresh.zero(state)
    assert torch.equal(state[5], torch.ones(2, 2, 2)), "a carried row's state was cleared"
    assert not state[3].any() and not state[0].any()
    untouched = [1, 2, 4, 6, 7]
    assert torch.equal(state[untouched], torch.ones(5, 2, 2, 2))


def _fake_aiter_prefill(monkeypatch) -> list[dict]:
    """AITER's eager prefill entry points, recording each call's arguments."""
    calls = []

    def chunk_gated_delta_rule_opt_vk(**kwargs):
        calls.append(kwargs)
        return torch.zeros_like(kwargs["v"]), None

    aiter_gdn = ModuleType("aiter.ops.triton.gated_delta_net")
    aiter_gdn.build_gated_delta_rule_prefill_metadata = lambda *args, **kwargs: None
    aiter_gdn.chunk_gated_delta_rule_opt_vk = chunk_gated_delta_rule_opt_vk
    monkeypatch.setitem(sys.modules, aiter_gdn.__name__, aiter_gdn)
    return calls


@pytest.mark.parametrize("strided", [False, True], ids=["packed", "strided"])
def test_a_kernel_is_handed_column_views_only_where_it_reads_them(strided):
    """A split projection hands `GDNManager.run` column views of its fused
    output. A kernel that doesn't read them strided (AITER's eager prefill,
    whose output stage reads q and k as packed rows; FlashInfer's unstaged
    one) gets all five packed, q and k too: with qk_l2norm off no norm copies
    them. One that does gets the views as they are."""
    manager = build(qk_l2norm=False)
    handed = []

    class Kernel:
        qk_l2norm_in_kernel = False
        takes_strided_inputs = strided

        def run(self, q, k, v, a, b, state, a_log, dt_bias):
            handed.append((q, k, v, a, b))
            return v

    manager._current = {manager._default_label: Kernel()}
    tokens, heads, hv = 6, 2, 4
    fused = torch.randn(tokens, 2 * heads * 128 + hv * 128 + 2 * hv)
    q, k, v, a, b = fused.split([heads * 128, heads * 128, hv * 128, hv, hv], dim=1)
    views = (q.view(tokens, heads, 128), k.view(tokens, heads, 128), v.view(tokens, hv, 128), a, b)
    assert not any(t.is_contiguous() for t in views)
    manager.run(*views, state_layer=torch.zeros(8, hv, 128, 128), a_log=torch.zeros(hv), dt_bias=torch.zeros(hv))
    (got,) = handed
    for name, given, view in zip("qkvab", got, views, strict=True):
        assert given.is_contiguous() is not strided, name
        assert torch.equal(given, view), name


@pytest.mark.parametrize("rows, hip", [(8, True), (16, False)])
def test_an_eager_prefill_of_more_rows_than_the_state_has_keeps_off_aiters_hip_stage(
    monkeypatch, rows, hip,
):
    """AITER 0.1.25's HIP hidden-state stage requires ``initial_state.size(0) >=
    rows``, indexed or not. A bucket the pool refuses to capture warms up on the
    eager kernel with all its rows on the sink: on an 8-row state, 16 rows take
    the Triton stage and 8 keep the HIP one."""
    calls = _fake_aiter_prefill(monkeypatch)
    kernel = AiterChunkedPrefill(_aiter_kernels())  # K = V = 128
    plan = _prefill_plan((4,) * rows, [0] * rows, [False] * rows)
    kernel.plan(plan)
    tokens = 4 * rows
    q = torch.zeros(tokens, 1, 128, dtype=torch.bfloat16)
    gate = torch.zeros(tokens, 1, dtype=torch.bfloat16)
    state = torch.zeros(8, 1)  # only its row count matters here
    kernel.run(plan, q, q, q, gate, gate, state, torch.zeros(1), torch.zeros(1))
    assert calls[0]["use_chunk_hip"] is hip
