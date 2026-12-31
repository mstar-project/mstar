"""``AUTO`` attention backends, resolved when the resource is built.

``AUTO`` resolves to FlashInfer on NVIDIA, Intel and CPU processes, the old
default. On ROCm it resolves to AITER, or to AMD's FlashInfer build where AITER
is unsafe or missing. A backend named in a spec or YAML is built as named.
Builds use the CPU device since the managers allocate nothing until their
first plan.
"""

import dataclasses
import inspect
import logging
import re
import types

import pytest
import torch

from mstar import platforms
from mstar.engine.resources import (
    AttentionConfig,
    AttentionSpec,
    AttnBackend,
    CrossAttentionConfig,
    CrossAttentionSpec,
    KVSpec,
    RaggedAttentionConfig,
    RaggedAttentionSpec,
    RaggedAttnBackend,
    RaggedBlockCausalAttentionSpec,
    RaggedCrossAttentionSpec,
    apply_yaml_overrides,
)
from mstar.engine.resources.attn import aiter as rocm_attn
from mstar.engine.resources.attn import dense as dense_module
from mstar.engine.resources.attn import flashinfer as flashinfer_module
from mstar.engine.resources.attn.aiter import AiterCrossManager, AiterPagedAttentionManager
from mstar.engine.resources.attn.base import (
    AttentionManager,
    aiter_paged_refusal,
    flashinfer_kwargs,
    flashinfer_platform_backend,
    resolve_attn_backend,
)
from mstar.engine.resources.attn.cross import CrossAttentionManager, FlashInferCrossManager
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.kernels import DecodeKernelChoice
from mstar.engine.resources.attn.ragged import aiter as rocm_ragged
from mstar.engine.resources.attn.ragged.aiter import (
    AiterRaggedCrossManager,
    AiterRaggedManager,
)
from mstar.engine.resources.attn.ragged.base import resolve_ragged_attn_backend
from mstar.engine.resources.attn.ragged.config import RaggedKeyPrefixAttentionSpec
from mstar.engine.resources.attn.ragged.dense import (
    DenseRaggedCrossManager,
    DenseRaggedKeyPrefixManager,
    DenseRaggedManager,
)
from mstar.engine.resources.attn.ragged.flashinfer import (
    FlashInferRaggedBlockCausalManager,
    FlashInferRaggedCrossManager,
    FlashInferRaggedManager,
)
from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.kv.config import PagedKVConfig, RingKVConfig, RingKVLayerConfig
from mstar.engine.resources.sequence_shard import SeqShardSpec
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def cpu_process(monkeypatch):
    """Resolve as a process without a GPU unless a test says otherwise, so the
    suite answers the same on a GPU node."""
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)


def paged_config() -> PagedKVConfig:
    return PagedKVConfig(
        num_layers=2, num_kv_heads=2, head_dim=64, num_qo_heads=4,
        max_seq_len=1024, max_num_pages=16, page_size=16,
    )


def ring_config() -> RingKVConfig:
    return RingKVConfig(
        num_layers=1, num_kv_heads=2, head_dim=64, num_qo_heads=4, tokens_per_frame=128,
        layers=(RingKVLayerConfig(ring_frames=3, ring_buckets=3, pinned_dilation=1),),
    )


def kv_info(kv_config) -> EngineResourceInfo:
    kv_spec = KVSpec(resource_key="kv", nodes={"node"}, config=kv_config)
    return EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16, dependencies={"kv": kv_spec})


def attention_spec(**config) -> AttentionSpec:
    return AttentionSpec(resource_key="attn", nodes={"node"}, config=AttentionConfig(kv_cache="kv", **config))


def cross_spec(**config) -> CrossAttentionSpec:
    return CrossAttentionSpec(
        resource_key="cross", nodes={"node"}, config=CrossAttentionConfig(kv_cache="kv", **config),
    )


def ragged_config(**config) -> RaggedAttentionConfig:
    return RaggedAttentionConfig(num_qo_heads=4, num_kv_heads=4, head_dim=64, **config)


# --- what a config declares when it names nothing ----------------------------


def test_every_attention_config_defaults_to_auto():
    assert AttentionConfig(kv_cache="kv").backend is AttnBackend.AUTO
    assert CrossAttentionConfig(kv_cache="kv").backend is AttnBackend.AUTO
    assert ragged_config().backend is RaggedAttnBackend.AUTO


# --- resolution ----------------------------------------------------------------


def test_auto_resolves_to_flashinfer():
    assert resolve_attn_backend(AttnBackend.AUTO, CPU) is AttnBackend.FLASHINFER
    assert resolve_ragged_attn_backend(RaggedAttnBackend.AUTO, CPU) is RaggedAttnBackend.FLASHINFER


@pytest.mark.parametrize("backend", [b for b in AttnBackend if b is not AttnBackend.AUTO], ids=str)
def test_an_explicit_backend_is_kept(backend):
    assert resolve_attn_backend(backend, CPU) is backend


@pytest.mark.parametrize("backend", [b for b in RaggedAttnBackend if b is not RaggedAttnBackend.AUTO], ids=str)
def test_an_explicit_ragged_backend_is_kept(backend):
    assert resolve_ragged_attn_backend(backend, CPU) is backend


# --- builds ----------------------------------------------------------------------


@pytest.mark.parametrize("backend", [AttnBackend.AUTO, AttnBackend.FLASHINFER], ids=str)
def test_paged_attention_builds_flashinfer(backend):
    manager = AttentionManager.build(attention_spec(backend=backend), kv_info(paged_config()))
    assert type(manager) is FlashInferManager


def test_auto_is_resolved_before_the_kv_config_check():
    """The KV config a backend requires is looked up for the resolved backend,
    so AUTO over a ring cache fails the way FlashInfer would."""
    with pytest.raises(TypeError, match="'flashinfer' requires a PagedKVConfig"):
        AttentionManager.build(attention_spec(backend=AttnBackend.AUTO), kv_info(ring_config()))


def test_dense_without_a_varlen_kernel_falls_back_to_autos_backend(monkeypatch, caplog):
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", "ImportError: not installed")
    dense_module._fa3_unavailable_reason.cache_clear()
    dense_module._warn_dense_fallback.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger=dense_module.logger.name):
            manager = AttentionManager.build(attention_spec(backend=AttnBackend.DENSE), kv_info(paged_config()))
    finally:
        dense_module._fa3_unavailable_reason.cache_clear()
        dense_module._warn_dense_fallback.cache_clear()
    assert type(manager) is FlashInferManager
    assert "using the paged 'flashinfer' backend" in caplog.text


class _FakeCudaPlatform:
    def __init__(self, capability):
        self.capability = capability

    def cuda_capability(self, device=None):
        return self.capability


@pytest.mark.parametrize(
    ("capability", "has_kernel"),
    [((8, 0), True), ((8, 9), True), ((9, 0), True), ((7, 5), False), ((10, 0), False), ((10, 3), False),
     ((12, 0), False)],
    ids=str,
)
def test_dense_needs_a_kernel_for_the_gpus_capability(capability, has_kernel, monkeypatch):
    """fa3-fwd imports on any NVIDIA GPU but has kernels only for sm_80 and sm_90a."""
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", None)
    monkeypatch.setattr(dense_module, "current_platform", _FakeCudaPlatform(capability))
    dense_module._fa3_unavailable_reason.cache_clear()
    try:
        reason = dense_module._fa3_unavailable_reason(torch.device("cuda", 0))
    finally:
        dense_module._fa3_unavailable_reason.cache_clear()
    if has_kernel:
        assert reason is None
    else:
        assert reason == f"fa3-fwd has no kernel for compute capability {capability[0]}.{capability[1]}"


@pytest.mark.parametrize("backend", [AttnBackend.AUTO, AttnBackend.FLASHINFER], ids=str)
def test_cross_attention_builds_flashinfer(backend):
    manager = CrossAttentionManager.build(cross_spec(backend=backend), kv_info(paged_config()))
    assert type(manager) is FlashInferCrossManager


def test_cross_attention_rejects_a_backend_it_does_not_implement():
    with pytest.raises(ValueError, match="Unknown cross attention backend"):
        CrossAttentionManager.build(cross_spec(backend=AttnBackend.FLEX), kv_info(paged_config()))


@pytest.mark.parametrize("backend", [RaggedAttnBackend.AUTO, RaggedAttnBackend.FLASHINFER], ids=str)
@pytest.mark.parametrize(
    ("spec_class", "manager_class"),
    [
        (RaggedAttentionSpec, FlashInferRaggedManager),
        (RaggedCrossAttentionSpec, FlashInferRaggedCrossManager),
    ],
)
def test_ragged_attention_builds_flashinfer(spec_class, manager_class, backend):
    spec = spec_class(resource_key="ragged", nodes={"node"}, config=ragged_config(backend=backend))
    manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    assert type(manager) is manager_class


def _clear_fa3_caches():
    dense_module._fa3_unavailable_reason.cache_clear()
    from mstar.engine.resources.attn.ragged import dense as ragged_dense

    ragged_dense._warn_ragged_dense_fallback.cache_clear()
    ragged_dense._warn_dense_on_flashinfer.cache_clear()


@pytest.mark.parametrize(
    ("spec_class", "manager_class"),
    [
        (RaggedAttentionSpec, DenseRaggedManager),
        (RaggedCrossAttentionSpec, DenseRaggedCrossManager),
    ],
)
def test_explicit_ragged_dense_builds_when_the_kernel_is_present(spec_class, manager_class, monkeypatch):
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", None)
    _clear_fa3_caches()
    try:
        spec = spec_class(
            resource_key="ragged", nodes={"node"},
            config=ragged_config(backend=RaggedAttnBackend.DENSE),
        )
        manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    finally:
        _clear_fa3_caches()
    assert type(manager) is manager_class


@pytest.mark.parametrize(
    ("spec_class", "manager_class"),
    [
        (RaggedAttentionSpec, FlashInferRaggedManager),
        (RaggedCrossAttentionSpec, FlashInferRaggedCrossManager),
    ],
)
def test_explicit_ragged_dense_falls_back_when_the_kernel_is_missing(
    spec_class, manager_class, monkeypatch, caplog,
):
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", "ImportError: not installed")
    _clear_fa3_caches()
    try:
        spec = spec_class(
            resource_key="ragged", nodes={"node"},
            config=ragged_config(backend=RaggedAttnBackend.DENSE),
        )
        with caplog.at_level(logging.WARNING, logger="mstar.engine.resources.attn.ragged.dense"):
            manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    finally:
        _clear_fa3_caches()
    assert type(manager) is manager_class
    assert "running it on FlashInfer's ragged prefill" in caplog.text


def test_block_causal_dense_falls_back_even_with_the_kernel_present(monkeypatch, caplog):
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", None)
    _clear_fa3_caches()
    try:
        spec = RaggedBlockCausalAttentionSpec(
            resource_key="ragged", nodes={"node"}, block_size=16,
            config=ragged_config(backend=RaggedAttnBackend.DENSE),
        )
        with caplog.at_level(logging.WARNING, logger="mstar.engine.resources.attn.ragged.dense"):
            manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    finally:
        _clear_fa3_caches()
    assert type(manager) is FlashInferRaggedBlockCausalManager
    assert "no block-causal kernel" in caplog.text


# --- deployment overrides --------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [("auto", AttnBackend.AUTO), ("flashinfer", AttnBackend.FLASHINFER), ("dense", AttnBackend.DENSE)],
)
def test_yaml_names_an_attention_backend(value, expected):
    spec, cross = attention_spec(backend=AttnBackend.DENSE), cross_spec()
    kv = KVSpec(resource_key="kv", nodes={"node"}, config=paged_config())
    apply_yaml_overrides(
        [kv, spec, cross], {"resources": {"attn": {"backend": value}, "cross": {"backend": value}}},
    )
    assert spec.config.backend is expected
    assert cross.config.backend is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("auto", RaggedAttnBackend.AUTO),
        ("flashinfer", RaggedAttnBackend.FLASHINFER),
        ("dense", RaggedAttnBackend.DENSE),
    ],
)
def test_yaml_names_a_ragged_backend(value, expected):
    spec = RaggedAttentionSpec(resource_key="ragged", nodes={"node"}, config=ragged_config())
    apply_yaml_overrides([spec], {"resources": {"ragged": {"backend": value}}})
    assert spec.config.backend is expected


def test_yaml_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="'aitre' is not a valid AttnBackend"):
        attention_spec().apply_yaml_overrides(backend="aitre")
    with pytest.raises(ValueError, match="'aitre' is not a valid AttnBackend"):
        cross_spec().apply_yaml_overrides(backend="aitre")
    ragged = RaggedAttentionSpec(resource_key="ragged", nodes={"node"}, config=ragged_config())
    with pytest.raises(ValueError, match="'aitre' is not a valid RaggedAttnBackend"):
        ragged.apply_yaml_overrides(backend="aitre")


# --- ROCm: AITER by default, FlashInfer's ROCm build where AITER would be unsafe ---



@pytest.fixture
def rocm(monkeypatch):
    """A ROCm process whose AITER and FlashInfer-ROCm installs each import or not."""

    def setup(aiter: bool = True, flashinfer: bool = True, varlen: bool = True):
        monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
        monkeypatch.setattr(
            rocm_attn, "aiter_paged_unavailable_reason",
            lambda: None if aiter else "ImportError: no aiter",
        )
        monkeypatch.setattr(
            rocm_attn, "flashinfer_rocm_unavailable_reason",
            lambda: None if flashinfer else "ImportError: no flashinfer.rocm",
        )
        monkeypatch.setattr(
            rocm_ragged, "aiter_varlen_unavailable_reason",
            lambda: None if varlen else "ImportError: no aiter",
        )

    return setup


def paged(page_size: int, num_qo_heads: int = 4, num_kv_heads: int = 2) -> PagedKVConfig:
    return PagedKVConfig(
        num_layers=2, num_kv_heads=num_kv_heads, head_dim=64, num_qo_heads=num_qo_heads,
        max_seq_len=1024, max_num_pages=16, page_size=page_size,
    )


@pytest.mark.parametrize("page_size", [128, 256, 96])
def test_rocm_auto_is_aiter_where_it_masks_page_tails(rocm, page_size):
    rocm()
    assert resolve_attn_backend(AttnBackend.AUTO, CPU, page_size) is AttnBackend.AITER


@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_rocm_auto_prefers_flashinfer_where_aiter_reads_page_tails_unmasked(rocm, page_size):
    rocm()
    assert resolve_attn_backend(AttnBackend.AUTO, CPU, page_size) is AttnBackend.FLASHINFER
    rocm(aiter=False)
    assert resolve_attn_backend(AttnBackend.AUTO, CPU, page_size) is AttnBackend.FLASHINFER


@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_rocm_auto_at_a_page_aiter_reads_unmasked_needs_amds_flashinfer(rocm, page_size):
    """Without AMD's FlashInfer build, AUTO at such a page is a startup error naming
    both ways out, instead of AITER and a warning: nothing zeroes a reused page's
    tail, and capture's dummy rows leave non-finite K/V there (chatterbox and
    cosyvoice3 ship page_size 64). A config naming ``aiter`` still builds."""
    rocm(flashinfer=False)
    with pytest.raises(RuntimeError, match=rf"page_size {page_size}.*amd-flashinfer.*page_size: 128"):
        resolve_attn_backend(AttnBackend.AUTO, CPU, page_size)
    with pytest.raises(RuntimeError, match="amd-flashinfer.*page_size: 128"):
        AttentionManager.build(attention_spec(), kv_info(paged(page_size)))
    assert resolve_attn_backend(AttnBackend.AITER, CPU, page_size) is AttnBackend.AITER
    manager = AttentionManager.build(attention_spec(backend=AttnBackend.AITER), kv_info(paged(page_size)))
    assert type(manager) is AiterPagedAttentionManager


def test_rocm_auto_without_aiter_is_flashinfer(rocm):
    rocm(aiter=False)
    assert resolve_attn_backend(AttnBackend.AUTO, CPU, 128) is AttnBackend.FLASHINFER


def test_rocm_auto_with_neither_is_a_startup_error(rocm):
    rocm(aiter=False, flashinfer=False)
    with pytest.raises(RuntimeError, match="amd-aiter.*amd-flashinfer"):
        resolve_attn_backend(AttnBackend.AUTO, CPU, 128)


def test_an_explicit_backend_is_kept_on_rocm(rocm):
    rocm(aiter=False, flashinfer=False)
    for backend in AttnBackend:
        if backend is not AttnBackend.AUTO:
            assert resolve_attn_backend(backend, CPU, 128) is backend


def test_cuda_never_asks_for_the_rocm_kernels(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)

    def unexpected_import():
        raise AssertionError("a CUDA process checked for a ROCm kernel library")

    monkeypatch.setattr(rocm_attn, "aiter_paged_unavailable_reason", unexpected_import)
    monkeypatch.setattr(rocm_attn, "flashinfer_rocm_unavailable_reason", unexpected_import)
    monkeypatch.setattr(rocm_ragged, "aiter_varlen_unavailable_reason", unexpected_import)
    assert resolve_attn_backend(AttnBackend.AUTO, CPU, 64) is AttnBackend.FLASHINFER
    assert resolve_ragged_attn_backend(RaggedAttnBackend.AUTO, CPU) is RaggedAttnBackend.FLASHINFER
    assert flashinfer_kwargs(paged(128, 8, 2), "auto") == {"backend": "auto", "decode_tensor_cores": True}
    # the spec's decode kernel choice passes through on CUDA
    assert flashinfer_kwargs(paged(128, 8, 2), "auto", False)["decode_tensor_cores"] is False


@pytest.mark.parametrize(
    ("heads", "tensor_cores"), [((4, 2), False), ((24, 8), False), ((8, 8), False), ((12, 2), True)],
)
def test_flashinfer_on_rocm_is_fa2_without_tensor_cores_where_it_dispatches(rocm, heads, tensor_cores):
    rocm()
    kwargs = flashinfer_kwargs(paged(128, *heads), "auto")
    assert kwargs == {"backend": "fa2", "decode_tensor_cores": tensor_cores}
    # a backend the deployment named is kept
    assert flashinfer_kwargs(paged(128, *heads), "aiter")["backend"] == "aiter"


def test_flashinfer_on_rocm_without_the_amd_build_names_the_alternatives(rocm):
    rocm(flashinfer=False)
    with pytest.raises(RuntimeError, match="'aiter' or 'auto'"):
        AttentionManager.build(attention_spec(backend=AttnBackend.FLASHINFER), kv_info(paged(128)))


def test_rocm_builds_aiter_for_paged_and_cross_attention(rocm):
    rocm()
    manager = AttentionManager.build(attention_spec(), kv_info(paged(128)))
    assert type(manager) is AiterPagedAttentionManager
    cross = CrossAttentionManager.build(cross_spec(), kv_info(paged(128)))
    assert type(cross) is AiterCrossManager


def test_rocm_flashinfer_manager_is_pinned_to_fa2(rocm):
    rocm()
    manager = AttentionManager.build(attention_spec(), kv_info(paged(64)))
    assert type(manager) is FlashInferManager
    assert manager._wrapper_kv_kwargs["backend"] == "fa2"
    assert manager._decode_tensor_cores is False


@pytest.mark.parametrize(("heads", "tensor_cores"), [((4, 2), False), ((12, 2), True)])
def test_aiters_non_causal_fallback_takes_flashinfers_rocm_arguments(rocm, monkeypatch, heads, tensor_cores):
    """A non-causal step of several queries a row runs on AMD's FlashInfer build with the backend
    (`flashinfer_platform_backend`) and decode kernel (`select_decode_kernel`, in the manager) every
    FlashInfer manager gets on ROCm, so each rule has one home."""
    rocm()
    asked = []

    def recorded(backend):
        asked.append(backend)
        return flashinfer_platform_backend(backend)

    monkeypatch.setattr(rocm_attn, "flashinfer_platform_backend", recorded)
    manager = AttentionManager.build(attention_spec(), kv_info(paged(128, *heads)))
    assert type(manager) is AiterPagedAttentionManager
    fallback = manager._noncausal_fallback()
    assert type(fallback) is FlashInferManager and asked == ["auto"]
    assert fallback._wrapper_kv_kwargs["backend"] == "fa2"
    assert fallback._decode_tensor_cores is tensor_cores
    paged_kernel = "paged_tc" if tensor_cores else "paged_cuda"
    assert fallback._decode_choice == DecodeKernelChoice(paged_kernel, paged_kernel)


def test_rocm_flashinfer_splits_a_combined_walk_with_its_decode_kernel_choice(rocm, monkeypatch):
    """A split walk on ROCm's FlashInfer gets the mixed wrapper, sized from the
    scheduler's caps, whose decode half takes the same tensor-core choice as a
    decode step."""
    rocm()
    info = dataclasses.replace(kv_info(paged(64)), max_rows_in_combined={"prefill": 2, "decode": None})
    split = CombinedSplit("mixed", prefill_walks=("prefill",))
    manager = AttentionManager.build(attention_spec(splits=(split,)), info)
    assert type(manager) is FlashInferManager
    built = {}
    monkeypatch.setattr(flashinfer_module, "FlashInferMixedWrapper", lambda **kw: built.update(kw))
    bucket = BucketKey(graph_walk="mixed", bs=4, num_tokens=16)
    manager._cg_wrapper(SlotLease(slot=0, bucket=bucket), "main", 4, force_prefill=True)
    assert (built["use_tensor_cores"], built["backend"], built["max_prefill_rows"]) == (False, "fa2", 2)


def test_aiter_builds_for_a_split_walk(rocm):
    rocm()
    split = CombinedSplit("mixed", prefill_walks=("prefill",))
    manager = AttentionManager.build(attention_spec(splits=(split,)), kv_info(paged(128)))
    assert type(manager) is AiterPagedAttentionManager


def test_aiter_is_refused_off_rocm(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    with pytest.raises(RuntimeError, match="runs on AMD GPUs"):
        AttentionManager.build(attention_spec(backend=AttnBackend.AITER), kv_info(paged(128)))


def test_aiter_refuses_what_its_kernel_was_not_checked_for(rocm):
    rocm()
    big = PagedKVConfig(
        num_layers=1, num_kv_heads=2, head_dim=512, max_seq_len=64, max_num_pages=4, page_size=128,
    )
    with pytest.raises(ValueError, match="head_dim 512"):
        AttentionManager.build(attention_spec(backend=AttnBackend.AITER), kv_info(big))
    info = EngineResourceInfo(
        device=CPU, compute_dtype=torch.float32,
        dependencies={"kv": KVSpec(resource_key="kv", nodes={"node"}, config=paged(128))},
    )
    with pytest.raises(ValueError, match="KV dtype"):
        AttentionManager.build(attention_spec(backend=AttnBackend.AITER), info)


@pytest.mark.parametrize(
    ("varlen", "flashinfer", "expected"),
    [(True, True, RaggedAttnBackend.AITER), (False, True, RaggedAttnBackend.FLASHINFER)],
)
def test_rocm_ragged_auto(rocm, varlen, flashinfer, expected):
    rocm(varlen=varlen, flashinfer=flashinfer)
    assert resolve_ragged_attn_backend(RaggedAttnBackend.AUTO, CPU) is expected


def test_rocm_ragged_with_neither_is_a_startup_error(rocm):
    rocm(varlen=False, flashinfer=False)
    with pytest.raises(RuntimeError, match="No ragged attention backend"):
        resolve_ragged_attn_backend(RaggedAttnBackend.AUTO, CPU)


@pytest.mark.parametrize(
    ("spec_class", "manager_class"),
    [(RaggedAttentionSpec, AiterRaggedManager), (RaggedCrossAttentionSpec, AiterRaggedCrossManager)],
)
def test_rocm_ragged_builds_aiter(rocm, spec_class, manager_class):
    rocm()
    spec = spec_class(resource_key="ragged", nodes={"node"}, config=ragged_config())
    manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    assert type(manager) is manager_class


def public_surface(manager) -> dict:
    """What a model or the engine can reach on ``manager``: every public
    property or attribute with its value, every method with its parameters."""
    surface = {}
    for name in dir(manager):
        if name.startswith("_"):
            continue
        value = getattr(manager, name)
        if callable(value) and not isinstance(inspect.getattr_static(manager, name), property):
            value = [(p.name, p.kind, p.default) for p in inspect.signature(value).parameters.values()]
        surface[name] = value
    return surface


@pytest.mark.parametrize(
    ("spec_class", "manager_class"),
    [(RaggedAttentionSpec, AiterRaggedManager), (RaggedCrossAttentionSpec, AiterRaggedCrossManager)],
)
def test_rocm_ragged_managers_are_drop_ins_for_flashinfers(rocm, spec_class, manager_class):
    """Models are written against the FlashInfer managers, so whatever AUTO
    builds on ROCm has to offer the same properties, with the same values for
    the same config, and the same methods."""
    rocm()

    def build(backend):
        spec = spec_class(resource_key="ragged", nodes={"node"}, config=ragged_config(backend=backend))
        apply_yaml_overrides([spec], {"resources": {"ragged": {"max_segments_per_request": 3}}})
        return build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))

    flashinfer, rocm_default = build(RaggedAttnBackend.FLASHINFER), build(RaggedAttnBackend.AUTO)
    assert type(rocm_default) is manager_class
    expected, got = public_surface(flashinfer), public_surface(rocm_default)
    # the FlashInfer wrapper type the manager builds, not something callers use
    del expected["wrapper_class"]
    assert expected["max_segments_per_request"] == 3
    # main's FlashInfer managers take split steps and the AITER ones don't; AUTO gives a
    # node that splits DENSE instead (test_rocm_ragged_auto_is_dense_where_aiter_cant_serve)
    assert (expected.pop("supports_split_steps"), got.pop("supports_split_steps")) == (True, False)
    assert got == expected


def shard_info(splits: bool, sp: int = 1, **dependencies) -> EngineResourceInfo:
    """A node at ``sp`` SP ranks whose sequence shard ``seq`` may split its steps over them, or runs
    them copied. ``SeqShardSpec.splits`` is True on a node storing KV by head at any SP size, so the
    node's steps split only at more than one rank, as the engine's ``splitting`` reads it."""
    seq = SeqShardSpec("seq", {"node"}, ("main",), 0)
    seq.splits = splits
    joint = types.SimpleNamespace(
        tp_group=types.SimpleNamespace(world_size=1), sp_group=types.SimpleNamespace(world_size=sp),
    )
    return EngineResourceInfo(
        device=CPU, compute_dtype=torch.bfloat16, joint_comm_group=joint, dependencies={"seq": seq, **dependencies},
    )


@pytest.mark.parametrize(
    ("spec_class", "aiter_class", "dense_class"),
    [
        (RaggedAttentionSpec, AiterRaggedManager, DenseRaggedManager),
        (RaggedCrossAttentionSpec, AiterRaggedCrossManager, DenseRaggedCrossManager),
    ],
)
@pytest.mark.parametrize(("splits", "sp"), [(True, 2), (True, 1), (False, 2)])
def test_rocm_ragged_auto_is_dense_where_aiter_cant_serve(
    rocm, monkeypatch, spec_class, aiter_class, dense_class, splits, sp,
):
    """The AITER ragged managers take no split steps, so on a node that splits them AUTO
    is DENSE: the same AITER varlen through main's dense managers, which do. A node that
    runs its steps copied keeps AITER, as does one at a single SP rank whose shard would
    split (Wan2.2, LTX-2.5, MiniMax-H3 at SP 1), and a config naming ``aiter`` is kept as is."""
    rocm()
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", None)
    _clear_fa3_caches()
    try:
        spec = spec_class(resource_key="ragged", nodes={"node"}, config=ragged_config())
        spec.shard_key = "seq"
        manager = build_resource(spec, shard_info(splits, sp))
        named = spec_class(resource_key="ragged", nodes={"node"}, config=ragged_config(backend=RaggedAttnBackend.AITER))
        named.shard_key = "seq"
        kept = build_resource(named, shard_info(splits, sp))
    finally:
        _clear_fa3_caches()
    splitting = splits and sp > 1
    assert type(manager) is (dense_class if splitting else aiter_class)
    if splitting:
        assert manager.supports_split_steps, "what AUTO built loads on the splitting node"
    assert type(kept) is aiter_class


def test_rocm_key_prefix_auto_is_dense(rocm, monkeypatch):
    """There is no AITER key-prefix manager, so AUTO's AITER would end in "Unknown ragged
    key-prefix attention backend"; DENSE runs AITER's varlen over the key prefix."""
    rocm()
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", None)
    _clear_fa3_caches()
    try:
        spec = RaggedKeyPrefixAttentionSpec(resource_key="ragged", nodes={"node"}, config=ragged_config())
        manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    finally:
        _clear_fa3_caches()
    assert type(manager) is DenseRaggedKeyPrefixManager


def test_rocm_paged_auto_is_flashinfer_where_aiter_cant_serve(rocm):
    """What of an attention AITER's paged manager can't serve, AUTO gives FlashInfer on
    ROCm (`aiter_paged_refusal`), so only a config naming ``aiter`` meets the engine's
    refusal at load (`supports_split_steps`, `supports_context_parallel`, `_refuse_unread`)."""
    rocm()
    plain = paged(128)
    assert aiter_paged_refusal(attention_spec(), plain, kv_info(plain)) is None
    assert aiter_paged_refusal(attention_spec(sliding_window=64), plain, kv_info(plain)) == "a sliding window"
    assert aiter_paged_refusal(attention_spec(sm_scale=0.1), plain, kv_info(plain)) == "an sm_scale"
    placed = dataclasses.replace(plain, context_parallel=True)
    assert aiter_paged_refusal(attention_spec(), placed, kv_info(placed)) == "a context-parallel pool"
    for splits, sp, expected in ((True, 2, "steps split over 2 SP ranks"), (True, 1, None), (False, 2, None)):
        spec = attention_spec()
        spec.shard_key = "seq"
        info = shard_info(splits, sp, kv=kv_info(plain).dependencies["kv"])
        assert aiter_paged_refusal(spec, plain, info) == expected, (splits, sp)
    # each reason picks FlashInfer, and none does off ROCm's AUTO
    assert resolve_attn_backend(AttnBackend.AUTO, CPU, 128, flashinfer_for="an sm_scale") is AttnBackend.FLASHINFER
    assert resolve_attn_backend(AttnBackend.AITER, CPU, 128, flashinfer_for="an sm_scale") is AttnBackend.AITER
    # built: an sm_scale reaches FlashInfer, which reads it, instead of AITER's refusal
    manager = AttentionManager.build(attention_spec(sm_scale=0.1), kv_info(plain))
    assert type(manager) is FlashInferManager and manager._sm_scale == 0.1
    with pytest.raises(ValueError, match="ignores sm_scale"):
        AttentionManager.build(attention_spec(backend=AttnBackend.AITER, sm_scale=0.1), kv_info(plain))


@pytest.mark.parametrize(("sp", "manager_class"), [(1, AiterPagedAttentionManager), (2, FlashInferManager)])
def test_rocm_paged_auto_leaves_aiter_only_over_several_sp_ranks(rocm, sp, manager_class):
    """Cosmos3 declares its sequence shard at every SP size, and ``SeqShardSpec.splits`` is True
    for a node storing KV by head at any of them, but at one SP rank no step splits. AUTO keeps
    AITER there, which needs no amd-flashinfer (FlashInfer failed at startup without it), and
    gives FlashInfer over two ranks, which the AITER manager doesn't split over."""
    rocm(flashinfer=sp > 1)
    plain = paged(128)
    spec = attention_spec()
    spec.shard_key = "seq"
    manager = AttentionManager.build(spec, shard_info(True, sp, kv=kv_info(plain).dependencies["kv"]))
    assert type(manager) is manager_class


@pytest.mark.parametrize(
    "case", ["a sliding window", "a context-parallel pool", "steps split over 2 SP ranks", "an sm_scale"],
)
def test_rocm_auto_names_amds_flashinfer_where_it_needs_it(rocm, case):
    """Each case AITER's manager can't serve makes AUTO FlashInfer on ROCm, which only AMD's
    build runs. Without it, startup names the case and amd-flashinfer, not the advice to name
    'aiter' or 'auto' that a config naming 'flashinfer' gets (`flashinfer_platform_backend`)."""
    rocm(flashinfer=False)
    plain = paged(128)
    spec, info = attention_spec(), kv_info(plain)
    if case == "a sliding window":
        # past max_seq_len, so the pool keeps no window and the build reaches the kernel's arguments
        spec = attention_spec(sliding_window=2048)
    elif case == "an sm_scale":
        spec = attention_spec(sm_scale=0.1)
    elif case == "a context-parallel pool":
        info = kv_info(dataclasses.replace(plain, context_parallel=True))
    else:
        spec.shard_key = "seq"
        info = shard_info(True, 2, kv=info.dependencies["kv"])
    expected = rf"FlashInfer build for {re.escape(case)},.*Install amd-flashinfer"
    with pytest.raises(RuntimeError, match=expected) as raised:
        AttentionManager.build(spec, info)
    assert "name backend" not in str(raised.value)


def test_rocm_dense_fallback_takes_autos_pick_for_a_splitting_node(rocm, monkeypatch):
    """A config naming 'dense' where no varlen kernel imports runs the paged backend AUTO picks
    for it, and over two SP ranks a splitting node's pick is FlashInfer: AITER's manager takes
    no split steps, which the engine refuses at load."""
    rocm()
    monkeypatch.setattr(dense_module, "_VARLEN_IMPORT_ERROR", "ImportError: not installed")
    dense_module._fa3_unavailable_reason.cache_clear()
    dense_module._warn_dense_fallback.cache_clear()
    try:
        spec = attention_spec(backend=AttnBackend.DENSE)
        spec.shard_key = "seq"
        manager = AttentionManager.build(spec, shard_info(True, 2, kv=kv_info(paged(128)).dependencies["kv"]))
    finally:
        dense_module._fa3_unavailable_reason.cache_clear()
        dense_module._warn_dense_fallback.cache_clear()
    assert type(manager) is FlashInferManager


def capability_flags(manager) -> dict[str, bool]:
    """Every bool a resource declares about what it can do (``supports_*``,
    ``prefix_skip_safe``), which the engine reads at load to refuse a node."""
    names = [n for n in dir(type(manager)) if n.startswith("supports_") or n == "prefix_skip_safe"]
    return {n: getattr(manager, n) for n in names if isinstance(getattr(manager, n), bool)}


# What AITER's paged manager can't do that FlashInfer's can. Each is a pool or a node
# AUTO keeps on FlashInfer on ROCm, so only a config naming ``aiter`` meets the refusal.
AITER_PAGED_LACKS = {"supports_split_steps", "supports_context_parallel"}


@pytest.mark.parametrize("kind", ["paged", "cross"])
def test_rocm_paged_and_cross_managers_declare_what_flashinfers_do(rocm, kind):
    """The engine refuses at load a node whose resources lack a flag it needs
    (``supports_drop`` under a rebuild policy: Qwen3.5, Orpheus, Omni's Thinker),
    and what AUTO builds on ROCm merges without a conflict, so a flag main adds
    later fails here instead of at load on an AMD GPU."""
    rocm()
    build = AttentionManager.build if kind == "paged" else CrossAttentionManager.build
    spec = attention_spec if kind == "paged" else cross_spec
    aiter, flashinfer = (
        build(spec(backend=b), kv_info(paged(128))) for b in (AttnBackend.AUTO, AttnBackend.FLASHINFER)
    )
    assert type(aiter) is (AiterPagedAttentionManager if kind == "paged" else AiterCrossManager)
    expected, got = capability_flags(flashinfer), capability_flags(aiter)
    lacks = AITER_PAGED_LACKS if kind == "paged" else set()
    assert {n: v for n, v in got.items() if n not in lacks} == {n: v for n, v in expected.items() if n not in lacks}
    assert all(expected[n] and not got[n] for n in lacks), "a difference listed here that is gone"
    if kind == "paged":
        assert aiter.supports_drop is True
        # the node's sequence shard is a dependency, as for FlashInfer's (`AttentionManager.depends_on`)
        aiter._shard_key = flashinfer._shard_key = "seq"
        assert aiter.depends_on() == flashinfer.depends_on() == {"kv", "seq"}
    # it keeps no resident table, so a resident node runs its steps without one, and the
    # base class's resident query packing (FlashInfer's `_resident_qo_indptr`) is never reached
    assert aiter.resident_refusal() is not None


def test_yaml_names_the_aiter_backends():
    spec = attention_spec()
    spec.apply_yaml_overrides(backend="aiter")
    assert spec.config.backend is AttnBackend.AITER
    ragged = RaggedAttentionSpec(resource_key="ragged", nodes={"node"}, config=ragged_config())
    ragged.apply_yaml_overrides(backend="aiter")
    assert ragged.config.backend is RaggedAttnBackend.AITER


def test_rocm_block_causal_auto_builds_flashinfer(rocm):
    """AITER's varlen has no block-causal case, so AUTO sends it to FlashInfer."""
    rocm()
    spec = RaggedBlockCausalAttentionSpec(
        resource_key="ragged", nodes={"node"}, config=ragged_config(), block_size=4,
    )
    manager = build_resource(spec, EngineResourceInfo(device=CPU, compute_dtype=torch.bfloat16))
    assert type(manager) is FlashInferRaggedBlockCausalManager


def test_rocm_auto_with_a_window_builds_flashinfer(rocm):
    """AITER's kernel reads no windowed pool, so AUTO resolves once to FlashInfer."""
    rocm()
    manager = AttentionManager.build(attention_spec(sliding_window=2048), kv_info(paged(128)))
    assert type(manager) is FlashInferManager
