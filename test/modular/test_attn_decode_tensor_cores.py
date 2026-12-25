"""An attention picks FlashInfer's tensor-core or CUDA-core decode kernel by its
query heads per KV head, a deployment can override it, and the choice reaches
every decode wrapper its manager builds.

CPU only: the wrapper classes are replaced by recorders, so nothing imports
FlashInfer.
"""

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.attn import cross as cross_mod
from mstar.engine.resources.attn import flashinfer as fi_mod
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttnBackend,
    CrossAttentionConfig,
    CrossAttentionSpec,
)
from mstar.engine.resources.attn.cross import CrossAttentionManager
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig
from mstar.engine.resources.step import BucketKey, SlotLease


class _Recorder:
    """Stands in for a FlashInfer wrapper class: keeps its kwargs."""

    built: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        type(self).built.append(self)


class _Decode(_Recorder):
    built = []


class _Prefill(_Recorder):
    built = []


class _Mixed(_Recorder):
    built = []


@pytest.fixture(autouse=True)
def _recorders(monkeypatch):
    monkeypatch.setenv("MSTAR_WORKSPACE_BUFFER_MB", "1")
    for cls in (_Decode, _Prefill, _Mixed):
        cls.built = []
    for mod in (fi_mod, cross_mod):
        monkeypatch.setattr(mod, "FlashInferDecodeWrapper", _Decode)
        monkeypatch.setattr(mod, "FlashInferPrefillWrapper", _Prefill)
    monkeypatch.setattr(fi_mod, "FlashInferMixedWrapper", _Mixed)


def _kv(num_qo_heads=4, num_kv_heads=2):
    return PagedKVConfig(num_layers=1, num_kv_heads=num_kv_heads, num_qo_heads=num_qo_heads, head_dim=64,
                         max_seq_len=256, max_num_pages=8, page_size=16)


def _info(kv):
    spec = KVSpec(resource_key="kv", nodes={"n"}, config=kv)
    return EngineResourceInfo(
        device=torch.device("cpu"), compute_dtype=torch.bfloat16, dependencies={"kv": spec, "ctx": spec},
    )


@pytest.mark.parametrize("flag, heads, expected", [
    (None, (2, 2), False), (None, (4, 2), False), (None, (6, 2), True), (None, (8, 2), True),
    (True, (4, 2), True), (False, (8, 2), False),
])
def test_self_attention_picks_its_decode_kernel_by_heads_unless_told(flag, heads, expected):
    spec = AttentionSpec(resource_key="attn", nodes={"n"}, config=AttentionConfig(
        kv_cache="kv", backend=AttnBackend.FLASHINFER,
    ))
    if flag is not None:
        spec.apply_yaml_overrides(decode_tensor_cores=flag)
    manager = AttentionManager.build(spec, _info(_kv(*heads)))
    manager._eager_wrapper("text", is_decode=True, slot=0)
    lease = SlotLease(slot=0, bucket=BucketKey(graph_walk="decode", bs=4, num_tokens=4))
    manager._cg_wrapper(lease, "text", num_rows=4, force_prefill=False)
    assert [w.kwargs["use_tensor_cores"] for w in _Decode.built] == [expected, expected]


def test_a_split_walks_mixed_wrapper_takes_the_flag():
    from mstar.engine.resources.spec import CombinedSplit

    split = CombinedSplit(combined_walk="mixed", prefill_walks=("prefill",))
    manager = fi_mod.FlashInferManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=torch.bfloat16, kv_config=_kv(),
        splits=(split,), decode_tensor_cores=False,
    )
    lease = SlotLease(slot=0, bucket=BucketKey(graph_walk="mixed", bs=4, num_tokens=16))
    manager._cg_wrapper(lease, "text", num_rows=4, force_prefill=False)
    assert _Mixed.built[0].kwargs["use_tensor_cores"] is False


@pytest.mark.parametrize("flag, heads, expected", [
    (None, (2, 2), False), (None, (8, 2), True), (True, (2, 2), True), (False, (8, 2), False),
])
def test_cross_attention_picks_its_decode_kernel_by_heads_unless_told(flag, heads, expected):
    spec = CrossAttentionSpec(resource_key="xattn", nodes={"n"}, config=CrossAttentionConfig(
        kv_cache="ctx", query_kv_cache="kv", backend=AttnBackend.FLASHINFER,
    ))
    if flag is not None:
        spec.apply_yaml_overrides(decode_tensor_cores=flag)
    manager = CrossAttentionManager.build(spec, _info(_kv(*heads)))
    manager._wrapper_for("text", None, num_rows=2, slot=0, decode=True)
    lease = SlotLease(slot=0, bucket=BucketKey(graph_walk="decode", bs=2, num_tokens=2))
    manager._wrapper_for("text", lease, num_rows=2, slot=0, decode=True)
    assert [w.kwargs["use_tensor_cores"] for w in _Decode.built] == [expected, expected]


@pytest.mark.parametrize("spec_cls,config", [
    (AttentionSpec, AttentionConfig(kv_cache="kv")),
    (CrossAttentionSpec, CrossAttentionConfig(kv_cache="ctx")),
])
def test_a_flag_that_is_not_a_yaml_boolean_is_refused(spec_cls, config):
    spec = spec_cls(resource_key="a", nodes={"n"}, config=config)
    with pytest.raises(ValueError, match="decode_tensor_cores must be true or false"):
        spec.apply_yaml_overrides(decode_tensor_cores="false")


def test_cross_attention_replans_a_new_split_of_the_same_pages():
    """Two steps over the same concatenated context pages and last-page
    lengths, split between the rows differently, are different plans: a
    skipped re-plan would keep the old split and a row would attend another's
    context."""
    from mstar.engine.resources.attn.config import AttentionStep
    from mstar.engine.resources.kv.plan import SequenceView
    from mstar.engine.resources.step import Segment, StepContext

    spec = CrossAttentionSpec(resource_key="xattn", nodes={"n"}, config=CrossAttentionConfig(
        kv_cache="ctx", backend=AttnBackend.FLASHINFER,
    ))
    manager = CrossAttentionManager.build(spec, _info(_kv()))
    plans = []
    wrapper = SimpleNamespace(plan=lambda **kw: plans.append(kw["paged_kv_indptr"].tolist()))
    manager._wrapper_for = lambda *args, **kwargs: ("slot", wrapper)
    step = AttentionStep(segments=(Segment("a", "main", 1), Segment("b", "main", 1)))
    label = manager._context_label
    for a_pages, b_pages in (([1, 2], [3]), ([1], [2, 3])):
        views = [
            SequenceView(rid, label, pages, 16 * len(pages), 0)
            for rid, pages in (("a", a_pages), ("b", b_pages))
        ]
        ctx = StepContext(
            request_ids=("a", "b"), graph_walk="decode", slot=0, capture=False,
            plan_results={"ctx": {label: SimpleNamespace(columns=None, views=views)}},
        )
        manager.plan(step, ctx)
    assert plans == [[0, 2, 3], [0, 1, 3]]
