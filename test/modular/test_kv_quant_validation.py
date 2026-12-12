"""A quantized pool that some owner can't serve is refused by ``validate_deployment``, before any worker starts.

Each refusal comes from the owner of the decision: the state adapter for which pools a state-contract Array declares,
the pool for what its pages store on the node's SP ranks and whether this GPU writes e4m3, and every resource over the
pool for what it reads. A pool off the contract can be written or read from a model's forward, where no format is
asked.

FlashInfer's paged attention reads fp8 pages on fa2 alone, with the scales folded around its kernels. Validation
refuses every other reader and setting, and names what blocks fp8, so none of them fails later on a worker.
"""

import re

import pytest
import yaml
from test_startup_graph_validation import ROOT, _qwen3_5, _qwen3_asr, _validate
from test_state_build_specs import _gdn
from test_validate_deployment import _cfg, _mla_llm, _Model, _paged_llm, _problems, _refused, _shard

from mstar import platforms
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttnBackend, BlockCausalAttentionSpec
from mstar.engine.resources.dsa.config import DSAConfig, DSASpec
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.state import Array, Attend, Bidirectional, Causal, KVEntry, KVFormatName, PagedNHD, Read, Window
from mstar.model.base import KVLabel
from mstar.platforms import CudaPlatform, RocmPlatform

FP8 = {"kv": {"quant": {"format": "fp8_e4m3fn"}}}
FA2 = {"backend": "flashinfer", "flashinfer_backend": "fa2"}
READS_PLAIN = (r"resources\.kv: quant stores the pool in fp8_e4m3fn, and resource 'attn' \(AttentionSpec\) reads it in "
               r"bfloat16, float16, float32, float64 only")


class _StubCuda(CudaPlatform):
    """An NVIDIA GPU of compute capability ``capability``, with no device to ask."""

    def __init__(self, capability: tuple[int, int]):
        self.capability = capability

    def cuda_capability(self, device=None):
        return self.capability


@pytest.fixture
def gpu(monkeypatch):
    """The conductor's GPU, which validation reads: an H200 unless a test sets another."""

    def on(platform):
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)

    on(_StubCuda((9, 0)))
    return on


class _Declaring(_Model):
    """Declares ``arrays`` through the state contract, with labels for each of its ``pools``."""

    def __init__(self, *arrays, pools=("kv",), **kw):
        super().__init__(kv_labels={pool: {"main": KVLabel()} for pool in pools}, **kw)
        self.arrays = list(arrays)

    def declare_state(self):
        return self.arrays


def _kv(layers=frozenset({0, 1, 2, 3}), **reads) -> Array:
    return Array("kv", nodes={"llm"}, layers=layers, entry=KVEntry(heads=4, head_dim=16), max_len=64,
                 reads=reads or {"attn": Read(mask=Causal(), op=Attend(q_heads=8))})


def test_a_hand_written_pool_is_refused_since_its_writes_and_reads_skip_the_contract(tmp_path):
    _refused(_paged_llm(), _cfg(tmp_path, resources=FP8),
             r"resources\.kv: quant stores the pool in fp8_e4m3fn, and only a pool a state-contract Array declares can "
             r"be quantized")


def test_an_mla_pool_is_refused_by_its_layout(tmp_path):
    problems = _problems(_mla_llm(), _cfg(tmp_path, resources=FP8))
    assert "resources.kv: quant stores the pool in fp8_e4m3fn, which its MLA pages don't store. They store bfloat16, " \
           "float16, float32, float64" in problems, problems


def test_a_pool_of_full_and_sliding_layers_is_left_to_its_readers(tmp_path):
    """Each group's pages take the layer's scale rows, so the layout stores fp8 and only the windowed attention
    refuses."""
    windowed = _kv(local=Read(mask=Window(4), op=Attend(q_heads=8), layers={2}),
                   full=Read(mask=Causal(), op=Attend(q_heads=8), layers={0, 1, 3}))
    problems = _problems(_Declaring(windowed), _cfg(tmp_path, resources=FP8))
    assert [problem for problem in problems if "fp8" in problem] == [
        "resources.kv: quant stores the pool in fp8_e4m3fn, and resource 'local' (AttentionSpec) reads it in bfloat16, "
        "float16, float32, float64 only (sliding_window: 4, whose plans no GPU run has read fp8 pages through)"
    ], problems


def test_a_pool_stored_by_head_over_two_sp_ranks_is_refused_by_its_layout(tmp_path):
    """Its heads split over TP and SP, while each rank takes its TP rank's scale rows."""
    group = {"node_names": ["llm"], "ranks": [0, 1], "sp_size": 2}
    model = _Declaring(_kv(), specs=[_shard()], tp_enabled_nodes=["llm"])
    problems = _problems(model, _cfg(tmp_path, [group], resources=FP8))
    assert any("which its NHD pages stored by head over 2 SP ranks don't store" in problem for problem in problems), (
        problems
    )


def test_a_pool_placed_by_position_over_two_sp_ranks_is_left_to_its_readers(tmp_path):
    """Placed by position, its heads split over TP alone, so each rank's scale rows are its TP rank's."""
    group = {"node_names": ["llm"], "ranks": [0, 1], "sp_size": 2}
    resources = {"kv": {**FP8["kv"], "context_parallel": True}}
    _refused(_Declaring(_kv(), tp_enabled_nodes=["llm"]), _cfg(tmp_path, [group], resources=resources),
             r"resource 'attn' \(AttentionSpec\) reads it in bfloat16, float16, float32, float64 only")


def test_a_declared_pool_is_refused_by_an_attention_that_reads_plain_formats_only(tmp_path):
    _refused(_Declaring(_kv()), _cfg(tmp_path, resources={**FP8, "attn": {"backend": "dense"}}),
             r"resources\.kv: quant stores the pool in fp8_e4m3fn, and resource 'attn' \(AttentionSpec\) reads it in "
             r"bfloat16, float16, float32, float64 only")


def test_a_recurrent_pool_over_the_pool_reads_no_stored_value(tmp_path, gpu):
    """Its snapshots are keyed by the pool's pages, so the deployment validates."""
    _validate(_Declaring(_kv(layers=frozenset({2, 5, 7, 9})), _gdn()), _cfg(tmp_path, resources=FP8))


def test_a_cross_attention_array_is_refused_by_its_reader(tmp_path):
    context = Array("ctx", nodes={"llm"}, layers={2, 3}, entry=KVEntry(heads=4, head_dim=16), max_len=64,
                    reads={"x": Read(mask=Bidirectional(), op=Attend(q_heads=8), queries="kv")})
    model = _Declaring(_kv(layers=frozenset({0, 1})), context, pools=("kv", "ctx"))
    _refused(model, _cfg(tmp_path, resources={"ctx": FP8["kv"]}),
             r"resources\.ctx: quant stores the pool in fp8_e4m3fn, and resource 'x' \(CrossAttentionSpec\) reads it "
             r"in bfloat16, float16, float32, float64 only")


def test_a_cross_attention_reads_only_the_packing_of_the_pool_its_queries_come_from(tmp_path):
    """Its queries' pool gives the step its rows, so a quantized decoder pool is refused by the decoder's attention
    alone."""
    context = Array("ctx", nodes={"llm"}, layers={2, 3}, entry=KVEntry(heads=4, head_dim=16), max_len=64,
                    reads={"x": Read(mask=Bidirectional(), op=Attend(q_heads=8), queries="kv")})
    model = _Declaring(_kv(layers=frozenset({0, 1})), context, pools=("kv", "ctx"))
    problems = _problems(model, _cfg(tmp_path, resources={**FP8, "attn": {"backend": "dense"}}))
    assert not any("CrossAttentionSpec" in problem for problem in problems), problems
    assert any("resource 'attn' (AttentionSpec) reads it in" in problem for problem in problems), problems


def test_qwen3_asrs_decoder_cache_validates_in_fp8(tmp_path, monkeypatch, gpu):
    """The shipped Qwen3 decoder on the contract: its RoPE resource reads no stored value, and its attention is
    FlashInfer's."""
    config = yaml.safe_load((ROOT / "configs/qwen3_asr.yaml").read_text())
    config["resources"]["kv_cache"]["quant"] = {"format": "fp8_e4m3fn", "scales": "unit"}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config))
    _validate(_qwen3_asr(config["model"], {}, tmp_path, monkeypatch), str(path))


def test_a_state_op_names_plain_formats_only_since_its_target_carries_no_scales():
    with pytest.raises(ValueError, match=r"PagedNHD.kv_formats names \['fp8_e4m3fn'\], and a state op's target carries "
                                         r"no scales"):
        PagedNHD(kv_formats={KVFormatName.FP8_E4M3FN})



def test_a_declared_pool_read_by_flashinfer_on_fa2_validates_from_sm89(tmp_path, gpu):
    gpu(_StubCuda((8, 9)))
    _validate(_Declaring(_kv()), _cfg(tmp_path, resources={**FP8, "attn": FA2}))


def test_qwen3_5s_shipped_config_validates_with_an_fp8_pool_read_by_flashinfer_on_fa2(tmp_path, monkeypatch, gpu):
    """Its KV pool is an Array of its full-attention layers. Its GDN state is a pool of its own, which keys snapshots by
    the KV pool's pages and reads none of them. The model turns decode_fmha on, so the deployment turns it off."""
    config = yaml.safe_load((ROOT / "configs/qwen3_5_0.8b.yaml").read_text())
    config["resources"]["kv_cache"] = {"quant": {"format": "fp8_e4m3fn", "scales": "unit"}}
    config["resources"]["attn"] = {**FA2, "decode_fmha": False}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config))
    _validate(_qwen3_5(config["model"], {}, tmp_path, monkeypatch), str(path))


def test_an_attention_left_on_auto_validates(tmp_path, gpu):
    """``auto`` is FlashInfer on every host that writes e4m3, and FlashInfer's ``auto`` plans fa2 over an fp8 pool."""
    _validate(_Declaring(_kv()), _cfg(tmp_path, resources=FP8))


@pytest.mark.parametrize("attn, why", [
    ({**FA2, "backend": "dense"}, "backend: dense, needs flashinfer or auto"),
    ({**FA2, "flashinfer_backend": "fa3"}, "flashinfer_backend: fa3, needs fa2 or auto"),
    ({**FA2, "decode_fmha": True}, "decode_fmha: true, whose wrapper is built for bf16 pages only"),
], ids=["dense", "fa3", "decode_fmha"])
def test_an_attention_on_another_backend_or_kernel_is_refused_saying_which(attn, why, tmp_path, gpu):
    _refused(_Declaring(_kv()), _cfg(tmp_path, resources={**FP8, "attn": attn}), rf"{READS_PLAIN} \({why}\)$")


@pytest.mark.parametrize("span, refused", [(2, True), (1, False)], ids=["verifies", "doesnt_verify"])
def test_verify_steps_named_on_fa3_are_refused_over_an_fp8_pool(span, refused):
    """FA3's paged kernel reads 16-bit pages. ``auto`` verifies an fp8 pool on FlashInfer instead."""
    spec = AttentionSpec("attn", {"llm"}, AttentionConfig("kv", verify_span=span, verify_backend="fa3"))
    pool = PagedKVConfig(num_layers=1, num_kv_heads=4, head_dim=16, max_seq_len=64, max_num_pages=8, page_size=16)
    assert any("verify_backend: fa3" in why for why in spec.kv_format_refusals(pool)) is refused


def test_flashinfer_over_a_context_parallel_pool_is_refused_saying_so(tmp_path, gpu):
    resources = {"kv": {**FP8["kv"], "context_parallel": True}, "attn": FA2}
    problems = _problems(_Declaring(_kv()), _cfg(tmp_path, resources=resources))
    why = "context_parallel: true, whose attention doesn't fold the scales"
    assert any(re.search(rf"{READS_PLAIN} \({why}\)$", problem) for problem in problems), problems


@pytest.mark.parametrize("platform, why", [
    (RocmPlatform(), "the scatter casts to e4m3 on an NVIDIA GPU of compute capability 8.9 or newer"),
    (_StubCuda((8, 0)),
     "the scatter casts to e4m3 on an NVIDIA GPU of compute capability 8.9 or newer, and this one is 8.0"),
], ids=["rocm", "sm80"])
def test_a_gpu_that_doesnt_write_e4m3_is_refused_by_the_pool_saying_which(platform, why, tmp_path, gpu):
    gpu(platform)
    _refused(_Declaring(_kv()), _cfg(tmp_path, resources={**FP8, "attn": FA2}),
             rf"resources\.kv: quant stores the pool in fp8_e4m3fn, which this GPU can't write: {re.escape(why)}$")


def test_every_setting_that_blocks_fp8_is_named(tmp_path, gpu):
    attn = {"backend": "dense", "flashinfer_backend": "fa3", "decode_fmha": True}
    problems = _problems(_Declaring(_kv()), _cfg(tmp_path, resources={**FP8, "attn": attn}))
    for why in ("backend: dense, needs flashinfer or auto", "flashinfer_backend: fa3, needs fa2 or auto",
                "decode_fmha: true, whose wrapper is built for bf16 pages only"):
        assert any(re.search(rf"{READS_PLAIN} \({why}\)$", problem) for problem in problems), (why, problems)


def test_a_block_causal_attention_is_refused_even_on_flashinfer_fa2(tmp_path, gpu):
    block = BlockCausalAttentionSpec(
        "attn", {"llm"}, AttentionConfig("kv", backend=AttnBackend.FLASHINFER, flashinfer_backend="fa2"), block_size=4,
    )
    problems = _problems(_paged_llm(block), _cfg(tmp_path, resources=FP8))
    assert "resources.kv: quant stores the pool in fp8_e4m3fn, and resource 'attn' (BlockCausalAttentionSpec) reads " \
           "it in bfloat16, float16, float32, float64 only (no GPU run has read fp8 pages through block-causal plans)" \
           in problems, problems


def test_a_dsa_resource_over_an_mla_pool_is_refused(tmp_path, gpu):
    model = _mla_llm()
    model._specs.append(DSASpec("dsa", {"llm"}, DSAConfig("kv", topk=4)))
    problems = _problems(model, _cfg(tmp_path, resources=FP8))
    assert "resources.kv: quant stores the pool in fp8_e4m3fn, and resource 'dsa' (DSASpec) reads it in bfloat16, " \
           "float16, float32, float64 only" in problems, problems
