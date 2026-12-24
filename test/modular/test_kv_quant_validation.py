"""A quantized pool that some owner can't serve is refused by ``validate_deployment``, before any worker starts.

Each refusal comes from the owner of the decision: the state adapter for which pools a state-contract Array declares,
the pool's layout for what its pages store on the node's SP ranks, and every resource over the pool for what it
reads. A pool off the contract can be written or read from a model's forward, where no format is asked. Until a
reader lists fp8, every fp8 deployment is refused by its reader, and none fails later on a worker.
"""

import pytest
import yaml
from test_startup_graph_validation import ROOT, _qwen3_asr
from test_state_build_specs import _gdn
from test_validate_deployment import _cfg, _mla_llm, _Model, _paged_llm, _problems, _refused, _shard

from mstar.engine.state import Array, Attend, Bidirectional, Causal, KVEntry, KVFormatName, PagedNHD, Read, Window
from mstar.model.base import KVLabel

FP8 = {"kv": {"quant": {"format": "fp8_e4m3fn"}}}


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
    """Each group's pages take the layer's scale rows, so the layout stores fp8 and only the attentions refuse."""
    windowed = _kv(local=Read(mask=Window(4), op=Attend(q_heads=8), layers={2}),
                   full=Read(mask=Causal(), op=Attend(q_heads=8), layers={0, 1, 3}))
    problems = _problems(_Declaring(windowed), _cfg(tmp_path, resources=FP8))
    assert not any("don't store" in problem for problem in problems), problems
    assert any("reads it in bfloat16, float16, float32, float64 only" in problem for problem in problems), problems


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
    _refused(_Declaring(_kv()), _cfg(tmp_path, resources=FP8),
             r"resources\.kv: quant stores the pool in fp8_e4m3fn, and resource 'attn' \(AttentionSpec\) reads it in "
             r"bfloat16, float16, float32, float64 only")


def test_a_recurrent_pool_over_the_pool_reads_no_stored_value(tmp_path):
    """Its snapshots are keyed by the pool's pages, so only the attention refuses."""
    _refused(_Declaring(_kv(layers=frozenset({2, 5, 7, 9})), _gdn()), _cfg(tmp_path, resources=FP8),
             r"resource 'attn' \(AttentionSpec\) reads it in bfloat16, float16, float32, float64 only")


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
    problems = _problems(model, _cfg(tmp_path, resources=FP8))
    assert not any("CrossAttentionSpec" in problem for problem in problems), problems
    assert any("resource 'attn' (AttentionSpec) reads it in" in problem for problem in problems), problems


def test_qwen3_asrs_decoder_cache_is_refused_by_its_attention(tmp_path, monkeypatch):
    """The shipped Qwen3 decoder on the contract: its RoPE resource reads no stored value, so only the attention
    refuses."""
    config = yaml.safe_load((ROOT / "configs/qwen3_asr.yaml").read_text())
    config["resources"]["kv_cache"]["quant"] = {"format": "fp8_e4m3fn", "scales": "unit"}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config))
    _refused(_qwen3_asr(config["model"], {}, tmp_path, monkeypatch), str(path),
             r"resources\.kv_cache: quant stores the pool in fp8_e4m3fn, and resource '\w+' \(AttentionSpec\) reads "
             r"it in bfloat16, float16, float32, float64 only")


def test_a_state_op_names_plain_formats_only_since_its_target_carries_no_scales():
    with pytest.raises(ValueError, match=r"PagedNHD.kv_formats names \['fp8_e4m3fn'\], and a state op's target carries "
                                         r"no scales"):
        PagedNHD(kv_formats={KVFormatName.FP8_E4M3FN})
