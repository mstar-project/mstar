"""A deployment quantizes a paged pool with ``resources.<key>.quant``, and every process reads the block itself.

The conductor, the API server's data workers and every worker apply the same overrides, so a scales file that changes
between their reads would leave TP ranks dividing by different scales. Each problem with the block or its scales file
is a ValueError when the overrides are applied, which validation reports beside the deployment's other problems
instead of a worker failing at build.
"""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_validate_deployment import _cfg, _paged_llm, _refused

from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttnBackend
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig, quant_digests
from mstar.engine.resources.kv.format import Fp8KV, PlainKV
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.position.config import PositionConfig, PositionSpec
from mstar.engine.resources.sequence_shard import SeqShardSpec
from mstar.testing_utils.engine import make_engine
from mstar.testing_utils.model import StubModel
from mstar.testing_utils.resource import make_resource
from mstar.worker import engine_manager

LAYERS, HEADS = 2, 4


def _config(**quant) -> PagedKVConfig:
    cfg = PagedKVConfig(num_layers=LAYERS, num_kv_heads=HEADS, head_dim=8, max_seq_len=64, max_num_pages=4,
                        page_size=16)
    if quant:
        cfg.apply_yaml_overrides(quant=quant)
    return cfg


def _scales_file(path, **tensors) -> str:
    tensors = {"k_scale": torch.full((LAYERS, HEADS), 0.5), "v_scale": torch.full((LAYERS, HEADS), 2.0), **tensors}
    save_file({key: value for key, value in tensors.items() if value is not None}, str(path))
    return str(path)


class _StubTransfer:
    """Moves no bytes."""

    def __init__(self, *args, **kwargs):
        pass


def _kv(cfg: PagedKVConfig, monkeypatch) -> KVManager:
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    return KVManager(cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
                     device=torch.device("cpu"), dtype=torch.bfloat16)


@pytest.mark.parametrize("quant", [{"scales": "unit"}, {}], ids=["unit", "default"])
def test_unit_scales_divide_every_layer_and_head_by_one(quant):
    stored = _config(format="fp8_e4m3fn", **quant).quant
    assert stored.k_scale.tolist() == stored.v_scale.tolist() == [[1.0] * HEADS] * LAYERS
    assert stored.digest == fingerprint("fp8_e4m3fn", "unit"), "unit scales should hash as unit, not as their values"


def test_a_scales_file_gives_each_layer_and_head_its_scale(tmp_path):
    k_scale = torch.arange(1, LAYERS * HEADS + 1, dtype=torch.float32).view(LAYERS, HEADS)
    stored = _config(format="fp8_e4m3fn", scales={"path": _scales_file(tmp_path / "s.safetensors", k_scale=k_scale)})
    assert torch.equal(stored.quant.k_scale, k_scale) and torch.equal(stored.quant.v_scale, torch.full_like(k_scale, 2))


def test_the_same_values_in_two_files_give_one_digest(tmp_path):
    one = _config(format="fp8_e4m3fn", scales={"path": _scales_file(tmp_path / "a.safetensors")}).quant
    two = _config(format="fp8_e4m3fn", scales={"path": _scales_file(tmp_path / "b.safetensors", extra=torch.ones(1))})
    other = _config(format="fp8_e4m3fn", scales={"path": _scales_file(
        tmp_path / "c.safetensors", v_scale=torch.full((LAYERS, HEADS), 3.0))}).quant
    assert one.digest == two.quant.digest, "the digest should follow the values, not the file"
    assert one.digest != other.digest, "pools with different scales would share prefix pages"


@pytest.mark.parametrize("quant, refusal", [
    ({"format": "fp8_e5m2"}, r"quant.format is 'fp8_e5m2', and the quantized formats are fp8_e4m3fn"),
    ({"format": "bfloat16"}, r"quant.format is 'bfloat16'"),
    ({"scales": "unit"}, r"quant takes `format` and `scales`"),
    ({"format": "fp8_e4m3fn", "scale": "unit"}, r"quant takes `format` and `scales`"),
    ({"format": "fp8_e4m3fn", "scales": "per_tensor"}, r"quant.scales is 'per_tensor', and it takes `unit` or"),
    ({"format": "fp8_e4m3fn", "scales": {"file": "s.safetensors"}}, r"quant.scales is \{'file'"),
    ({"format": ["fp8_e4m3fn"]}, r"quant.format is \['fp8_e4m3fn'\], and the quantized formats are"),
], ids=["format", "plain_format", "no_format", "key", "scale_kind", "scales_key", "list_format"])
def test_a_quant_block_with_an_unknown_key_format_or_scale_kind_is_refused(quant, refusal):
    with pytest.raises(ValueError, match=refusal):
        _config().apply_yaml_overrides(quant=quant)


@pytest.mark.parametrize("tensors, refusal", [
    ({"v_scale": None}, r"has no v_scale, only \['k_scale'\]"),
    ({"v_scale": torch.ones(LAYERS, HEADS, dtype=torch.float16)}, r"holds v_scale as \[2, 4\] of torch.float16"),
    ({"k_scale": torch.ones(LAYERS, 2 * HEADS)}, r"holds k_scale as \[2, 8\] of torch.float32, and the pool takes "
                                                  r"\[2, 4\] of torch.float32"),
    ({"k_scale": torch.zeros(LAYERS, HEADS)}, "holds a k_scale entry that isn't finite and positive"),
    ({"k_scale": -torch.ones(LAYERS, HEADS)}, "holds a k_scale entry that isn't finite and positive"),
    ({"v_scale": torch.tensor([[1.0, 1.0, float("inf"), 1.0]] * LAYERS)}, "holds a v_scale entry that isn't finite"),
    ({"v_scale": torch.tensor([[1.0, 1.0, float("nan"), 1.0]] * LAYERS)}, "holds a v_scale entry that isn't finite"),
], ids=["missing_key", "dtype", "shape", "zero", "negative", "inf", "nan"])
def test_a_scales_file_the_pool_cant_take_is_refused(tensors, refusal, tmp_path):
    path = _scales_file(tmp_path / "s.safetensors", **tensors)
    with pytest.raises(ValueError, match=f"quant.scales.path '{path}' {refusal}"):
        _config().apply_yaml_overrides(quant={"format": "fp8_e4m3fn", "scales": {"path": path}})


@pytest.mark.parametrize("contents", [None, b"not a safetensors file"], ids=["missing", "unparseable"])
def test_a_scales_file_that_cant_be_read_is_reported_as_a_problem(contents, tmp_path):
    path = tmp_path / "s.safetensors"
    if contents is not None:
        path.write_bytes(contents)
    quant = {"format": "fp8_e4m3fn", "scales": {"path": str(path)}}
    _refused(_paged_llm(), _cfg(tmp_path, resources={"kv": {"quant": quant}}),
             rf"resources\.kv: quant\.scales\.path '{path}' can't be read as safetensors")


def test_a_paged_pool_refusing_an_fp8_dtype_points_to_quant():
    advice = r"To store K and V in fp8, set `quant: \{format: fp8_e4m3fn\}`"
    with pytest.raises(ValueError, match=rf"a quantized dtype.*{advice}"):
        _config().apply_yaml_overrides(dtype="float8_e4m3fn")


def test_a_quantized_pool_stores_fp8_under_its_digest_and_a_plain_one_stores_its_dtype(tmp_path, monkeypatch):
    plain = _kv(_config(), monkeypatch)
    unit = _kv(_config(format="fp8_e4m3fn"), monkeypatch)
    static = _kv(_config(format="fp8_e4m3fn", scales={"path": _scales_file(tmp_path / "s.safetensors")}), monkeypatch)
    assert isinstance(plain.kv_cache.format, PlainKV) and plain.kv_cache.tensor.dtype == torch.bfloat16
    assert isinstance(unit.kv_cache.format, Fp8KV) and unit.kv_cache.tensor.dtype == torch.float8_e4m3fn
    assert static.kv_cache.format.k_scale.tolist() == [[0.5] * HEADS] * LAYERS
    roots = {plain.fingerprint(), unit.fingerprint(), static.fingerprint()}
    assert len(roots) == 3, "pools that store different bytes would share prefix pages"


def test_a_pool_whose_pages_cant_store_its_format_is_refused_where_it_is_built(monkeypatch):
    """The build asks what validation asks, so an MLA pool never writes e4m3 with no scale, which stores NaN past
    448."""
    cfg = PagedKVConfig(num_layers=LAYERS, num_kv_heads=1, head_dim=12, max_seq_len=64, max_num_pages=4, page_size=16,
                        layout=KVLayout.MLA, kv_lora_rank=8, qk_rope_head_dim=4)
    cfg.apply_yaml_overrides(quant={"format": "fp8_e4m3fn"})
    with pytest.raises(ValueError, match=r"KV kv: quant stores the pool in fp8_e4m3fn, which its MLA pages don't"):
        _kv(cfg, monkeypatch)


def _build_with(read: KVSpec, conductor_quant_digests, monkeypatch):
    monkeypatch.setattr(engine_manager, "deployment_setup", lambda *args: None)
    monkeypatch.setattr(engine_manager, "serving_resources", lambda *args: [read])
    monkeypatch.setattr(engine_manager, "deployment_precisions", lambda *args: pytest.fail("built past the check"))
    model = SimpleNamespace(declare_state=list, kernel_settings=dict, get_graph_walk_graphs=dict,
                            get_combined_graph_walks=dict)
    engine_manager.EngineManager.build(
        {"LLM"}, torch.device("cpu"), {}, None, SimpleNamespace(my_entity_id="w0"), model, None,
        conductor_digests={}, conductor_quant_digests=conductor_quant_digests,
    )


def test_a_worker_whose_scales_file_changed_since_the_conductor_read_it_refuses_before_it_builds(tmp_path, monkeypatch):
    path = _scales_file(tmp_path / "s.safetensors")
    spawned = quant_digests([KVSpec("kv", {"LLM"}, _config(format="fp8_e4m3fn", scales={"path": path}))])
    _scales_file(tmp_path / "s.safetensors", k_scale=torch.full((LAYERS, HEADS), 0.25))
    read = KVSpec("kv", {"LLM"}, _config(format="fp8_e4m3fn", scales={"path": path}))
    with pytest.raises(RuntimeError, match=rf"the worker w0 and the conductor read different KV scales for kv, the "
                                           rf"worker w0 from resources\.kv\.quant\.scales\.path '{path}'"):
        _build_with(read, spawned, monkeypatch)


def test_a_worker_given_no_scales_digests_refuses_a_quantized_pool(monkeypatch):
    """A hop that drops the digests leaves the check on, as if the conductor had no quantized pool."""
    read = KVSpec("kv", {"LLM"}, _config(format="fp8_e4m3fn"))
    with pytest.raises(RuntimeError, match=r"read different KV scales for kv \(only on the worker w0\)"):
        _build_with(read, None, monkeypatch)


def test_a_reader_that_doesnt_list_the_pools_format_is_refused_where_it_binds(monkeypatch):
    """An engine built without `validate_deployment` asks the pool the same question validation asks the spec."""
    kv = _kv(_config(format="fp8_e4m3fn"), monkeypatch)
    attention = AttentionSpec("attn", {"llm"}, AttentionConfig(kv_cache="kv", backend=AttnBackend.DENSE))
    assert kv.read_refusal(attention) == (
        "KV kv: the pool is stored in fp8_e4m3fn, and resource 'attn' (AttentionSpec) reads it in bfloat16, float16, "
        "float32, float64 only (backend: dense, needs flashinfer or auto)"
    )
    assert kv.read_refusal(PositionSpec("pos", {"llm"}, PositionConfig(kv_cache="kv"))) is None, (
        "RoPE reads positions alone, which every format keeps"
    )
    shard = SeqShardSpec("shard", {"llm"}, ("main",), 0)
    shard.stripe_pool = "kv"
    assert kv.read_refusal(shard) is None, "a ring's stripes read each row's stored length alone"


@pytest.mark.parametrize("backend, refused", [(AttnBackend.DENSE, True), (AttnBackend.AUTO, False)], ids=str)
def test_the_engine_asks_the_pool_before_a_reader_binds_to_it(monkeypatch, backend, refused):
    """An engine built without `validate_deployment` asks each pool before a resource over it binds."""
    kv = _kv(_config(format="fp8_e4m3fn"), monkeypatch)
    bound = []
    attn = make_resource(bind_dependencies=bound.append)
    engine = make_engine(_resources={"kv": kv, "attn": attn})
    specs = {
        "kv": KVSpec(resource_key="kv", nodes={"llm"}, config=kv.config),
        "attn": AttentionSpec("attn", {"llm"}, AttentionConfig(kv_cache="kv", backend=backend)),
    }
    if refused:
        with pytest.raises(ValueError, match=r"KV kv: the pool is stored in fp8_e4m3fn, and resource 'attn' "
                                             r"\(AttentionSpec\) reads it in .* only \(backend: dense"):
            engine._open_prefix_caches(specs, StubModel(), {"llm": 1}, frozenset(), None)
    else:
        engine._open_prefix_caches(specs, StubModel(), {"llm": 1}, frozenset(), None)
    assert len(bound) == (0 if refused else 1), (
        "the attention bound to a pool it can't read" if refused else "an attention on auto didn't bind"
    )
