"""Every write to an fp8 pool is held to `Fp8KV.quantize`, so its rule has to hold at the edges.

torch's cast to e4m3 doesn't saturate: 465 casts to NaN, and a NaN in a page poisons every read that attends it. The
rule clamps first, so one large K value stores as the largest e4m3 value instead. Each KV head divides by its own
scale, and a TP rank takes the scale rows of the heads it holds, or it would divide its heads by other heads' scales.

A reader attends the stored values as they are, with K's scales folded into q and V's into its output. That is the
same attention as over the dequantized values only if each query head takes the scale of the KV head it reads.
"""

import pytest
import torch

from mstar.engine.resources.kv.format import Fp8KV, KVQuant, PlainKV
from mstar.engine.resources.kv.keys import fingerprint

CPU = torch.device("cpu")


def _fp8(
    k_scale: torch.Tensor, v_scale: torch.Tensor | None = None, tp: int = 1, rank: int = 0, num_qo_heads: int = 8,
) -> Fp8KV:
    v_scale = k_scale if v_scale is None else v_scale
    quant = KVQuant("fp8_e4m3", "static", k_scale, v_scale, path="scales.safetensors")
    return Fp8KV(quant, tp, rank, CPU, num_qo_heads)


def _stored(fmt: Fp8KV, k: torch.Tensor, layer: int = 0) -> torch.Tensor:
    return fmt.quantize(k, k, layer)[0].float()


def test_values_past_the_e4m3_range_store_as_its_largest_value():
    k = torch.tensor([449.0, 465.0, 1000.0, float("inf"), -500.0, float("-inf")]).view(6, 1, 1)
    stored = _stored(_fp8(torch.ones(1, 1)), k).flatten().tolist()
    assert stored == [448.0] * 4 + [-448.0] * 2, f"stored {stored}, and a cast alone would store NaN past 464"


def test_a_nan_stays_nan():
    k = torch.tensor([float("nan"), 1.0]).view(2, 1, 1)
    stored = _stored(_fp8(torch.ones(1, 1)), k).flatten()
    assert stored[0].isnan() and stored[1] == 1.0, "the clamp turned a NaN into a finite value"


def test_each_kv_head_divides_by_its_own_scale():
    scales = torch.tensor([[1.0, 2.0, 0.5, 8.0], [3.0, 3.0, 3.0, 3.0]])
    k = scales[0][None, :, None] * torch.tensor([1.0, -2.0, 0.25])[:, None, None]
    stored = _stored(_fp8(scales), k, layer=0)
    assert torch.equal(stored, torch.tensor([1.0, -2.0, 0.25])[:, None, None].expand(3, 4, 1)), (
        "a head was divided by another head's or another layer's scale"
    )


def test_v_divides_by_its_own_scales():
    scales = torch.tensor([[1.0, 2.0, 0.5, 8.0]])
    k = scales[0][None, :, None]
    k_stored, v_stored = _fp8(scales, scales * 2).quantize(k, k, 0)
    assert v_stored.float().flatten().tolist() == [0.5] * 4 and k_stored.float().flatten().tolist() == [1.0] * 4, (
        "V took K's scales"
    )


def test_a_tie_rounds_to_the_even_neighbour():
    # 6.25 is halfway between 6.0 and 6.5, and 2**-10 halfway between 0 and e4m3's smallest subnormal, 2**-9
    k = torch.tensor([6.25, -6.25, 2.0**-10, 3 * 2.0**-10]).view(4, 1, 1)
    stored = _stored(_fp8(torch.ones(1, 1)), k).flatten().tolist()
    assert stored == [6.0, -6.0, 0.0, 2.0**-8], f"stored {stored}, and round-to-nearest-even gives 6, -6, 0, 2**-8"


def test_rounding_matches_torchs_cast_after_the_divide():
    torch.manual_seed(0)
    scales = torch.rand(2, 4) + 0.1
    # magnitudes from below e4m3's smallest subnormal to past its largest value
    k = (torch.randn(64, 4, 16) * 2.0 ** torch.randint(-12, 10, (64, 4, 16))).to(torch.bfloat16)
    expected = (k.float() / scales[1][:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    stored = _fp8(scales).quantize(k, k, 1)[0]
    assert torch.equal(stored.view(torch.uint8), expected.view(torch.uint8)), "the stored bytes aren't torch's cast"


@pytest.mark.parametrize("tp, rank, heads", [(2, 1, [2, 3]), (4, 3, [3]), (8, 5, [2])],
                         ids=["fewer_ranks", "one_head_each", "ranks_share_a_head"])
def test_a_rank_takes_the_scale_rows_of_the_kv_heads_it_holds(tp, rank, heads):
    k_scale = torch.arange(8, dtype=torch.float32).view(2, 4) + 1
    v_scale = k_scale + 10
    fmt = _fp8(k_scale, v_scale, tp=tp, rank=rank)
    assert fmt.k_scale.tolist() == k_scale[:, heads].tolist(), f"rank {rank} of {tp} took K scales of other heads"
    assert fmt.v_scale.tolist() == v_scale[:, heads].tolist(), f"rank {rank} of {tp} took V scales of other heads"


def test_the_digest_hashes_each_tables_fp32_bytes_in_the_page_key_encoding():
    k_scale, v_scale = torch.rand(3, 2), torch.rand(3, 2)
    quant = KVQuant("fp8_e4m3", "static", k_scale, v_scale, path="scales.safetensors")
    assert quant.digest == fingerprint("fp8_e4m3", "static", k_scale.numpy().tobytes(), v_scale.numpy().tobytes())
    assert KVQuant.unit("fp8_e4m3", 3, 2).digest == fingerprint("fp8_e4m3", "unit")


def test_every_rank_of_a_pool_hashes_one_digest():
    k_scale, v_scale = torch.rand(3, 2), torch.rand(3, 2)
    assert _fp8(k_scale, v_scale, tp=2, rank=1).digest == _fp8(k_scale, v_scale).digest, (
        "two ranks of one pool would key their prefix pages under different roots"
    )


def test_unit_scales_that_arent_all_one_are_refused():
    with pytest.raises(ValueError, match="unit scales are 1.0 for every layer and KV head"):
        KVQuant("fp8_e4m3", "unit", torch.full((3, 2), 0.5), torch.ones(3, 2))


@pytest.mark.parametrize("tp, rank, kv_heads", [(1, 0, [0, 1, 2, 3]), (8, 5, [2])], ids=["tp1", "ranks_share_a_head"])
def test_each_query_head_takes_the_scale_of_the_kv_head_it_reads(tp, rank, kv_heads):
    # 4 KV heads and 16 query heads, so four query heads read each KV head
    k_scale = torch.arange(8, dtype=torch.float32).view(2, 4) + 1
    fmt = _fp8(k_scale, k_scale + 10, tp=tp, rank=rank, num_qo_heads=16 // tp)
    want = k_scale[:, kv_heads].repeat_interleave(16 // tp // len(kv_heads), dim=1)
    assert fmt.k_scale_qo.tolist() == want.tolist(), f"a query head of rank {rank} of {tp} took another KV head's scale"
    assert fmt.v_scale_qo.tolist() == (want + 10).tolist(), f"a query head of rank {rank} of {tp} took K's scale for V"


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Every query over every key in fp32, with ``q``'s heads in groups over ``k``'s."""
    group = q.shape[1] // k.shape[1]
    k, v = (t.float().repeat_interleave(group, dim=1).transpose(0, 1) for t in (k, v))
    scores = q.float().transpose(0, 1) @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    return (scores.softmax(-1) @ v).transpose(0, 1)


def test_attending_the_stored_values_through_the_fold_matches_attending_them_dequantized():
    torch.manual_seed(0)
    k_scale, v_scale = torch.rand(2, 2) + 0.05, torch.rand(2, 2) + 0.05
    fmt = _fp8(k_scale, v_scale, num_qo_heads=4)
    k, v = torch.randn(12, 2, 16), torch.randn(12, 2, 16)
    stored_k, stored_v = fmt.quantize(k, v, 1)
    q = torch.randn(5, 4, 16)
    folded = fmt.unfold_o(_attend(fmt.fold_q(q, 1), stored_k, stored_v), 1)
    dequantized = _attend(q, stored_k.float() * k_scale[1][:, None], stored_v.float() * v_scale[1][:, None])
    torch.testing.assert_close(folded, dequantized, rtol=1e-5, atol=1e-6)


def test_the_fold_rounds_once_to_the_dtype_it_was_given():
    torch.manual_seed(0)
    k_scale = torch.rand(2, 2) + 0.05
    fmt = _fp8(k_scale, 3 * k_scale, num_qo_heads=4)
    q = torch.randn(5, 4, 16, dtype=torch.bfloat16)
    per_head = k_scale[1].repeat_interleave(2)[:, None]
    assert torch.equal(fmt.fold_q(q, 1), (q.float() * per_head).to(torch.bfloat16)), "q was rounded more than once"
    assert torch.equal(fmt.unfold_o(q, 1), (q.float() * 3 * per_head).to(torch.bfloat16)), "the output took K's scales"


def test_the_fold_refuses_a_reader_that_names_no_layer():
    fmt, x = _fp8(torch.ones(2, 2), num_qo_heads=4), torch.ones(1, 4, 16)
    for call in (fmt.fold_q, fmt.unfold_o):
        with pytest.raises(ValueError, match="a reader of an fp8 pool must pass the layer it reads"):
            call(x, None)


def test_an_fp8_read_folds_q_before_the_kernel_and_its_output_after_it():
    torch.manual_seed(0)
    fmt = _fp8(torch.rand(2, 2) + 0.05, torch.rand(2, 2) + 0.05, num_qo_heads=4)
    calls = []

    def attend(q, label, kv_cache_layer, layer_idx):
        calls.append((q, label, kv_cache_layer, layer_idx))
        return q + 1

    q = torch.randn(5, 4, 16)
    out = fmt.nhd_read(attend)(q, "main", "pages", 1)
    ((kernel_q, label, pages, layer),) = calls
    assert torch.equal(kernel_q, fmt.fold_q(q, 1)), "the kernel got q without the layer's K scales"
    assert (label, pages, layer) == ("main", "pages", 1), "the kernel got another call's label, pages or layer"
    assert torch.equal(out, fmt.unfold_o(kernel_q + 1, 1)), "the kernel's output didn't take the layer's V scales"


def test_a_plain_pools_attention_calls_its_kernel_with_nothing_around_it():
    def attend(q, label, kv_cache_layer, layer_idx):
        return q

    assert PlainKV(torch.bfloat16).nhd_read(attend) is attend, "a plain pool's read adds a call around its kernel"
