"""Every write to an fp8 pool is held to `Fp8KV.quantize`, so its rule has to hold at the edges.

torch's cast to e4m3 doesn't saturate: 465 casts to NaN, and a NaN in a page poisons every read that attends it. The
rule clamps first, so one large K value stores as the largest e4m3 value instead. Each KV head divides by its own
scale, and a TP rank takes the scale rows of the heads it holds, or it would divide its heads by other heads' scales.
"""

import pytest
import torch

from mstar.engine.resources.kv import format as format_module
from mstar.engine.resources.kv.format import Fp8KV, KVFormatName, KVQuant
from mstar.platforms import CudaPlatform, RocmPlatform

CPU = torch.device("cpu")


def _fp8(
    k_scale: torch.Tensor, v_scale: torch.Tensor | None = None, tp: int = 1, rank: int = 0, device=CPU,
) -> Fp8KV:
    v_scale = k_scale if v_scale is None else v_scale
    quant = KVQuant(KVFormatName.FP8_E4M3FN, "static", k_scale, v_scale, path="scales.safetensors")
    return Fp8KV(quant, tp, rank, device)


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


def test_the_reference_divides_in_fp32_then_clamps_then_casts():
    torch.manual_seed(0)
    scales = torch.rand(2, 4) + 0.1
    # magnitudes from below e4m3's smallest subnormal to past its largest value
    k = (torch.randn(64, 4, 16) * 2.0 ** torch.randint(-12, 10, (64, 4, 16))).to(torch.bfloat16)
    expected = (k.float() / scales[1][:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    stored = _fp8(scales).quantize(k, k, 1)[0]
    assert torch.equal(stored.view(torch.uint8), expected.view(torch.uint8)), (
        "the stored bytes aren't the fp32 divide, clamp and cast"
    )


@pytest.mark.parametrize("tp, rank, heads", [(2, 1, [2, 3]), (4, 3, [3]), (8, 5, [2])],
                         ids=["fewer_ranks", "one_head_each", "ranks_share_a_head"])
def test_a_rank_takes_the_scale_rows_of_the_kv_heads_it_holds(tp, rank, heads):
    k_scale = torch.arange(8, dtype=torch.float32).view(2, 4) + 1
    v_scale = k_scale + 10
    fmt = _fp8(k_scale, v_scale, tp=tp, rank=rank)
    assert fmt.k_scale.tolist() == k_scale[:, heads].tolist(), f"rank {rank} of {tp} took K scales of other heads"
    assert fmt.v_scale.tolist() == v_scale[:, heads].tolist(), f"rank {rank} of {tp} took V scales of other heads"


def test_every_rank_of_a_pool_hashes_one_digest():
    k_scale, v_scale = torch.rand(3, 2), torch.rand(3, 2)
    assert _fp8(k_scale, v_scale, tp=2, rank=1).digest == _fp8(k_scale, v_scale).digest, (
        "two ranks of one pool would key their prefix pages under different roots"
    )


def test_unit_scales_that_arent_all_one_are_refused():
    with pytest.raises(ValueError, match="unit scales are 1.0 for every layer and KV head"):
        KVQuant(KVFormatName.FP8_E4M3FN, "unit", torch.full((3, 2), 0.5), torch.ones(3, 2))


@pytest.mark.parametrize("platform, capability, refusal", [
    (RocmPlatform, None, r"pages on cuda:0: the scatter casts to e4m3 on an NVIDIA GPU of compute capability 8\.9 or "
                         r"newer$"),
    (CudaPlatform, (8, 0), r"compute capability 8\.9 or newer, and this one is 8\.0$"),
], ids=["rocm", "sm80"])
def test_an_fp8_pool_is_refused_on_a_gpu_the_scatter_cant_cast_to_e4m3_on(monkeypatch, platform, capability, refusal):
    """A KVCache built directly skips validation, so the format checks its device when it is built, not when the
    scatter first compiles."""
    monkeypatch.setattr(format_module, "current_platform", platform())
    monkeypatch.setattr(platform, "cuda_capability", lambda self, device=None: capability)
    with pytest.raises(ValueError, match=refusal):
        _fp8(torch.ones(1, 1), device=torch.device("cuda", 0))
