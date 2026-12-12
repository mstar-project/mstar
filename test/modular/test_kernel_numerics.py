"""The parity bar of ``mstar.kernels.numerics`` and ``mstar.kernels.registry.Tolerance``:
one round-to-nearest-even of an fp32 result passes ``rounded_once``, a truncating store
does not though every element is within an ulp, and ``accumulated`` and ``exact`` mean
what they say."""

import math

import pytest
import torch

from mstar.kernels.numerics import compare, reference_outputs, ulp
from mstar.kernels.registry import Tolerance


def _ref(n=4096, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, dtype=torch.float64, generator=g) * 3


def _truncate_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """fp32 to bf16 by dropping the low mantissa bits, as a truncating store does."""
    bits = x.float().view(torch.int32) & -65536
    return bits.view(torch.float32).to(torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp32_math_rounded_once_passes(dtype):
    ref = _ref()
    tol = Tolerance.rounded_once()
    result = compare(ref.float().to(dtype), ref, tol)
    assert result.ok, result.summary()
    assert result.max_ulps <= 1.0 and result.mismatched == 0
    assert tol.error(ref.float().to(dtype), ref) <= 1.0


def test_a_truncating_store_fails_on_the_norm_alone():
    ref = _ref()
    tol = Tolerance.rounded_once()
    out = _truncate_to_bf16(ref)
    result = compare(out, ref, tol)
    assert not result.ok
    assert result.mismatched == 0, "every element is within one ulp"
    assert result.rel_norm > 1e-3
    assert tol.error(out, ref) > 1.0


def test_an_element_two_ulps_off_fails():
    ref = _ref()
    out = ref.to(torch.bfloat16)
    out[7] = (ref[7] + 2 * ulp(ref[7:8], torch.bfloat16)[0]).to(torch.bfloat16)
    tol = Tolerance.rounded_once(rel_norm=1.0)
    result = compare(out, ref, tol)
    assert not result.ok and result.mismatched == 1 and result.max_ulps >= 1.5
    assert tol.error(out, ref) > 1.0


def test_accumulated_allows_summation_order_but_not_a_wrong_result():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 2048, dtype=torch.float64, generator=g)
    w = torch.randn(512, 2048, dtype=torch.float64, generator=g) / 2048 ** 0.5
    ref = x @ w.T
    gemm = (x.bfloat16().float() @ w.bfloat16().float().T).bfloat16()
    tol = Tolerance.accumulated()
    assert compare(gemm, ref, tol).ok
    assert tol.error(gemm, ref) <= 1.0
    assert not compare(gemm * 1.05, ref, tol).ok
    assert tol.error(gemm * 1.05, ref) > 1.0


def test_exact_is_bit_for_bit():
    ref = _ref()
    out = ref.to(torch.bfloat16)
    tol = Tolerance.exact()
    assert compare(out, ref, tol).ok
    assert tol.error(out, ref) == 0.0
    out[0] = (ref[0] + ulp(ref[:1], torch.bfloat16)[0]).to(torch.bfloat16)
    assert not compare(out, ref, tol).ok
    assert math.isinf(tol.error(out, ref))


def test_a_nan_where_the_reference_is_finite_fails():
    ref = _ref(16)
    out = ref.to(torch.bfloat16)
    out[3] = float("nan")
    tol = Tolerance.rounded_once(rel_norm=1.0)
    result = compare(out, ref, tol)
    assert not result.ok and result.mismatched == 1
    assert math.isinf(tol.error(out, ref))


def test_nonfinite_values_must_match_in_kind_and_sign():
    tol = Tolerance.rounded_once(rel_norm=1.0)
    pos_inf = torch.tensor([1.0, float("inf")], dtype=torch.float64)
    neg_inf = torch.tensor([1.0, float("-inf")], dtype=torch.bfloat16)
    nan_val = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    same_inf = torch.tensor([1.0, float("inf")], dtype=torch.bfloat16)
    assert not compare(neg_inf, pos_inf, tol).ok
    assert not compare(nan_val, pos_inf, tol).ok
    assert compare(same_inf, pos_inf, tol).ok
    assert compare(nan_val, torch.tensor([1.0, float("nan")], dtype=torch.float64), tol).ok


def test_integer_outputs_compare_exactly():
    ref = torch.arange(10)
    assert compare(ref.int(), ref, Tolerance.rounded_once()).ok
    assert not compare(ref.int() + 1, ref, Tolerance.rounded_once()).ok


def test_shapes_must_match():
    with pytest.raises(ValueError, match="shape"):
        compare(torch.zeros(3), torch.zeros(4, dtype=torch.float64), Tolerance.exact())


def test_ulp_of_bf16():
    values = torch.tensor([1.0, 1.5, 0.75, -2.0, 0.0], dtype=torch.float64)
    spacing = ulp(values, torch.bfloat16)
    assert spacing[:4].tolist() == [2 ** -7, 2 ** -7, 2 ** -8, 2 ** -6]
    assert 0 < spacing[4] < 1e-38


def test_reference_outputs_run_in_fp64_and_return_mutated_args():
    def add_into(out, x):
        out.add_(x)
        return x * 2

    out, x = torch.ones(3, dtype=torch.bfloat16), torch.full((3,), 0.5, dtype=torch.bfloat16)
    doubled, mutated = reference_outputs(add_into, [out, x], mutated=(0,))
    assert doubled.dtype == mutated.dtype == torch.float64
    assert mutated.tolist() == [1.5] * 3 and doubled.tolist() == [1.0] * 3
    assert out.tolist() == [1.0] * 3, "the caller's tensors are left alone"

    out64 = torch.ones(3, dtype=torch.float64)
    x64 = torch.full((3,), 0.5, dtype=torch.float64)
    _, mutated64 = reference_outputs(add_into, [out64, x64], mutated=(0,))
    assert mutated64.tolist() == [1.5] * 3
    assert out64.tolist() == [1.0] * 3, "CPU fp64 inputs are copied, not mutated in place"


def test_accumulated_error_matches_compare_rounded_reference():
    ref = torch.tensor([1.0 + 1e-4, -2.0], dtype=torch.float64)
    out = ref.to(torch.bfloat16)
    tol = Tolerance.accumulated(rtol=0.0, atol=0.0)
    assert compare(out, ref, tol).ok
    assert tol.error(out, ref) == 0.0


def test_large_int64_values_compare_exactly_without_float64_rounding():
    big = torch.tensor([1 << 53, (1 << 60) + 1], dtype=torch.int64)
    off_by_one = torch.tensor([(1 << 53) + 1, (1 << 60) + 1], dtype=torch.int64)
    assert compare(big, big.clone(), Tolerance.exact()).ok
    res = compare(off_by_one, big, Tolerance.exact())
    assert not res.ok and res.mismatched == 1 and res.max_abs == 1.0


def test_non_floating_outputs_reject_out_of_range_nonfinite_and_complex():
    assert not compare(torch.tensor([0], dtype=torch.int8), torch.tensor([256.0], dtype=torch.float64),
                       Tolerance.exact()).ok
    assert not compare(torch.tensor([0], dtype=torch.int64), torch.tensor([float("inf")], dtype=torch.float64),
                       Tolerance.exact()).ok
    assert not compare(torch.tensor([0], dtype=torch.int64), torch.tensor([1e30], dtype=torch.float64),
                       Tolerance.exact()).ok
    assert not compare(torch.tensor([True]), torch.tensor([2.0], dtype=torch.float64), Tolerance.exact()).ok
    assert compare(torch.tensor([True, False]), torch.tensor([1.0, 0.0], dtype=torch.float64), Tolerance.exact()).ok
    with pytest.raises(ValueError, match="complex"):
        compare(torch.zeros(2, dtype=torch.complex64), torch.zeros(2, dtype=torch.complex64), Tolerance.exact())


def test_expected_dtype_mismatch_is_rejected():
    from mstar.kernels.numerics import expected_dtypes

    ref = _ref(16)
    with pytest.raises(ValueError, match="dtype"):
        compare(ref.float(), ref, Tolerance.rounded_once(), expected_dtype=torch.bfloat16)

    x = torch.ones(4, dtype=torch.bfloat16)
    assert expected_dtypes(lambda t: t * 2, [x]) == [torch.bfloat16]
