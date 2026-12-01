"""``mstar::skinny_linear``'s schema and fake kernel, through its ``F.linear``
fallback on the CPU, and which calls ``linear`` may send to it (the AMD kernel
itself is in ``test/rocm/test_skinny_linear.py``)."""

import pytest
import torch
import torch.nn.functional as F

from mstar.model.components import skinny_linear as sk
from mstar.model.components.skinny_linear import fits_skinny, linear, use_skinny

BF16 = torch.bfloat16


@pytest.mark.parametrize("rows", [1, 2])
def test_op_passes_opcheck_and_matches_f_linear(rows):
    torch.manual_seed(rows)
    x, w = torch.randn(rows, 64), torch.randn(96, 64)
    torch.library.opcheck(torch.ops.mstar.skinny_linear.default, (x, w))
    torch.testing.assert_close(torch.ops.mstar.skinny_linear(x, w), F.linear(x, w))


def _pair(rows, n, k, dtype=BF16, wdtype=None):
    """Meta tensors: `fits_skinny` reads only shapes, dtypes and strides."""
    return (torch.empty(rows, k, dtype=dtype, device="meta"),
            torch.empty(n, k, dtype=wdtype or dtype, device="meta"))


@pytest.mark.parametrize(("rows", "n", "k", "dtype"), [
    (1, 4096, 4096, BF16), (2, 4096, 4096, BF16), (1, 4096, 4096, torch.float16),
    (1, 248320, 4096, BF16),  # the LM head
    (1, 4096, 32768, BF16), (2, 4096, 16384, BF16),  # exactly the LDS
])
def test_decode_widths_fit(rows, n, k, dtype):
    assert fits_skinny(*_pair(rows, n, k, dtype))


@pytest.mark.parametrize(("why", "x", "w"), [
    ("three rows", *_pair(3, 4096, 4096)),
    ("fp32", *_pair(1, 4096, 4096, torch.float32)),
    ("K not a multiple of 8", *_pair(1, 4096, 4100)),
    ("two rows past the LDS", *_pair(2, 4096, 16392)),
    ("one row past the LDS", *_pair(1, 4096, 32776)),
    ("an odd output width", *_pair(1, 4095, 4096)),
    ("an fp8 weight", *_pair(1, 4096, 4096, BF16, torch.float8_e4m3fn)),
    ("no rows", *_pair(0, 4096, 4096)),
])
def test_other_shapes_and_dtypes_dont(why, x, w):
    assert not fits_skinny(x, w), why


def test_a_transposed_weight_doesnt():
    x, w = _pair(1, 4096, 4096)
    assert not fits_skinny(x, w.T)


def test_cpu_tensors_and_biased_calls_stay_on_f_linear(monkeypatch):
    torch.manual_seed(0)
    x, w, b = torch.randn(1, 64, dtype=BF16), torch.randn(64, 64, dtype=BF16), torch.randn(64, dtype=BF16)
    with torch.inference_mode():
        assert fits_skinny(x, w) and not use_skinny(x, w), "a CPU tensor"
        assert not use_skinny(x, w, b)
        # the device check isn't even asked for a biased call
        monkeypatch.setattr(sk, "_kernel_available", lambda device: pytest.fail("asked"))
        assert not use_skinny(x, w, b)
        assert torch.equal(linear(x, w, b), F.linear(x, w, b))
