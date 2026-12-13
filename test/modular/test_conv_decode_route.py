"""Host-side routing contract for ``causal_conv1d_update``'s ROCm decode kernel.

Tests ``causal_conv1d_update`` and ``_decode_kernel_fits`` directly on meta
tensors with kernel recorders so it runs in CPU Core CI without ROCm or
Triton hardware.
"""

from __future__ import annotations

import pytest
import torch
import triton

from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform
from mstar.utils import causal_conv1d as conv_pkg
from mstar.utils.causal_conv1d import causal_conv1d_update
from mstar.utils.causal_conv1d import kernels as conv_kernels
from mstar.utils.causal_conv1d.kernels import _decode_kernel_fits


class _Recorder:
    """Stand-in for a ``@triton.jit`` kernel: ``kernel[grid](*args, **kw)``."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append({"grid": grid, "args": args, "kwargs": kwargs})

        return launch


def _meta_operands(
    rows: int = 2,
    dim: int = 8,
    width: int = 4,
    state_len: int = 3,
    dtype: torch.dtype = torch.bfloat16,
):
    x = torch.empty(rows, dim, dtype=dtype, device="meta")
    state = torch.empty(rows + 2, dim, state_len, dtype=dtype, device="meta")
    weight = torch.empty(dim, width, dtype=dtype, device="meta")
    bias = torch.empty(dim, dtype=dtype, device="meta")
    slots = torch.empty(rows, dtype=torch.int32, device="meta")
    return x, state, weight, bias, slots


@pytest.fixture
def recorders(monkeypatch):
    decode_rec = _Recorder()
    general_rec = _Recorder()
    monkeypatch.setattr(conv_kernels, "_causal_conv1d_decode_kernel", decode_rec)
    monkeypatch.setattr(conv_kernels, "_causal_conv1d_update_kernel", general_rec)
    # The conftest triton stub has no next_power_of_2; real triton does.
    monkeypatch.setattr(
        triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False
    )
    conv_kernels._use_decode_kernel.cache_clear()
    conv_kernels._supports_pdl.cache_clear()
    yield decode_rec, general_rec
    conv_kernels._use_decode_kernel.cache_clear()
    conv_kernels._supports_pdl.cache_clear()


@pytest.mark.parametrize(
    ("platform", "expect_decode", "expect_pdl"),
    [
        (RocmPlatform(), True, False),
        (CudaPlatform(), False, True),
        (CpuPlatform(), False, False),
    ],
    ids=["rocm", "cuda-hopper", "cpu"],
)
def test_update_routes_to_decode_kernel_only_on_rocm(
    monkeypatch, recorders, platform, expect_decode, expect_pdl
):
    decode_rec, general_rec = recorders
    monkeypatch.setattr(conv_kernels, "current_platform", platform)
    if isinstance(platform, CudaPlatform):
        monkeypatch.setattr(platform, "cuda_capability", lambda device=None: (9, 0))
    conv_kernels._use_decode_kernel.cache_clear()
    conv_kernels._supports_pdl.cache_clear()

    x, state, weight, bias, slots = _meta_operands(rows=3, dim=512)
    out = causal_conv1d_update(
        x=x,
        conv_state=state,
        weight=weight,
        bias=bias,
        activation="silu",
        conv_state_indices=slots,
        null_block_id=0,
    )
    if expect_decode:
        assert len(decode_rec.calls) == 1 and len(general_rec.calls) == 0
        call = decode_rec.calls[0]
        assert call["grid"] == (3, 2)
        assert call["kwargs"]["HAS_BIAS"] is True
        assert call["kwargs"]["SILU_ACTIVATION"] is True
        assert out is x
    else:
        assert len(decode_rec.calls) == 0 and len(general_rec.calls) == 1
        assert general_rec.calls[0]["kwargs"]["launch_pdl"] is expect_pdl


def test_decode_kernel_fits_checks_each_constraint_independently():
    x, state, weight, _, slots = _meta_operands()
    assert _decode_kernel_fits(x, state, weight, slots)
    # strided rows with contiguous feature dimension still fit
    wide = torch.empty(2, 16, dtype=x.dtype, device="meta")
    assert _decode_kernel_fits(wide[:, :8], state, weight, slots)
    # strided feature column
    assert not _decode_kernel_fits(wide[:, ::2], state, weight, slots)
    # 3D input (multi-token)
    assert not _decode_kernel_fits(x.unsqueeze(-1), state, weight, slots)
    # width=5 with state_len=3 checked independently
    assert not _decode_kernel_fits(x, state, torch.empty(8, 5, dtype=x.dtype, device="meta"), slots)
    # width=4 with state_len=4 checked independently
    assert not _decode_kernel_fits(x, torch.empty(4, 8, 4, dtype=x.dtype, device="meta"), weight, slots)
    # mismatched dtype
    assert not _decode_kernel_fits(x.to(torch.float32), state, weight, slots)
    # missing conv_state_indices
    assert not _decode_kernel_fits(x, state, weight, None)
    assert not _decode_kernel_fits(x, state, weight)


@pytest.mark.parametrize(
    "case",
    [
        "no_indices",
        "explicit_out",
        "no_update_state",
        "query_start_loc",
        "num_accepted_tokens",
        "apc_last_block",
        "apc_initial_state",
        "null_block_id_none",
        "width_5_state_3",
        "width_4_state_4",
    ],
)
def test_rocm_falls_back_to_general_kernel_when_operand_does_not_fit(monkeypatch, recorders, case):
    decode_rec, general_rec = recorders
    monkeypatch.setattr(conv_kernels, "current_platform", RocmPlatform())
    conv_kernels._use_decode_kernel.cache_clear()

    x, state, weight, bias, slots = _meta_operands()
    kwargs = dict(
        x=x,
        conv_state=state,
        weight=weight,
        bias=bias,
        activation="silu",
        conv_state_indices=slots,
        null_block_id=0,
    )
    if case == "no_indices":
        kwargs["conv_state_indices"] = None
    elif case == "explicit_out":
        kwargs["out"] = torch.empty_like(x)
    elif case == "no_update_state":
        kwargs["update_state"] = False
    elif case == "query_start_loc":
        kwargs["query_start_loc"] = torch.empty(3, dtype=torch.int32, device="meta")
        kwargs["max_query_len"] = 1
    elif case == "num_accepted_tokens":
        kwargs["num_accepted_tokens"] = torch.empty(2, dtype=torch.int32, device="meta")
    elif case == "apc_last_block":
        kwargs["block_idx_last_scheduled_token"] = torch.empty(2, dtype=torch.int32, device="meta")
    elif case == "apc_initial_state":
        kwargs["initial_state_idx"] = torch.empty(2, dtype=torch.int32, device="meta")
    elif case == "null_block_id_none":
        kwargs["null_block_id"] = None
    elif case == "width_5_state_3":
        kwargs["weight"] = torch.empty(8, 5, dtype=x.dtype, device="meta")
    elif case == "width_4_state_4":
        kwargs["conv_state"] = torch.empty(4, 8, 4, dtype=x.dtype, device="meta")

    causal_conv1d_update(**kwargs)
    assert len(decode_rec.calls) == 0 and len(general_rec.calls) == 1


@pytest.mark.parametrize(
    ("activation", "expect_silu"),
    [(None, False), (False, False), (True, True), ("silu", True), ("swish", True)],
)
def test_decode_kernel_activations(monkeypatch, recorders, activation, expect_silu):
    decode_rec, general_rec = recorders
    monkeypatch.setattr(conv_kernels, "current_platform", RocmPlatform())
    conv_kernels._use_decode_kernel.cache_clear()

    x, state, weight, _, slots = _meta_operands()
    causal_conv1d_update(x, state, weight, activation=activation, conv_state_indices=slots, null_block_id=0)
    assert len(decode_rec.calls) == 1 and len(general_rec.calls) == 0
    assert decode_rec.calls[0]["kwargs"]["SILU_ACTIVATION"] is expect_silu


@pytest.mark.parametrize("bad_activation", ["gelu", "relu", ""])
def test_unknown_activation_raises_assertion_error(monkeypatch, recorders, bad_activation):
    monkeypatch.setattr(conv_kernels, "current_platform", RocmPlatform())
    conv_kernels._use_decode_kernel.cache_clear()

    x, state, weight, _, slots = _meta_operands()
    with pytest.raises(AssertionError):
        causal_conv1d_update(
            x, state, weight, activation=bad_activation, conv_state_indices=slots, null_block_id=0
        )


def test_decode_launcher_is_private():
    assert "causal_conv1d_decode" not in conv_pkg.__all__
    assert not hasattr(conv_pkg, "causal_conv1d_decode")
    assert hasattr(conv_kernels, "_causal_conv1d_decode")


def test_write_indices_uses_decode_kernel_on_rocm_and_general_on_cuda(monkeypatch, recorders):
    """Twin-slot decode passes write_indices != conv_state_indices: ROCm keeps the fast
    width-4 decode kernel with HAS_WRITE_INDICES=True, while CUDA stays on the general
    update kernel with launch_pdl=True."""
    decode_rec, general_rec = recorders
    x, state, weight, bias, slots = _meta_operands(rows=2, dim=512)
    write_slots = torch.empty((2,), dtype=torch.int32, device="meta")

    monkeypatch.setattr(conv_kernels, "current_platform", RocmPlatform())
    conv_kernels._use_decode_kernel.cache_clear()
    causal_conv1d_update(
        x, state, weight, bias=bias, activation="silu",
        conv_state_indices=slots, null_block_id=0, write_indices=None,
    )
    assert len(decode_rec.calls) == 1 and len(general_rec.calls) == 0
    assert decode_rec.calls[-1]["kwargs"]["HAS_WRITE_INDICES"] is False

    causal_conv1d_update(
        x, state, weight, bias=bias, activation="silu",
        conv_state_indices=slots, null_block_id=0, write_indices=write_slots,
    )
    assert len(decode_rec.calls) == 2 and len(general_rec.calls) == 0
    assert decode_rec.calls[-1]["kwargs"]["HAS_WRITE_INDICES"] is True
    assert decode_rec.calls[-1]["args"][5] is write_slots

    cuda = CudaPlatform()
    monkeypatch.setattr(cuda, "cuda_capability", lambda device=None: (9, 0))
    monkeypatch.setattr(conv_kernels, "current_platform", cuda)
    conv_kernels._use_decode_kernel.cache_clear()
    conv_kernels._supports_pdl.cache_clear()
    causal_conv1d_update(
        x, state, weight, bias=bias, activation="silu",
        conv_state_indices=slots, null_block_id=0, write_indices=write_slots,
    )
    assert len(decode_rec.calls) == 2 and len(general_rec.calls) == 1
    assert general_rec.calls[0]["kwargs"]["HAS_WRITE_INDICES"] is True
    assert general_rec.calls[0]["kwargs"]["launch_pdl"] is True
