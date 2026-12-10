"""Inkling 2's short convolutions over packed rows with carried state, against per-row references."""

import math

import pytest
import torch
import torch.nn.functional as F

from mstar.model.inkling2.components.language_model import DynamicConv, StaticConv, _windows, conv_index

KERNEL, CHANNELS = 4, 6
# a prefill, a decode row, a padding row, a short row and a long one
SPANS = [5, 1, 0, 2, 7]


@pytest.fixture(autouse=True)
def _threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _case(pad: int = 3):
    torch.manual_seed(0)
    cu = torch.tensor([0, *torch.tensor(SPANS).cumsum(0).tolist()], dtype=torch.int32)
    tokens = int(cu[-1]) + pad
    x = torch.randn(tokens, CHANNELS)
    state = torch.randn(len(SPANS), CHANNELS, KERNEL - 1)
    return cu, conv_index(cu, tokens, KERNEL), x, state


def _row(cu, state, x, r):
    """Row r's inputs with its state before them, oldest first: (kernel - 1 + span, channels)."""
    return torch.cat([state[r].T, x[cu[r]:cu[r + 1]]])


def test_windows_and_new_state_follow_each_row():
    cu, idx, x, state = _case()
    windows, new_state = _windows(x, state, idx)
    for r, span in enumerate(SPANS):
        ext = _row(cu, state, x, r)
        for i in range(span):
            for lag in range(KERNEL):
                assert torch.equal(windows[cu[r] + i, lag], ext[KERNEL - 1 + i - lag])
        # a padding row keeps its state
        assert torch.equal(new_state[r], ext[-(KERNEL - 1):].T)


def test_static_conv_is_conv1d_over_the_state_prefixed_row():
    cu, idx, x, state = _case()
    conv = StaticConv(CHANNELS, KERNEL)
    conv.weight.data.normal_()
    out, _ = conv(x, state, idx)
    for r, span in enumerate(SPANS):
        if span:
            ext = _row(cu, state, x, r).T[None]
            ref = F.conv1d(ext, conv.weight, groups=CHANNELS)[0].T
            torch.testing.assert_close(out[cu[r]:cu[r + 1]], (ref + x[cu[r]:cu[r + 1]]) / math.sqrt(KERNEL + 1))


def test_dynamic_conv_is_the_references_unfold():
    """transformers' ``Inkling2LoopDynamicShortConvolution``: windows by unfold, lag-major taps of
    ``static_weight.T.view(heads, -1, kernel)`` plus per-token per-head weights."""
    heads, hidden = 2, 5
    cu, idx, x, state = _case()
    dyn_in = torch.randn(x.shape[0], hidden)
    conv = DynamicConv(CHANNELS, hidden, heads, KERNEL)
    conv.static_weight.data.normal_()
    conv.weight_proj.weight.data.normal_()
    out, _ = conv(x, dyn_in, state, idx)
    for r, span in enumerate(SPANS):
        if not span:
            continue
        rows = slice(cu[r], cu[r + 1])
        context = _row(cu, state, x, r).T[None]  # 1, C, K-1+span
        windows = context.unfold(-1, KERNEL, 1).flip(-1).transpose(1, 2)  # 1, span, C, K
        windows = windows.reshape(1, span, heads, -1, KERNEL)
        dynamic = conv.weight_proj(dyn_in[rows]).view(1, span, heads, 1, KERNEL)
        weights = conv.static_weight.T.view(heads, -1, KERNEL) + dynamic
        ref = (windows * weights).sum(-1).reshape(span, CHANNELS)
        torch.testing.assert_close(out[rows], (ref + x[rows]) / math.sqrt(2 * KERNEL + 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the causal conv1d kernel needs a GPU")
@pytest.mark.parametrize("channels", [256, 2304])
def test_a_decode_step_on_the_kernel_matches_the_windows(channels):
    """A decode step's static convolution on ``causal_conv1d_update`` (the folded taps) gives what the gathered
    windows give, and shifts each row's state the same way."""
    torch.manual_seed(0)
    rows = 6
    conv = StaticConv(channels, KERNEL).cuda()
    conv.weight.data.normal_()
    conv.finalize()
    x = torch.randn(rows, channels, device="cuda").bfloat16()
    state = torch.randn(rows, channels, KERNEL - 1, device="cuda")
    idx = conv_index(torch.arange(rows + 1, dtype=torch.int32, device="cuda"), rows, KERNEL)
    windows, windows_state = conv(x, state.clone(), idx)
    kernel, kernel_state = conv(x, state.clone(), idx._replace(decode_rows=torch.arange(rows, dtype=torch.int32,
                                                                                        device="cuda")))
    torch.testing.assert_close(kernel.float(), windows.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(kernel_state, windows_state)
