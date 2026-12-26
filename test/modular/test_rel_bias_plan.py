"""CPU tests for rel_bias decode split planning."""

import pytest
import torch

pytest.importorskip("triton")


@pytest.mark.parametrize("num_sms", [78, 132, 148, 160])
def test_plan_decode_attention_clamps_full_layer_splits_for_large_batches(monkeypatch, num_sms):
    """Full-layer decode/verify plans stay on the single-split decode kernel past 6 * num_sms / kv_heads rows instead
    of integer-dividing to 0 and falling back to FA4; oversize query tiles still return 0."""
    from mstar.engine.resources.attn import rel_bias_vllm

    monkeypatch.setattr(rel_bias_vllm, "_num_sms", lambda _dev: num_sms)
    dev = torch.device("cpu")
    for num_reqs in (1, 64, 96, 128, 256, 512, 1024):
        for span in (1, 8):
            assert rel_bias_vllm.plan_decode_attention(False, num_reqs, span, 24, 8, 1024, dev) >= 1
            assert rel_bias_vllm.plan_decode_attention(True, num_reqs, span, 24, 8, 1024, dev) >= 1
    # Query tile too large for decode_tile_fits still returns 0.
    assert rel_bias_vllm.plan_decode_attention(False, 1, 64, 24, 8, 1024, dev) == 0
