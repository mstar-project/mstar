"""The Wan-VAE decode dtype follows the conv library (CPU, no weights).

On a ROCm build ``torch.backends.cudnn.version()`` returns MIOpen's version, so the
cuDNN 9.16 threshold can't decide there; bf16 is MIOpen's fast dtype.
"""

import pytest
import torch

from mstar.model.components.diffusion import decode_utils


class _Platform:
    def __init__(self, rocm: bool):
        self._rocm = rocm

    def is_rocm(self) -> bool:
        return self._rocm


@pytest.mark.parametrize(("rocm", "version", "expected"), [
    (False, 91600, torch.bfloat16),
    (False, 91500, torch.float32),
    (False, None, torch.float32),
    # MIOpen's version, as torch reports it on ROCm, on either side of the cuDNN threshold
    (True, 3005001, torch.bfloat16),
    (True, 0, torch.bfloat16),
    (True, None, torch.bfloat16),
])
def test_the_wan_vae_decode_dtype_follows_the_conv_library(monkeypatch, rocm, version, expected):
    monkeypatch.setattr(decode_utils, "current_platform", _Platform(rocm))
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: version)
    assert decode_utils.wan_vae_decode_dtype() is expected
