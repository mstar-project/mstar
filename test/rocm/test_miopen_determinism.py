"""Forward and transposed convs repeat bit for bit under the platform's env defaults.

The transposed conv is LTX-2.5's first vocoder upsampler, where MIOpen's find put it
on the split-K backward-data solver on MI300X and gave a different result on every
call. The forward Conv1d and channels-last Conv2d cases exercise the forward
implicit-GEMM XDLOPS NHWC path so MI300X runs can verify both solver switches. Each
case runs in a fresh process that applies the defaults before the first device call,
as the conductor does for its workers.
"""

import json
import os
import subprocess
import sys

import pytest

from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

_CHILD_TEMPLATE = r"""
import json
from mstar.platforms import apply_process_env_defaults
apply_process_env_defaults()
import torch

torch.manual_seed(0)
{setup}
with torch.no_grad():
    outs = [conv(x) for _ in range(10)]
print(json.dumps({{"distinct": len({{o.contiguous().cpu().view(torch.int16).numpy().tobytes() for o in outs}})}}))
"""


def _run_repeat_check(setup: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MIOPEN_DEBUG_CONV")}
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_TEMPLATE.format(setup=setup)],
        env=env, capture_output=True, text=True, timeout=600, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1])["distinct"] == 1


def test_bf16_conv_transpose_repeats():
    _run_repeat_check(
        'conv = torch.nn.ConvTranspose1d(1536, 768, 11, stride=5, padding=3).to("cuda", torch.bfloat16)\n'
        'x = torch.randn(1, 1536, 501).to("cuda", torch.bfloat16)'
    )


def test_bf16_conv1d_forward_repeats():
    _run_repeat_check(
        'conv = torch.nn.Conv1d(1536, 768, 7, padding=3).to("cuda", torch.bfloat16)\n'
        'x = torch.randn(1, 1536, 501).to("cuda", torch.bfloat16)'
    )


def test_bf16_conv2d_nhwc_forward_repeats():
    _run_repeat_check(
        'conv = torch.nn.Conv2d(512, 512, 3, padding=1).to("cuda", torch.bfloat16, memory_format=torch.channels_last)\n'
        'x = torch.randn(1, 512, 64, 64).to("cuda", torch.bfloat16, memory_format=torch.channels_last)'
    )
