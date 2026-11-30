"""``mstar::skinny_linear``'s schema and fake kernel, through its ``F.linear``
fallback on the CPU (the AMD kernel itself is in ``test/rocm/test_skinny_linear.py``)."""

import pytest
import torch
import torch.nn.functional as F

from mstar.model.components import skinny_linear  # noqa: F401  (registers the op)


@pytest.mark.parametrize("rows", [1, 2])
def test_op_passes_opcheck_and_matches_f_linear(rows):
    torch.manual_seed(rows)
    x, w = torch.randn(rows, 64), torch.randn(96, 64)
    torch.library.opcheck(torch.ops.mstar.skinny_linear.default, (x, w))
    torch.testing.assert_close(torch.ops.mstar.skinny_linear(x, w), F.linear(x, w))
