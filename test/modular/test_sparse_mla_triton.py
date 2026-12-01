"""The Triton sparse MLA against the fp32 torch path it replaces on the GPU: each row's absorbed attention over its
picked latents of a flat pool layer, dead picks skipped, with and without a sink per head, at Hy4-flash's latent
shape (rank 512, rope 64) and its heads per rank (TP8: 4 and 8; TP1: 32 and 64)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="a Triton kernel")


@pytest.mark.parametrize("heads", [4, 8, 32, 64])
@pytest.mark.parametrize("rows, picks", [(1, 512), (5, 2048), (64, 512), (3, 40)])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_sparse_mla_matches_the_fp32_gather(heads, rows, picks, with_sinks):
    from mstar.engine.resources.dsa.paged import sparse_latent_attention
    from mstar.engine.resources.dsa.sparse_mla import sparse_mla

    torch.manual_seed(0)
    dev, rank, rope, slots_total, scale = torch.device("cuda"), 512, 64, 5000, 256 ** -0.5
    kv = torch.randn(slots_total, rank + rope, device=dev, dtype=torch.bfloat16)
    q_nope = torch.randn(rows, heads, rank, device=dev, dtype=torch.bfloat16)
    q_pe = torch.randn(rows, heads, rope, device=dev, dtype=torch.bfloat16)
    slots = torch.randint(0, slots_total, (rows, picks), device=dev)
    # a tail of dead picks per row, and one row with none live
    live = torch.arange(picks, device=dev)[None] < torch.randint(1, picks + 1, (rows, 1), device=dev)
    if rows > 2:
        live[2] = False
    slots = torch.where(live, slots, -1)
    sinks = torch.randn(heads, device=dev) * 3 if with_sinks else None
    query = torch.cat([q_nope, q_pe], -1)
    want = sparse_latent_attention(query, kv[slots.clamp_min(0)], live, rank, scale, sinks)
    want = torch.where(live.any(1)[:, None, None], want, 0.0)
    got = sparse_mla(q_nope, q_pe, kv, slots, scale, sinks).float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
