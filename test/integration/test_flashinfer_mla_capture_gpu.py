"""A captured FlashInfer MLA plan, replanned for fewer tokens than its capture, against the same
plan run eager.

FlashInfer's MLA planner sizes the kernel's grid from the plan: pairs of CTAs on one work list
when the rows average more than 64 packed (token x head) queries, single CTAs otherwise. A graph
keeps the grid it was captured with, so a replay whose plan picks the other one runs the
capture's grid over work laid out for the other: at 8 heads a rank (GLM-5.2 at TP8) a prefill of
a few short prompts in a 16-row bucket left whole requests' attention unwritten, and they replied
with garbage.
"""
import pytest
import torch

from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAWrapper, flashinfer_mla_supports
from mstar.engine.resources.attn.workspace import Workspace

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer's MLA kernel needs a GPU")

DEVICE = torch.device("cuda:0")
HEADS = 8  # GLM-5.2's 64 heads at TP8
LORA, ROPE, PAGE = 512, 64, 16


def _wrapper(rows: int, tokens: int, cuda_graph: bool) -> FlashInferMLAWrapper:
    if not flashinfer_mla_supports(LORA, ROPE):
        pytest.skip("FlashInfer without the MLA kernel")
    return FlashInferMLAWrapper(
        workspace_buffer=Workspace(torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE), "test"),
        num_qo_heads=HEADS, kv_lora_rank=LORA, qk_rope_head_dim=ROPE, page_size=PAGE,
        sm_scale=192 ** -0.5, batch_size=rows if cuda_graph else None,
        max_num_pages=_pages(rows, tokens) if cuda_graph else None, device=DEVICE, use_cuda_graph=cuda_graph,
    )


def _pages(rows: int, tokens: int) -> int:
    return 1 + tokens // PAGE + rows  # page 0 stays the sink


def _plan(wrapper: FlashInferMLAWrapper, rows: int, lens: list[int]) -> None:
    """A prefill of rows ``lens`` (0: a padding row, no pages), each on pages of its own."""
    lens = lens + [0] * (rows - len(lens))
    pages = [-(-n // PAGE) for n in lens]
    kv_indptr = torch.tensor([0, *torch.tensor(pages).cumsum(0).tolist()], dtype=torch.int32)
    wrapper.plan(
        qo_indptr=torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32),
        paged_kv_indptr=kv_indptr,
        paged_kv_indices=torch.arange(1, 1 + int(kv_indptr[-1]), dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor(
            [n - (p - 1) * PAGE if p else 0 for n, p in zip(lens, pages, strict=True)], dtype=torch.int32),
        causal=True, dtype=torch.bfloat16,
    )


def _captured(rows: int, tokens: int):
    """A wrapper captured on ``tokens`` spread over ``rows``, as the engine captures a prefill
    bucket, its graph, the graph's output and the static inputs it reads."""
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    cache = torch.randn(_pages(rows, tokens), PAGE, LORA + ROPE, generator=gen, device=DEVICE, dtype=torch.bfloat16)
    q_nope = torch.randn(tokens, HEADS, LORA, generator=gen, device=DEVICE, dtype=torch.bfloat16)
    q_pe = torch.randn(tokens, HEADS, ROPE, generator=gen, device=DEVICE, dtype=torch.bfloat16)
    wrapper = _wrapper(rows, tokens, cuda_graph=True)
    _plan(wrapper, rows, [tokens // rows] * rows)
    wrapper.run(q_nope, q_pe, cache)  # warm up off the graph, as the engine's capture does
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = wrapper.run(q_nope, q_pe, cache)
    return wrapper, graph, out, (q_nope, q_pe, cache), gen


@pytest.mark.parametrize(("rows", "tokens", "lens"), [
    # 150 tokens: as many a row as the capture's on its side of FlashInfer's split
    pytest.param(16, 256, [25] * 6, id="six-prompts-and-padding-rows"),
    pytest.param(16, 256, [25] * 5, id="five-prompts-and-padding-rows"),
    pytest.param(16, 256, [7] * 16, id="every-row-real"),
    # without the tail row this one plans the other grid too and still comes out right, its one work tile
    # landing on the first CTA pair: only the planned grid tells (test/modular/test_flashinfer_mla_gates.py)
    pytest.param(1, 64, [8], id="one-short-prompt"),
])
def test_a_replan_for_fewer_tokens_replays_as_it_runs_eager(rows, tokens, lens):
    wrapper, graph, out, (q_nope, q_pe, cache), gen = _captured(rows, tokens)
    _plan(wrapper, rows, lens)
    q_nope.copy_(torch.randn(q_nope.shape, generator=gen, device=DEVICE, dtype=q_nope.dtype))
    q_pe.copy_(torch.randn(q_pe.shape, generator=gen, device=DEVICE, dtype=q_pe.dtype))
    out.fill_(float("nan"))  # what the replay leaves unwritten stays visible
    graph.replay()
    torch.cuda.synchronize()

    eager = _wrapper(rows, tokens, cuda_graph=False)
    _plan(eager, rows, lens)
    real = sum(lens)
    want = eager.run(q_nope[:real], q_pe[:real], cache)  # an eager plan runs its queries alone
    torch.testing.assert_close(out[:real], want, atol=2e-2, rtol=2e-2)


def test_a_plan_past_the_captures_tokens_is_refused():
    wrapper, *_ = _captured(16, 256)
    with pytest.raises(ValueError, match="257 query tokens on a wrapper captured on 256"):
        _plan(wrapper, 16, [16] * 15 + [17])
