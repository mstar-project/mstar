"""``compile_blocks`` compiles every graph of a block under its Inductor options, also
when an eager call in the middle (an attention, a cache write) splits the block into
graphs. Inductor runs up to its code generation; no GPU."""

from __future__ import annotations

import pytest
import torch
import torch._inductor.config as inductor_config
from torch import nn

from mstar.engine.accelerator_graph_runner import deterministic_inductor_options
from mstar.model.components.diffusion.compile_utils import _inductor_options, compile_blocks


@pytest.fixture
def generated(monkeypatch, torch_flag):
    """The Inductor flags in effect as each graph reaches code generation. The graph then runs as traced: its C++
    build is most of a minute, and the flags are all these tests read."""
    from torch._inductor import compile_fx
    from torch._inductor.output_code import OutputCode

    class Traced(OutputCode):
        def __init__(self, gm):
            self.gm, self._boxed_call = gm, True

        def __call__(self, inputs):
            return self.gm(*inputs)

        def post_compile(self, *args):
            pass

    flags = []

    def generate(gm, *args, **kwargs):
        flags.append((inductor_config.deterministic, inductor_config.emulate_precision_casts))
        return Traced(gm)

    monkeypatch.setattr(compile_fx, "fx_codegen_and_compile", generate)
    torch_flag(inductor_config, "force_disable_caches", True)  # a cached graph is not generated again
    torch._dynamo.reset()
    yield flags
    torch._dynamo.reset()  # nothing later may run a graph from here


@torch.compiler.disable
def _eager_middle(x):
    return x * 2


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(64)

    def forward(self, x):
        x = self.norm(x) + 1
        x = _eager_middle(x)
        return self.norm(x) * 3


@pytest.mark.skipif(not deterministic_inductor_options(), reason="this torch has no Inductor deterministic mode")
def test_a_block_split_by_an_eager_call_compiles_deterministic(generated):
    block = _Block()
    x = torch.randn(5, 64)
    with torch.no_grad():
        want = block(x)
        compile_blocks([block])
        torch.testing.assert_close(block(x), want)
    # one graph before the eager call and one after it, both deterministic and rounding as eager
    assert generated == [(True, True), (True, True)]


def test_autotune_keeps_the_level_mode_and_drops_deterministic():
    options = _inductor_options({"mode": "max-autotune-no-cudagraphs", "dynamic": False}, deterministic=False)
    assert options["max_autotune"] and options["emulate_precision_casts"]
    assert not options.get("deterministic", False)
