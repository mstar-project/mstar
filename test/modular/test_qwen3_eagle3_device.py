"""Qwen3 with an EAGLE-3 drafter on CUDA: a tiny random target and drafter on the real `Engine` with the device's own
kernels (FlashInfer's paged attention, the fused q/k-norm RoPE K/V writes, the position resource's RoPE for the
drafter's layer, the sampler's verify), eager and captured, in bfloat16 under autocast, captured planned ahead
(`mode: asynchronous`), and `mode: auto` where FA3 verify runs and where it doesn't. What a served 8B model would
otherwise be the first to run: a captured verify step (the seed's
read, the chain's scratch passes, the target, verify, settle, the drafter's kept entries and the next seed in one
graph) on the resident tables, its anchor read off the device when planned ahead.

Greedy tokens and drafts must match the dense float64 recomputation on the same weights up to the margin rule of
`test_qwen3_dspark_device`: where the two first differ, the oracle's top-2 gap is a near tie a bfloat16 step may flip.
With the oracle's own continuation forced as drafts, blocks are accepted whole and the same rule checks what each
settle and seed kept.

`test_qwen3_eagle3.py` covers the same on the CPU.
"""
from __future__ import annotations

import sys

import pytest
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

from qwen3_dspark_cpu import make_model, reference_eagle3_drafts, write_checkpoints, write_eagle3  # noqa: E402
from test_qwen3_dspark_device import (  # noqa: E402, F401  (_env: the device fixture)
    MARGIN,
    MODES,
    PROMPTS,
    SHAPES,
    K,
    _check_device_reads,
    _check_tokens,
    _cuda_reason,
    _env,
    _first_divergence,
    _Force,
    _oracle,
    _run,
)

pytestmark = pytest.mark.skipif(_cuda_reason() is not None, reason=str(_cuda_reason()))

LAYER = {key: SHAPES[key] for key in (
    "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size",
)}


def _check_resident(driver, captured: bool) -> None:
    """Captured where FA3 can run its verify steps, every decode capture replays on the resident tables with nothing
    planned on the host, so the EAGLE-3 steps the test checks are the ones a served model runs."""
    from mstar.engine.resources.attn.fa3_paged import fa3_paged_unavailable_reason

    if not captured or fa3_paged_unavailable_reason(torch.device("cuda"), SHAPES["head_dim"], torch.bfloat16):
        return
    planner = driver.eng._submodules["LLM"].resident
    assert planner is not None and "decode" in planner.walks, "the verify walk planned on the host"
    assert not planner.host_planned("decode"), planner.host_planned("decode")


def _model(tmp_path, mode: str):
    target, _ = write_checkpoints(tmp_path, target={**SHAPES, "torch_dtype": "bfloat16"})
    return make_model(target, write_eagle3(tmp_path, {"draft_vocab_size": 128}, LAYER), K, mode, method="eagle3")


@pytest.mark.parametrize("captured, mode", MODES)
def test_greedy_tokens_and_drafts_match_a_dense_recomputation(tmp_path, captured, mode):
    model = _model(tmp_path, mode)
    driver, sub = _run(model, PROMPTS, captured)
    _check_device_reads(driver, mode)
    _check_resident(driver, captured)
    ref = _oracle(model, sub)
    _check_tokens(ref, PROMPTS, driver.out)
    checked = 0
    for rid, at, drafts in driver.drafts:
        seq = PROMPTS[rid] + driver.out[rid]
        margins: list[float] = []
        want, _ = reference_eagle3_drafts(ref.model, ref.drafter, seq, at, margins)
        j = _first_divergence(want, drafts)
        # past the first difference the chain drafts from another token
        assert j is None or margins[j] <= MARGIN, (rid, at, want, drafts, margins)
        checked += 1
    assert checked >= 2 * len(PROMPTS)


def test_a_float32_draft_head_seeds_in_the_compute_dtype(tmp_path):
    """A head kept in float32 (``fp32_modules: [drafter.lm_head]``) under bfloat16 autocast: the seed holds the layer's
    output in the node's compute dtype, as it declares, whatever dtype the head's weights are in."""
    model = _model(tmp_path, "synchronous")
    driver, sub = _run(model, PROMPTS, False, prepare=lambda sub: sub.drafter.lm_head.float())
    assert sub.drafter.lm_head.weight.dtype == torch.float32
    _check_tokens(_oracle(model, sub), PROMPTS, driver.out)
    assert driver.accepted


@pytest.mark.parametrize("captured, mode", MODES)
def test_accepted_blocks_keep_what_the_next_steps_attend(tmp_path, captured, mode):
    """The oracle's continuation as drafts: blocks are mostly accepted whole, and the tokens still follow the margin
    rule, so each settle kept the entries the next steps attend, at their positions."""
    model = _model(tmp_path, mode)
    force = _Force(model)
    driver, sub = _run(model, PROMPTS, captured, force=force)
    _check_device_reads(driver, mode)
    _check_resident(driver, captured)
    _check_tokens(_oracle(model, sub), PROMPTS, driver.out)
    assert sum(driver.accepted) >= K * len(driver.accepted) // 2, driver.accepted


def test_auto_where_fa3_verify_can_t_run_plans_each_step_once_the_last_is_cut(tmp_path, monkeypatch):
    """``mode: auto``, as the shipped config sets it, where FA3's paged kernel can't run (as off Hopper): the engine
    plans each verify step once the last is cut, at lag 1, over captures built asynchronous, whose rows read each
    anchor on the device. With the oracle's continuation as drafts, the tokens follow the margin rule and blocks are
    mostly accepted whole."""
    from mstar.engine.resources.attn import fa3_paged

    monkeypatch.setattr(fa3_paged, "fa3_paged_unavailable_reason",
                        lambda *args, **kwargs: "paged FA3 runs on SM90, not compute capability (8, 0)")
    model = _model(tmp_path, "auto")
    driver, sub = _run(model, PROMPTS, True, force=_Force(model), ahead=False)
    _check_device_reads(driver, "auto")
    _check_tokens(_oracle(model, sub), PROMPTS, driver.out)
    assert sum(driver.accepted) >= K * len(driver.accepted) // 2, driver.accepted
