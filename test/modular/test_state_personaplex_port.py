"""PersonaPlex builds the specs and steps it wrote by hand before its port to the state contract.

The hand-written specs and steps below are the reference, copied from the model as it stood before the port
(``get_node_resources`` and the two ``declare_step``s), so the adapter can't pass by agreeing with itself. The
decoder's state blocks are the one part taken from the decoder rather than written out: they are the served Mimi's
conv tails and keys and values, which ``test_personaplex_mimi`` holds to a real build.
"""

from __future__ import annotations

import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from test_state_ports import _assert_equal_per_key, _assert_steps_equal, _bind

from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep
from mstar.engine.resources.kv.config import KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.position.config import PositionConfig, PositionSpec, PositionStep
from mstar.engine.resources.recurrent.config import (
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.sampler.config import SamplerSpec, SamplerStep
from mstar.engine.resources.spec import apply_yaml_overrides
from mstar.engine.resources.step import Segment, SubmoduleStep
from mstar.engine.state.adapters import StateSetup
from mstar.engine.state.analysis import state_declaration_problems
from mstar.model.base import enabled_resources, serving_resources
from mstar.model.personaplex import config as cfg
from mstar.model.personaplex.personaplex_model import PersonaPlexModel
from mstar.model.personaplex.submodules import LMSubmodule, MimiDecoderSubmodule
from mstar.model.submodule_base import ARNodeInputs, NodeInputs, NodeSubmodule, engine_step


def _model() -> PersonaPlexModel:
    return PersonaPlexModel(skip_weight_loading=True)


def _mimi_blocks() -> dict[str, RecurrentBlockConfig]:
    from mstar.model.personaplex.components.mimi import MimiCodec, build_hf_mimi
    from mstar.model.personaplex.components.mimi_stream import IncrementalMimiDecoder

    with torch.device("meta"):
        codec = MimiCodec(build_hf_mimi().float())
    return {name: RecurrentBlockConfig(shape, dtype)
            for name, (shape, dtype) in IncrementalMimiDecoder(codec).state_blocks().items()}


def _reference(model: PersonaPlexModel) -> list:
    """``get_node_resources`` as it stood before the port."""
    c = model.lm_config
    kv = PagedKVConfig(
        num_layers=c.num_layers, num_kv_heads=c.num_heads, head_dim=c.head_dim,
        max_seq_len=cfg.MAX_TEMPORAL_FORWARDS, num_qo_heads=c.num_heads, max_num_pages=128,
        dtype=torch.bfloat16,  # the engine's KV default then; the LM now names it, being outside autocast
    )
    lm = {cfg.LM_NODE}
    return [
        KVSpec(resource_key=cfg.LM_KV, nodes=lm, config=kv),
        AttentionSpec(resource_key=cfg.LM_ATTN, nodes=lm, config=AttentionConfig(kv_cache=cfg.LM_KV)),
        PositionSpec(
            resource_key=cfg.LM_POS, nodes=lm,
            config=PositionConfig(kv_cache=cfg.LM_KV, interleave=True, rope_theta=float(c.rope_theta)),
        ),
        SamplerSpec(resource_key=cfg.TEXT_SAMPLER, nodes=lm, vocab_size=c.text_card, enable_repetition_penalty=False),
        SamplerSpec(resource_key=cfg.DEPTH_SAMPLER, nodes=lm, vocab_size=c.card, enable_repetition_penalty=False),
        RecurrentStateSpec(
            resource_key=cfg.LM_CACHE, nodes=lm,
            config=RecurrentStateConfig(num_layers=1, blocks={
                "tokens": RecurrentBlockConfig((cfg.NUM_CODEBOOKS, cfg.CACHE_SIZE), torch.int64),
                "provided": RecurrentBlockConfig((cfg.NUM_CODEBOOKS, cfg.CACHE_SIZE), torch.int64),
                "offset": RecurrentBlockConfig((), torch.int64),
            }, labels=(cfg.KV_LABEL,)),
        ),
        RecurrentStateSpec(
            resource_key=cfg.MIMI_STATE, nodes={cfg.MIMI_DECODER_NODE},
            config=RecurrentStateConfig(num_layers=1, blocks=_mimi_blocks(), max_slots=cfg.DEFAULT_DECODER_STREAMS + 1),
        ),
    ]


def test_specs_equal_the_hand_written_ones():
    model = _model()
    _assert_equal_per_key(enabled_resources(model, {}, StateSetup()), _reference(model))


def test_specs_equal_the_hand_written_ones_after_a_deployments_overrides():
    model = _model()
    deployment = {"resources": {cfg.LM_KV: {"page_size": 64, "max_num_pages": 512},
                                cfg.LM_CACHE: {"max_slots": 33}, cfg.MIMI_STATE: {"max_slots": 33}}}
    expected = _reference(model)
    apply_yaml_overrides(expected, deployment)
    _assert_equal_per_key(serving_resources(model, deployment), expected)


def test_the_lm_kv_has_a_dtype_though_the_lm_runs_outside_autocast():
    """The worker gives a resource its nodes' compute dtype, and the LM keeps its build dtypes without autocast, so
    it gives the LM's none: without its own dtype the KV refuses to build at startup."""
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.engine.state.adapters import build_specs

    model = _model()
    node_dtype = model.get_node_precision(cfg.LM_NODE).compute_dtype
    assert node_dtype is None
    info = EngineResourceInfo(device=torch.device("cpu"), compute_dtype=None, node_dtypes={cfg.LM_NODE: node_dtype})
    declared = build_specs(model.declare_state(), kernel_settings=model.kernel_settings(), setup=StateSetup())
    specs = {spec.resource_key: spec for spec in declared}
    assert info.resolve_dtype(specs[cfg.LM_KV].config.dtype, cfg.LM_KV) == torch.bfloat16


def test_the_declaration_has_no_problems():
    assert state_declaration_problems(_model()) == []


def _node(cls) -> NodeSubmodule:
    node = cls.__new__(cls)
    NodeSubmodule.__init__(node)
    return node


def _reference_step(steps: dict, rids) -> SubmoduleStep:
    return SubmoduleStep(segments=[Segment(request_id=rid, label=cfg.KV_LABEL, span=1) for rid in rids], steps=steps)


@pytest.mark.parametrize("walk", [cfg.CONDITIONING_WALK, cfg.GENERATE_WALK, cfg.GENERATE_AUDIO_WALK])
def test_lm_steps_equal_the_hand_written_ones(walk):
    node = _bind(_node(LMSubmodule), _model(), cfg.LM_NODE)
    steps = {cfg.LM_KV: KVStep(), cfg.LM_ATTN: AttentionStep(causal=True), cfg.LM_POS: PositionStep(),
             cfg.LM_CACHE: RecurrentStep()}
    if walk != cfg.CONDITIONING_WALK:
        steps |= {name: SamplerStep(apply_penalty=False) for name in (cfg.TEXT_SAMPLER, cfg.DEPTH_SAMPLER)}
    step = engine_step(node, walk, [1, 2], [ARNodeInputs(input_seq_len=1)] * 2)
    _assert_steps_equal(step, _reference_step(steps, [1, 2]))


def test_decoder_step_equals_the_hand_written_one():
    node = _bind(_node(MimiDecoderSubmodule), _model(), cfg.MIMI_DECODER_NODE)
    inputs = [NodeInputs(kwargs={"frames": 4, "keep": 7680, "emitted": 7680}),
              NodeInputs(kwargs={"frames": 0, "keep": 0, "emitted": 0})]
    step = engine_step(node, cfg.CODEC_WALK, [1, 2], inputs)
    _assert_steps_equal(step, _reference_step({cfg.MIMI_STATE: RecurrentStep()}, [1, 2]))
