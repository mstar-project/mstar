"""Qwen3-Omni vision prefill rows ride in the Thinker's mixed steps: deepstack
is packed over every row (zeros beside non-vision rows), each row advances
MRoPE positions by its own rule, and such a step replays captures that take
deepstack. A decode row's Talker mask is a tensor of its own."""
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.accelerator_graph_config import decode_rows_then_prompt
from mstar.model.qwen3_omni.config import THINKER_ATTN, THINKER_KV, THINKER_MIXED, THINKER_SHARD, THINKER_TEXT_DECODE
from mstar.model.qwen3_omni.submodules import TalkerSubmodule, ThinkerSubmodule
from mstar.model.submodule_base import ARNodeInputs, with_segment_steps

HIDDEN = 4


@pytest.fixture
def thinker():
    thinker = object.__new__(ThinkerSubmodule)
    thinker.__dict__["config"] = SimpleNamespace(
        vision=SimpleNamespace(deepstack_visual_indexes=[1, 2]), thinker_hidden_size=HIDDEN,
        thinker_capture_batch_sizes=None,
    )
    return thinker


def _row(n, walk, deepstack=None, advance=None):
    tensor_inputs = {}
    if deepstack is not None:
        tensor_inputs = {"deepstack": deepstack, "mrope_pos_advance": advance}
    return ARNodeInputs(input_seq_len=n, graph_walk=walk, tensor_inputs=tensor_inputs)


def test_deepstack_is_packed_over_every_row(thinker):
    vision = [torch.full((3, HIDDEN), 1.0), torch.full((3, HIDDEN), 2.0)]
    rows = [_row(1, "thinker_decode"), _row(3, "prefill_vision", vision, 9), _row(2, "prefill_text")]

    out = thinker._deepstack_inputs(rows, torch.float, torch.device("cpu"))

    assert sorted(out) == ["deepstack_0", "deepstack_1"]
    assert out["deepstack_0"][:, 0].tolist() == [0, 1, 1, 1, 0, 0]
    assert out["deepstack_1"][:, 0].tolist() == [0, 2, 2, 2, 0, 0]


def test_each_row_of_a_mixed_step_advances_positions_by_its_own_rule(thinker):
    vision = [torch.zeros(3, HIDDEN)] * 2
    rows = [_row(1, "thinker_decode"), _row(3, "prefill_vision", vision, 9), _row(2, "prefill_text")]

    step = thinker.declare_step(THINKER_MIXED, [0, 1, 2], rows)

    assert step.state[THINKER_KV].advance == (1, 9, 2)


class _TokenEmbedder:
    """The Thinker body as `preprocess` reads it: token ``t`` embeds as a row of ``t``s."""

    mask_padding = False
    model = SimpleNamespace(embed_tokens=lambda ids: ids.float().unsqueeze(-1).expand(-1, HIDDEN))

    def maybe_log_expert_load(self, synthetic=False):
        pass


@pytest.mark.parametrize("walks", [
    ["thinker_decode"] * 3,
    ["thinker_decode", "prefill_text", "thinker_decode", "thinker_decode"],
    ["prefill_text", "thinker_decode"],
])
def test_a_step_s_decode_rows_are_embedded_each_in_its_place(thinker, walks):
    """A step's decode tokens are embedded in one call and laid back in row
    order beside the prompt rows' own embeddings."""
    lens = [1 if walk == "thinker_decode" else 2 for walk in walks]
    thinker.config.thinker_head_dim, thinker.config.thinker_text = 128, SimpleNamespace(rope_theta=1e6)
    thinker.__dict__.update(
        model=_TokenEmbedder(), _cached_device=torch.device("cpu"), _inv_freq=None,
        kv=SimpleNamespace(
            _check_open=lambda call: None, label="main",
            positions=SimpleNamespace(pos_ids=lambda label: torch.arange(sum(lens))),
        ),
    )
    rows = [
        ARNodeInputs(input_seq_len=1, input_ids=torch.tensor([10 + i]), graph_walk=walk) if walk == "thinker_decode"
        else ARNodeInputs(input_seq_len=2, input_embeds=torch.full((2, HIDDEN), -1.0 - i), graph_walk=walk)
        for i, walk in enumerate(walks)
    ]
    engine_inputs = SimpleNamespace(synthetic=False, request_ids=list(range(len(rows))), real_seq_len=None)

    embeds = thinker.preprocess(THINKER_MIXED, engine_inputs, rows)["input_embeds"]

    expected = [10 + i if walk == "thinker_decode" else -1 - i for i, walk in enumerate(walks) for _ in range(lens[i])]
    assert embeds[:, 0].tolist() == expected, "a decode row was handed another row's embedding"


@pytest.mark.parametrize("step_walk,walks,key", [
    (THINKER_MIXED, ["thinker_decode", "prefill_vision"], "deepstack"),
    (THINKER_MIXED, ["thinker_decode", "prefill_text"], None),
    ("prefill_vision", ["prefill_vision", "prefill_vision"], "deepstack"),
])
def test_a_step_with_a_vision_row_replays_the_deepstack_captures(thinker, step_walk, walks, key):
    info = {i: SimpleNamespace(graph_walk=w, step_metadata={}) for i, w in enumerate(walks)}

    assert thinker.cg_key_info(step_walk, info) == key


def test_mixed_steps_replay_captures_of_their_own_laid_out_for_the_split(thinker):
    configs = thinker.get_accelerator_graph_configs(torch.device("cpu"))
    mixed = [c for c in configs if THINKER_MIXED in c.replay_graph_walks]

    # the attention resource finds a step's split by the walk its capture ran under
    assert [c.capture_graph_walk for c in mixed] == [THINKER_MIXED, THINKER_MIXED]
    assert sorted(str(c.additional_key_info) for c in mixed) == ["None", "deepstack"]
    assert all(c.token_layout is decode_rows_then_prompt for c in mixed)
    vision = [c for c in configs if "prefill_vision" in c.replay_graph_walks]
    assert len(vision) == 1 and vision[0].additional_key_info == "deepstack"


def test_an_unchunked_deployment_captures_mixed_steps_as_far_as_vision_prefill(thinker):
    """Chunking is off on an SP Thinker, so a mixed step can hold a whole vision prompt; its serving config
    takes the mixed captures to the vision ladder's top rather than leaving such steps eager."""
    from pathlib import Path

    import yaml

    from mstar.engine.accelerator_graph_config import apply_token_ladders

    path = Path(__file__).resolve().parents[2] / "configs" / "qwen3omni_thinker_tp4_sp2.yaml"
    ladders = yaml.safe_load(path.read_text())["prefill_token_buckets"]["Thinker"]
    configs = thinker.get_accelerator_graph_configs(torch.device("cpu"))
    # no budget on the node: nothing trims the ladder
    apply_token_ladders("Thinker", configs, ladders, lambda walk, rows: None, lambda c: c.capture_batch_sizes)
    mixed = [c for c in configs if c.capture_graph_walk == THINKER_MIXED]
    assert len(mixed) == 2
    for config in mixed:
        assert config.capture_token_lengths[1][-1] == ThinkerSubmodule.PREFILL_VISION_TOKEN_BUCKETS[-1]


def test_a_step_at_the_token_budget_has_a_capture_of_its_size(thinker):
    budget = ThinkerSubmodule.MAX_BATCH_TOKENS
    mixed = [c for c in thinker.get_accelerator_graph_configs(torch.device("cpu"))
             if THINKER_MIXED in c.replay_graph_walks]
    assert len(mixed) == 2
    for config in mixed:
        assert all(budget in ladder for ladder in config.capture_token_lengths.values())
    # a Thinker prefill chunk reaches the Talker whole, as one prefill row
    assert budget in TalkerSubmodule.TALKER_PREFILL_TOKEN_BUCKETS


def test_a_mixed_step_runs_every_multi_token_walk_on_the_prefill_kernel(monkeypatch):
    from mstar.model.components.aut_submodule import AuTEncoderSubmodule
    from mstar.model.qwen3_omni.qwen3_omni_model import THINKER_MIXED_SPLIT, Qwen3OmniModel

    model = object.__new__(Qwen3OmniModel)
    model.config = SimpleNamespace(audio_encoder=None)
    monkeypatch.setattr(AuTEncoderSubmodule, "max_windows_per_replay", classmethod(lambda cls, audio: 1))
    assert model.kernel_settings()[THINKER_ATTN]["splits"] == (THINKER_MIXED_SPLIT,)

    walks = Qwen3OmniModel.get_combined_graph_walks(model)["Thinker"][THINKER_MIXED]
    assert THINKER_MIXED_SPLIT.combined_walk == THINKER_MIXED
    # the split's decode kernel reads only one-token rows; any other walk there would end its run
    assert set(THINKER_MIXED_SPLIT.prefill_walks) == walks - {"thinker_decode", THINKER_TEXT_DECODE}


@pytest.mark.parametrize("step_walk,walks", [
    (THINKER_MIXED, ["thinker_decode", "prefill_vision"]),
    (THINKER_MIXED, ["thinker_decode", "prefill_text"]),
    ("prefill_vision", ["prefill_vision", "prefill_vision"]),
])
def test_declare_step_stamps_the_key_cg_key_info_leased(thinker, step_walk, walks):
    vision = [torch.zeros(1, HIDDEN)] * 2
    rows = [_row(1, w, vision if w == "prefill_vision" else None, 4) for w in walks]
    info = {i: SimpleNamespace(graph_walk=w, step_metadata={}) for i, w in enumerate(walks)}

    step = thinker.declare_step(step_walk, list(range(len(rows))), rows)

    assert step.cg_key_info == thinker.cg_key_info(step_walk, info)


@pytest.mark.parametrize("step_walk,walks", [
    ("thinker_decode", ["thinker_decode", "thinker_decode"]),
    ("prefill_text", ["prefill_text"]),
    ("prefill_vision", ["prefill_vision"]),
    (THINKER_MIXED, ["thinker_decode", "prefill_audio"]),
])
def test_every_step_plans_the_sequence_shard_over_its_tokens(thinker, step_walk, walks):
    """The Thinker's attention and positions depend on its sequence shard, whose step the engine
    adds from the node's segments (the Thinker declares none), at any SP size."""
    rows = [_row(1 if w == "thinker_decode" else 3, w) for w in walks]

    step = with_segment_steps(thinker.declare_step(step_walk, list(range(len(rows))), rows), (THINKER_SHARD,))

    assert step.steps[THINKER_SHARD].segments == tuple(step.segments) and len(step.segments) == len(rows)


class _DecodeModel:
    """The Thinker body at decode: one hidden per row, a token per row."""

    model = SimpleNamespace(embed_tokens=lambda input_ids: torch.randn(len(input_ids), HIDDEN))

    def __call__(self, input_embeds, **kwargs):
        return input_embeds, input_embeds, input_embeds

    def lm_head(self, hidden):
        return hidden


class _Greedy:
    """A sampler's handle, over a resource that takes each row's best token."""

    _open, _drawn, sampler, rows = True, 0, SimpleNamespace(draws=1 << 30), ()
    resource = SimpleNamespace(sample=lambda request_ids, logits: logits.argmax(-1))


def _decode_inputs(rows):
    """What ``preprocess`` hands an eager decode step's forward."""
    return {"input_ids": torch.zeros(rows, dtype=torch.long), "cos_3d": torch.zeros(rows), "sin_3d": torch.zeros(rows)}


def _decode_rows_outputs(thinker, step_walk, walks):
    """What postprocess leaves for each decode row of a step: from a decode
    step (row views of one clone) or a mixed one (cut from the pack)."""
    rids = [str(i) for i in range(len(walks))]
    if step_walk == "thinker_decode":
        thinker.__dict__.update(model=_DecodeModel(), sampler=_Greedy())
        engine_inputs = SimpleNamespace(request_ids=rids)
        out = thinker.forward_batched(step_walk, engine_inputs, **_decode_inputs(len(rids)))
        # what the engine hands each row: views of one clone of the batch tensor
        rows = out.clone_row_outputs(len(rids))
        per_row = [{name: [rows[name].split(1)[i]] for name in rows} for i in range(len(rids))]
    else:
        lens = [1 if w == "thinker_decode" else 3 for w in walks]
        inputs = [
            ARNodeInputs(input_seq_len=n, graph_walk=w, tensor_inputs={} if w == "thinker_decode" else {
                "masks_for_talker": torch.ones(2, n),
            })
            for n, w in zip(lens, walks, strict=True)
        ]
        packed = {"__batched_thinker_states__": torch.randn(sum(lens), 2 * HIDDEN)}
        unpacked = thinker.unpack_packed_outputs(packed, rids, lens, inputs, {})
        per_row = [unpacked[rid] for rid in rids]
    for rid, walk, outputs in zip(rids, walks, per_row, strict=True):
        thinker.postprocess(rid, SimpleNamespace(graph_walk=walk, step_metadata={}), outputs)
    return [o for o, w in zip(per_row, walks, strict=True) if w == "thinker_decode"]


@pytest.mark.parametrize("step_walk,walks", [
    ("thinker_decode", ["thinker_decode"] * 3),
    (THINKER_MIXED, ["thinker_decode", "prefill_text", "thinker_decode", "thinker_decode"]),
])
def test_every_decode_row_gets_its_own_talker_mask(thinker, step_walk, walks):
    """A decode row's Talker mask is ``[False]`` in storage of its own, in a
    decode step or a mixed one: the RDMA/TCP store registers each output
    tensor's address for remote reads, and one tensor shared by every row
    would be registered once per row at the same address."""
    masks = [o["thinker_mask"][0] for o in _decode_rows_outputs(thinker, step_walk, walks)]

    assert all(m.dtype == torch.bool and m.shape == (1,) and not m.any() for m in masks)
    assert len({m.data_ptr() for m in masks}) == len(masks)


def test_a_decode_step_s_thinker_states_are_the_rows_the_engine_handed_out(thinker):
    """A decode step's ``thinker_states`` row output is already the Talker's
    layer-0 row, so postprocess leaves the engine's row view as it is: a
    rebound slice would fail the row-output fast store's identity check."""
    rids = ["0", "1", "2"]
    thinker.__dict__.update(model=_DecodeModel(), sampler=_Greedy())
    engine_inputs = SimpleNamespace(request_ids=rids)
    out = thinker.forward_batched("thinker_decode", engine_inputs, **_decode_inputs(len(rids)))
    rows = out.clone_row_outputs(len(rids))
    views = rows["thinker_states"].split(1)
    for i, rid in enumerate(rids):
        outputs = {name: [rows[name].split(1)[i]] for name in rows}
        outputs["thinker_states"] = [views[i]]
        thinker.postprocess(rid, SimpleNamespace(graph_walk="thinker_decode", step_metadata={}), outputs)
        assert outputs["thinker_states"][0] is views[i]
        assert outputs["thinker_states"][0].shape == (1, HIDDEN)
    # a lone decode row runs the unbatched forward: the same layer-0 row
    info = SimpleNamespace(graph_walk="thinker_decode", step_metadata={})
    single = SimpleNamespace(request_ids=["0"], single_request_info=info)
    outputs = thinker.forward("thinker_decode", single, **_decode_inputs(1))
    thinker.postprocess("0", info, outputs)
    assert outputs["thinker_states"][0].shape == (1, HIDDEN)


@pytest.mark.parametrize("step_walk,rows,batched", [
    (THINKER_MIXED, 1, True), ("thinker_decode", 1, False), ("thinker_decode", 2, True),
])
def test_a_mixed_step_left_with_one_row_still_runs_batched(thinker, step_walk, rows, batched):
    """The per-request forward samples a decode row only in a step of the decode walk. When the
    prefix cache served the other rows, a mixed step's one decode row got no token and failed."""
    row = _row(1, "thinker_decode")

    assert thinker.can_batch(SimpleNamespace(graph_walk=step_walk), [row] * rows) is batched
