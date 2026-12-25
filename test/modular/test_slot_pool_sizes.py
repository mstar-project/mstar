"""``max_concurrent_requests`` sizes every pool that gives each request a slot.

A voice chat session takes a slot in six pools. Five of them keep one more, for padding rows."""

from __future__ import annotations

import pytest
import torch

from mstar.engine.resources.kv.bounded.config import BoundedKVSpec
from mstar.engine.resources.recurrent.config import RecurrentBlockConfig, RecurrentStateConfig, RecurrentStateSpec
from mstar.model.base import serving_resources
from mstar.model.glm5_next.config import KDA_STATE, MTP_SEED
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel
from mstar.model.nemotron_duplex.nemotron_duplex_model import NemotronDuplexModel


def _slots(model, **config) -> dict[str, int]:
    specs = serving_resources(model, config)
    return {spec.resource_key: spec.config.max_slots for spec in specs
            if isinstance(spec, (BoundedKVSpec, RecurrentStateSpec))}


def test_every_slot_pool_holds_the_requests_the_cap_admits():
    model = NemotronDuplexModel("unused")
    for config, sessions in (({}, model.DEFAULT_SESSIONS), ({"max_concurrent_requests": 48}, 48)):
        values = ("encoder_state", "encoder_front", "mamba_state", "talker_prev", "codec_state")
        assert _slots(model, **config) == {"encoder_kv": sessions, **dict.fromkeys(values, sessions + 1)}


def test_a_count_in_the_yaml_wins_over_the_cap():
    model = NemotronDuplexModel("unused")
    slots = _slots(model, max_concurrent_requests=8, resources={"mamba_state": {"max_slots": 20}})
    assert slots["mamba_state"] == 20 and slots["codec_state"] == 9


def test_a_pool_that_follows_another_follows_its_new_size():
    model = Glm5NextModel("x", config_variant="reduced", mtp_num_draft_tokens=1)
    slots = _slots(model, max_concurrent_requests=64)
    assert slots[KDA_STATE] == slots[MTP_SEED] == 65


@pytest.mark.parametrize(("no_sink", "slots"), [(False, 13), (True, 12)])
def test_a_request_gets_a_slot_for_each_label(no_sink, slots):
    config = RecurrentStateConfig(
        num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(4,), dtype=torch.float32)},
        labels=("cond", "uncond"), disable_sink_slot=no_sink,
    )
    config.size_for(6)
    assert config.max_slots == slots and config.usable_slots == 12


@pytest.mark.parametrize("cap", [0, "16", True])
def test_a_cap_that_is_no_count_is_refused(cap):
    with pytest.raises(ValueError, match="max_concurrent_requests must be an integer >= 1"):
        serving_resources(NemotronDuplexModel("unused"), {"max_concurrent_requests": cap})
