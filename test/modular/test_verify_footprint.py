"""A verify step writes its whole block before its settle takes the rejected entries back, so on every deployment we
ship that drafts, a request's footprint must cover the most its steps write. Each test runs one request in a pool that
holds just the footprint admission reserves, from the layout the model and its storage give: the worst case (a rewound
pool keeps one entry a step, a holed one its whole block) must admit every step and never take a page past it."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, ".")

import pytest
import torch
import yaml
from test_glm_configs import GREEDY, LONG, PICKER
from test_glm_configs import _config as glm_config
from test_kv_prefix_lease import _StubTransfer

from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.step import Segment, StepContext
from mstar.engine.state import Array
from mstar.engine.state.adapters import BINDINGS, Holes, Verify, kv_layouts, storage_of
from mstar.model.base import serving_resources
from mstar.model.registry import get_model_class

CONFIGS = Path(__file__).parents[2] / "configs"
LOGGER = "mstar.engine.resources.kv.manager"
RID = "r"


def _drafting() -> list:
    """Every deployment we ship whose model drafts tokens, so verifies them: a config that sets
    ``mtp_num_draft_tokens``, and each GLM config under glm.mdx's MTP override, alone and with its long-context one."""
    configs = [
        pytest.param(deployment, id=path.stem) for path in sorted(CONFIGS.glob("*.yaml"))
        if ((deployment := yaml.safe_load(path.read_text())).get("model_kwargs") or {}).get("mtp_num_draft_tokens")
    ]
    overrides = [
        pytest.param(glm_config(name, chosen), id="-".join((Path(name).stem, *chosen)))
        for name in PICKER for chosen in ((GREEDY,), (GREEDY, LONG))
    ]
    return configs + overrides


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def test_the_drafting_configs_are_found():
    assert _drafting(), "an empty list would skip the guard"


def _write(kv: KVManager, walk: str, label: str, span: int) -> bool:
    step, ctx = KVStep(segments=(Segment(RID, label, span),)), StepContext(
        request_ids=(RID,), graph_walk=walk, slot=0, capture=False,
    )
    if not kv.admit(step, ctx).ok:
        return False
    kv.plan(step, ctx)
    kv.commit(step, ctx)
    return True


@pytest.mark.parametrize("deployment", _drafting())
def test_a_verify_step_writes_inside_the_pages_admission_reserved(deployment, caplog):
    model = get_model_class(deployment["model"])("", tokenizer_mode="byte", **deployment["model_kwargs"])
    declared = model.declare_state()
    verifying = {each.name: each for each in declared if isinstance(each, Array) and each.verify_span > 1}
    specs = {spec.resource_key: spec for spec in serving_resources(model, deployment)}
    state_layout = model.process_prompt("hello", ["text"], ["text"]).metadata["state_layout"]
    checked = 0
    for key, by_label in kv_layouts(declared, state_layout, {}).items():
        if key not in verifying:
            continue
        array, page = verifying[key], specs[key].config.tokens_per_page
        block = array.verify_span
        kept = block if isinstance(BINDINGS[storage_of(array), Verify], Holes) else 1
        for label, layout in by_label.items():
            prompt = sum(span.length for span in layout.spans)
            # a budget that ends the prompt and an entry a step on a page's last slot, so whatever a step writes
            # past those takes the next page
            cap = -(prompt + 1) % page + 1
            caps = model.get_loop_caps(max_output_tokens=cap + 1)
            [(loop, _)] = layout.growth
            assert caps[loop] == cap
            request = KVReqConfig(needed_labels=[label])
            request.apply_conductor_config(kv_layout={label: layout.row()}, loop_caps=caps)
            footprint = request.kv_layout[label].pages(caps, page)
            kv = KVManager(
                cfg=PagedKVConfig(
                    num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=(footprint + 1) * page,
                    max_num_pages=footprint + 1, page_size=page,  # the sink page and the footprint
                ),
                name=key, joint_comm_group=None, transfer_engine_info=None,
                device=torch.device("cpu"), dtype=torch.float32,
            )
            kv.ingest_request(RID, request)
            with caplog.at_level(logging.ERROR, logger=LOGGER):
                assert _write(kv, "prefill", label, prompt)
                for step in range(cap):
                    assert _write(kv, "decode", label, block), (
                        f"{key}/{label}'s decode step {step} of {cap} writes a {block}-entry block "
                        f"past the {footprint} pages its footprint reserved (layout {request.kv_layout[label]})"
                    )
                    kv.correct_len(RID, label, kept - block)
            assert not caplog.records, caplog.text
            assert kv._streams[RID][label].peak <= footprint
            checked += 1
    assert checked, "no paged array verifies"
