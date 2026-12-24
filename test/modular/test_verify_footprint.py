"""A verify step writes its whole block before its settle takes the rejected entries back, and the worker builds the
next step before a step's stop lands, so on every deployment we ship that drafts, a request's footprint must cover the
most its steps write. Each test runs one request in a pool that holds just the footprint admission reserves, from the
layout the model and its storage give, with the KV manager's debug checks on: the steps that write furthest must each
be admitted, commit inside the layout and never take a page past the footprint."""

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
        if (deployment := yaml.safe_load(path.read_text())).get("model") in ("glm52", "glm5_next")
        and (deployment.get("model_kwargs") or {}).get("mtp_num_draft_tokens")
    ]
    overrides = [
        pytest.param(glm_config(name, chosen), id="-".join((Path(name).stem, *chosen)))
        for name in PICKER for chosen in ((GREEDY,), (GREEDY, LONG))
    ]
    return configs + overrides


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    # each commit checked against the layout, and a stream's most pages kept
    monkeypatch.setattr(manager_mod, "_DEBUG_ASSERTS", True)


def _steps(prompt: int, page: int, block: int, holed: bool) -> tuple[int, list[int | None]]:
    """The decode cap and what each verify step keeps (None: never settled) for the steps that write furthest past
    ``prompt``. A holed pool keeps each block whole, so ``cap`` full steps. A rewound one keeps at least one entry a
    step and stops once ``cap`` are kept: steps that keep ``cap - 1`` in all, one that keeps its whole block and
    stops, and the step the worker built before that stop landed, which writes ``2 * block - 1`` past
    ``prompt + cap``. Its cap puts that last entry on a page's first slot, so a footprint one entry short holds a
    page too few."""
    if holed:
        cap = -(prompt + 1) % page + 1
        return cap, [block] * cap
    cap = (2 - prompt - 2 * block) % page
    cap += page if cap < 3 else 0
    return cap, [2] + [1] * (cap - 3) + [block, None]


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
        holed = isinstance(BINDINGS[storage_of(array), Verify], Holes)
        for label, layout in by_label.items():
            prompt = sum(span.length for span in layout.spans)
            cap, steps = _steps(prompt, page, block, holed)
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
                for step, kept in enumerate(steps):
                    assert _write(kv, "decode", label, block), (
                        f"{key}/{label}'s decode step {step} of {len(steps)} writes a {block}-entry block "
                        f"past the {footprint} pages its footprint reserved (layout {request.kv_layout[label]})"
                    )
                    if kept is not None:
                        kv.correct_len(RID, label, kept - block)
            assert not caplog.records, caplog.text
            assert kv._streams[RID][label].peak <= footprint
            checked += 1
    assert checked, "no paged array verifies"


@pytest.mark.parametrize("deployment", _drafting())
def test_the_startup_check_refuses_a_pool_a_full_length_request_cannot_reserve(deployment):
    """The startup check sizes a verifying pool's request as admission does, with the rows its verify blocks write
    past the kept entries: the smallest pool it passes admits a request whose loop runs to the pool's last position,
    the most `KVReqConfig.validate` lets a layout hold, and a page fewer, which would refuse that request with a 400,
    fails the deployment's validation instead. A holed pool keeps its blocks inside its rows, so its check is the
    same with and without them."""
    model = get_model_class(deployment["model"])("", tokenizer_mode="byte", **deployment["model_kwargs"])
    declared = model.declare_state()
    verifying = {each.name for each in declared if isinstance(each, Array) and each.verify_span > 1}
    state_layout = model.process_prompt("hello", ["text"], ["text"]).metadata["state_layout"]

    def sized(key: str, pages: int | None) -> tuple[dict, object]:
        """The deployment with ``key``'s pool at ``pages`` (None: as shipped), and that pool's spec. Capped at one
        request, which a pool sized from this one's pages (GLM-5.2's draft seeds) still holds."""
        resources = deployment.get("resources") or {}
        pool = {**(resources.get(key) or {}), **({} if pages is None else {"max_num_pages": pages})}
        config = {**deployment, "max_concurrent_requests": 1, "resources": {**resources, key: pool}}
        (spec,) = (spec for spec in serving_resources(model, config) if spec.resource_key == key)
        return config, spec

    checked = 0
    for key, by_label in kv_layouts(declared, state_layout, {}).items():
        if key not in verifying:
            continue
        ((label, layout),) = by_label.items()
        ((loop, slots),) = layout.growth
        _, spec = sized(key, None)
        caps = {loop: (spec.config.max_seq_len - sum(span.length for span in layout.spans)) // slots}
        request = KVReqConfig(needed_labels=[label])
        request.apply_conductor_config(kv_layout={label: layout.row()}, loop_caps=caps)
        # with the sink page, in pages as max_num_pages counts them
        holds = spec.config.pages_of(1 + request.pages(spec.nodes, caps, spec.config), round_up=True)

        config, spec = sized(key, holds)
        model.validate_config_yaml(config, "cfg.yaml")
        request.validate(spec)
        config, spec = sized(key, holds - 1)
        with pytest.raises(ValueError, match=f"a request at full length and the sink page need {holds} pages"):
            model.validate_config_yaml(config, "cfg.yaml")
        with pytest.raises(ValueError, match="pages"):
            request.validate(spec)
        checked += 1
    assert checked, "no paged array verifies"
