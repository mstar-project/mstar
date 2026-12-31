"""The GLM serving configs against docs/mintlify/models/glm.mdx: its deploy picker names every
one, and each config, with the overrides the page gives for it applied, starts and holds its
requests."""
import json
import logging
import re
from pathlib import Path

import pytest
import yaml

from mstar.engine.accelerator_graph_config import DEFAULT_CAPTURE_BATCH_SIZES
from mstar.model.registry import get_model_class, model_init_kwargs
from mstar.model.utils import check_kv_pools_fit
from mstar.validation import validate_deployment

ROOT = Path(__file__).resolve().parents[2]
DOCS = (ROOT / "docs" / "mintlify" / "models" / "glm.mdx").read_text()
# the page's checkpoint picker, whose list is JSON (test/ci/test_model_recipes.py reads it too)
DEPLOY = re.compile(r"<DeployCommand [^>]*?checkpoints=\{(\[.*?\])\} />", re.S)
KV_KEY = {"glm5_next": "kv_cache", "glm52": "kv"}


def _picker() -> dict[str, dict]:
    """Config file name -> its entry in the deploy picker, with its checkpoint's launcher key
    as ``model``."""
    (checkpoints,) = DEPLOY.findall(DOCS)
    return {
        config["file"]: {**config, "model": checkpoint["key"]}
        for checkpoint in json.loads(checkpoints)
        for config in checkpoint["configs"]
    }


def _overrides() -> dict[str, dict[str, dict]]:
    """Model -> what the override is for -> the YAML block the page gives for it (a block
    whose first line is ``# <model>: <what>``)."""
    found: dict[str, dict[str, dict]] = {}
    for body in re.findall(r"^```yaml\n(.*?)^```$", DOCS, re.M | re.S):
        if m := re.match(r"# (glm\w+): (.+)\n", body):
            found.setdefault(m[1], {})[m[2]] = yaml.safe_load(body)
    return found


PICKER = _picker()
OVERRIDES = _overrides()
GREEDY, LONG = "greedy requests (MTP)", "long context"
# each config plain, with each override, and with both (MTP first, as the docs say)
DEPLOYMENTS = [
    pytest.param(name, overrides, id="-".join((name, *overrides)))
    for name in PICKER
    for overrides in ((), (GREEDY,), (LONG,), (GREEDY, LONG))
]


def _merged(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        nested = isinstance(value, dict) and isinstance(base.get(key), dict)
        out[key] = _merged(base[key], value) if nested else value
    return out


def _config(name: str, overrides: tuple[str, ...] = ()) -> dict:
    """``configs/<name>`` with the page's overrides applied in order."""
    cfg = yaml.safe_load((ROOT / "configs" / name).read_text())
    for what in overrides:
        cfg = _merged(cfg, OVERRIDES[cfg["model"]][what])
    return cfg


def _model(cfg: dict):
    """The model as the conductor builds it from the config; no checkpoint is read."""
    name = cfg["model"]
    return get_model_class(name)(**{**model_init_kwargs(name), **cfg.get("model_kwargs", {})})


def test_the_picker_lists_every_glm_config():
    assert set(PICKER) == {p.name for p in (ROOT / "configs").glob("glm*.yaml")}
    assert set(OVERRIDES) == {"glm5_next", "glm52"}
    for model in OVERRIDES.values():
        assert set(model) == {GREEDY, LONG}


@pytest.mark.parametrize("name", sorted(PICKER))
def test_config_matches_its_entry(name):
    entry, cfg = PICKER[name], _config(name)
    assert cfg["model"] == entry["model"]
    gpus = entry["gpus"]
    for group in cfg["node_groups"]:
        if "LLM" in group["node_names"]:
            assert sorted(group["ranks"]) == list(range(gpus)) and group["tp_size"] == gpus
        else:
            assert set(group["ranks"]) <= set(range(gpus))
    assert entry["layout"] == f"TP{gpus}"
    # every config is plain, 2048 tokens without MTP: the page gives MTP and long context as overrides
    assert cfg["model_kwargs"].get("mtp_num_draft_tokens", 0) == 0
    assert cfg["max_seq_len"] == _model(cfg).config.index_topk


@pytest.mark.parametrize("name, overrides", DEPLOYMENTS)
def test_deployment_starts(name, overrides, tmp_path):
    cfg = _config(name, overrides)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg))
    model = _model(cfg)
    validate_deployment(model, cfg, str(path))
    assert model.config.dsa_long_context == (LONG in overrides)
    if LONG in overrides:
        from mstar.engine.resources.dsa.prefill import PREFILL_CHUNK_TOKENS
        from mstar.engine.state.adapters import LATENT, storage_of

        assert cfg["model_kwargs"]["max_seq_len"] == cfg["max_seq_len"] > model.config.index_topk
        assert model.config.max_seq_len == cfg["max_seq_len"]
        assert "max_batch_tokens" not in cfg
        assert cfg["resources"]["index_keys"] == {"shard_prefill": True}
        (policy,) = model.get_chunking_policies()["LLM"]
        assert policy.max_batch_tokens == PREFILL_CHUNK_TOKENS
        if "prefill_token_buckets" in cfg:
            ladders = cfg["prefill_token_buckets"]["LLM"]["prefill"]
            assert max(n for ladder in ladders.values() for n in ladder) <= PREFILL_CHUNK_TOKENS
        if GREEDY in overrides:
            declared = {each.name: each for each in model.declare_state()}
            kv = KV_KEY[cfg["model"]]
            assert storage_of(declared[kv]) is LATENT
            assert declared["index_keys"].verify_span == declared[kv].verify_span == (
                model.config.mtp_num_draft_tokens + 1
            )
            assert model.config.num_hidden_layers in declared["index_keys"].layers
    assert (model.config.mtp_num_draft_tokens > 0) == (GREEDY in overrides)


@pytest.mark.parametrize("name, overrides", DEPLOYMENTS)
def test_pools_hold_every_request(name, overrides, caplog):
    """Startup's pool check, as it runs: the short configs hold every request at full length
    (GLM-5.3's KDA pool a slot per request), so no admitted request finds a pool full. The
    long-context pools hold one full window only, which startup passes since each request
    reserves its footprint at admission, and the rest wait there."""
    cfg = _config(name, overrides)
    # past the largest decode capture the scheduler splits decode into two steps
    assert cfg["max_concurrent_requests"] <= max(DEFAULT_CAPTURE_BATCH_SIZES)
    caplog.set_level(logging.INFO)
    check_kv_pools_fit(_model(cfg), cfg, name, logging.getLogger(__name__))
    waits = [record.getMessage() for record in caplog.records if "wait there for pages" in record.getMessage()]
    assert [f"resources.{KV_KEY[cfg['model']]}" in wait for wait in waits] == ([True] if LONG in overrides else [])


@pytest.mark.parametrize("name, overrides", [d for d in DEPLOYMENTS if d.values[0].startswith("glm5_next")])
def test_glm53_captures_the_models_prefill_ladder(name, overrides):
    """Every GLM-5.3 deployment captures the model's prefill ladder, to 4096 tokens, which a
    config's list would replace. A bucket past 4096 adds captures to boot and memory to every
    GPU for a step whose kernels, not their launches, set its time; such a step runs eager. With
    long context the ladder also stays within what a captured DSA prefill plans."""
    from mstar.engine.resources.dsa import sparse_mla
    from mstar.model.glm5_next.submodules import PREFILL_CAPTURE_BATCH_SIZES, prefill_token_buckets

    cfg = _config(name, overrides)
    assert "prefill_token_buckets" not in cfg
    model = _model(cfg)
    batch_sizes = model.config.prefill_capture_batch_sizes or PREFILL_CAPTURE_BATCH_SIZES
    ladder = prefill_token_buckets(model.config, batch_sizes)
    assert max(ladder) == 4096 <= sparse_mla.MAX_ROWS
