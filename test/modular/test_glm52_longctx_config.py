"""GLM-5.2's long-context config: the path it builds, the chunks it prefills in, the pages it holds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mstar.engine.resources.dsa.prefill import PREFILL_CHUNK_TOKENS  # noqa: E402
from mstar.model.glm52.config import INDEX_KEYS, KV  # noqa: E402
from mstar.model.glm52.glm52_model import Glm52Model  # noqa: E402


def test_longctx_config_window_fits_its_pages():
    """The long-context yaml builds the DSA path, and its cache (the latents and, on the same
    pages, the index keys) holds a full window."""
    import yaml

    path = Path(__file__).resolve().parents[2] / "configs" / "glm52_tp8_longctx.yaml"
    cfg = yaml.safe_load(path.read_text())
    model = Glm52Model("", tokenizer_mode="byte", config_variant="full", **cfg["model_kwargs"])
    assert model.config.dsa_long_context
    assert cfg["resources"][INDEX_KEYS] == {"shard_prefill": True}
    # every captured prefill bucket is one chunk: a prompt's first chunk replays one, never a part of one
    assert "max_batch_tokens" not in cfg
    (policy,) = model.get_chunking_policies()["LLM"]
    assert policy.max_batch_tokens == PREFILL_CHUNK_TOKENS
    ladders = cfg["prefill_token_buckets"]["LLM"]["prefill"]
    assert max(n for ladder in ladders.values() for n in ladder) <= PREFILL_CHUNK_TOKENS
    assert model.config.max_seq_len == cfg["max_seq_len"]
    assert set(cfg["resources"]) == {KV, INDEX_KEYS}
    res = cfg["resources"][KV]
    # the manager holds one page back as its sink
    assert (res["max_num_pages"] - 1) * res["page_size"] >= model.config.max_seq_len


def test_longctx_mtp_config_drafts_past_index_topk():
    """The long-context MTP yaml builds the DSA path with drafting: the keys verify with the latents, whose settle
    takes a rejected block's rows back, an MTP index plane among them; its pool holds a full window, as the
    long-context yaml's."""
    import yaml

    from mstar.engine.state.adapters import LATENT, storage_of

    path = Path(__file__).resolve().parents[2] / "configs" / "glm52_tp8_longctx_mtp.yaml"
    cfg = yaml.safe_load(path.read_text())
    model = Glm52Model("", tokenizer_mode="byte", config_variant="full", **cfg["model_kwargs"])
    assert model.config.dsa_long_context and model.config.mtp_num_draft_tokens == 3
    declared = {each.name: each for each in model.declare_state()}
    assert storage_of(declared[KV]) is LATENT
    assert declared[INDEX_KEYS].verify_span == declared[KV].verify_span == 4
    assert model.config.num_hidden_layers in declared[INDEX_KEYS].layers
    assert "max_batch_tokens" not in cfg
    assert cfg["resources"][INDEX_KEYS] == {"shard_prefill": True}
    res = cfg["resources"][KV]
    assert (res["max_num_pages"] - 1) * res["page_size"] >= model.config.max_seq_len
