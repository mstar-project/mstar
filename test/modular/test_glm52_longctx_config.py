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
