"""A checkpoint download that fails raises in every model that resolves its
snapshot through ``resolve_snapshot_dir``, instead of carrying on with the repo
id as if it were a folder."""
import pytest

from mstar.engine.precision import NodePrecision
from mstar.model.nemotron_duplex.nemotron_duplex_model import NemotronDuplexModel
from mstar.model.orpheus.orpheus_model import OrpheusModel
from mstar.model.qwen3_omni.qwen3_omni_model import Qwen3OmniModel
from mstar.model.whisper.whisper_model import WhisperModel

REPO = "some-org/some-repo"


@pytest.fixture
def offline(monkeypatch):
    import huggingface_hub

    def failed(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", failed)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", failed)


@pytest.mark.parametrize("model_cls", [OrpheusModel, WhisperModel, Qwen3OmniModel])
def test_a_failed_download_raises_at_construction(offline, model_cls):
    with pytest.raises(OSError, match="disk full"):
        model_cls(REPO)


def test_orpheus_checkpoint_path_raises(offline):
    model = object.__new__(OrpheusModel)
    model.model_path_hf, model.cache_dir = REPO, None
    with pytest.raises(OSError, match="disk full"):
        model.checkpoint_path()


@pytest.mark.parametrize("node", ["nano_llm", "conformer_encoder", "eartts_talker"])
def test_nemotron_duplex_nodes_raise(offline, node):
    model = object.__new__(NemotronDuplexModel)
    model.model_path_hf, model.cache_dir = REPO, None
    with pytest.raises(OSError, match="disk full"):
        model._create_submodule(node, "cpu", NodePrecision(None))


def test_a_local_checkpoint_never_reaches_the_hub(offline, tmp_path):
    model = object.__new__(OrpheusModel)
    model.model_path_hf, model.cache_dir = str(tmp_path), None
    assert model.checkpoint_path() == str(tmp_path)
