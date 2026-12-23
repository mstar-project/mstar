"""The preprocess worker warms the model's prompt-side state once at start."""

import logging
import sys
from types import SimpleNamespace

import pytest

from mstar.api_server.data_worker import warm_up_model
from mstar.model.base import Model
from mstar.model.registry import get_model_class


def test_default_warmup_is_a_no_op():
    assert Model.warmup_preprocess.__doc__
    assert Model.warmup_preprocess(object()) is None


def test_warm_up_model_calls_and_survives_failures(caplog):
    calls = []

    class Fine:
        def warmup_preprocess(self):
            calls.append("fine")

    class Broken:
        def warmup_preprocess(self):
            raise RuntimeError("no spaCy model")

    warm_up_model(Fine())
    assert calls == ["fine"]
    warm_up_model(None)
    warm_up_model(object())  # a model without the hook
    with caplog.at_level(logging.ERROR):
        warm_up_model(Broken())
    assert "warmup_preprocess failed" in caplog.text


def test_omnivoice_warms_its_data_worker_assets():
    """OmniVoice loads its tokenizer and duration estimator on first use; the
    preprocess warm-up pulls that forward to start-up."""
    from mstar.model.omnivoice.omnivoice_model import OmniVoiceModel

    model = OmniVoiceModel.__new__(OmniVoiceModel)
    calls = []
    model._ensure_data_worker_assets = lambda: calls.append("loaded")
    model.warmup_preprocess()
    assert calls == ["loaded"]


@pytest.mark.parametrize("name, attrs, warms", [
    *((name, {}, True) for name in ("qwen3_8b", "qwen3_5_4b", "muse_glimmer", "ripple_65b", "inkling2_mini", "phi4mm")),
    ("glm5_next", {"vision_config": object()}, True),
    ("glm5_next", {}, False),  # its text chats never reach `encode_ids`
    *((name, {}, False) for name in ("deepseek_ocr", "higgs_audio", "qwen3_asr")),
])
def test_a_model_that_encodes_with_fastokens_runs_its_first_encode_at_start(monkeypatch, name, attrs, warms):
    calls = []

    class Backend:
        def encode(self, text, **kwargs):
            calls.append("encode")
            return SimpleNamespace(ids=[1])

    class Tokenizer:
        backend_tokenizer = SimpleNamespace(to_str=lambda: "{}")

    def build(json):
        calls.append("build")
        return Backend()

    monkeypatch.setitem(sys.modules, "fastokens", SimpleNamespace(Tokenizer=SimpleNamespace(from_json_str=build)))
    cls = get_model_class(name)
    model = object.__new__(cls)
    # GLM-5-next's `tokenizer` is a property that loads into `_tokenizer`
    vars(model).update(attrs, **{"_tokenizer" if name == "glm5_next" else "tokenizer": Tokenizer()})

    warm_up_model(model)

    assert calls == (["build", "encode"] if warms else [])
