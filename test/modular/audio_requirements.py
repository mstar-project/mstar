"""Which tests of audio input can run here, asked of the installed packages and never of the code under test: a loader
that broke would otherwise skip its own test."""

import importlib.util

import pytest


def _wav_decoder() -> str | None:
    if importlib.util.find_spec("soundfile") is not None:
        return "soundfile"
    if importlib.util.find_spec("av") is not None:
        return "av"
    try:
        import torchcodec.decoders  # noqa: F401
    except Exception:  # noqa: BLE001  not installed, or no FFmpeg libraries for it, which it reports as a RuntimeError
        return None
    return "torchcodec"


# what a loader that tries soundfile, PyAV, or torchcodec reads a WAV with here, if anything
WAV_DECODER = _wav_decoder()
requires_wav_decoder = pytest.mark.skipif(WAV_DECODER is None, reason="needs soundfile, av, or torchcodec")
