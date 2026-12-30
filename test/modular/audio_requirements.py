"""Which tests of audio input can run here, asked of the installed packages and never of the code under test: a loader
that broke would otherwise skip its own test."""

import io
import wave

import pytest


def _tiny_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(bytes(64))
    return buf.getvalue()


def _wav_decoder() -> str | None:
    try:
        import soundfile  # noqa: F401
    except Exception:  # noqa: BLE001  missing package or missing libsndfile
        pass
    else:
        return "soundfile"
    try:
        import av  # noqa: F401
    except Exception:  # noqa: BLE001  missing package or broken native libs
        pass
    else:
        return "av"
    try:
        from torchcodec.decoders import AudioDecoder

        # torchcodec 0.16 imports without FFmpeg and fails only when asked to decode
        AudioDecoder(_tiny_wav()).get_all_samples()
    except Exception:  # noqa: BLE001  not installed, or no audio-capable FFmpeg libraries
        return None
    return "torchcodec"


# what a loader that tries soundfile, PyAV, or torchcodec reads a WAV with here, if anything
WAV_DECODER = _wav_decoder()
requires_wav_decoder = pytest.mark.skipif(WAV_DECODER is None, reason="needs soundfile, av, or torchcodec")
