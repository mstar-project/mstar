"""Audio window planning for ``/v1/audio/transcriptions``, without FastAPI."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mstar.api_server import media_io

if TYPE_CHECKING:
    from mstar.api_server.openai.adapters import Transcript

SAMPLE_RATE = 16000
# parallel mode: how far before a fixed boundary to look for the quietest cut,
# and the frame length compared
CUT_SEARCH_SECONDS = 2.0
CUT_FRAME_SECONDS = 0.02
# a tail shorter than this holds no speech, and some models refuse one so short
MIN_TAIL_SECONDS = 0.02
# longest upload the route accepts, in seconds
MAX_DURATION_SECONDS = 30 * 60
_SF_UNKNOWN_FRAMES = 2**62


def audio_duration_seconds(path: str) -> float | None:
    """Duration from the container, or None when it can't be read."""
    try:
        import soundfile as sf

        info = sf.info(path)
        # libsndfile reports an unknown length (a FLAC whose header leaves the
        # sample count out) as the largest frame count
        if info.frames < _SF_UNKNOWN_FRAMES:
            return float(info.frames) / float(info.samplerate)
    except Exception:  # noqa: BLE001 — try the FFmpeg decoder
        pass
    try:
        from torchcodec.decoders import AudioDecoder

        meta = AudioDecoder(path).metadata
        duration = getattr(meta, "duration_seconds_from_header", None)
        if duration is None:
            duration = getattr(meta, "duration_seconds", None)
        return float(duration) if duration is not None else None
    except Exception:  # noqa: BLE001 — best effort
        return None


@dataclass
class Window:
    """One engine request's worth of audio and where it sits in the upload."""

    path: str
    offset: float
    duration: float
    request_id: str | None = None
    raw_text: str = ""
    # the accepted parse (sequential mode drops an unfinished last segment)
    transcript: Transcript | None = None
    # the temperature it was accepted at; None where no retry ladder ran (the request's)
    temperature: float | None = None
    compression_ratio: float = 0.0


class WindowPlanner:
    """Cuts an upload into windows for a model with a clip bound.

    ``fixed()`` cuts the whole file up front (parallel mode), moving each cut
    to the quietest frame within ``search_seconds`` before its nominal
    boundary. ``window_at(offset)`` cuts one window from ``offset`` on
    (sequential mode, where the previous window decides where the next
    starts). A file of at most ``whole_seconds`` (default: the window
    length) is a single window either way and is never re-encoded.
    """

    def __init__(
        self, audio_path: str, max_seconds: float | None, upload_dir: Path, *,
        balanced: bool = False, search_seconds: float = CUT_SEARCH_SECONDS,
        frame_seconds: float = CUT_FRAME_SECONDS, whole_seconds: float | None = None,
    ):
        self.audio_path = audio_path
        self.max_seconds = max_seconds
        self.whole_seconds = max_seconds if whole_seconds is None else whole_seconds
        self.balanced = balanced
        # a cut moves back at most a third of a window, so short windows a
        # request asks for keep most of their length
        self.search_seconds = search_seconds if max_seconds is None else min(search_seconds, max_seconds / 3)
        self.frame_seconds = frame_seconds
        self.upload_dir = Path(upload_dir)
        self.duration = audio_duration_seconds(audio_path)
        self.files = [audio_path]
        self._audio = None
        self._count = 0
        # a disconnect can clean up while a thread is still cutting windows
        self._lock = threading.Lock()
        self._closed = False

    @property
    def single(self) -> bool:
        return self.max_seconds is None or self.duration is None or self.duration <= self.whole_seconds

    def whole(self) -> Window:
        return Window(path=self.audio_path, offset=0.0, duration=self.duration or 0.0)

    @property
    def decodes(self) -> bool:
        """``prepare()`` decodes the upload (otherwise it does nothing)."""
        return not self.single or self.duration is None

    def prepare(self) -> None:
        """Decode an upload that will be windowed, so a file the decoder
        refuses (e.g. an unsupported sample rate, or audio past
        :data:`MAX_DURATION_SECONDS`, where the decode stops whatever the
        header says) fails before any window runs. A file with no header
        duration is decoded too: a refusal fails here the same way, and once
        its length is known it is windowed when longer than the model's clip.
        One that does not decode here (or with no audio decoder in this
        process) is sent whole to the data worker, whose decode has the same
        cap and reports its own errors."""
        if not self.single:
            self._decoded()
        elif self.duration is None:
            try:
                self._decoded()
            except media_io.AudioRefusedError:
                raise
            except Exception:  # noqa: BLE001 — not decodable here; the data worker reports it
                pass

    def done(self, offset: float) -> bool:
        return self.single or offset >= (self.duration or 0.0) - MIN_TAIL_SECONDS

    def fixed(self) -> list[Window]:
        if self.single:
            return [self.whole()]
        pieces = media_io.split_windows(
            self._decoded(), self.max_seconds, SAMPLE_RATE,
            search_seconds=self.search_seconds, frame_seconds=self.frame_seconds, balanced=self.balanced,
        )
        if len(pieces) > 1 and len(pieces[-1]) < MIN_TAIL_SECONDS * SAMPLE_RATE:
            # a cut at the boundary of audio that ends in silence leaves a sliver
            pieces.pop()
        windows, offset = [], 0.0
        for piece in pieces:
            windows.append(self._write(piece, offset))
            offset += len(piece) / SAMPLE_RATE
        return windows

    def window_at(self, offset: float) -> Window:
        if self.single:
            return self.whole()
        audio = self._decoded()
        start = int(round(offset * SAMPLE_RATE))
        stop = media_io.window_stop(start, len(audio), int(round(self.max_seconds * SAMPLE_RATE)), self.balanced)
        return self._write(audio[start:stop], offset)

    def cut(self, offset: float, duration: float) -> Window:
        """``duration`` seconds of the upload from ``offset`` on, as a window."""
        audio = self._decoded()
        start = int(round(offset * SAMPLE_RATE))
        return self._write(audio[start:start + int(round(duration * SAMPLE_RATE))], offset)

    def _decoded(self):
        if self._audio is None:
            self._audio = media_io.decode_audio(self.audio_path, SAMPLE_RATE, MAX_DURATION_SECONDS)
            self.duration = len(self._audio) / SAMPLE_RATE
        return self._audio

    def _write(self, piece, offset: float) -> Window:
        stem = Path(self.audio_path).stem
        path = media_io.write_wav(piece, str(self.upload_dir / f"{stem}_w{self._count:04d}.wav"), SAMPLE_RATE)
        with self._lock:
            if self._closed:
                Path(path).unlink(missing_ok=True)
                raise RuntimeError("the request was closed while its upload was being cut")
            self.files.append(path)
        self._count += 1
        return Window(path=path, offset=offset, duration=len(piece) / SAMPLE_RATE)

    def cleanup(self) -> None:
        with self._lock:
            self._closed = True
            files, self.files = self.files, []
        for path in files:
            Path(path).unlink(missing_ok=True)


def plan_windows(audio_path: str, max_seconds: float | None, upload_dir: Path) -> list[Window]:
    """The whole file as one window, or fixed ``max_seconds`` windows when
    the model's clip length bounds it (each written next to the upload)."""
    return WindowPlanner(audio_path, max_seconds, upload_dir).fixed()
