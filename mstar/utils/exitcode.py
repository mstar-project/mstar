"""Words for why a child process died, for log lines and error messages."""

import contextlib
import re
import signal
from pathlib import Path


def describe_exitcode(exitcode: int | None) -> str:
    """Render ``multiprocessing.Process.exitcode`` as the exit code, the name of
    the signal that killed the process, or unknown while it is still running."""
    if exitcode is None:
        return "an unknown status"
    if exitcode < 0:
        try:
            return f"signal {signal.Signals(-exitcode).name}"
        except ValueError:
            return f"signal {-exitcode}"
    return f"exit code {exitcode}"


def leave_worker_error(socket_dir: str, worker_id: str, error: BaseException) -> None:
    """Leave ``error``, on one line, for the API server to end its output with (``take_worker_error``). The first
    worker to fail is the one kept, since its peers may then fail for want of it.

    Of a longer text, such as a compiler's output, the line is the first and the first that reads like the cause."""
    first, *rest = str(error).splitlines() or [""]
    cause = next((line for line in rest if re.search(r"\b(error|fatal|not found)\b|Error:", line, re.IGNORECASE)), "")
    line = " ".join(f"{worker_id} failed with {type(error).__name__}: {first} {cause}".split())
    with contextlib.suppress(OSError), open(_worker_error(socket_dir), "x") as f:
        f.write(line[:1000])


def take_worker_error(socket_dir: str) -> str:
    """The line ``leave_worker_error`` left, removing it; "" when there is none."""
    try:
        line = _worker_error(socket_dir).read_text()
        _worker_error(socket_dir).unlink()
    except OSError:
        return ""
    return line


def _worker_error(socket_dir: str) -> Path:
    return Path(socket_dir) / "worker_error.txt"
