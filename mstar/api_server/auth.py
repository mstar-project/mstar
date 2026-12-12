"""Optional API key for the HTTP and WebSocket surface.

Off unless ``--api-key`` or ``MSTAR_API_KEY`` sets a key. When set, every
request except the probe and scrape paths (``/health``, ``/metrics``) must carry
``Authorization: Bearer <key>`` (what the OpenAI SDKs send for ``api_key``);
Anthropic's routes take ``x-api-key: <key>`` too, and refuse in Anthropic's
error shape. WebSocket routes are checked at the handshake. A deployment that serves the
openpi socket (an ``openpi:`` block) also takes openpi_client's conventions
there, and only there: ``Authorization: Api-Key <key>`` on the ``/`` handshake,
and ``/healthz`` without a key. ``mstar-server`` enforces the key on the HTTP
and WebSocket surface; this module resolves the key and keeps it out of child
processes.
"""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)

API_KEY_ENV = "MSTAR_API_KEY"


def resolve_api_key(flag: str | None = None) -> str | None:
    """The deployment's key: ``--api-key`` if given, else ``MSTAR_API_KEY``.
    An empty value means no key."""
    key = flag if flag is not None else os.environ.get(API_KEY_ENV)
    return key or None


def keep_api_key_from_children(api_key: str | None) -> None:
    """Only the HTTP frontend needs the key. Drop it from the environment and
    ``sys.argv`` (the spawn start method copies both into each child) before
    this process spawns the conductor, workers or media subprocesses."""
    os.environ.pop(API_KEY_ENV, None)
    if api_key is None:
        return
    redacted = []
    for arg in sys.argv:
        if arg == api_key:
            arg = "<redacted>"
        elif arg.partition("=")[2] == api_key:
            arg = arg.partition("=")[0] + "=<redacted>"
        redacted.append(arg)
    sys.argv[:] = redacted


def warn_if_no_api_key(api_key: str | None, host: str, port: int) -> None:
    if api_key is None:
        logger.warning(
            "No API key set (--api-key or %s): any client that can reach %s:%s can "
            "run requests. Set a key, or bind --host 127.0.0.1, unless a gateway in "
            "front of this server authenticates clients.", API_KEY_ENV, host, port)
