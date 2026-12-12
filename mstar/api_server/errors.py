"""Framework-free HTTP-status exception for the API server, conductor, and bridge."""

from __future__ import annotations

import http
from typing import Any


class APIError(Exception):
    """Error carrying an HTTP status code and client-visible detail.

    Raised by :class:`~mstar.api_server.entrypoint.APIServer`,
    :class:`~mstar.api_server.lora_admin.LoraAdmin`, and the conductor's LoRA
    and request admission paths so none of them depend on ``fastapi``.
    """

    def __init__(self, status_code: int, detail: Any = None) -> None:
        if detail is None:
            try:
                detail = http.HTTPStatus(status_code).phrase
            except ValueError:
                detail = ""
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"{status_code}: {detail}" if detail else str(status_code))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(status_code={self.status_code!r}, detail={self.detail!r})"
