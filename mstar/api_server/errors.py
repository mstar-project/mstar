"""A framework-free exception carrying an HTTP status."""

from __future__ import annotations

import http
from typing import Any


class APIError(Exception):
    """Error carrying an HTTP status code and client-visible detail.

    ``exception_status_text`` reads it as it reads FastAPI's ``HTTPException``,
    so code that raises it answers clients without importing a web framework.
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
