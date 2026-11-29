"""``GET /art/capabilities`` on a server ART started (`mstar.integrations.art`)."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from mstar.integrations.art import CAPABILITIES

router = APIRouter()


@router.get("/art/capabilities")
async def art_capabilities():
    return JSONResponse(content=CAPABILITIES)
