"""benchmark/glm5_next/bench_vision.py: the /generate request it sends M* for an image prompt (CPU)."""

import asyncio
import base64
import json
import types
import urllib.request

import pytest

pytest.importorskip("mstar_rust")
pytest.importorskip("aiohttp")

from test_rust_frontend import BINARY, _model_stack, _StubAPIServer

from benchmark.glm5_next.bench_vision import Prompt, _generate
from mstar.api_server.openai.adapters import ADAPTER_REGISTRY
from mstar.api_server.rust_frontend import CHAT_TEMPLATE_ENV, chat_template_facts
from mstar.model.multimodal import check_attachments, parts_from_modalities

pytestmark = pytest.mark.skipif(BINARY is None, reason="mstar-server binary not built")


class _Body:
    """What ``MultipartWriter.write`` writes the form to (aiohttp 3.11 has no ``as_bytes``)."""

    def __init__(self):
        self.data = b""

    async def write(self, chunk):
        self.data += bytes(chunk)


@pytest.mark.parametrize("n", [1, 2], ids=["image", "two_images"])
def test_generate_names_one_image_slot_per_file(n):
    stub = _StubAPIServer()
    facts = chat_template_facts(ADAPTER_REGISTRY["glm5_next"], types.SimpleNamespace(prompt_limit=lambda: 4096))
    images = [base64.b64encode(f"jpeg {k}".encode()).decode() for k in range(n)]
    form, body = _generate(Prompt("How do these two dishes differ?", images), max_tokens=8)(), _Body()
    asyncio.run(form.write(body))

    with _model_stack("glm5_next", stub, env={CHAT_TEMPLATE_ENV: json.dumps(facts)}) as (port, _upload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/generate",
            data=body.data,
            headers={"Content-Type": form.content_type},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            assert response.status == 200
            response.read()

    (sent,) = stub.submitted
    # glm5_next's intake (multimodal_decoder.media_intake) runs this check, and a mismatch is a 400
    check_attachments(
        parts_from_modalities(sent["in"], sent["text"]),
        {m: len(paths) for m, paths in (sent["files"] or {}).items()},
    )
    assert sent["in"] == ["image"] * n + ["text"]
