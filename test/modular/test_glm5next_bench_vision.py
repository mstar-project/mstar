"""benchmark/glm5_next/bench_vision.py: the /generate request it sends M* for an image prompt (CPU)."""

import asyncio
import base64

import pytest

pytest.importorskip("aiohttp")

from fastapi.testclient import TestClient  # noqa: E402

from benchmark.glm5_next.bench_vision import Prompt, _generate  # noqa: E402
from mstar.api_server import entrypoint  # noqa: E402
from mstar.model.multimodal import check_attachments, parts_from_modalities  # noqa: E402


class _Server:
    """Stand-in for ``APIServer``: records what /generate submits and streams one chunk back."""

    def __init__(self, upload_dir):
        self.upload_dir = upload_dir
        self.submitted = None

    async def wait_for_request_id(self, request_id):
        pass

    def submit_request(self, **kwargs):
        self.submitted = kwargs
        return "r"

    def submission_key(self, request_id):
        return request_id

    async def open_result_stream(self, request_id, raw_request=None):
        return None

    def async_stream_results(self, request_id, binary=False, chunks=None):
        async def body():
            yield b'{"modality": "text"}\n'
        return body()

    def release_submission(self, key):
        pass


class _Body:
    """What ``MultipartWriter.write`` writes the form to (aiohttp 3.11 has no ``as_bytes``)."""

    def __init__(self):
        self.data = b""

    async def write(self, chunk):
        self.data += bytes(chunk)


@pytest.mark.parametrize("n", [1, 2], ids=["image", "two_images"])
def test_generate_names_one_image_slot_per_file(monkeypatch, tmp_path, n):
    server = _Server(tmp_path)
    monkeypatch.setattr(entrypoint, "api_server", server)
    images = [base64.b64encode(f"jpeg {k}".encode()).decode() for k in range(n)]
    form, body = _generate(Prompt("How do these two dishes differ?", images), max_tokens=8)(), _Body()
    asyncio.run(form.write(body))

    response = TestClient(entrypoint.app).post(
        "/generate", content=body.data, headers={"content-type": form.content_type},
    )

    assert response.status_code == 200
    sent = server.submitted
    # glm5_next's intake (multimodal_decoder.media_intake) runs this check, and a mismatch is a 400
    check_attachments(
        parts_from_modalities(sent["input_modalities"], sent["text"]),
        {m: len(paths) for m, paths in sent["file_paths"].items()},
    )
    assert sent["input_modalities"] == ["image"] * n + ["text"]
