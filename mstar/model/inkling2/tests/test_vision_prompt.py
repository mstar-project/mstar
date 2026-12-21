"""Inkling 2 image markers and the RGB patch order that feeds their slots."""

import numpy as np
import pytest
import torch
from PIL import Image

from mstar.model.inkling2.processing import image_tiles, on_checkerboard
from mstar.model.inkling2.prompt import FRAMING, IMAGE_MARKER_ID, IMAGE_SLOT_ID, InklingPrompt
from mstar.model.media_limits import RequestMediaBudget, read_image
from mstar.model.multimodal import MediaRun, expand_media_pads

VOCAB = dict(zip(FRAMING, (200002, 200000, 200001, 200003, 200004, 200008, 200022, 200024, 200049,
                           200010, 200006), strict=True))
PROMPT = InklingPrompt(VOCAB, lambda texts: [list(text.encode()) for text in texts])


def test_images_interleave_with_text_and_tool_results_in_prompt_order():
    messages = [
        {"role": "user", "content": ["look", {"type": "image_url"}, {"type": "text", "text": "here"}]},
        {"role": "tool", "name": "zoom", "content": [{"type": "input_image"}]},
        {"role": "assistant", "content": "It is"},
    ]
    options = {"reasoning_effort": "none", "continue_final_message": True}
    grids = [(1, 2, 3), (1, 1, 2)]
    expected = [
        200002, 200004, *b"Thinking effort level: 0", 200010,
        200000, 200004, *b"look", 200010,
        200000, 200005, *([200054] * 6), 200010,
        200000, 200004, *b"here", 200010,
        200003, *b"zoom", 200005, 200054, 200054, 200010,
        200001, 200004, *b"It is",
    ]
    assert PROMPT.render(messages, options, image_grids=grids) == expected
    # Media intake expands one provisional slot per image, after decoding the attachment.
    ids = PROMPT.render(messages, options, image_grids=[(1, 1, 1)] * 2)
    layout = expand_media_pads(torch.tensor(ids), {IMAGE_SLOT_ID: [
        MediaRun(6, "image", grids[0]), MediaRun(2, "image", grids[1])]})
    assert layout.ids.tolist() == expected
    assert layout.grid == grids and layout.tokens == [6, 2]
    assert all(expected[i - 1] == IMAGE_MARKER_ID for i in layout.offset)


@pytest.mark.parametrize("kind", ["image", "image_pil", "image_url", "input_image"])
def test_only_prepared_images_get_slots(kind):
    request = {"image_grids": [(1, 2, 2)]}  # a client cannot supply the loader's grids
    messages = [{"role": "user", "content": [{"type": kind}]}]
    with pytest.raises(ValueError, match="image without"):
        PROMPT.render(messages, request)
    with pytest.raises(ValueError, match="more image attachments"):
        PROMPT.render(messages, request, image_grids=[(1, 1, 1)] * 2)
    with pytest.raises(ValueError, match="image grid"):
        PROMPT.render(messages, request, image_grids=[(2, 1, 3)])
    messages[0]["content"].insert(0, "<|content_image|><|unused_200054|>")
    ids = PROMPT.render(messages, request, image_grids=[(1, 1, 1)])
    assert ids.count(200005) == ids.count(200054) == 1


def test_patch_order_padding_and_normalization():
    rgb = torch.arange(41 * 83 * 3).byte().view(41, 83, 3)
    tiles, grid = image_tiles(rgb.permute(2, 0, 1), 40, 0.5, 0.5, 1 / 255)
    assert grid == (2, 3)
    assert tiles.shape == (6, 40, 40, 3) and tiles.dtype == torch.float32
    for i in range(6):
        row, col = divmod(i, 3)
        source = rgb[row * 40:row * 40 + 40, col * 40:col * 40 + 40]
        expected = torch.full((40, 40, 3), -1.0)
        expected[:source.size(0), :source.size(1)] = source.float()
        expected = (expected - 127.5) / 127.5
        torch.testing.assert_close(tiles[i], expected)


@pytest.mark.parametrize("channels", [2, 4])
def test_transparency_blends_on_eight_pixel_squares(tmp_path, channels):
    data = np.arange(17 * 19 * channels).astype(np.uint8).reshape(17, 19, channels)
    path = tmp_path / "transparent.png"
    Image.fromarray(data).save(path)
    decoded = read_image(str(path), rgb=True, composite=on_checkerboard)
    alpha = data[..., -1:].astype(np.int32)
    y, x = np.indices(data.shape[:2])
    bg = np.where((y // 8 + x // 8) % 2 == 0, 204, 153)[..., None]
    rgb = (data[..., :-1] * alpha + bg * (255 - alpha) + 127) // 255
    np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), np.broadcast_to(rgb, (17, 19, 3)))


def test_read_image_charges_budget_and_scales_16bit_grayscale_png(tmp_path, monkeypatch):
    path = tmp_path / "sample.png"
    Image.new("RGB", (80, 31), "red").save(path)
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(80 * 31))
    budget = RequestMediaBudget(2)
    with budget.file():
        image = read_image(str(path), rgb=True, composite=on_checkerboard)
    assert image.shape == (3, 31, 80)
    with budget.file(), pytest.raises(ValueError, match="pixels"):
        read_image(str(path), rgb=True, composite=on_checkerboard)

    arr16 = np.array([[0, 256, 32768, 65535]], dtype=np.uint16)
    p16 = tmp_path / "gray16.png"
    Image.fromarray(arr16).save(p16)
    img16 = read_image(str(p16), rgb=True, composite=on_checkerboard)
    assert img16.shape == (3, 1, 4) and img16.dtype is torch.uint8
    assert img16[0, 0].tolist() == [0, 1, 128, 255]
