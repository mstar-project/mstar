"""Inkling 2 image markers and the RGB patch order that feeds their slots."""

import numpy as np
import pytest
import torch
from PIL import Image, PngImagePlugin

from mstar.model.inkling2.image_processor import MAX_IMAGE_TOKENS, PATCH_SIZE, prepare_images, read_image
from mstar.model.inkling2.prompt import FRAMING, IMAGE_MARKER_ID, IMAGE_SLOT_ID, InklingPrompt
from mstar.model.media_limits import RequestMediaBudget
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


def test_patch_order_padding_and_pixel_range_across_images():
    rgb = torch.arange(41 * 83 * 3).byte().view(41, 83, 3)
    gray = torch.full((1, 40, 40), 255, dtype=torch.uint8)
    patches, grids = prepare_images([rgb.permute(2, 0, 1), gray])
    assert grids == [(1, 2, 3), (1, 1, 1)]
    assert patches.shape == (7, 40, 40, 3) and patches.is_contiguous()
    assert patches.dtype == torch.bfloat16 and patches.device.type == "cpu"
    for i in range(6):
        row, col = divmod(i, 3)
        source = rgb[row * 40:row * 40 + 40, col * 40:col * 40 + 40]
        expected = torch.full_like(patches[0], -1)
        expected[:source.size(0), :source.size(1)] = source
        assert torch.equal(patches[i], expected)
    assert (patches[-1] == 255).all()


@pytest.mark.parametrize("channels", [2, 4])
def test_transparency_blends_on_eight_pixel_squares_before_padding(tmp_path, channels):
    data = np.arange(17 * 19 * channels).astype(np.uint8).reshape(17, 19, channels)
    path = tmp_path / "transparent.png"
    Image.fromarray(data).save(path)
    decoded = read_image(str(path))
    alpha = data[..., -1:].astype(np.int32)
    y, x = np.indices(data.shape[:2])
    bg = np.where((y // 8 + x // 8) % 2 == 0, 204, 153)[..., None]
    rgb = (data[..., :-1] * alpha + bg * (255 - alpha) + 127) // 255
    np.testing.assert_array_equal(decoded.permute(1, 2, 0).numpy(), np.broadcast_to(rgb, (17, 19, 3)))
    patches, _ = prepare_images([decoded, torch.from_numpy(data).permute(2, 0, 1)])
    assert torch.equal(patches[0], patches[1])


def test_image_over_the_slot_limit_is_refused_from_its_header(tmp_path, monkeypatch):
    # Almost no pixels, but the last partial cell alone puts it over the slot limit.
    path = tmp_path / "thin.png"
    Image.new("L", (MAX_IMAGE_TOKENS * PATCH_SIZE + 1, 1)).save(path)

    def fail_decode(*args, **kwargs):
        pytest.fail("an oversized image reached the pixel decoder")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", fail_decode)
    with pytest.raises(ValueError, match=f"image tokens per request, got {MAX_IMAGE_TOKENS + 1}"):
        read_image(str(path))


def test_decode_retains_original_orientation_and_charges_image_budget(tmp_path, monkeypatch):
    path = tmp_path / "sideways.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (80, 31), "red").save(path, exif=exif)
    monkeypatch.setenv("MSTAR_MAX_IMAGE_PIXELS", str(80 * 31))
    budget = RequestMediaBudget(2)
    with budget.file():
        image = read_image(str(path))
    assert image.shape == (3, 31, 80)
    with budget.file(), pytest.raises(ValueError, match="pixels"):
        read_image(str(path))
    path.write_bytes(path.read_bytes()[:-2])
    assert torch.equal(image, read_image(str(path)))


@pytest.mark.parametrize("image", [torch.zeros(3, 40, 40), torch.zeros(5, 1, 1, dtype=torch.uint8),
                                   torch.zeros(3, 0, 1, dtype=torch.uint8)])
def test_bad_raw_image_is_a_request_error(image):
    with pytest.raises(ValueError, match="image"):
        prepare_images([image])


def test_read_image_scales_16bit_grayscale_png_and_accepts_bmp_tiff(tmp_path):
    """16-bit grayscale PNGs must scale to 8-bit instead of clipping >255 to white,
    and BMP/TIFF uploads must be accepted through PILLOW_IMAGE_FORMATS."""
    import numpy as np

    arr16 = np.array([[0, 256, 32768, 65535]], dtype=np.uint16)
    p16 = tmp_path / "gray16.png"
    Image.fromarray(arr16).save(p16)
    img16 = read_image(str(p16))
    assert img16.shape == (3, 1, 4) and img16.dtype is torch.uint8
    assert img16[0, 0].tolist() == [0, 1, 128, 255]

    for ext in ("bmp", "tiff"):
        p = tmp_path / f"sample.{ext}"
        Image.new("RGB", (40, 40), (12, 34, 56)).save(p)
        img = read_image(str(p))
        assert img.shape == (3, 40, 40) and img[:, 0, 0].tolist() == [12, 34, 56]
