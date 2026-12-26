"""M*'s Inkling 2 image preprocessing (`mstar/model/inkling2/processing.py`) against transformers'
`Inkling2ImageProcessor`, tile for tile, on odd sizes, a 1 x 1 image, a 12 MP one, greyscale and transparent
images. Exits nonzero if any differs.

Runs in an environment with M* and transformers >= 5.24. processing.py is loaded by path, so this checkout's is
tested, and it imports the installed ``mstar``.

usage: python -I test/inkling2/processor_parity.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoImageProcessor

MODEL = "thinkingmachines/Inkling-2-Mini"
spec = importlib.util.spec_from_file_location(
    "processing", Path(__file__).resolve().parents[2] / "mstar/model/inkling2/processing.py",
)
proc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proc)


def main() -> int:
    ref = AutoImageProcessor.from_pretrained(snapshot_download(MODEL))
    g = np.random.default_rng(0)
    fails = 0
    for h, w, mode in [(40, 40, "RGB"), (1, 1, "RGB"), (37, 83, "RGB"), (480, 641, "RGB"), (3024, 4032, "RGB"),
                       (123, 77, "RGBA"), (300, 200, "RGBA"), (64, 64, "L")]:
        arr = g.integers(0, 256, (h, w, {"RGB": 3, "RGBA": 4, "L": 1}[mode]), dtype=np.uint8)
        img = Image.fromarray(arr[..., 0] if mode == "L" else arr, mode)
        out = ref(images=[img], return_tensors="pt")
        want, grid = out["pixel_values"], out["image_grid_thw"][0]
        # what M*'s loader hands the intake: RGB, transparency composited on the checkerboard
        chw = torch.from_numpy(np.array(img.convert("RGBA" if mode == "RGBA" else "RGB"))).permute(2, 0, 1)
        if mode == "RGBA":
            chw = proc.on_checkerboard(chw)
        tiles, (rows, cols) = proc.image_tiles(chw.contiguous(), 40, 0.5, 0.5, 1 / 255)
        shaped = tiles.shape == want.shape and (rows, cols) == tuple(grid[1:].tolist())
        fp32 = shaped and torch.equal(tiles, want)
        same = shaped and torch.equal(tiles.bfloat16(), want.bfloat16())
        print(f"{h}x{w} {mode}: grid {rows}x{cols}, reference {tuple(grid[1:].tolist())}, fp32 tiles "
              f"{'equal' if fp32 else 'differ'}, bf16 tiles (what the tower takes) {'equal' if same else 'DIFFER'}")
        fails += not same
    print("all equal" if not fails else f"{fails} differ")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
