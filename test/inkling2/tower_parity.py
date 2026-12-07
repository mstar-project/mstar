"""M*'s Inkling 2 vision tower against `record_vision.py`'s oracle, offline: the recorded tiles through
`Inkling2VisionTower` (its embed, block loop and project, as the node runs them), with each image's attention
done by SDPA over its rows (the served node runs the engine's ragged kernel instead). Prints, per prompt, the
relative error of M*'s bf16 embeddings and of the reference's bf16 ones, both against the reference tower in
fp32. Exits nonzero if M*'s error is more than twice the reference's.

usage: INKLING2_VISION_ORACLE=<OUT_DIR> python test/inkling2/tower_parity.py   (one GPU, ~2 GB)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from mstar.model.inkling2.components.vision import (
    Inkling2VisionConfig,
    Inkling2VisionTower,
    interpolation,
    patch_rows,
    rotary_positions,
)
from mstar.model.inkling2.weight_loader import load_inkling2_vision_weights

ORACLE = Path(os.environ["INKLING2_VISION_ORACLE"])
MODEL = "thinkingmachines/Inkling-2-Mini"


class SegmentAttention:
    """A stand-in for the tower's `VISION_TOKENS` handle: each image's rows attend to each other alone."""

    def __init__(self, segments: list[int]):
        self.segments = segments

    def add(self, layer, *, k, v):
        self.k, self.v = k, v

    def read(self, layer, q):
        out = []
        for qs, ks, vs in zip(q.split(self.segments), self.k.split(self.segments), self.v.split(self.segments),
                              strict=True):
            # blocks of query rows, the same math per row: a 12 MP photo's whole score matrix doesn't fit
            ks, vs = ks.transpose(0, 1), vs.transpose(0, 1)
            for block in qs.split(2048):
                out.append(F.scaled_dot_product_attention(block.transpose(0, 1), ks, vs).transpose(0, 1))
        return torch.cat(out)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def main() -> int:
    snap = snapshot_download(MODEL)
    config = Inkling2VisionConfig.from_hf(json.loads(Path(snap, "config.json").read_text()))
    torch.set_default_dtype(torch.bfloat16)
    tower = Inkling2VisionTower(config, "vision_tokens").cuda()
    torch.set_default_dtype(torch.float32)
    load_inkling2_vision_weights(tower, snap, device="cuda")
    tower.rotary.inv_freq = tower.rotary.inv_freq.float()
    tower.eval()
    worst = 0.0
    for name in ("bagel", "logo", "two", "photo", "big"):
        rec = torch.load(ORACLE / f"{name}.pt")
        merge = config.merge
        grids = [(h * merge, w * merge) for _, h, w in rec["image_grid_thw"].tolist()]
        segments = [h * w + 1 for h, w in grids]
        indices, weights = interpolation(grids, config.posemb_grid, merge)
        tensors = {
            "pixel_values": rec["pixel_values"].cuda().bfloat16(),
            "interp_indices": indices.cuda(), "interp_weights": weights.cuda(),
            "positions": rotary_positions(grids, merge).cuda(), "patch_index": patch_rows(segments).cuda(),
        }
        handle = SegmentAttention(segments)
        for layer in tower.layers:
            layer.self_attn.state = handle
        with torch.no_grad():
            hidden, cos, sin = tower.embed(**tensors)
            out = tower.project(tower.encode(hidden, cos, sin), **tensors).cpu()
        ref32 = rec["image_embeds_fp32"]
        ours, theirs = rel(out, ref32), rel(rec["image_embeds"], ref32)
        print(f"{name}: M* bf16 vs fp32 {ours:.4%}, reference bf16 vs fp32 {theirs:.4%}, "
              f"M* vs reference bf16 {rel(out, rec['image_embeds']):.4%}")
        worst = max(worst, ours / theirs)
    print(f"worst ratio of M*'s error to the reference's: {worst:.2f}")
    return 0 if worst <= 2.0 else 1


if __name__ == "__main__":
    sys.exit(main())
