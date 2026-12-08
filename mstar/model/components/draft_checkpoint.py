"""Where a drafter's checkpoint lives, and what it holds: a drafter's config is read when its model parses the draft
block, and its weights load later, on a worker, from that same snapshot."""
from __future__ import annotations

import json
from pathlib import Path


def weights_dir(checkpoint: str, checkpoint_dir: str | None, cache_dir: str | None) -> Path:
    """``checkpoint_dir`` (where ``checkpoint``, a hub id or a directory, resolved when its config was read) with its
    weights in it. A hub id's are fetched at the commit its config was read at (the snapshot directory's name), so the
    weights and the prefix-cache root read one snapshot even if the hub's branch moved since."""
    from mstar.utils.hf_snapshot import resolve_snapshot_dir

    directory = Path(checkpoint_dir or checkpoint)
    if Path(checkpoint).is_dir():
        return directory
    return resolve_snapshot_dir(
        checkpoint, cache_dir=cache_dir, allow_patterns=["*.json", "*.safetensors"],
        revision=directory.name if checkpoint_dir else None,
    )


def tensor_names(directory: Path) -> set[str]:
    """Every tensor name of the safetensors checkpoint in ``directory``, from its index or its one file's header."""
    index = directory / "model.safetensors.index.json"
    if index.exists():
        return set(json.loads(index.read_text())["weight_map"])
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as f:
        return set(f.keys())
