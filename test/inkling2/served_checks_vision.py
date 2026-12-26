"""Live checks of a running Inkling 2 server's vision node against `record_vision.py`'s oracle. Exits nonzero
on any failure.

Parity: each image prompt's greedy tokens must follow the oracle until a step where the oracle's top-2 logits
are within ``TIE`` (`served_checks.py`): alone; with the image prompts and a text prompt all at once; and four
12 MP photos at once. The photo ran alone before, so with prefix caching on, these four skip its pages up to a
boundary inside the image. The two large images (`record_vision.LARGE`) run the tower past its largest captured
step, and the larger one's prompt is chunked even alone.

Negative controls: wherever the oracle leaves its greedy run with the tower's rotary off or with its position
table resampled with ``align_corners=True``, the served output must leave it too (unless it already left the
oracle at a tie before that token).

Contract: streamed text equals non-streamed, and two identical image requests return the same text.

Serve a config without DSpark: a drafting server returns a run of tokens at a time, and these compare one by one.

usage: INKLING2_VISION_ORACLE=<record_vision.py's OUT_DIR> python test/inkling2/served_checks_vision.py [base_url]
"""

from __future__ import annotations

import base64
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch

sys.path.insert(0, str(Path(__file__).parent))
from record import MODEL, prompts  # noqa: E402
from record_vision import vision_prompts  # noqa: E402
from served_checks import TIE, first_diff, gaps  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ORACLE = Path(os.environ["INKLING2_VISION_ORACLE"])
CONTROLS = ("no_rope", "align_corners")


def generate(images: list[Path], text: str, stream: bool = False, max_tokens: int = 48) -> list[str]:
    """The reply's text pieces, one per token, to the images (in order, before the text) and the text."""
    form = {"text": text, "streaming": "true" if stream else "false",
            "input_modalities": ",".join(["image"] * len(images) + ["text"]),
            "model_kwargs": json.dumps({"max_output_tokens": max_tokens, "temperature": 0.0,
                                        "reasoning_effort": "none"})}
    files = [("files", (p.name, p.read_bytes())) for p in images]
    r = requests.post(f"{BASE}/generate", data=form, files=files or None, stream=stream, timeout=900)
    r.raise_for_status()
    if not stream:
        return [base64.b64decode(c["data"]).decode("utf-8", "replace") for c in r.json()["outputs"]["text"]]
    pieces = []
    for line in r.iter_lines():
        if line:
            chunk = json.loads(line)
            if chunk.get("modality") == "text":
                pieces.append(base64.b64decode(chunk["data"]).decode("utf-8", "replace"))
    return pieces


def check(name: str, got: list[str], tok, fails: list[str], tag: str) -> None:
    rec = torch.load(ORACLE / f"{name}.pt")
    want = [tok.decode([i]) for i in rec["output_ids"].tolist()]
    k = first_diff(got, want)
    if k is None:
        print(f"  {tag} {name}: all {len(want)} tokens match: {''.join(got)!r}")
    else:
        gap = float(gaps(rec)[k]) if k < len(want) else float("inf")
        ok = gap < TIE
        print(f"  {tag} {name}: first diff at token {k} (oracle top-2 gap {gap:.3f}) {'tie, ok' if ok else 'FAIL'}: "
              f"{got[k:k + 3]} vs {want[k:k + 3]}")
        if not ok:
            fails.append(f"{tag} {name} leaves the oracle at token {k}, where its top-2 gap is {gap:.3f} >= {TIE}")
    for mechanism in CONTROLS:
        control = [tok.decode([i]) for i in torch.load(ORACLE / f"control_{mechanism}_{name}.pt")["output_ids"]]
        leaves = first_diff(want, control)
        if leaves is None or (k is not None and k <= leaves):
            continue
        c = first_diff(got, control)
        if c is None or c > leaves:
            fails.append(f"{tag} {name} follows the {mechanism} control to token {c}, past the oracle's {leaves}")


def main() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    fails: list[str] = []
    cases = vision_prompts(ORACLE)

    print("parity, one request at a time")
    solo = {name: generate(*case) for name, case in cases.items()}
    for name, got in solo.items():
        check(name, got, tok, fails, "solo")

    print("parity, the image prompts and a text prompt at once")
    with ThreadPoolExecutor(len(cases) + 1) as pool:
        text = pool.submit(generate, [], prompts()["math"])
        together = dict(zip(cases, pool.map(lambda case: generate(*case), cases.values()), strict=True))
        text.result()
    for name, got in together.items():
        check(name, got, tok, fails, "concurrent")

    print("parity, four 12 MP photos at once")
    with ThreadPoolExecutor(4) as pool:
        photos = list(pool.map(lambda _: generate(*cases["photo"]), range(4)))
    for i, got in enumerate(photos):
        check("photo", got, tok, fails, f"photo {i + 1} of 4")

    print("contract")
    if generate(*cases["bagel"], stream=True) != solo["bagel"]:
        fails.append("streamed text differs from non-streamed")
    if generate(*cases["bagel"]) != solo["bagel"]:
        fails.append("two identical image requests returned different text")

    for f in fails:
        print("FAIL:", f)
    print("all checks passed" if not fails else f"{len(fails)} check(s) failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
