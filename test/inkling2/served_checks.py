"""Live checks on a running Inkling 2 server: greedy parity with the oracle, its negative controls, and the
serving contract. Exits nonzero on any failure.

Parity: each prompt's greedy tokens must follow the oracle (`record.py`) until a step where the oracle's top-2
logits are within ``TIE``: there bf16 rounding decides, and M* and the reference round differently (both sit
within a few percent of an fp32-compute run of the same weights). The prompts run alone and then all at once,
so prefill and decode rows share steps.

Negative controls: the output must leave the reference's greedy runs with the loop's messages off and with the
distance bias off within ``CONTROL_STEPS`` tokens (the oracle leaves them within 3 to 8).

Contract: streamed text equals non-streamed; two identical requests return the same text; ``max_output_tokens``
of 1 and 2 return exactly that many tokens; malformed ``model_kwargs`` and a ``reasoning_effort`` the chat template
refuses are each a 400, and the server answers normally afterwards; ``reasoning_effort`` sent in
``chat_template_kwargs`` acts as the top-level one; a stream cancelled mid-reply leaves it healthy.

usage: INKLING2_ORACLE=<record.py's OUT_DIR> python test/inkling2/served_checks.py [base_url]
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

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
# where the reference's top two are this close, the kernels decide; Phi-4-multimodal's served checks allow the same
TIE = 0.5
CONTROL_STEPS = 12
CONTROLS = ("no_messages", "no_bias")


def generate(text: str, max_tokens: int = 48, stream: bool = False, **kwargs) -> list[str]:
    """The reply's text pieces, one per token."""
    form = {"text": text, "streaming": "true" if stream else "false",
            "model_kwargs": json.dumps({k: v for k, v in {"max_output_tokens": max_tokens, "temperature": 0.0,
                                                          "reasoning_effort": "none", **kwargs}.items()
                                        if v is not None})}
    r = requests.post(f"{BASE}/generate", data=form, stream=stream, timeout=900)
    r.raise_for_status()
    if not stream:
        return [base64.b64decode(c["data"]).decode("utf-8", "replace") for c in r.json()["outputs"]["text"]]
    pieces = []
    for line in r.iter_lines():
        if not line:
            continue
        # one {"modality", "data"} object a token
        chunk = json.loads(line)
        if chunk.get("modality") == "text":
            pieces.append(base64.b64decode(chunk["data"]).decode("utf-8", "replace"))
    return pieces


def gaps(rec: dict) -> torch.Tensor:
    """The oracle's top-2 logit gap at each greedy step."""
    if "step_logits" in rec:
        top = rec["step_logits"].topk(2).values
    else:
        top = rec["step_top20_values"][:, :2]
    return top[:, 0] - top[:, 1]


def first_diff(a: list[str], b: list[str]) -> int | None:
    k = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    return k if k is not None or len(a) == len(b) else min(len(a), len(b))


def oracle() -> Path:
    """`record.py`'s OUT_DIR; read on use, so `served_checks_vision.py` imports the helpers without it."""
    return Path(os.environ["INKLING2_ORACLE"])


def check_parity(name: str, got: list[str], tok, fails: list[str], tag: str) -> None:
    rec = torch.load(oracle() / f"{name}.pt")
    want = [tok.decode([i]) for i in rec["output_ids"].tolist()]
    k = first_diff(got, want)
    if k is None:
        print(f"  {tag} {name}: all {len(want)} tokens match")
        return
    gap = float(gaps(rec)[k]) if k < len(want) else float("inf")
    ok = gap < TIE
    print(f"  {tag} {name}: first diff at token {k} (oracle top-2 gap {gap:.3f}) {'tie, ok' if ok else 'FAIL'}: "
          f"{got[k:k + 3]} vs {want[k:k + 3]}")
    if not ok:
        fails.append(f"{tag} {name} leaves the oracle at token {k}, where its top-2 gap is {gap:.3f} >= {TIE}")
    for mechanism in CONTROLS:
        control = [tok.decode([i]) for i in torch.load(oracle() / f"control_{mechanism}_{name}.pt")["output_ids"]]
        c = first_diff(got, control)
        if c is None or c >= CONTROL_STEPS:
            fails.append(f"{tag} {name} follows the {mechanism} control for {c} tokens")


def main() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    fails: list[str] = []
    texts = prompts()

    print("parity, one request at a time")
    solo = {name: generate(text) for name, text in texts.items()}
    for name, got in solo.items():
        check_parity(name, got, tok, fails, "solo")

    print("parity, all prompts at once")
    with ThreadPoolExecutor(len(texts)) as pool:
        together = dict(zip(texts, pool.map(generate, texts.values()), strict=True))
    for name, got in together.items():
        check_parity(name, got, tok, fails, "concurrent")

    print("contract")
    sky = texts["sky"]
    if generate(sky, stream=True) != solo["sky"]:
        fails.append("streamed text differs from non-streamed")
    if generate(sky) != solo["sky"]:
        fails.append("two identical requests returned different text")
    for n in (1, 2):
        if len(generate(sky, max_tokens=n)) != n:
            fails.append(f"max_output_tokens={n} did not return exactly {n} tokens")
    bad = requests.post(f"{BASE}/generate", data={"text": sky, "streaming": "false", "model_kwargs": "{not json"},
                        timeout=60)
    if bad.status_code != 400:
        fails.append(f"a malformed model_kwargs returned {bad.status_code}, not 400")
    # a value only the model's chat template refuses
    for effort in ("bogus", 1.5):
        bad = requests.post(f"{BASE}/generate", timeout=60, data={
            "text": sky, "streaming": "false", "model_kwargs": json.dumps({"reasoning_effort": effort})})
        if bad.status_code != 400:
            fails.append(f"reasoning_effort={effort!r} returned {bad.status_code}, not 400")
    nested = generate(sky, chat_template_kwargs={"reasoning_effort": "none"}, reasoning_effort=None)
    if nested != solo["sky"]:
        fails.append("reasoning_effort in chat_template_kwargs did not act as the top-level one")
    form = {"text": sky, "streaming": "true", "model_kwargs": json.dumps({"max_output_tokens": 400})}
    r = requests.post(f"{BASE}/generate", data=form, stream=True, timeout=600)
    next(r.iter_lines())
    r.close()
    if requests.get(f"{BASE}/health", timeout=30).status_code != 200 or generate(sky) != solo["sky"]:
        fails.append("the server changed after a 400 and a cancelled stream")

    for f in fails:
        print("FAIL:", f)
    print("all checks passed" if not fails else f"{len(fails)} check(s) failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
