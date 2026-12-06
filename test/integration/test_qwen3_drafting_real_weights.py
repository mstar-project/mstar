"""Qwen3-8B with each drafter, served from real weights, against plain Qwen3-8B's greedy replies (GPU).

Serves configs/qwen3_8b.yaml and each drafter's shipped config (``DRAFTERS``), synchronous and planned ahead
(``draft.mode: asynchronous``), on one GPU and as two tensor-parallel ranks (the drafter against plain at the same
size; skipped on one GPU), with ``test/e2e``'s server harness, one request at a time, and collects each prompt's
greedy token ids (``return_token_ids``), stop tokens included, and the ``mstar_spec_*`` counters. The prompts and the
fp32 reference are `test_qwen3_real_weights`'s.

- Where a drafted reply first differs from plain's, its token must be within ``MARGIN`` of the top token of
  transformers' Qwen3-8B in fp32 (no TF32), teacher-forced on the shared prefix: a bf16 near tie that a verify step's
  other row count may flip, or a place where plain's own bf16 token sits under fp32's top (on an H200 it does, by
  0.32, at token 95 of short prompt 6, where every drafter takes fp32's top). A settle that kept the wrong count, or
  a verify that kept a rejected draft, leaves plain where fp32 is sure of another token; a reply that stops early or
  runs on differs at its end, by its stop token. A drafter that kept a wrong entry, seed or token map drafts what the
  target rejects, so its mean accepted length falls.
- Each drafter's mean accepted length over the run, tau = (accepted + verify rows) / verify rows, reaches its floor.
- EAGLE-3 as shipped (``draft.mode: auto``) also serves every prompt sampled, at ``SAMPLING``: each reply has
  tokens and fits the output length, at most half are plain's greedy ones, and tau reaches ``SAMPLED_TAU``. No
  parity check: a sampled reply has no one right answer to compare against.

Skips unless CUDA, transformers and prometheus_client are present and the target's and the drafter's checkpoints are
fully cached; it never downloads.

    pytest test/integration/test_qwen3_drafting_real_weights.py -q -s
"""
from __future__ import annotations

import base64
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

import pytest
import requests
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
TARGET = "Qwen/Qwen3-8B"
# a bf16 near tie, in nats of fp32 log-prob
MARGIN = 0.25


class Drafter(NamedTuple):
    id: str
    config: str
    checkpoint: str
    # the least mean accepted length: about 85% of the least an H200 measured over these prompts (DSpark 4.32 to 4.75,
    # EAGLE-3 2.37 to 2.52, by mode and run), where a drafter whose drafts the target rejects sits near 1 (1.20 for
    # EAGLE-3 drafting in its own vocabulary's ids)
    tau: float
    # the config's draft.mode replaced; None serves it as shipped
    mode: str | None = None
    # the LLM's tensor-parallel size, against plain Qwen3-8B at the same size
    tp: int = 1


_DSPARK = "deepseek-ai/dspark_qwen3_8b_block7"
_EAGLE3 = "RedHatAI/Qwen3-8B-speculator.eagle3"
# each mode named, whatever a config ships
DRAFTERS = [
    Drafter("dspark", "configs/qwen3_8b_dspark.yaml", _DSPARK, 3.7, "synchronous"),
    Drafter("dspark-async", "configs/qwen3_8b_dspark.yaml", _DSPARK, 3.7, "asynchronous"),
    Drafter("eagle3", "configs/qwen3_8b_eagle3.yaml", _EAGLE3, 2.0, "synchronous"),
    Drafter("eagle3-async", "configs/qwen3_8b_eagle3.yaml", _EAGLE3, 2.0, "asynchronous"),
    Drafter("dspark-tp2", "configs/qwen3_8b_dspark_tp2.yaml", _DSPARK, 3.7, "synchronous", tp=2),
    Drafter("dspark-async-tp2", "configs/qwen3_8b_dspark_tp2.yaml", _DSPARK, 3.7, "asynchronous", tp=2),
    Drafter("eagle3-tp2", "configs/qwen3_8b_eagle3.yaml", _EAGLE3, 2.0, "synchronous", tp=2),
    Drafter("eagle3-async-tp2", "configs/qwen3_8b_eagle3.yaml", _EAGLE3, 2.0, "asynchronous", tp=2),
]
SPEC_COUNTERS = ("mstar_spec_accepted_tokens_total", "mstar_spec_verify_rows_total")
# EAGLE-3 sampled: one seed for every prompt, the checkpoint's other sampling defaults
SAMPLING = {"temperature": 0.7, "seed": 1205}
# the least mean accepted length sampled: about 85% of an H200's 2.34 over these prompts, where a verify that rejects
# every draft sits at 1
SAMPLED_TAU = 2.0


def _plain_module():
    """`test_qwen3_real_weights`, by path (the integration tests are no package): its prompts, its cache lookup and
    its fp32 reference."""
    key = "_integration_test_qwen3_real_weights"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, Path(__file__).with_name("test_qwen3_real_weights.py"))
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


plain = _plain_module()

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not plain._snapshot(TARGET), reason=f"{TARGET} is not fully cached"),
]


class _Run(NamedTuple):
    replies: list[list[int]]
    # (accepted drafts, verify rows) over the run; zeros for plain
    counts: tuple[float, float]


def _counts(url: str) -> tuple[float, float]:
    text = requests.get(url + "/metrics", timeout=30).text

    def total(name: str) -> float:
        return sum(float(v) for v in re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M))

    return total(SPEC_COUNTERS[0]), total(SPEC_COUNTERS[1])


def _reply(url: str, prompt: str, sampling: dict | None = None) -> list[int]:
    """One streamed reply's token ids: greedy, or as ``sampling`` sets."""
    kwargs = {"max_output_tokens": plain.TOKENS, "enable_thinking": False, "return_token_ids": True,
              **(sampling or {"temperature": 0})}
    data = {"text": prompt, "output_modalities": "text", "streaming": "true", "model_kwargs": json.dumps(kwargs)}
    r = requests.post(url + "/generate", data=data, stream=True, timeout=900)
    r.raise_for_status()
    ids = []
    for line in r.iter_lines():
        if line:
            chunk = json.loads(line)
            if chunk["modality"] == "error":
                raise AssertionError(base64.b64decode(chunk["data"]).decode(errors="replace"))
            ids += (chunk.get("metadata") or {}).get("token_ids", [])
    return ids


def _serve(tmp_path: Path, config: str, mode: str | None = None, tp: int = 1, sampling: dict | None = None) -> _Run:
    """``config``, as shipped or with its draft ``mode`` replaced and the LLM on ``tp`` tensor-parallel GPUs, each
    prompt answered on its own, in order, greedily or as ``sampling`` sets."""
    server = plain._server_module()
    log = tmp_path / f"{Path(config).stem}.log"
    path = REPO / config
    served = yaml.safe_load(path.read_text())
    if mode is not None:
        served["model_kwargs"]["draft"]["mode"] = mode
    if tp > 1:
        served["node_groups"] = [{"node_names": ["LLM"], "ranks": list(range(tp)), "tp_size": tp}]
    if served != yaml.safe_load(path.read_text()):
        path = tmp_path / Path(config).name
        path.write_text(yaml.safe_dump(served, sort_keys=False))
    command = [
        sys.executable, "-u", "-m", "mstar.api_server.entrypoint", "--config", str(path),
        "--host", server.HOST, "--port", "{port}", "--socket-path-prefix", str(tmp_path / "ipc"),
        "--upload-dir", str(tmp_path / "upload"), "--tensor-comm-protocol", "SHM", "--enable-metrics",
    ]
    with server.Server(REPO, path, log, command=command, env={"HF_HUB_OFFLINE": "1"}) as url:
        before = _counts(url)
        replies = [_reply(url, p, sampling) for _, p in plain.ALL_PROMPTS]
        after = _counts(url)
    return _Run(replies, (after[0] - before[0], after[1] - before[1]))


@pytest.fixture(scope="module")
def plain_runs(tmp_path_factory):
    """Plain Qwen3-8B's run at a tensor-parallel size, each size served once."""
    pytest.importorskip("prometheus_client")
    runs: dict[int, _Run] = {}

    def at(tp: int) -> _Run:
        if tp not in runs:
            runs[tp] = _serve(tmp_path_factory.mktemp(f"plain-tp{tp}"), "configs/qwen3_8b.yaml", tp=tp)
        return runs[tp]

    return at


@pytest.fixture(scope="module", params=DRAFTERS, ids=lambda d: d.id)
def drafted(request, tmp_path_factory) -> tuple[Drafter, _Run]:
    drafter = request.param
    if torch.cuda.device_count() < drafter.tp:
        pytest.skip(f"needs {drafter.tp} GPUs")
    if not plain._snapshot(drafter.checkpoint):
        pytest.skip(f"{drafter.checkpoint} is not fully cached")
    pytest.importorskip("prometheus_client")
    return drafter, _serve(tmp_path_factory.mktemp(drafter.id), drafter.config, drafter.mode, drafter.tp)


@pytest.fixture(scope="module")
def reference():
    transformers = pytest.importorskip("transformers")
    return plain._Reference(transformers, plain._snapshot(TARGET))


def _first_difference(a: list[int], b: list[int]) -> int | None:
    n = min(len(a), len(b))
    at = next((j for j in range(n) if a[j] != b[j]), None)
    if at is None and len(a) != len(b):
        raise AssertionError(f"one reply is the other's prefix, {len(a)} and {len(b)} tokens, with no stop token")
    return at


def test_greedy_replies_are_plain_greedys_up_to_fp32_near_ties(plain_runs, drafted, reference):
    drafter, run = drafted
    plain_run = plain_runs(drafter.tp)
    differ = {
        i: j for i, (want, got) in enumerate(zip(plain_run.replies, run.replies, strict=True))
        if (j := _first_difference(want, got)) is not None
    }
    # the fp32 log-probs at each first difference, given the shared prefix
    rows = reference.log_probs(torch.float32, [plain_run.replies[i][:differ[i] + 1] if i in differ else [0]
                                               for i in range(len(run.replies))])
    # how far under fp32's top each reply's token sits there: the drafted reply's, then plain's
    under = {}
    for i, j in differ.items():
        top = rows[i][j].max()
        under[i] = (j, float(top - rows[i][j, run.replies[i][j]]), float(top - rows[i][j, plain_run.replies[i][j]]))
    name = [n for n, _ in plain.ALL_PROMPTS]
    for i, (j, ours, plains) in under.items():
        print(f"{drafter.id}: {name[i]} prompt {i} first differs at token {j}: its token {ours:.4f} under fp32's "
              f"top, plain's {plains:.4f}")
    print(f"{drafter.id}: {len(run.replies) - len(differ)}/{len(run.replies)} replies identical to plain's")
    far = {i: u for i, u in under.items() if u[1] > MARGIN}
    assert not far, f"{drafter.id}: replies leave plain's where fp32 is sure of another token: {far}"


def test_drafts_are_accepted(drafted):
    drafter, run = drafted
    accepted, rows = run.counts
    assert rows > 0, f"{drafter.id}: no verify step ran"
    tau = (accepted + rows) / rows
    print(f"{drafter.id}: tau {tau:.3f} over {rows:.0f} verify rows")
    assert tau >= drafter.tau, f"{drafter.id}: mean accepted length {tau:.3f} under {drafter.tau}"


def test_eagle3_sampled_serves_and_its_drafts_are_accepted(plain_runs, tmp_path_factory):
    if not plain._snapshot(_EAGLE3):
        pytest.skip(f"{_EAGLE3} is not fully cached")
    pytest.importorskip("prometheus_client")
    # a short directory: the server's IPC sockets live under it, within the socket path limit
    run = _serve(tmp_path_factory.mktemp("eagle3-sampled"), "configs/qwen3_8b_eagle3.yaml", sampling=SAMPLING)
    lengths = [len(reply) for reply in run.replies]
    assert all(0 < n <= plain.TOKENS for n in lengths), f"reply lengths {lengths}, past 0 to {plain.TOKENS}"
    greedy = plain_runs(1).replies
    same = sum(a == b for a, b in zip(run.replies, greedy, strict=True))
    print(f"eagle3-sampled: {same}/{len(greedy)} replies are plain's greedy ones")
    # a temperature that never reached the sampler leaves nearly every reply plain's: all but a near tie's
    assert same <= len(greedy) // 2, f"{same}/{len(greedy)} sampled replies are plain's greedy ones"
    accepted, rows = run.counts
    assert rows > 0, "no verify step ran"
    tau = (accepted + rows) / rows
    print(f"eagle3-sampled: tau {tau:.3f} over {rows:.0f} verify rows")
    assert tau >= SAMPLED_TAU, f"sampled mean accepted length {tau:.3f} under {SAMPLED_TAU}"
