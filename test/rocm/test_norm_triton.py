"""M*'s Triton fused add + RMSNorm on AMD GPUs (``mstar.kernels.triton.norm``).

It must compute FlashInfer's numerics: the new residual is the fp32 sum rounded
once, and the output is the norm rounded once. Checked against the op's fp64
reference, first by launching the kernel over the tiles its knobs give, then
through ``mstar::fused_add_rms_norm`` with a kernel table that routes to it.
"""

import json

import pytest
import torch

from mstar.engine.resources.rms_norm.rms_norm import FUSED_ADD_RMS_NORM
from mstar.kernels import Tolerance
from mstar.kernels.numerics import compare, reference_outputs
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

DEV = "cuda"
EPS = 1e-6
HIDDEN = 1000  # pads to a 1024-wide tile


def _knobs(elems_per_thread, rows_per_program, waves_per_eu):
    return {"elems_per_thread": elems_per_thread, "rows_per_program": rows_per_program, "waves_per_eu": waves_per_eu}


def _inputs(rows, hidden, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    h = torch.randn(rows, hidden, dtype=dtype, device=DEV, generator=g)
    r = torch.randn(rows, hidden, dtype=dtype, device=DEV, generator=g) * 4
    w = torch.randn(hidden, dtype=dtype, device=DEV, generator=g) * 0.5
    return h, r, w


def _check(h, r, h0, r0, w, gemma):
    """``h`` and ``r`` after the op on ``h0`` and ``r0``: the residual bit for bit, the output
    rounded once."""
    ref_h, ref_r = reference_outputs(FUSED_ADD_RMS_NORM.reference, (h0, r0, w, EPS, gemma),
                                     FUSED_ADD_RMS_NORM.mutated_args())
    for name, out, ref, tol in (("residual", r, ref_r, Tolerance.exact()),
                                ("output", h, ref_h, Tolerance.rounded_once())):
        result = compare(out, ref, tol)
        assert result.ok, f"{name}: {result.summary()}"


def _launch(h, r, w, gemma, knobs):
    from mstar.kernels.triton import norm as triton_norm

    options = triton_norm.launch_options(h.shape[1], knobs, current_platform.warp_size(h.device))
    triton_norm.fused_add_rms_norm(h, r, w, EPS, gemma, options)


@pytest.mark.parametrize("knobs", [_knobs(2, 1, 0), _knobs(8, 4, 1), _knobs(32, 8, 2)],
                         ids=lambda k: f"rows_per_program={k['rows_per_program']}")
@pytest.mark.parametrize("hidden", [HIDDEN, 2048, 5120])
@pytest.mark.parametrize("rows", [1, 7, 513, 2050])  # all but 1 leave a partial last tile of 4 or 8 rows
@pytest.mark.parametrize(("dtype", "gemma"), [(torch.bfloat16, False), (torch.bfloat16, True),
                                            (torch.float16, False), (torch.float16, True)],
                         ids=["bf16", "bf16-gemma", "fp16", "fp16-gemma"])
def test_kernel_matches_the_reference_at_every_tile(knobs, hidden, rows, dtype, gemma):
    h, r, w = _inputs(rows, hidden, dtype, seed=rows + hidden)
    h0, r0 = h.clone(), r.clone()
    _launch(h, r, w, gemma, knobs)
    _check(h, r, h0, r0, w, gemma)


@pytest.mark.parametrize("rows_per_program", [1, 8])
def test_kernel_takes_rows_any_stride_apart(rows_per_program):
    """Rows of wider buffers, each its own stride apart: the kernel writes only their columns."""
    g = torch.Generator(device=DEV).manual_seed(rows_per_program)
    h_buf = torch.randn(37, 1536, dtype=torch.bfloat16, device=DEV, generator=g)
    r_buf = torch.randn(37, 1280, dtype=torch.bfloat16, device=DEV, generator=g) * 4
    w = torch.randn(HIDDEN, dtype=torch.bfloat16, device=DEV, generator=g)
    h_before, r_before = h_buf.clone(), r_buf.clone()
    _launch(h_buf[:, :HIDDEN], r_buf[:, :HIDDEN], w, False, _knobs(8, rows_per_program, 0))
    _check(h_buf[:, :HIDDEN], r_buf[:, :HIDDEN], h_before[:, :HIDDEN], r_before[:, :HIDDEN], w, False)
    assert torch.equal(h_buf[:, HIDDEN:], h_before[:, HIDDEN:]) and torch.equal(r_buf[:, HIDDEN:], r_before[:, HIDDEN:])


@pytest.fixture
def triton_launches(tmp_path, monkeypatch):
    """This GPU's only fused_add_rms_norm table routes bf16 rows of ``HIDDEN`` to Triton, 1, 4
    then 8 rows per program up to 2048 tokens, and FlashInfer above. Yields the token count of
    each Triton launch."""
    from mstar.kernels import device_key, registry, table
    from mstar.kernels.triton import norm as triton_norm

    rows = {"4": _knobs(2, 1, 0), "512": _knobs(8, 4, 1), "2048": _knobs(32, 8, 2)}
    entry = {"dtype": "bfloat16", "shape": {"hidden": HIDDEN},
             "provenance": {"device": "test", "date": "2026-12-12", "harness": "test_norm_triton.py"},
             "rows": {**{k: {"impl": "triton", "config": v} for k, v in rows.items()}, "*": {"impl": "flashinfer"}}}
    stem = device_key(torch.device(DEV, torch.cuda.current_device())).stems()[0]
    (tmp_path / "fused_add_rms_norm").mkdir()
    (tmp_path / "fused_add_rms_norm" / f"{stem}.json").write_text(
        json.dumps({"format": 2, "op": "fused_add_rms_norm", "entries": [entry]}))
    monkeypatch.setenv(table.TABLES_ENV, str(tmp_path))
    launches, launch = [], triton_norm.fused_add_rms_norm

    def counted(h, *args, **kwargs):
        launches.append(h.shape[0])
        launch(h, *args, **kwargs)

    monkeypatch.setattr(triton_norm, "fused_add_rms_norm", counted)
    registry.reset_lookups()
    yield launches
    registry.reset_lookups()


@pytest.mark.parametrize("gemma", [False, True])
def test_the_op_runs_triton_where_its_table_says(triton_launches, gemma):
    for rows in (3, 7, 513, 2050):
        h, r, w = _inputs(rows, HIDDEN, seed=rows)
        h0, r0 = h.clone(), r.clone()
        torch.ops.mstar.fused_add_rms_norm(h, r, w, EPS, gemma)
        _check(h, r, h0, r0, w, gemma)
    assert triton_launches == [3, 7, 513], "2050 tokens take the flashinfer '*' row"


@pytest.mark.parametrize("gemma", [False, True])
def test_the_op_runs_flashinfer_for_a_strided_weight(triton_launches, gemma):
    h, r, _ = _inputs(4, HIDDEN, seed=99)
    w = (torch.randn(2 * HIDDEN, dtype=torch.bfloat16, device=DEV) * 0.5)[::2]
    h0, r0 = h.clone(), r.clone()
    torch.ops.mstar.fused_add_rms_norm(h, r, w, EPS, gemma)
    assert triton_launches == []
    _check(h, r, h0, r0, w, gemma)


def test_sweep_keeps_triton_inside_the_measured_range():
    from benchmark.kernels.fused_add_rms_norm import DEFAULT, FusedAddRmsNormSweep
    from mstar.kernels import Choice

    tuned = Choice("triton", _knobs(8, 4, 1))
    rows = FusedAddRmsNormSweep.rows
    assert rows([(128, DEFAULT), (512, tuned), (2048, tuned)]) == (
        (128, DEFAULT), (2048, tuned), (None, DEFAULT),
    )
    assert rows([(128, tuned), (512, DEFAULT), (2048, DEFAULT)]) == ((128, tuned), (None, DEFAULT))
