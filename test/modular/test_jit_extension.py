"""``mstar.kernels.hip.build.JitExtension`` without a compiler: how a build is
named and staged, which architectures it targets, and how a failed build is
kept and reported. ``torch.utils.cpp_extension.load`` is stubbed."""

import fcntl
import itertools
import os
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

try:
    from torch.utils.file_baton import FileBaton
except ImportError:
    FileBaton = None

from mstar import platforms
from mstar.kernels.hip import build
from mstar.kernels.hip.build import JitExtension, hip_runtime_ldflags
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform

_unique = itertools.count()


@pytest.fixture
def ext_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)
    return tmp_path


def _source(root, checkout, text, name="op.cu"):
    path = root / checkout / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_two_checkouts_of_one_source_share_a_build(ext_root):
    a = JitExtension("_mstar_test", [_source(ext_root, "wt_a", "// v1\n")])
    b = JitExtension("_mstar_test", [_source(ext_root, "wt_b", "// v1\n")])
    assert a.build_name() == b.build_name() and a.build_name().startswith("_mstar_test_")
    assert a.stage() == b.stage()
    (staged,) = a.stage()
    assert "wt_a" not in staged and "wt_b" not in staged and staged.endswith("/op.cu")

    b.sources[0].write_text("// v2\n")
    assert b.build_name() != a.build_name() and b.stage() != [staged]
    assert open(staged).read() == "// v1\n"


def test_what_a_build_is_named_by(ext_root):
    source = _source(ext_root, "wt", "// v1\n")
    header = _source(ext_root, "wt", "#pragma once\n", "op.cuh")
    names = {
        JitExtension("_mstar_test", [source]).build_name(),
        JitExtension("_mstar_test", [source], is_python_module=True).build_name(),
        JitExtension("_mstar_test", [source], extra_cuda_cflags=["-O3"]).build_name(),
        JitExtension("_mstar_test", [source], archs=["gfx942"]).build_name(),
        JitExtension("_mstar_test", [source], archs=["gfx942", "gfx950"]).build_name(),
        JitExtension("_mstar_test", [_source(ext_root, "wt", "// v2\n", "other.cu")]).build_name(),
        JitExtension("_mstar_test", [source], headers=[header]).build_name(),
        JitExtension("_mstar_test", [source, header]).build_name(),
    }
    assert len(names) == 8


def test_headers_are_staged_beside_the_sources_under_their_names(ext_root):
    source = _source(ext_root, "wt", '#include "op.cuh"\n')
    header = _source(ext_root, "wt", "#pragma once\n", "op.cuh")
    extension = JitExtension("_mstar_test", [source], headers=[header])
    (staged,) = extension.stage()
    assert sorted(os.listdir(os.path.dirname(staged))) == ["op.cu", "op.cuh"]


def test_nested_headers_preserve_relative_paths_across_checkouts(ext_root):
    src_a = _source(ext_root, "wt_a", '#include "sub/op.cuh"\n')
    hdr_a = _source(ext_root, "wt_a/sub", "#pragma once\n", "op.cuh")
    src_b = _source(ext_root, "wt_b", '#include "sub/op.cuh"\n')
    hdr_b = _source(ext_root, "wt_b/sub", "#pragma once\n", "op.cuh")
    ext_a = JitExtension("_mstar_test", [src_a], headers=[hdr_a])
    ext_b = JitExtension("_mstar_test", [src_b], headers=[hdr_b])
    assert ext_a.build_name() == ext_b.build_name()
    (staged,) = ext_a.stage()
    assert os.path.isfile(os.path.join(os.path.dirname(staged), "sub", "op.cuh"))


def test_concurrent_staging_across_threads_does_not_collide(ext_root):
    from concurrent.futures import ThreadPoolExecutor

    source = _source(ext_root, "wt_conc", "// concurrent\n")
    ext = JitExtension("_mstar_test", [source])
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: ext.stage(), range(16)))
    assert all(r == results[0] for r in results)
    assert open(results[0][0]).read() == "// concurrent\n"


class _Rocm(RocmPlatform):
    def arch(self, device=None):
        return "gfx942"


class _Hopper(CudaPlatform):
    def arch(self, device=None):
        return "sm_90"


def test_rocm_builds_for_the_device_or_the_archs_named(ext_root, monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", _Rocm)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    source = _source(ext_root, "wt", "// v1\n")
    assert JitExtension("_mstar_test", [source])._arch_flags() == ["--offload-arch=gfx942"]
    fat = JitExtension("_mstar_test", [source], archs=["gfx942", "gfx950"])
    assert fat._arch_flags() == ["--offload-arch=gfx942", "--offload-arch=gfx950"]
    assert fat.target_archs() == ("gfx942", "gfx950")


def test_cuda_keeps_its_own_arch_choice_unless_archs_are_named(ext_root, monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", _Hopper)
    monkeypatch.setattr(torch.version, "hip", None)
    source = _source(ext_root, "wt", "// v1\n")
    plain = JitExtension("_mstar_test", [source])
    assert plain._arch_flags() == []
    assert plain.target_archs() == ("sm_90",), "the build is still named by the device's arch"
    named = JitExtension("_mstar_test", [source], archs=["sm_90a", "sm_100"])
    assert named._arch_flags() == [
        "-gencode=arch=compute_90a,code=sm_90a", "-gencode=arch=compute_100,code=sm_100",
    ]


def test_arch_flags_follow_current_platform_not_torch_version_hip(ext_root, monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    source = _source(ext_root, "wt", "// v1\n")
    assert JitExtension("_mstar_test", [source], archs=["sm_90"])._arch_flags() == [
        "-gencode=arch=compute_90,code=sm_90",
    ]


def test_target_archs_omits_empty_platform_arch(ext_root, monkeypatch):
    class _EmptyArch(CudaPlatform):
        def arch(self, device=None):
            return ""

    monkeypatch.setattr(platforms, "resolve_platform", _EmptyArch)
    source = _source(ext_root, "wt", "// v1\n")
    assert JitExtension("_mstar_test", [source]).target_archs() == ()


class _Load:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError(f"Error building extension {kwargs['name']!r}: hipcc failed")
        return f"/built/{kwargs['name']}.so"


def _extension(ext_root, **kwargs):
    # a source of its own, so no other test's build result is cached under its name
    text = f"// test {next(_unique)}\n"
    return JitExtension("_mstar_test", [_source(ext_root, f"wt{next(_unique)}", text)], **kwargs)


def test_a_build_runs_once_per_process(ext_root, monkeypatch):
    load = _Load()
    monkeypatch.setattr(cpp_extension, "load", load)
    checked = []
    extension = _extension(ext_root, check=checked.append)
    assert extension.unavailable_reason() is None
    assert extension.load() == f"/built/{extension.build_name()}.so"
    assert len(load.calls) == 1 and checked == [f"/built/{extension.build_name()}.so"]
    assert load.calls[0]["name"] == extension.build_name()
    assert load.calls[0]["sources"] == extension.stage()


def test_a_failed_build_is_kept_as_the_reason(ext_root, monkeypatch):
    broken = _Load(fail=True)
    monkeypatch.setattr(cpp_extension, "load", broken)
    extension = _extension(ext_root)
    reason = extension.unavailable_reason()
    assert reason.startswith("RuntimeError: Error building extension") and "hipcc failed" in reason
    with pytest.raises(RuntimeError, match="did not build"):
        extension.load()
    assert len(broken.calls) == 1


def test_a_check_that_fails_makes_the_build_unavailable(ext_root, monkeypatch):
    monkeypatch.setattr(cpp_extension, "load", _Load())

    def missing_op(library):
        raise AttributeError("no op moe_align_block_size")

    reason = _extension(ext_root, check=missing_op).unavailable_reason()
    assert reason == "AttributeError: no op moe_align_block_size"


def test_rocm_links_the_hip_runtime_already_loaded(ext_root, monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", _Rocm)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(build, "hip_runtime_ldflags", lambda: ["-L/venv/rocm/lib"])
    load = _Load()
    monkeypatch.setattr(cpp_extension, "load", load)
    extension = _extension(ext_root, extra_ldflags=["-lfoo"])
    extension.load()
    assert load.calls[0]["extra_ldflags"] == ["-lfoo", "-L/venv/rocm/lib"]
    assert load.calls[0]["extra_cuda_cflags"] == ["--offload-arch=gfx942"]


def test_hip_runtime_ldflags_reads_the_mapped_library(tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00-7f10 r-xp 00000000 08:01 1 /usr/lib/libc.so.6\n"
        "7f20-7f30 r-xp 00000000 08:01 2 /venv/torch/lib/libamdhip64.so.7\n"
    )
    assert hip_runtime_ldflags(str(maps)) == ["-L/venv/torch/lib", "-Wl,-rpath,/venv/torch/lib"]
    assert hip_runtime_ldflags(str(tmp_path / "missing")) == []


@pytest.mark.skipif(FileBaton is None, reason="torch.utils.file_baton removed")
def test_build_preserves_held_torch_lock(ext_root, monkeypatch):
    # An unknown lock implementation, even alongside a leftover FileBaton import.
    monkeypatch.delattr(cpp_extension, "FileLock", raising=False)
    monkeypatch.setattr(cpp_extension, "FileBaton", FileBaton, raising=False)
    monkeypatch.setattr(cpp_extension, "_jit_compile", lambda: None)
    extension = _extension(ext_root)
    lock = extension.build_dir() / "lock"

    def load(**kwargs):
        assert not (lock.parent / "mstar_build.lock").exists()
        assert lock.exists()
        assert lock.stat().st_ino == inode

    monkeypatch.setattr(cpp_extension, "load", load)
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        inode = os.fstat(held.fileno()).st_ino
        extension.load()


def test_unheld_filelock_left_by_finished_build_survives_next_load(ext_root, monkeypatch):
    """PyTorch 2.14's FileLock leaves an unheld ``lock`` file behind after a build finishes;
    the next load must leave it untouched instead of unlinking it."""
    major_minor = tuple(int(p) for p in torch.__version__.split(".")[:2])
    if major_minor < (2, 14):
        pytest.skip(f"PyTorch {torch.__version__} predates FileLock")
    assert not build._torch_uses_file_baton()
    extension = _extension(ext_root)
    lock = extension.build_dir() / "lock"
    lock.touch()
    inode = lock.stat().st_ino

    def load(**kwargs):
        assert not (lock.parent / "mstar_build.lock").exists()
        assert lock.exists()
        assert lock.stat().st_ino == inode
        return "module"

    monkeypatch.setattr(cpp_extension, "load", load)
    assert extension.load() == "module"
    assert lock.exists() and lock.stat().st_ino == inode


@pytest.mark.skipif(FileBaton is None, reason="torch.utils.file_baton removed")
def test_build_removes_abandoned_baton_under_flock(ext_root, monkeypatch):
    events = []

    def record(event):
        with (directory / "mstar_build.lock").open("r") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        events.append(event)

    extension = _extension(ext_root, check=record)
    # Older M* checkouts used the unsalted name without taking the flock.
    monkeypatch.setattr(cpp_extension, "_jit_compile", lambda: None)
    old = extension.build_dir() / "lock"
    old.touch()
    monkeypatch.setattr(cpp_extension, "_jit_compile", lambda: FileBaton)
    directory = extension.build_dir()
    baton = directory / "lock"
    assert baton != old
    baton.touch()
    unlink = Path.unlink

    def remove(path, **kwargs):
        if path == baton:
            record("unlink")
        unlink(path, **kwargs)

    def load(**kwargs):
        assert not baton.exists()
        record("load")
        return "module"

    monkeypatch.setattr(Path, "unlink", remove)
    monkeypatch.setattr(cpp_extension, "load", load)
    extension.load()
    assert events == ["unlink", "load", "module"]
    assert old.exists()
