"""Tests under ``test/`` run under the env defaults serving sets for its platform.

The conductor applies ``process_env_defaults()`` before it spawns workers. On
ROCm such a default can change which kernels a library picks (MIOpen's conv
solvers, say), so a GPU test without them can run kernels serving never picks
and report numbers that don't match serving.

pytest reads this file only when a run collects tests under ``test/``. A run
of only the model packages' own tests (``pytest mstar/model/<name>/tests``)
gets no defaults from it; export them for such a run.
"""

import os


def apply_rocm_env_defaults() -> None:
    """Apply the platform's env defaults when this process drives ROCm GPUs,
    keeping any value already set unless the default adds to it, as serving
    does. Other builds are never asked for devices."""
    try:
        from mstar import platforms
    except ImportError:  # test/ci also runs without torch
        return
    built_for = platforms.built_for_platform()
    if not built_for.is_rocm():
        return
    # set before resolving, since counting devices starts the HIP runtime
    before = {key: os.environ.get(key) for key in built_for.process_env_defaults()}
    platforms.apply_process_env_defaults()
    if not platforms.resolve_platform().is_rocm():
        # GPUs hidden, so this is a CPU run and keeps the CPU env as it was
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def pytest_configure(config):
    # before collection, which imports test modules that may touch the device
    apply_rocm_env_defaults()
