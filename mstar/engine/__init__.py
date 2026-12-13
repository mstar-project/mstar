import logging
import os

from mstar.utils.cache_home import user_cache_dir


def _default_compile_caches() -> None:
    """Keep Inductor's cache (compiled graphs, autotune picks) under
    ``~/.cache/mstar`` rather than torch's ``/tmp/torchinductor_<user>``, so a
    new container or a reboot that keeps ``~/.cache`` starts warm, and Triton's
    kernels (Inductor's and others' alike) in its ``triton`` subdirectory, so
    where they land doesn't depend on what compiled first and one directory
    holds them all. Importing this package creates the directory.

    Must run before anything imports ``torch._dynamo``, which writes torch's
    own default into the environment; ``Platform.process_env_defaults`` runs
    too late for that. Exported values win, and without a writable home
    torch's and Triton's defaults stay.
    """
    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        try:
            path = user_cache_dir() / "mstar" / "torchinductor"
            path.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError):
            return
        if not os.access(path, os.W_OK):
            return
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(path)
    if not os.environ.get("TRITON_CACHE_DIR"):
        os.environ["TRITON_CACHE_DIR"] = os.path.join(os.environ["TORCHINDUCTOR_CACHE_DIR"], "triton")


_default_compile_caches()

import torch  # noqa: E402

from mstar.utils.dynamo import recompile_limit, with_recompile_limit  # noqa: E402, F401

logger = logging.getLogger(__name__)


def apply_dynamo_config() -> None:
    # dynamo config is per-thread since torch 2.12, so every compiling thread calls this. Before 2.12 it is
    # process-wide, and a compiled forward may have raised the limit transiently, so a thread starting later
    # never lowers it below the configured floor.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, recompile_limit())
    torch._dynamo.config.allow_unspec_int_on_nn_module = True
    torch._dynamo.config.specialize_int = False


def apply_torch_config() -> None:
    apply_dynamo_config()
    # Process-wide, so set once here and never from a thread initializer: a
    # thread starting mid-step would overwrite a node's fp32_precision_scope.
    torch.set_float32_matmul_precision('high')


apply_torch_config()
