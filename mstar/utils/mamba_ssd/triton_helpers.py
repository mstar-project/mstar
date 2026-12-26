# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Vendored from vLLM's ``model_executor/layers/mamba/ops/triton_helpers.py``
# and ``mamba_ssm.py`` (``softplus``).

from typing import Any

import triton
import triton.language as tl

_autotuned_configs: dict[tuple, Any] = {}


def launch_autotuned(kernel: Any, grid: Any, **kwargs) -> None:
    """Launch a ``@triton.autotune`` kernel with the config it already picked.

    ``Autotuner.run`` rebuilds its cache key on every launch, adding host
    overhead per layer. This builds an equivalent key directly from ``kwargs``:
    the kernel's autotune ``key`` values plus the dtype (or None) of every
    argument.
    """
    key = (
        kernel,
        *[kwargs.get(name) for name in kernel.keys],
        *[getattr(arg, "dtype", None) for arg in kwargs.values()],
    )
    config = _autotuned_configs.get(key)
    if config is None:
        kernel[grid](**kwargs)
        if kernel.best_config.pre_hook is None:
            _autotuned_configs[key] = kernel.best_config
        return
    kernel.fn[grid](**kwargs, **config.all_kwargs())


@triton.jit
def fast_exp(x):
    """Faster alternative to ``tl.exp()`` using the hardware exp2 instruction."""
    LOG2E = tl.constexpr(1.4426950408889634)
    return tl.math.exp2(LOG2E * x)


@triton.jit
def softplus(dt):
    return tl.where(dt <= 20.0, tl.math.log(tl.math.exp(dt) + 1.0), dt)
