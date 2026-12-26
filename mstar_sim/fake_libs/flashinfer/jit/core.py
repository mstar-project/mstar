"""Unemulated ``flashinfer.jit.core`` stand-in for ``mstar_sim`` seam checks."""


def current_compilation_context(*args, **kwargs):
    raise NotImplementedError("mstar_sim: flashinfer.jit.core.current_compilation_context has no stand-in yet")


def gen_jit_spec(*args, **kwargs):
    raise NotImplementedError("mstar_sim: flashinfer.jit.core.gen_jit_spec has no stand-in yet")
