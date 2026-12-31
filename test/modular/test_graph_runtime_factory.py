"""``worker._make_graph_runtime``: every worker gets the Rust runtime.

Every worker test injects a runtime directly, so without this nothing checks
that the factory builds one -- which is how the Rust bookkeeper once shipped
never being instantiated at all.

The guards matter as much as the build. The runtime holds an Arc to the
transport and a SHARE of the bookkeeper, so a mismatched communicator or
bookkeeper is not a degraded mode -- it is a runtime that cannot send, or two
views of the refcounts that drift apart with nothing raising.
"""
import sys

import pytest

sys.path.insert(0, ".")

import torch  # noqa: F401  (import order: torch before mstar internals)

from mstar.communication.codec import WireCodec
from mstar.communication.rust_communicator import RustZMQCommunicator
from mstar.communication.tensor_store import (
    PythonTensorBookkeeping,
    RustTensorBookkeeping,
    TensorStore,
)
from mstar.distributed.base import ShardingConfig
from mstar.graph.base import GraphNode
from mstar.graph.runtime.rust import RustGraphRuntime
from mstar.model.base import WorkerGraph
from mstar.worker.worker import _make_graph_runtime

WG_ID = 0
NODE = "prefill"


def _kwargs(communicator=None, bookkeeping=None):
    section = GraphNode(name=NODE, input_names={"prompt"}, outputs=[])
    store = TensorStore(bookkeeping=bookkeeping or RustTensorBookkeeping())
    return dict(
        my_worker_id="worker0",
        my_worker_graphs=[WorkerGraph(
            section=section, graph_walks={"prefill"}, ranks=[0],
            worker_graph_id=WG_ID,
        )],
        all_wg_ids_to_graph_walks={WG_ID: {"prefill"}},
        all_wg_ids_to_dyn_loops={WG_ID: set()},
        all_wg_ids_to_nodes={WG_ID: {NODE}},
        node_to_partition={NODE: "default"},
        sharding_config=ShardingConfig(
            groups=[], tp_enabled_nodes=set(), shard_dim={},
        ),
        tensor_manager=type("_TM", (), {"tensor_store": store})(),
        communicator=communicator,
    )


def _rust_communicator(codec=WireCodec):
    comm = RustZMQCommunicator.__new__(RustZMQCommunicator)
    comm.codec = codec
    return comm


def test_the_factory_builds_the_rust_runtime():
    bookkeeping = RustTensorBookkeeping()
    runtime = _make_graph_runtime(**_kwargs(
        communicator=_rust_communicator(), bookkeeping=bookkeeping,
    ))
    assert isinstance(runtime, RustGraphRuntime)
    # The same object, not a rebuilt one: the store and the runtime have to
    # see each other's refcount moves.
    assert runtime._bookkeeping is bookkeeping


def test_tensor_store_defaults_to_the_rust_bookkeeper():
    """``_make_graph_runtime`` shares the store's bookkeeper via ``_rust``."""
    bookkeeping = TensorStore().bookkeeping
    assert type(bookkeeping) is RustTensorBookkeeping
    assert hasattr(bookkeeping, "_rust")


def test_a_communicator_other_than_the_rust_one_is_refused():
    """The runtime sends on a share of the communicator's transport, which
    only the Rust communicator has."""
    with pytest.raises(ValueError, match="needs the Rust communicator"):
        _make_graph_runtime(**_kwargs())
    with pytest.raises(ValueError, match="built a object"):
        _make_graph_runtime(**_kwargs(communicator=object()))


def test_a_codec_other_than_msgpack_is_refused():
    with pytest.raises(ValueError, match="needs the msgpack codec"):
        _make_graph_runtime(**_kwargs(communicator=_rust_communicator(codec=object)))


def test_a_python_bookkeeper_is_refused():
    """The runtime takes a share of the bookkeeper, so a Python one cannot be
    handed over -- and a copy would let the two views of the refcounts drift
    apart silently."""
    with pytest.raises(ValueError, match="Rust TensorBookkeeping"):
        _make_graph_runtime(**_kwargs(
            communicator=_rust_communicator(), bookkeeping=PythonTensorBookkeeping(),
        ))
