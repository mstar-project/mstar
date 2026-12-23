"""What a model declares about linear attention: variant, backend, spec, step.

Kept free of the managers so declaring a step does not import FlashInfer. The
state lives in a ``RecurrentStatePool`` (as `kv/` is to `attn/`), and head
geometry is read off its blocks rather than declared here.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal

import torch

from mstar.engine.resources.spec import CombinedSplit, NodeResourceSpec
from mstar.engine.resources.step import ResourceStep

if TYPE_CHECKING:
    from mstar.engine.resources.base import Resource
    from mstar.engine.resources.recurrent.config import RecurrentStateConfig
    from mstar.engine.resources.sequence_shard import SeqShardSpec


def bf16_gdn_state_fits(head_k_dim: int, head_v_dim: int) -> bool:
    """Whether FlashInfer's bf16 GDN decode kernel takes a state of these head dims: K = V = 128 only."""
    return head_k_dim == head_v_dim == 128


def gdn_verify_refusal(state_dtype: torch.dtype, world_size: int) -> str | None:
    """Why a GDN Value can't take verify steps on a pool that stores its state in ``state_dtype``, on a node whose
    lockstep instance has ``world_size`` ranks, or None. Both follow from the deployment, so validation
    (`deployment_problems`) refuses them before a worker spawns, and the resource's bind (`GDNManager.bind_verify`)
    again for a caller that skips validation."""
    if state_dtype is not torch.float32:
        return (f"the pool stores the state in {state_dtype}, where the multi-token kernel (FlashInfer's "
                "gated_delta_rule_mtp) reads float32")
    if world_size > 1:
        return f"the node runs on {world_size} ranks, and no test covers the verify rerun on more than one"
    return None


class LinearAttnVariant(Enum):
    # gated delta rule: scalar decay per head. Qwen3.5, Qwen3-Next.
    GDN = "gdn"
    # Kimi delta attention: diagonal decay per K channel. Kimi Linear, GLM-5.3.
    KDA = "kda"
    # Mamba-2 / SSD: per-head scalar decay exp(dt * A), grouped B/C. Nemotron-H.
    MAMBA2 = "mamba2"


class LinearAttnBackend(Enum):
    # the platform's default, decided when the resource is built
    AUTO = "auto"
    # GDN: FlashInfer's CUTLASS kernels (NVIDIA)
    FLASHINFER = "flashinfer"
    # GDN: AITER's Triton and FlyDSL kernels (AMD)
    AITER = "aiter"
    TRITON = "triton"  # KDA: the fused kernels in kda_triton.py


@dataclass
class LinearAttnConfig:
    recurrent_state: str  # name of the recurrent state pool
    variant: LinearAttnVariant
    # Which kernel library runs a GDN layer; Mamba-2 runs mstar's own Triton
    # kernels under every backend.
    backend: LinearAttnBackend = LinearAttnBackend.AUTO

    # Defaults to head_k_dim ** -0.5 off the pool's geometry, as the kernels'
    # own default does.
    sm_scale: float | None = None

    # L2-normalise q and k for the delta rule: in the kernel where it can, by
    # `GDNManager.run` where it cannot (any unstaged chunked prefill). Qwen3.5 needs
    # it (the HF reference passes it) and skipping it diverges silently.
    qk_l2norm: bool = True

    # Mamba-2 only: clamp on dt after softplus, as HF's ``time_step_limit``
    # (Nemotron-H leaves it open: (0, inf)).
    time_step_limit: tuple[float, float] = (0.0, float("inf"))

    # GDN only: combined walks whose steps run decode rows on the decode kernel
    # and prompt rows on the prefill one (`GDNMixedWrapper`)
    splits: tuple[CombinedSplit, ...] = ()

    # The largest prefill capture bucket, in tokens, of a backend whose
    # captured prefill may be bounded (AITER's); larger buckets run eagerly.
    # A set bound holds for both of AITER's captured kernels. None takes each
    # kernel's default: for a bucket the chunked kernel serves, the longest
    # bucket a step of a mixed step's walks replays (`splits`, up to the step
    # budget) and never under 512, and 512 for one the sequential kernel
    # serves or where no split is captured
    # (`AiterGDNKernels.captured_prefill_bound`).
    # FlashInfer's chunked prefill captures as is and ignores this.
    max_captured_prefill_tokens: int | None = None


# How a split step's prompt rows reach the recurrence (`linear_attn.base`): "ulysses" trades tokens
# for heads, "state_passing" hands each rank's state on to the next. The spec picks, from the
# pool's head counts (`LinearAttnSpec.split_exchange`)
LinearSpExchange = Literal["ulysses", "state_passing"]


@dataclass
class LinearAttnSpec(NodeResourceSpec):
    config: LinearAttnConfig
    # the sequence shard over its nodes, if any (`derive`)
    shard_key: str | None = field(default=None, init=False, repr=False)

    def depends_on(self) -> set[str]:
        keys = {self.config.recurrent_state}
        if self.shard_key is not None:
            keys.add(self.shard_key)
        return keys

    def derive(self, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
        from mstar.engine.resources.sequence_shard import take_shard_edge

        return take_shard_edge(self, specs)

    def resolve_exchange(self, specs: Mapping[str, NodeResourceSpec]) -> str:
        """``none`` where the node's shard never splits, else ``ulysses``: the shard reads only
        whether this resource takes split steps, and which exchange they take needs the ranks
        (``split_exchange``)."""
        from mstar.engine.resources.sequence_shard import shard_exchange

        return "none" if shard_exchange(self, specs) == "none" else "ulysses"

    def splits_eagerly(self, specs: Mapping[str, NodeResourceSpec]) -> bool:
        # both exchanges plan their conv halo and hand-off per rank on the host
        return self.resolve_exchange(specs) != "none"

    def split_exchange(self, pool: "RecurrentStateConfig", tp: int, sp: int) -> LinearSpExchange:
        """How a split step's prompt rows reach the recurrence, from the head counts the model
        declared: ``ulysses`` where each TP rank's heads split ``sp`` ways (Mamba-2's B/C groups may
        also be fewer a TP rank than SP ranks: each SP rank's heads then read one group, repeated
        to it), ``state_passing`` where they don't. Alike on every rank."""
        uneven = any(
            (n // tp) % sp and not (what == "B/C groups" and sp % (n // tp) == 0)
            for what, n in _unsharded_heads(pool, self.config.variant).items()
        )
        return "state_passing" if uneven else "ulysses"

    def split_step_refusals(
        self, node: str, shard: "SeqShardSpec", tp: int, sp: int, specs: Mapping[str, "NodeResourceSpec"],
    ) -> list[str]:
        pool = specs[self.config.recurrent_state].config
        name = f"linear attention {self.resource_key!r}"
        if self.config.variant is LinearAttnVariant.KDA:
            # KDAManager sets no supports_split_steps, which the engine refuses at build; a spec can't
            # see the built class (`resource_class` is LinearAttnManager for every variant), so this
            # names the variant. Both change together if KDA gains split steps
            return [
                f"{name} is Kimi delta attention, which takes no split steps, so node {node!r} can't split them: "
                "run it on TP ranks alone, or store its KV by position (context_parallel) with its sequence "
                "shard's exchange at auto, so its steps run copied"
            ]
        refusals = []
        # A split step writes no prefix snapshots (`LinearAttnManager._plan_split`), so a pool that keeps them
        # where its KV cache opens over the node's ranks is refused here, before any worker starts, not at the
        # first keyed prompt long enough to split. Whether the model names its checkpoint isn't known here:
        # counted as named, as the cache opens for any model that does
        size, kv = tp * sp, specs.get(pool.kv_cache)
        snapshots = specs[self.config.recurrent_state].keeps_prefix_cache(size, checkpoint_named=True)
        if snapshots and kv is not None and kv.keeps_prefix_cache(size, checkpoint_named=True):
            refusals.append(
                f"{name}'s pool {self.config.recurrent_state!r} keeps prefix snapshots (prefix_slots) under KV "
                f"{pool.kv_cache!r}'s prefix cache (prefix_cache_tp), and node {node!r} splits its steps over {sp} "
                "SP ranks, which write none: set prefix_slots to 0, turn prefix_cache_tp off, or store its KV by "
                "position (context_parallel) with its sequence shard's exchange at auto, so its steps run copied"
            )
        is_aiter_gdn = False
        if self.config.variant is LinearAttnVariant.GDN:
            from mstar.engine.resources.linear_attn.base import resolve_linear_attn_backend

            # from the torch build, as every process answers (`restore_refusal` too)
            is_aiter_gdn = resolve_linear_attn_backend(self.config.backend) is LinearAttnBackend.AITER
        striped = shard.axis == 1 or shard.stripe_pool is not None
        if striped:
            how = "each row (axis 1)" if shard.axis == 1 else f"by KV {shard.stripe_pool!r}'s stored positions"
            refusals.append(
                f"{name} splits a step's rows into contiguous pieces, and node {node!r}'s shard splits {how}"
            )
        if is_aiter_gdn:
            # AITER's prefill raises on a non-contiguous initial_state when it updates it in place,
            # and has no chunked kernel to hand state on with
            refusals.append(
                f"{name} runs AITER's GDN kernels, which update the state pool in place only where it is "
                "contiguous (a Ulysses block of heads isn't) and have no chunked kernel to hand state on "
                f"with, so node {node!r} can't split its steps: run it on TP ranks alone, store its KV by "
                "position (context_parallel) with its sequence shard's exchange at auto, so its steps run "
                "copied, or run it on FlashInfer's GDN kernels (linear_attn.backend: flashinfer) where they "
                "exist"
            )
        elif (
            not striped
            and self.split_exchange(pool, tp, sp) == "state_passing" and sp >= 3
            and self.config.variant is not LinearAttnVariant.MAMBA2
        ):
            dk, dv = _unsharded_head_dims(pool)
            if dk != dv:
                refusals.append(
                    f"{name}'s heads don't split {sp} ways per TP rank, so it hands state on over {sp} SP ranks "
                    f"(state_passing), whose middle pieces' transition needs equal key and value head dims; "
                    f"they are {dk} and {dv}"
                )
        return refusals

    def combined_splits(self) -> tuple[CombinedSplit, ...]:
        return self.config.splits

    @property
    def writes_prefix_snapshots(self) -> bool:
        # GDN's wrapper, KDA's kernels and Mamba-2's scan write the state at page boundaries
        # into the pool's snapshot slots.
        return self.config.variant in (
            LinearAttnVariant.GDN,
            LinearAttnVariant.KDA,
            LinearAttnVariant.MAMBA2,
        )

    @property
    def restores_prefix(self) -> bool:
        # its state is the pool's
        return True

    def restore_refusal(self) -> str | None:
        if self.config.variant is not LinearAttnVariant.GDN:
            return None
        from mstar.engine.resources.linear_attn.gdn_kernels import snapshot_refusal

        return snapshot_refusal(self.config.backend)

    @property
    def resource_class(self) -> "type[Resource]":
        from mstar.engine.resources.linear_attn.base import LinearAttnManager

        return LinearAttnManager

    def apply_yaml_overrides(
        self,
        backend: str | LinearAttnBackend | None = None,
        max_captured_prefill_tokens: int | None = None,
    ):
        """Let the deployment pick the backend and how far prefill capture
        reaches; slot capacity is tuned on the pool."""
        if backend is not None:
            self.config.backend = LinearAttnBackend(backend)
        if max_captured_prefill_tokens is not None:
            if max_captured_prefill_tokens < 0:
                raise ValueError(
                    "max_captured_prefill_tokens must be >= 0, got "
                    f"{max_captured_prefill_tokens}"
                )
            self.config.max_captured_prefill_tokens = max_captured_prefill_tokens


def _unsharded_heads(pool: "RecurrentStateConfig", variant: LinearAttnVariant) -> dict[str, int]:
    """The pool's head counts as the model declared them, before any rank shards them."""
    if variant is LinearAttnVariant.MAMBA2:
        heads, head_dim, state_size = pool.blocks["ssm"]._unsharded_shape
        conv_dim = pool.blocks["conv"]._unsharded_shape[0]
        return {"heads": heads, "B/C groups": (conv_dim - heads * head_dim) // (2 * state_size)}
    v_heads, v_dim, k_dim = pool.blocks["state"]._unsharded_shape
    conv_dim = pool.blocks["conv"]._unsharded_shape[0]
    return {"key heads": (conv_dim - v_heads * v_dim) // (2 * k_dim), "value heads": v_heads}


def _unsharded_head_dims(pool: "RecurrentStateConfig") -> tuple[int, int]:
    _, v_dim, k_dim = pool.blocks["state"]._unsharded_shape
    return k_dim, v_dim


@dataclass(frozen=True)
class LinearAttnStep(ResourceStep):
    """One step's work for a linear-attention layer stack.

    Carries no state semantics: the segments give the rows and spans, and the
    pool's own step says what becomes of the slots. The walk is derived from
    the spans.

    ``speculative``: every row is a verify block of a speculating node, which
    first replays the accepted part of the row's last block (the pool's
    speculative blocks); the span is the block's length, the same for every row.
    """

    speculative: bool = False
