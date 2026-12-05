import torch

from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.kv.manager import KVManager


class AttentionCallable:
    """A convenience wrapper around kv and attn that wraps the KV write and
    attention call in one pure-tensor function, with helper methods for
    setting layer and label information. ``write(k, v)`` writes the K/V alone.

    On a node whose steps split over its SP ranks, the call goes through the
    attention resource's exchange (`AttentionManager.exchange`), which hands the
    write and the attention the tokens and heads its pool's storage needs. One
    instance can drive a whole stack, so the label is one cursor for it; a
    model that varies its label per layer threads it explicitly instead. A
    drafter's KV layer set is the exception to sharing one: the engine counts
    its layers by their callables, so each layer of the set holds its own.

    A cacheless (ragged) attention needs no callable: call the resource's
    ``run(q, k, v, label=...)`` with the span's label bound.
    """

    def __init__(
        self, kv: KVManager, attn: AttentionManager | None=None, layer_set: str | None = None,
    ):
        self.kv = kv
        # Can be changed at runtime, e.g., for a model that switches
        self.attn = attn
        # A stack that joined the pool as a layer set (a drafter's) addresses its own layers
        # 0..n-1: the pool's layers from where the set sits (`KVManager.layer_set`).
        self.layer_set = layer_set
        self._layer_offset = 0 if layer_set is None else kv.layer_set(layer_set).first

    @torch.compiler.disable
    def bind_step(self, label: str, attn: AttentionManager | None = None) -> None:
        if attn is not None:
            self.attn = attn
        assert self.attn is not None, (
            "no attention resource: pass `attn` here or at construction"
        )
        self.attn.set_default_label(label)
        self.kv.set_default_label(label)

    @property
    def label(self) -> str:
        """This step's label. Read through to the resource, not stored here, so
        one instance can drive a whole stack of per-layer callables — and so a
        layer that no longer takes a label as an argument can still reach it
        (the position resource carries no cursor, so `apply_qk` is passed this).
        """
        return self.kv.default_label

    @torch.compiler.disable
    def set_layer_idx(self, layer_idx: int) -> None:
        """``layer_idx`` among this stack's layers: its layer set's, if it joined one."""
        layer_idx += self._layer_offset
        self.attn.set_default_layer_idx(layer_idx)
        self.kv.set_default_layer_idx(layer_idx)

    @torch.compiler.disable
    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self._exchanged(q, k, v)

    @torch.compiler.disable
    def write(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write this step's K/V without attending (a second K over the same tokens, say), on SP
        ranks through the exchange, so it lands on the heads this rank stores. A no-op where the
        attention writes K/V inside its own run (``requires_kv_write`` False)."""
        self._exchanged(None, k, v)

    @torch.compiler.disable
    def write_alone(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write K/V that no attention run follows (a drafter's context, `norm_rope_write`): `write`, except
        that a backend that writes K/V only inside its own run is refused, since nothing would write them, and
        with no attention resource bound they go straight to the pool, as there is no exchange to go through."""
        self._refuse_unwritten()
        if self.attn is None:
            self.kv.write_kv(k, v)
            return
        self._exchanged(None, k, v)

    @torch.compiler.disable
    def norm_rope_write(
        self, k: torch.Tensor, v: torch.Tensor, k_norm: torch.nn.Module, pos_ids: torch.Tensor, rope_theta: float,
    ) -> None:
        """`norm_rope_attend`'s write without the attention, for K/V no run follows: k's per-head RMSNorm and
        plain RoPE and the KV write in one launch, or, through the attention's exchange, k normed and rotated in
        place and written by `write_alone`. Both paths refuse what `write_alone` refuses."""
        self._refuse_unwritten()
        no_q = k.new_empty(k.shape[0], 0, k.shape[2])
        if not self._norm_rope_kv(no_q, k, v, k_norm, k_norm, pos_ids, rope_theta):
            self.write_alone(k, v)

    def _refuse_unwritten(self) -> None:
        if self.attn is not None and not self.attn.requires_kv_write:
            raise ValueError(
                f"{type(self.attn).__name__} writes K/V only inside its own attention run, so K/V written without "
                "attending (a drafter's context) would never reach the pool; run the layer on a paged backend"
            )

    def _exchanges(self) -> bool:
        # a stand-in attention (Cosmos3's warmup's, the tests' fakes) is no AttentionManager; a node
        # that never splits keeps the direct call
        return isinstance(self.attn, AttentionManager) and self.attn.step_exchanges()

    def _exchanged(self, q: torch.Tensor | None, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        if self._exchanges():
            return self.attn.exchange(self._attend, q, k, v)
        return self._attend(q, k, v)

    def _attend(
        self, q: torch.Tensor | None, k: torch.Tensor, v: torch.Tensor, tokens: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        # q None: the write alone. `tokens`: which of the step's tokens k and v are, named only by
        # the ring's exchange (`sequence_shard.ring`), so a stand-in KV needn't take it
        if self.attn.requires_kv_write:
            if tokens is None:
                self.kv.write_kv(k, v)
            else:
                self.kv.write_kv(k, v, tokens=tokens)
        if q is None:
            return None
        return self.attn.run(q, kv_cache_layer=self.kv.layer_view(), k=k, v=v)

    @torch.compiler.disable
    def norm_rope_attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_norm: torch.nn.Module, k_norm: torch.nn.Module,
        pos_ids: torch.Tensor, rope_theta: float,
    ) -> torch.Tensor:
        """Per-head q/k RMSNorm (``q_norm``, ``k_norm``), plain RoPE at
        ``pos_ids`` and ``rope_theta``, and attention, on CUDA (a layer off it
        rotates through its position resource instead). For a backend that
        reads K/V from the paged cache, the step's KV write rides in the
        norm/RoPE kernel (``qk_norm_rope_kv_write``) rather than a launch of its
        own; a step that attends the fresh K/V (``reads_step_kv``) gets them
        normed and rotated. Where ``__call__`` goes through the attention's exchange (a split
        step, or a node that splits over KV stored by head), so do the write and the attention (the
        unfused branch); a copied decode step over KV stored by position keeps the fused write."""
        # the fused kernel leaves k as it was, so a step that attends its k and v needs them normed and rotated
        rotated = self.attn.reads_step_kv()
        if not self._norm_rope_kv(q, k, v, q_norm, k_norm, pos_ids, rope_theta, needs_rotated_kv=rotated):
            return self(q, k, v)
        return self.attn.run(q, kv_cache_layer=self.kv.layer_view())

    @torch.compiler.disable
    def _norm_rope_kv(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_norm: torch.nn.Module, k_norm: torch.nn.Module,
        pos_ids: torch.Tensor, rope_theta: float, *, needs_rotated_kv: bool = False,
    ) -> bool:
        """The norm and RoPE `norm_rope_attend` and `norm_rope_write` share: True when the step's K/V were written
        into the pool in the same launch (``qk_norm_rope_kv_write``), False when q and k were normed and rotated
        in place instead, for the caller to write (and attend). In place where the attention's exchange runs,
        which writes the tokens and heads this rank stores, or where the caller reads the normed and rotated K/V
        (``needs_rotated_kv``). A ``q`` of no heads norms and rotates k alone."""
        from mstar.utils.attention import qk_norm_rope_inplace, qk_norm_rope_kv_write

        eps = _norm_eps(q_norm, k_norm)
        if needs_rotated_kv or self._exchanges():
            qk_norm_rope_inplace(q, k, q_norm.weight, k_norm.weight, pos_ids, *eps, rope_theta)
            return False
        layer, page_idx, slot_idx, n = self.kv.write_target()
        qk_norm_rope_kv_write(
            q, k, v, q_norm.weight, k_norm.weight, pos_ids, layer, page_idx, slot_idx, min(n, k.shape[0]),
            *eps, rope_theta,
        )
        return True


def _norm_eps(q_norm: torch.nn.Module, k_norm: torch.nn.Module) -> tuple[float, float]:
    """The q and k norms' epsilons. The fused kernels scale by ``weight``, so a
    Gemma-style norm (scale ``1 + weight``) is refused rather than mis-scaled."""
    if getattr(q_norm, "gemma_mode", False) or getattr(k_norm, "gemma_mode", False):
        raise ValueError("the fused q/k norm kernels scale by weight; a gemma_mode RMSNorm needs its own path")
    return float(q_norm.variance_epsilon), float(k_norm.variance_epsilon)
