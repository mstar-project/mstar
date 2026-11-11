"""What a target that hosts a drafter (Qwen3's DSpark, EAGLE-3 and draft model) calls on it: the declaration,
built from config alone, and the module it builds on a worker."""
from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Protocol

from mstar.engine.precision import NodePrecision
from mstar.engine.resources.draft.drafter import Drafter, DrafterDecl, PrefillInputs

if TYPE_CHECKING:
    import torch
    from torch import nn

    from mstar.engine.resources.step import ResourceStep


class HostedDrafter(Drafter, Protocol):
    @abstractmethod
    def prefill(self, inputs: PrefillInputs) -> torch.Tensor | None:
        """Its state over a prompt step's rows, after the target's forward wrote what it reads. Returns
        each prompt's first carry, ``[rows, width]``, for a drafter that declares one, which the node stores
        (`ARNodeSubmodule.store_draft_carry`); None otherwise. A hosted drafter runs its own stack over the
        prompt, so it has to say what it keeps."""
        ...


class HostedDrafterDecl(DrafterDecl, Protocol):
    num_draft_tokens: int

    @abstractmethod
    def prefill_steps(self) -> dict[str, ResourceStep]:
        """Its resources' steps on a prompt step (`VerifyNode.prefill_steps`)."""
        ...

    @abstractmethod
    def verify_steps(self) -> dict[str, ResourceStep]:
        """Its resources' steps on a verify step (`VerifyNode.verify_steps`)."""
        ...

    @abstractmethod
    def build(
        self, *, device, comm_group=None, precision: NodePrecision = NodePrecision(None),
        target: nn.Module | None = None,
    ) -> HostedDrafter:
        """The drafter on ``device``, allocated in the hosting node's ``precision``."""
        ...
