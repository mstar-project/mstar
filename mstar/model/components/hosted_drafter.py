"""What a target that hosts a drafter (Qwen3's DSpark, EAGLE-3 and draft model) calls on it: the declaration,
built from config alone, and the module it builds on a worker."""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import torch

from mstar.engine.precision import NodePrecision
from mstar.engine.resources.draft.drafter import Drafter, DrafterDecl, PrefillInputs

if TYPE_CHECKING:
    from torch import nn

    from mstar.engine.resources.step import ResourceStep


class PromptInput(NamedTuple):
    """A ``[tokens]`` input a hosted drafter's prompt step reads beside the ids, under its name in
    `PrefillInputs.tensors`. ``build`` maps a whole prompt's ``[tokens]`` ids to it before the step cuts the
    prompt, so a chunk or a cached prefix cuts it with the ids, and a chunk's last row can read what follows
    the chunk. The scaffold builds, cuts, packs and captures it by name (`SampledTokenDecoder`)."""
    build: Callable[[torch.Tensor], torch.Tensor]
    dtype: torch.dtype = torch.long


class HostedDrafter(Drafter, Protocol):
    # its declaration, which the scaffold reads (`needs`, `prompt_inputs`)
    decl: HostedDrafterDecl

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

    def prompt_inputs(self) -> Mapping[str, PromptInput]:
        """The per-token inputs its prompt step reads beside the ids, by name; none by default."""
        return {}

    @abstractmethod
    def build(
        self, *, device, comm_group=None, precision: NodePrecision = NodePrecision(None),
        target: nn.Module | None = None,
    ) -> HostedDrafter:
        """The drafter on ``device``, allocated in the hosting node's ``precision``."""
        ...


def checkpoint_weights_dir(checkpoint: str, checkpoint_dir: str | None, cache_dir: str | None) -> Path:
    """The directory a hosted drafter's ``build`` loads ``checkpoint``'s weights from: ``checkpoint_dir``, the
    local directory the model read its config in (`DrafterDecl.checkpoint_dir`), with its weights in it. A hub
    id's are fetched at the commit its config was read at (the snapshot directory's name), so the weights and the
    prefix-cache root read one snapshot even if the hub's branch moved since."""
    from mstar.utils.hf_snapshot import resolve_snapshot_dir

    directory = Path(checkpoint_dir or checkpoint)
    if Path(checkpoint).is_dir():
        return directory
    return resolve_snapshot_dir(
        checkpoint, cache_dir=cache_dir, allow_patterns=["*.json", "*.safetensors"],
        revision=directory.name if checkpoint_dir else None,
    )
