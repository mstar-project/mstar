"""Kumo Tabular encoder + verdict projector for TLP in M*."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import cast

import torch
from safetensors import safe_open
from torch import Tensor, nn


@contextmanager
def _captured_inputs(layer: nn.Module):
    captured: list[Tensor] = []
    hook = layer.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        yield captured
    finally:
        hook.remove()


class TLPProjector(nn.Module):
    """Exact match to ``sdm.models.kumo.tlp.model._Projector``."""

    def __init__(self, in_channels: int, out_channels: int, num_views: int = 8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_views = num_views
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 4 * in_channels),
            nn.GELU(),
            nn.Linear(4 * in_channels, out_channels),
            nn.GELU(),
            nn.Linear(out_channels, out_channels),
        )
        self.view_embed = nn.Embedding(num_views, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x) + self.view_embed.weight


class TLPTabularEncoder(nn.Module):
    """Frozen/merged ``KumoTabular`` + ``TLPProjector`` loaded from ``tabular.safetensors``."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        out_channels: int,
        num_views: int = 8,
        encoder_size: str = "large",
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        import sdm.processing as sp
        from sdm import Recipe, Task
        from sdm.models.kumo.tabular import KumoTabular

        self._sp = sp
        self._Recipe = Recipe
        self._Task = Task
        self.device = torch.device(device)
        self.num_views = num_views

        self.encoder = KumoTabular(
            task=Task.classification,
            size=encoder_size,
            pretrained=False,
            device="meta",
        )
        in_channels = cast(nn.Linear, self.encoder.models[Task.classification].icl_block.head[0]).in_features
        with torch.device("meta"):
            self.projector = TLPProjector(
                in_channels=in_channels,
                out_channels=out_channels,
                num_views=num_views,
            )

        tab_path = Path(model_dir) / "tabular.safetensors"
        state: dict[str, Tensor] = {}
        with safe_open(str(tab_path), framework="pt", device=str(self.device)) as f:
            for k in f.keys():
                if k.startswith(("encoder.", "projector.")):
                    state[k] = f.get_tensor(k)
        missing, unexpected = self.load_state_dict(state, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Mismatched tabular.safetensors (missing={missing[:5]}, unexpected={unexpected[:5]})"
            )
        self.requires_grad_(False).eval()

    @property
    def _verdict_layer(self) -> nn.Linear:
        return cast(nn.Linear, self.encoder.models[self._Task.classification].icl_block.head[0])

    def _encoder_recipe(self):
        recipe = self.encoder.default_recipe().remove_from_features(self._sp.FlipSign)
        return self._Recipe(features=recipe.features, output=recipe.output)

    @torch.inference_mode()
    def encode(
        self,
        x_context,
        y_context,
        x_query,
        *,
        seed: int = 0,
    ) -> Tensor:
        """Run KumoTabular over ``(x_context, y_context, x_query)`` and project verdicts.

        Returns ``[R_query, num_views, out_channels]``.
        """
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with _captured_inputs(self._verdict_layer) as captured:
            self.encoder(
                x_context.to(self.device),
                y_context.to(self.device),
                x_query.to(self.device),
                recipe=self._encoder_recipe(),
                num_estimators=self.num_views,
                estimator_batch_size=None,
                generator=gen,
            )
        hidden = (
            torch.cat(captured)
            .view(self.num_views, -1, self.projector.in_channels)
            .transpose(0, 1)
        )
        return self.projector(hidden)
