"""Kumo Tabular encoder + verdict projector for TLP in M*."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from typing import Any, cast

import torch
from torch import Tensor, nn

from mstar.model.loader import load_weights_into
from mstar.model.tlp.components.tabular_data import reconstruct_table_tensors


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
    """Frozen/merged ``KumoTabular`` + ``TLPProjector`` loaded via ``mstar.model.loader``.

    Constructed without loading weights so callers follow M*'s standard
    ``meta`` -> ``materialize`` -> ``load_weights`` lifecycle.
    """

    def __init__(
        self,
        *,
        out_channels: int,
        num_views: int = 8,
        encoder_size: str = "large",
    ) -> None:
        super().__init__()
        import sdm.processing as sp
        from sdm import Recipe, Task
        from sdm.models.kumo.tabular import KumoTabular

        self._sp = sp
        self._Recipe = Recipe
        self._Task = Task
        self.num_views = num_views

        self.encoder = KumoTabular(
            task=Task.classification,
            size=encoder_size,
            pretrained=False,
            device="meta",
        )
        in_channels = cast(nn.Linear, self.encoder.models[Task.classification].icl_block.head[0]).in_features
        self.projector = TLPProjector(
            in_channels=in_channels,
            out_channels=out_channels,
            num_views=num_views,
        )

    @property
    def device(self) -> torch.device:
        return self.projector.view_embed.weight.device

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        """Load ``encoder.*`` and ``projector.*`` parameters and persistent buffers from ``tabular.safetensors``."""
        params = dict(self.named_parameters())
        extra_buffers = {k: v for k, v in self.state_dict().items() if k not in params}
        loaded_buffers: set[str] = set()

        def _param_stream() -> Iterable[tuple[str, Tensor]]:
            for key, tensor in weights:
                if not key.startswith(("encoder.", "projector.")):
                    continue
                if key in extra_buffers:
                    with torch.no_grad():
                        extra_buffers[key].copy_(tensor.to(extra_buffers[key].dtype))
                    loaded_buffers.add(key)
                    continue
                yield key, tensor

        loaded = load_weights_into(self, _param_stream(), strict=True)
        missing_buffers = sorted(extra_buffers.keys() - loaded_buffers)
        if missing_buffers:
            raise ValueError(f"{len(missing_buffers)} buffer(s) got no weight, e.g. {missing_buffers[:5]}")
        return loaded | loaded_buffers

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
        dev = self.device
        gen = torch.Generator(device=dev).manual_seed(seed)
        with _captured_inputs(self._verdict_layer) as captured:
            self.encoder(
                x_context.to(dev),
                y_context.to(dev),
                x_query.to(dev),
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

    @torch.inference_mode()
    def encode_tensors(
        self,
        x_ctx_num: Tensor,
        x_ctx_cat: Tensor,
        y_ctx_cat: Tensor,
        x_qry_num: Tensor,
        x_qry_cat: Tensor,
        schema: Mapping[str, Any],
        *,
        seed: int = 0,
    ) -> Tensor:
        """Reconstruct ``sdm.TableTensor``s on-device from plain tensors and project verdicts."""
        x_ctx, y_ctx, x_qry = reconstruct_table_tensors(
            x_ctx_num, x_ctx_cat, y_ctx_cat, x_qry_num, x_qry_cat, schema, device=self.device,
        )
        return self.encode(x_ctx, y_ctx, x_qry, seed=seed)
