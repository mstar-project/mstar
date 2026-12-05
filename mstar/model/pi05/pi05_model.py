"""Pi05Model: Physical Intelligence's Pi0.5 vision-language-action model.

Pi0.5 is a robotics VLA model. It takes camera images, a text task prompt,
and a robot proprioceptive state vector as inputs, and produces a 50-step
robot action trajectory through flow-matching denoising.

Architecture (3 nodes):
    vit_encoder    (enc_dec) - SigLIP So400m/14 + linear connector
    LLM            (ar)      - PaliGemma prefix expert: writes the KV cache.
    action_expert  (ar)      - reads that KV cache and runs the 10-step
                               flow-matching loop in one step, with adaRMS
                               timestep conditioning, and emits the actions.

One graph walk, so the action step follows the prefix on the worker with no
round trip through the conductor. The two experts share KV-cache dimensions and
one KV cache, so both nodes have to be in one node group.
"""

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from mstar.communication.tensors import NameToTensorList
from mstar.engine.precision import NodePrecision
from mstar.engine.state import Array, Attend, Bidirectional, KVEntry, Layout, Positions, Read, Rope, Span
from mstar.graph.base import (
    GraphEdge,
    GraphNode,
    GraphSection,
    Sequential,
    TensorPointerInfo,
)
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import (
    KVLabel,
    Model,
    ProcessPromptOutput,
    ReloadTarget,
    RobotIO,
    TensorAndMetadata,
    WalkStep,
)
from mstar.model.loader import LLAMA_STACKED_PARAMS, load_hf_weights
from mstar.model.media_limits import read_image
from mstar.model.pi05.components.action_expert import Pi05ActionExpert, Pi05TimeMLP
from mstar.model.pi05.components.flow_matching import discretize_state
from mstar.model.pi05.components.normalization import Pi05NormStats, load_norm_stats
from mstar.model.pi05.components.paligemma import Pi05PaliGemmaExpert
from mstar.model.pi05.components.siglip import Pi05SiglipEncoder
from mstar.model.pi05.components.tokenization import Pi05Tokenizer, pi05_prompt
from mstar.model.pi05.config import (
    CHUNK_WALK,
    LLM_ATTN,
    LLM_KV,
    LLM_NODES,
    Pi05Config,
    load_pi05_config,
)
from mstar.model.pi05.submodules import Pi05ActionSubmodule, Pi05LLMSubmodule, Pi05ViTEncoderSubmodule
from mstar.model.submodule_base import NodeSubmodule

if TYPE_CHECKING:
    from mstar.model.loader.reload import CheckpointSnapshot

logger = logging.getLogger(__name__)


# Lerobot key prefixes from the lerobot/pi05_base safetensors layout.
_PALIGEMMA_PREFIX = "paligemma_with_expert.paligemma.model."
_GEMMA_EXPERT_PREFIX = "paligemma_with_expert.gemma_expert.model."
_PALIGEMMA_LM_HEAD = "paligemma_with_expert.paligemma.lm_head.weight"
_GEMMA_EXPERT_LM_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"
# Checkpoints saved from a lerobot PI05Policy (lerobot/pi05_droid) put every key
# under "model." and also store PaliGemma's input embedding, which is tied to
# the lm_head above.
_POLICY_KEY_PREFIX = "model."
_PALIGEMMA_EMBED_TOKENS = _PALIGEMMA_PREFIX + "language_model.embed_tokens.weight"


def _strip_policy_prefix(flat: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Key a policy-saved checkpoint like lerobot/pi05_base, which has no prefix.

    The embedding copy is dropped because ``_lerobot_remap`` already loads
    ``embed_tokens`` from the lm_head, and the two are the same tensor.
    """
    if not flat or not all(k.startswith(_POLICY_KEY_PREFIX) for k in flat):
        return flat
    out = {k.removeprefix(_POLICY_KEY_PREFIX): v for k, v in flat.items()}
    if _PALIGEMMA_LM_HEAD in out:
        out.pop(_PALIGEMMA_EMBED_TOKENS, None)
    return out


class _Pi05LLMWeightContainer(nn.Module):
    """Flat wrapper holding the LLM-side components for the new loader.

    The loader walks ``named_parameters()`` to build its dispatch table,
    so this wrapper exposes the LLM components as direct attributes whose
    paths line up 1:1 with the names produced by :meth:`Pi05Model._lerobot_remap`.
    """

    def __init__(
        self,
        embed_tokens: nn.Embedding,
        paligemma,
        action_expert,
        action_in_proj: nn.Linear,
        action_out_proj: nn.Linear,
        time_mlp,
    ):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.paligemma = paligemma
        self.action_expert = action_expert
        self.action_in_proj = action_in_proj
        self.action_out_proj = action_out_proj
        self.time_mlp = time_mlp


def _reset_non_persistent_buffers(module: nn.Module, device) -> None:
    """Re-initialize non-persistent buffers like ``position_ids`` after a
    ``meta + to_empty`` materialization.

    Modules constructed on the meta device skip ``post_init``, and
    ``to_empty`` only allocates uninitialized storage for parameters and
    buffers. Non-persistent buffers (registered with ``persistent=False``)
    are not in the state_dict, so ``load_state_dict`` will not restore them
    either — leaving them as garbage. The most common offender is HuggingFace
    SigLIP's ``position_ids`` buffer (``register_buffer("position_ids",
    arange(num_positions), persistent=False)``), which feeds the position
    embedding lookup. If left as garbage int64 it produces wildly incorrect
    image embeddings (off by the full norm of the position table).

    This walks the module tree and resets any sub-module that has a
    ``position_ids`` buffer to the canonical ``arange(num_positions)``.
    """
    with torch.no_grad():
        for sub in module.modules():
            pos = getattr(sub, "position_ids", None)
            if isinstance(pos, torch.Tensor):
                shape = pos.shape
                num_positions = shape[-1]
                pos.copy_(
                    torch.arange(
                        num_positions, device=pos.device, dtype=pos.dtype
                    ).expand(shape)
                )


def _flat(value):
    """Leaves of a nested list/tuple."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flat(item)
    else:
        yield value


class Pi05Model(Model):
    """Pi0.5 vision-language-action model implementation."""

    PREPROCESS_ONLY_KWARGS = ("robot_state",)
    # load_image and process_prompt share only the fast tokenizer, called without padding or truncation
    PREPROCESS_PARALLEL = True
    # load_image is a PNG decode per camera, and only that
    PREPROCESS_PARALLEL_IMAGES = True

    CHUNK_WALK = CHUNK_WALK
    _checkpoint: "CheckpointSnapshot | str | None" = None

    def __init__(
        self,
        model_path_hf: str,
        cache_dir: str | None = None,
        skip_weight_loading: bool = False,
        **kwargs,
    ):
        self.model_path_hf = model_path_hf
        self.cache_dir = cache_dir
        self.skip_weight_loading = skip_weight_loading
        # Yaml-driven Pi05Config overrides forwarded by the entrypoint
        # (e.g. {"action_horizon": 15} for the DROID benchmark variant).
        # Applied inside _load_config() *before* weights or CUDA graphs
        # are materialized so weight shapes and graph captures use
        # consistent values.
        self._yaml_config_overrides: dict = dict(kwargs)

        self.config: Pi05Config = self._load_config()
        self.norm_stats: Pi05NormStats | None = load_norm_stats(self.config.norm_stats)
        self.tokenizer: Pi05Tokenizer | None = self._load_tokenizer()

        self._repo_dir: Path | None = None
        self._lerobot_flat: dict[str, torch.Tensor] | None = None
        self._checkpoint: CheckpointSnapshot | str | None = None
        self._submodule_cache: dict[str, NodeSubmodule | None] = {}

        # Components, materialized lazily by get_submodule().
        self.embed_tokens: nn.Embedding | None = None
        self.paligemma: Pi05PaliGemmaExpert | None = None
        self.action_expert: Pi05ActionExpert | None = None
        self.action_in_proj: nn.Linear | None = None
        self.action_out_proj: nn.Linear | None = None
        self.time_mlp: Pi05TimeMLP | None = None
        self.siglip: Pi05SiglipEncoder | None = None

    # ------------------------------------------------------------------
    # Config + tokenizer
    # ------------------------------------------------------------------

    def _load_config(self) -> Pi05Config:
        if self.skip_weight_loading:
            cfg = Pi05Config()
        else:
            # The checkpoint's config.json sets the action horizon (chunk_size), so a
            # deployment that cannot read it must not fall back to the default 50 steps,
            # unless config.json is genuinely absent (config-less RLinf checkpoints) and
            # action_horizon is pinned explicitly in the deployment YAML overrides.
            local_dir = Path(self.model_path_hf)
            if local_dir.is_dir():
                config_file = local_dir / "config.json"
                if config_file.is_file():
                    try:
                        with open(config_file) as f:
                            cfg = load_pi05_config(json.load(f))
                    except Exception as exc:
                        raise RuntimeError(
                            f"could not read the config.json of {self.model_path_hf}: {exc}"
                        ) from exc
                elif "action_horizon" in self._yaml_config_overrides:
                    cfg = Pi05Config()
                else:
                    raise RuntimeError(
                        f"could not read the config.json of {self.model_path_hf}: "
                        "missing config.json and action_horizon is not set"
                    )
            else:
                from huggingface_hub import hf_hub_download, snapshot_download
                from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

                try:
                    config_path = hf_hub_download(
                        repo_id=self.model_path_hf,
                        filename="config.json",
                        cache_dir=self.cache_dir,
                    )
                    with open(config_path) as f:
                        cfg = load_pi05_config(json.load(f))
                except LocalEntryNotFoundError as exc:
                    if "action_horizon" not in self._yaml_config_overrides:
                        raise RuntimeError(
                            f"could not read the config.json of {self.model_path_hf}: {exc}"
                        ) from exc
                    try:
                        snap = snapshot_download(
                            repo_id=self.model_path_hf,
                            cache_dir=self.cache_dir,
                            local_files_only=True,
                        )
                    except Exception:
                        raise RuntimeError(
                            f"could not read the config.json of {self.model_path_hf}: {exc}"
                        ) from exc
                    config_file = Path(snap) / "config.json"
                    if config_file.is_file():
                        try:
                            with open(config_file) as f:
                                cfg = load_pi05_config(json.load(f))
                        except Exception as cfg_exc:
                            raise RuntimeError(
                                f"could not read the config.json of {self.model_path_hf}: {cfg_exc}"
                            ) from cfg_exc
                    else:
                        cfg = Pi05Config()
                except EntryNotFoundError as exc:
                    if "action_horizon" in self._yaml_config_overrides:
                        cfg = Pi05Config()
                    else:
                        raise RuntimeError(
                            f"could not read the config.json of {self.model_path_hf}: {exc}"
                        ) from exc
                except Exception as exc:
                    raise RuntimeError(
                        f"could not read the config.json of {self.model_path_hf}: {exc}"
                    ) from exc

        # Overlay yaml-driven overrides (e.g. action_horizon for DROID).
        # Applied last so they win over both HF config.json and Pi05Config
        # defaults. Unknown keys are warned and ignored — common typo trap.
        if self._yaml_config_overrides:
            # Snapshot the values that yaml is about to touch, so the log
            # below shows a clean before→after diff for the parameters
            # that actually changed (and only those).
            keys_to_log = list(self._yaml_config_overrides.keys()) + [
                # Always show num_flow_steps so users can confirm it's NOT
                # being aliased with action_horizon (they're independent —
                # num_flow_steps is the denoising-loop iteration count).
                "num_flow_steps",
                "action_horizon",
                "action_dim",
            ]
            keys_to_log = list(dict.fromkeys(keys_to_log))  # dedupe, preserve order
            before = {k: getattr(cfg, k, "<missing>") for k in keys_to_log}

            valid = {f.name for f in Pi05Config.__dataclass_fields__.values()}
            for k, v in self._yaml_config_overrides.items():
                if k in valid:
                    setattr(cfg, k, v)
                else:
                    logger.warning(
                        "Pi05Model: yaml model_kwargs key %r is not a Pi05Config "
                        "field; ignored. Valid fields: %s", k, sorted(valid),
                    )

            after = {k: getattr(cfg, k, "<missing>") for k in keys_to_log}
            logger.info(
                "Pi05Model._load_config: applied yaml model_kwargs overrides. "
                "Before=%s -> After=%s (num_flow_steps is the denoising-loop "
                "iteration count, NOT the trajectory length; it is unaffected "
                "by action_horizon override)",
                before, after,
            )
        else:
            logger.info(
                "Pi05Model._load_config: no yaml overrides; "
                "action_horizon=%d, action_dim=%d, num_flow_steps=%d",
                cfg.action_horizon, cfg.action_dim, cfg.num_flow_steps,
            )
        return cfg

    def _load_tokenizer(self) -> Pi05Tokenizer | None:
        if self.skip_weight_loading:
            return None
        from transformers import AutoTokenizer

        # Pi0.5 production code (lerobot's processor_pi05.py) uses the
        # PaliGemma tokenizer at "google/paligemma-3b-pt-224". The
        # lerobot/pi05_base repo itself does NOT ship tokenizer files, so
        # AutoTokenizer.from_pretrained(self.model_path_hf) returns 404 on
        # tokenizer.json/tokenizer.model. We try the model repo first (in
        # case a future release adds them) and fall back to the canonical
        # PaliGemma repo. ``use_fast=True`` is required so we don't need
        # the slow sentencepiece+protobuf path.
        errors = []
        for repo in (self.model_path_hf, "google/paligemma-3b-pt-224"):
            try:
                hf_tok = AutoTokenizer.from_pretrained(
                    repo, cache_dir=self.cache_dir, use_fast=True
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{repo}: {exc}")
                continue
            if repo != self.model_path_hf:
                logger.info(
                    "Pi0.5 tokenizer loaded from fallback repo %s "
                    "(model repo %s has no tokenizer files)",
                    repo,
                    self.model_path_hf,
                )
            return Pi05Tokenizer(hf_tok, self.config)
        # Without a tokenizer every request would fail at ingest, so refuse to start.
        # google/paligemma-3b-pt-224 is gated: the HF token needs its license accepted.
        raise ValueError("Pi0.5 found no tokenizer:\n" + "\n".join(errors))

    def _ensure_repo(self) -> Path:
        if self._repo_dir is not None:
            return self._repo_dir
        local_dir = Path(self.model_path_hf)
        if local_dir.is_dir():
            self._repo_dir = local_dir
            return self._repo_dir
        from huggingface_hub import snapshot_download

        local = snapshot_download(
            repo_id=self.model_path_hf, cache_dir=self.cache_dir
        )
        self._repo_dir = Path(local)
        return self._repo_dir

    def _ensure_lerobot_flat(self) -> dict[str, torch.Tensor]:
        """Lazily load ``model.safetensors`` from the lerobot snapshot.

        lerobot's Pi0.5 checkpoints (pi05_base, pi05_droid) ship as a single
        14-17 GB safetensors blob (not a sharded HF index), so we load it once
        into CPU memory and cache it. Both ``get_submodule`` calls
        (vit_encoder + LLM) consume the same dict.
        """
        if self._lerobot_flat is not None:
            return self._lerobot_flat
        from safetensors.torch import load_file

        repo_dir = self._ensure_repo()
        safetensors_path = repo_dir / "model.safetensors"
        if not safetensors_path.exists():
            raise FileNotFoundError(
                f"Pi0.5 checkpoint missing: {safetensors_path}. Expected a single "
                "safetensors blob in the lerobot/pi05_base snapshot."
            )
        logger.info("Loading Pi0.5 weights from %s", safetensors_path)
        self._lerobot_flat = _strip_policy_prefix(load_file(str(safetensors_path), device="cpu"))
        return self._lerobot_flat

    def _lerobot_remap(self, name: str) -> str | None:
        """Translate one lerobot Pi0.5 key into the matching mstar
        parameter path under the LLM weight container, or ``None`` to drop.

        The LLM container layout (see :class:`_Pi05LLMWeightContainer`)
        is::

            embed_tokens.weight
            paligemma.<gemma transformer keys>
            action_expert.<gemma transformer keys>
            action_in_proj.{weight,bias}
            action_out_proj.{weight,bias}
            time_mlp.linear_{in,out}.{weight,bias}

        Siglip / connector keys live on a different module
        (``vit_encoder``), so they are dropped here and picked up by
        :meth:`_extract_siglip_state_dict`.
        """
        # Top-level wrappers (already match in name).
        if name.startswith("action_in_proj.") or name.startswith("action_out_proj."):
            return name
        if name.startswith("time_mlp_in."):
            return "time_mlp.linear_in." + name.removeprefix("time_mlp_in.")
        if name.startswith("time_mlp_out."):
            return "time_mlp.linear_out." + name.removeprefix("time_mlp_out.")

        # PaliGemma uses tied embeddings; lm_head.weight IS the input
        # embedding matrix, which we hold separately as embed_tokens.
        if name == _PALIGEMMA_LM_HEAD:
            return "embed_tokens.weight"
        if name.startswith(_PALIGEMMA_PREFIX):
            inner = name.removeprefix(_PALIGEMMA_PREFIX)
            if inner.startswith("language_model."):
                return "paligemma." + inner.removeprefix("language_model.")
            # vision_tower / multi_modal_projector belong to the SigLIP
            # submodule; drop here and let _extract_siglip_state_dict
            # route them.
            return None

        # The gemma_expert lm_head exists in the checkpoint because
        # GemmaForCausalLM owns it, but Pi0.5 inference never decodes
        # tokens through it.
        if name == _GEMMA_EXPERT_LM_HEAD:
            return None
        if name.startswith(_GEMMA_EXPERT_PREFIX):
            return "action_expert." + name.removeprefix(_GEMMA_EXPERT_PREFIX)

        return None

    @staticmethod
    def _siglip_tower_prefix(encoder: nn.Module) -> str:
        """Where ``encoder`` keeps SigLIP's embeddings/encoder/post_layernorm:
        ``vision_model.vision_model.`` where SiglipVisionModel wraps a
        SiglipVisionTransformer (transformers 4.x), ``vision_model.`` where it
        holds them itself (5.20)."""
        suffix = "embeddings.patch_embedding.weight"
        for name, _ in encoder.named_parameters():
            if name.endswith(suffix):
                return name.removesuffix(suffix)
        raise ValueError("no SigLIP patch embedding in the vision encoder")

    @staticmethod
    def _normalize_lerobot_specs(
        specs: dict[str, tuple[tuple[int, ...], str]],
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        """Normalize ``PI05Policy`` checkpoint specs (``model.`` prefix +
        duplicate tied ``embed_tokens.weight``) to match bare ``pi05_base`` /
        ``RLinf`` specs."""
        if not specs or not all(k.startswith(_POLICY_KEY_PREFIX) for k in specs):
            return specs
        out = {k.removeprefix(_POLICY_KEY_PREFIX): v for k, v in specs.items()}
        if _PALIGEMMA_LM_HEAD in out:
            out.pop(_PALIGEMMA_EMBED_TOKENS, None)
        return out

    @staticmethod
    def _siglip_remap(key: str, tower_prefix: str) -> str | None:
        if not key.startswith(_PALIGEMMA_PREFIX):
            return None
        inner = key.removeprefix(_PALIGEMMA_PREFIX)
        if inner.startswith("vision_tower.vision_model."):
            return tower_prefix + inner.removeprefix("vision_tower.vision_model.")
        if inner.startswith("multi_modal_projector.linear."):
            return "connector." + inner.removeprefix("multi_modal_projector.linear.")
        return None

    @staticmethod
    def _extract_siglip_state_dict(
        flat: dict[str, torch.Tensor], tower_prefix: str,
    ) -> dict[str, torch.Tensor]:
        """Bucket the SigLIP-relevant subset of the lerobot flat dict
        into a ``Pi05SiglipEncoder.state_dict()``-compatible mapping.

        The renamed entries are fed straight into ``load_hf_weights`` —
        no stacked-param routing is needed for SigLIP, just the flat
        key rename and the surrounding prefix filter. ``tower_prefix`` is
        :meth:`_siglip_tower_prefix` of the encoder being loaded.
        """
        out: dict[str, torch.Tensor] = {}
        for key, tensor in flat.items():
            if (mapped := Pi05Model._siglip_remap(key, tower_prefix)) is not None:
                out[mapped] = tensor
        return out

    def _record_startup_snapshot(self) -> None:
        if getattr(self, "_checkpoint", None) is None and getattr(self, "_repo_dir", None) is not None:
            from mstar.model.loader import HF_DEFAULT_SKIP_FRAGMENTS
            from mstar.model.loader.reload import snapshot_for_reload

            self._checkpoint = snapshot_for_reload(
                self._repo_dir,
                skip_fragments=HF_DEFAULT_SKIP_FRAGMENTS,
                normalize_specs=self._normalize_lerobot_specs,
                label="Pi0.5",
            )

    # ------------------------------------------------------------------
    # Model ABC: structure
    # ------------------------------------------------------------------

    def declare_state(self) -> list[Array]:
        """One cache for both experts. PaliGemma keeps the prefix, image rows and text ids in one segment that sees
        itself whole, and the action expert adds its tokens as scratch, which see the prefix and each other. vit_encoder
        is stateless, and actions come from flow matching, so there is no sampler."""
        c = self.config
        return [Array(
            LLM_KV, nodes=set(LLM_NODES), layers=frozenset(range(c.num_layers)),
            entry=KVEntry(heads=c.num_kv_heads, head_dim=c.head_dim), max_len=c.max_position_embeddings,
            # Factors of 1 scale nothing, and setting them picks flashinfer's Llama 3.1 kernel over its plain one.
            positions=Positions(rope=Rope(
                theta=c.rope_theta, low_freq_factor=1.0, high_freq_factor=1.0, old_context_len=8192,
            )),
            reads={LLM_ATTN: Read(mask=Bidirectional(), op=Attend(q_heads=c.num_qo_heads))},
        )]

    def validate_config_yaml(self, config: dict, config_path: str) -> None:
        """The action step follows the prefix on the worker only inside one node group.
        A group on other ranks would also hold its own KV cache, where the action expert
        attends over an empty prefix and answers without error."""
        groups = config.get("node_groups")
        if groups and not any(set(LLM_NODES) <= set(group.get("node_names", [])) for group in groups):
            raise ValueError(
                f"{config_path}: node_groups must list {' and '.join(LLM_NODES)} in one entry, "
                "so the action step follows the prefix on the worker that holds its KV cache"
            )

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        # Pi0.5 encodes the robot state as a decimal-string suffix on the
        # language prompt (e.g. "Task: pick up the block, State: 12 87 ...;
        # \nAction: ") and tokenizes the whole thing with the PaliGemma
        # tokenizer. So the model only ever sees a single "text_inputs"
        # stream — there are no separate state-bin tokens. This matches
        # lerobot's processor_pi05.Pi05PrepareStateTokenizerProcessorStep.
        # One walk, so the action step follows the prefix KV write on the worker
        # with no round trip through the conductor. ``prefix_done`` only orders
        # the two: the action step reads the prefix through the shared KV.
        chunk = Sequential(
            [
                GraphNode(
                    name="vit_encoder",
                    input_names=["image_inputs"],
                    outputs=[GraphEdge(next_node="LLM", name="img_emb")],
                ),
                GraphNode(
                    name="LLM",
                    input_names=["img_emb", "text_inputs"],
                    outputs=[GraphEdge(next_node="action_expert", name="prefix_done")],
                ),
                GraphNode(
                    name="action_expert",
                    input_names=["prefix_done"],
                    outputs=[
                        GraphEdge(
                            next_node=EMIT_TO_CLIENT,
                            name="actions",
                            output_modality="action",
                        ),
                    ],
                ),
            ]
        )

        return {
            self.CHUNK_WALK: chunk,
        }

    # ------------------------------------------------------------------
    # Model ABC: I/O
    # ------------------------------------------------------------------

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        **kwargs,
    ) -> NameToTensorList | ProcessPromptOutput:
        """Tokenize the Pi0.5 prompt + robot state into a single token stream.

        openpi's PaligemmaTokenizer (and lerobot's
        ``Pi05PrepareStateTokenizerProcessorStep``) put the state into the
        prompt as text::

            "Task: <text>, State: <bin0> <bin1> ...;\\nAction: "

        with one bin per state value (see :func:`discretize_state`), and the
        PaliGemma tokenizer encodes the whole string. With ``norm_stats``
        configured, ``robot_state`` is the raw state and is normalized first,
        as openpi's policy does; without, it is binned as given.
        """
        robot_state = self._robot_state(kwargs.get("robot_state"))
        if self.tokenizer is None:
            # Tokenizer-less fallback for dummy mode (skip_weight_loading), used by structural unit tests.
            if prompt is not None:
                return {
                    "text_inputs": [
                        torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long)
                    ]
                }
            return {}

        state_bins = None
        if robot_state is not None:
            state = robot_state
            if self.norm_stats is not None:
                state = self.norm_stats.normalize_state(state)
            state_bins = discretize_state(state, num_bins=self.config.state_token_bins).tolist()
        text_ids = self.tokenizer.encode_prompt(pi05_prompt(prompt, state_bins))
        cfg = self.config
        # the ViT drops the tokens of the camera slots a request leaves empty
        images = len(kwargs.get("tensors", {}).get("image_inputs", ()))
        if not images:
            raise ValueError("a pi0.5 request needs at least one camera image")
        image_rows = images * (cfg.vit_image_size // cfg.vit_patch_size) ** 2
        layout = Layout(
            spans=(
                Span("rows", self.CHUNK_WALK, image_rows, image_rows, "img_emb"),
                Span("ids", self.CHUNK_WALK, text_ids.numel(), text_ids.numel(), "text_inputs"),
            ),
            scratch=cfg.action_horizon,
        )
        return ProcessPromptOutput({"text_inputs": [text_ids]}, {"state_layout": {LLM_KV: {"main": layout}}})

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        """The decoded RGB camera image, left uint8 ``(C, H, W)``: the ViT step
        normalizes uint8 on the GPU, so the API server skips a float pass per
        camera and stages a quarter of the bytes for the worker."""
        return self.load_decoded_image(read_image(filepath, rgb=True), device)

    def load_decoded_image(self, image: torch.Tensor, device: str) -> TensorAndMetadata:
        return TensorAndMetadata(image.to(device))

    def robot_io(self) -> RobotIO:
        return RobotIO("robot_state", self.config.action_horizon, self.config.action_dim)

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        return {LLM_KV: {"main": KVLabel()}}

    def _robot_state(self, raw) -> torch.Tensor | None:
        """The client's ``robot_state`` as a float64 vector of at most ``state_dim``
        finite values; anything else is a ``ValueError``. A value outside [-1, 1]
        (after ``norm_stats``, when configured) bins as openpi's (``discretize_state``)."""
        if raw is None:
            return None
        limit = self.config.state_dim
        if isinstance(raw, torch.Tensor):
            state = raw.to(torch.float64)
        else:
            if isinstance(raw, (str, bytes)) or any(isinstance(v, (bool, str, bytes)) for v in _flat(raw)):
                raise ValueError(f"robot_state must be a list of at most {limit} numbers; got {raw!r}")
            try:
                state = torch.tensor(raw, dtype=torch.float64)
            except (TypeError, ValueError, RuntimeError):
                raise ValueError(f"robot_state must be a list of at most {limit} numbers; got {raw!r}") from None
        if state.dim() != 1 or not 1 <= state.numel() <= limit:
            raise ValueError(
                f"robot_state must be a list of 1 to {limit} numbers; got shape {tuple(state.shape)}"
            )
        if not torch.isfinite(state).all():
            # NaN and +inf would bin as 255 and -inf as -1: an ordinary-looking state token
            raise ValueError("robot_state must be finite; it holds NaN or inf")
        return state

    def request_kwargs(self) -> frozenset[str]:
        # flow steps and the rest come from the deployment YAML, not the request
        return frozenset({"robot_state"})

    def max_input_files(self) -> dict[str, int]:
        # one image per camera slot the SigLIP capture holds
        return {"image": self.config.num_cameras}

    def postprocess(self, output: torch.Tensor, modality: str, request_kwargs: dict | None = None) -> bytes:
        if modality == "action":
            actions = output.detach().cpu()
            if self.norm_stats is not None:
                actions = self.norm_stats.unnormalize_actions(actions)
            return actions.to(torch.float32).numpy().tobytes()
        raise ValueError(f"Unsupported modality for Pi0.5: {modality!r}")

    # ------------------------------------------------------------------
    # Model ABC: forward pass orchestration
    # ------------------------------------------------------------------

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        """One walk: SigLIP over the camera images, the prefill over them and the
        prompt, then the action expert's flow, whose initial noise it draws."""
        # The prefill's LLM waits on the images' embeddings, so a request without
        # them could never finish. process_prompt always emits the prompt's tokens.
        if not input_signals.get("image_inputs"):
            raise ValueError("Pi0.5 requires camera images (image_inputs)")
        return [WalkStep(self.CHUNK_WALK)]

    # ------------------------------------------------------------------
    # Model ABC: submodule loading
    # ------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """openpi's precision (``to_bfloat16_for_selected_params``). SigLIP is
        bf16 but for its patch and position embeddings, without autocast. The
        two experts are bf16 under bf16 autocast, with the norms (whose
        rounding compounds across the layers) and the time MLP stored fp32."""
        if node_name == "vit_encoder":
            return NodePrecision(
                torch.bfloat16,
                fp32_modules=("*embeddings.patch_embedding", "*embeddings.position_embedding"),
                autocast=False,
            )
        expert = "paligemma" if node_name == "LLM" else "action_expert"
        fp32 = (f"{expert}.layers.*.input_layernorm", f"{expert}.layers.*.post_attention_layernorm", f"{expert}.norm")
        if node_name == "action_expert":
            fp32 += ("time_mlp",)
        return NodePrecision(torch.bfloat16, fp32_modules=fp32, autocast=True)

    def get_submodule(
        self, node_name: str, device: str = "cpu", tp_group=None,
        precision: NodePrecision = NodePrecision(None),
    ) -> torch.nn.Module | None:
        # ``precision`` is not applied at allocation: everything loads in fp32
        # and the engine narrows to it after, which rounds exactly as a meta
        # cast would and keeps the fp32 params the checkpoint's values. Pi0.5
        # (~14 GB) does not hit the load-time peak that allocating in the
        # param dtype avoids.
        if node_name in self._submodule_cache:
            return self._submodule_cache[node_name]
        submodule = self._create_submodule(node_name, device)
        self._submodule_cache[node_name] = submodule
        if submodule is not None:
            logger.info("Successfully loaded Pi0.5 submodule for %s", node_name)
        return submodule

    def _create_submodule(
        self, node_name: str, device: str
    ) -> NodeSubmodule | None:
        if node_name == "vit_encoder":
            self._init_vit_components(device)
            return Pi05ViTEncoderSubmodule(
                encoder=self.siglip, config=self.config
            )
        if node_name == "LLM":
            self._init_llm_components(device)
            return Pi05LLMSubmodule(
                embed_tokens=self.embed_tokens,
                paligemma=self.paligemma,
                config=self.config,
            )
        if node_name == "action_expert":
            self._init_llm_components(device)
            return Pi05ActionSubmodule(
                action_expert=self.action_expert,
                action_in_proj=self.action_in_proj,
                action_out_proj=self.action_out_proj,
                time_mlp=self.time_mlp,
                config=self.config,
            )
        return None

    def _init_vit_components(self, device: str):
        if self.siglip is not None:
            return
        # Construct on the "meta" device — a special PyTorch device that
        # tracks shape/dtype but allocates no real storage. This lets us
        # build the module structure with the correct parameter shapes
        # without paying for ~ViT-bytes of CUDA memory + a throwaway random
        # init that we'd immediately overwrite with the lerobot weights.
        # ``mod.to_empty(device=device)`` then materializes uninitialized
        # tensors on the target device, and the loader overwrites them
        # with the real weights via ``param.data.copy_(...)``. Same
        # pattern HuggingFace ``from_pretrained`` uses under the hood.
        with torch.device("meta" if not self.skip_weight_loading else "cpu"):
            self.siglip = Pi05SiglipEncoder(self.config)
        if self.skip_weight_loading:
            self.siglip = self.siglip.to_empty(device=device)
            _reset_non_persistent_buffers(self.siglip, device)
            return

        flat = self._ensure_lerobot_flat()
        self.siglip.to_empty(device=device)
        # CRITICAL: HF's SiglipVisionEmbeddings registers ``position_ids`` as
        # a NON-persistent buffer (persistent=False), so it's not in any
        # state_dict. ``to_empty`` materializes it as uninitialized GPU
        # memory, ``_init_weights`` is never called (we never go through
        # post_init), and ``load_state_dict(strict=False)`` does not restore
        # it. The result is garbage int64 indices feeding into
        # ``position_embedding``, which corrupts every image embedding by
        # ~the full norm of the position table. We must manually reset any
        # non-persistent ``position_ids`` buffer with the canonical
        # ``arange`` values before running the forward.
        _reset_non_persistent_buffers(self.siglip, device)
        # ``load_hf_weights`` drops keys with no matching parameter (stray
        # pooling-head keys, since ``vision_use_head=False``). The reverse,
        # a parameter no key reached, would keep to_empty's garbage, so check.
        siglip_sd = self._extract_siglip_state_dict(flat, self._siglip_tower_prefix(self.siglip))
        loaded = load_hf_weights(self.siglip, siglip_sd.items())
        missing = sorted(set(dict(self.siglip.named_parameters())) - loaded)
        if missing:
            raise KeyError(
                f"Pi0.5 SigLIP: {len(missing)} parameters not in the checkpoint, "
                f"e.g. {missing[:3]}"
            )
        self._record_startup_snapshot()

    def _init_llm_components(self, device: str):
        if self.embed_tokens is not None:
            return
        # See ``_init_vit_components`` for why we build on the meta device:
        # it lets us instantiate ~14 GB worth of Pi0.5 LLM parameters with
        # zero real memory and zero random init, then materialize them on
        # ``device`` via ``to_empty`` and overwrite with lerobot weights.
        meta = torch.device("meta" if not self.skip_weight_loading else "cpu")
        with meta:
            self.embed_tokens = nn.Embedding(
                self.config.vocab_size,
                self.config.hidden_size,
                padding_idx=self.config.pad_token_id,
            )
            self.paligemma = Pi05PaliGemmaExpert(self.config)
            self.action_expert = Pi05ActionExpert(self.config)
            self.action_in_proj = nn.Linear(
                self.config.action_dim, self.config.action_hidden_size, bias=True
            )
            self.action_out_proj = nn.Linear(
                self.config.action_hidden_size, self.config.action_dim, bias=True
            )
            self.time_mlp = Pi05TimeMLP(hidden_size=self.config.action_hidden_size)

        if self.skip_weight_loading:
            for mod in (
                self.embed_tokens,
                self.paligemma,
                self.action_expert,
                self.action_in_proj,
                self.action_out_proj,
                self.time_mlp,
            ):
                mod.to_empty(device=device)
            return

        flat = self._ensure_lerobot_flat()
        # Wrap the LLM components in a flat container so the loader's
        # named_parameters() table has entries like ``paligemma.layers.0.
        # self_attn.qkv_proj.weight`` for the stacked-param rules to route
        # ``q/k/v_proj.weight`` checkpoint keys into.
        wrapper = _Pi05LLMWeightContainer(
            embed_tokens=self.embed_tokens,
            paligemma=self.paligemma,
            action_expert=self.action_expert,
            action_in_proj=self.action_in_proj,
            action_out_proj=self.action_out_proj,
            time_mlp=self.time_mlp,
        )
        wrapper.to_empty(device=device)
        load_hf_weights(
            wrapper,
            flat.items(),
            stacked_params=LLAMA_STACKED_PARAMS,
            name_remapper=self._lerobot_remap,
        )
        self._record_startup_snapshot()

    def _get_reload_targets(self) -> tuple[ReloadTarget, ...]:
        from mstar.model.loader import HF_DEFAULT_SKIP_FRAGMENTS

        return (
            ReloadTarget(
                nodes=("vit_encoder", "LLM", "action_expert"),
                snapshot=lambda: self._checkpoint,
                apply_fn=self._apply_reload,
                skip_fragments=HF_DEFAULT_SKIP_FRAGMENTS,
                normalize_specs=self._normalize_lerobot_specs,
                label="Pi0.5",
            ),
        )

    def _apply_reload(self, path: str, submodules: dict[str, nn.Module]) -> None:
        from mstar.model.loader import HF_DEFAULT_SKIP_FRAGMENTS, LLAMA_STACKED_PARAMS
        from mstar.model.loader.base import StackedMatcher, dispatch_weight
        from mstar.model.loader.iterators import iter_safetensors_file, iter_safetensors_shards
        from mstar.model.loader.quantization import UnservedQuantizationError, is_quantized_part
        from mstar.model.loader.reload import tensor_specs

        vit = submodules.get("vit_encoder")
        llm = submodules.get("LLM")
        action = submodules.get("action_expert")
        if vit is None and llm is None and action is None:
            return

        # Bypass and release any cached startup flat dict; reload streams directly
        # from ``path`` on CPU so storage stays bounded and stale weights cannot leak.
        self._lerobot_flat = None

        raw_specs = tensor_specs(path, HF_DEFAULT_SKIP_FRAGMENTS)
        policy_prefixed = bool(raw_specs) and all(k.startswith(_POLICY_KEY_PREFIX) for k in raw_specs)
        has_lm_head = (
            (_POLICY_KEY_PREFIX + _PALIGEMMA_LM_HEAD) in raw_specs
            if policy_prefixed
            else _PALIGEMMA_LM_HEAD in raw_specs
        )

        if vit is not None:
            tower_prefix = self._siglip_tower_prefix(vit.encoder)
            vit_params = dict(vit.encoder.named_parameters())
            loaded_vit: set[str] = set()
        else:
            tower_prefix = ""
            vit_params = {}
            loaded_vit = set()

        if llm is not None or action is not None:
            container = nn.Module()
            if llm is not None:
                container.embed_tokens = llm.embed_tokens
                container.paligemma = llm.paligemma
            if action is not None:
                container.action_expert = action.action_expert
                container.action_in_proj = action.action_in_proj
                container.action_out_proj = action.action_out_proj
                container.time_mlp = action.time_mlp
            llm_params = dict(container.named_parameters())
            match_stacked = StackedMatcher(LLAMA_STACKED_PARAMS)
            loaded_llm: set[str] = set()
            llm_shards: dict[str, set[str | int]] = {}
        else:
            llm_params = {}
            match_stacked = None
            loaded_llm = set()
            llm_shards = {}

        src = Path(path)
        weights = (
            iter_safetensors_file(src, device="cpu")
            if src.is_file()
            else iter_safetensors_shards(src, device="cpu")
        )

        for raw_key, tensor in weights:
            key = raw_key
            if policy_prefixed:
                key = key.removeprefix(_POLICY_KEY_PREFIX)
                if has_lm_head and key == _PALIGEMMA_EMBED_TOKENS:
                    continue
            if any(frag in key for frag in HF_DEFAULT_SKIP_FRAGMENTS):
                continue

            if vit is not None:
                siglip_name = self._siglip_remap(key, tower_prefix)
                if siglip_name is not None:
                    if siglip_name in vit_params:
                        dispatch_weight(vit_params[siglip_name], tensor)
                        loaded_vit.add(siglip_name)
                    continue

            if match_stacked is not None:
                llm_name = self._lerobot_remap(key)
                if llm_name is None:
                    continue
                target, shard_id = match_stacked(llm_name)
                if target in llm_params:
                    dispatch_weight(llm_params[target], tensor, shard_id)
                    loaded_llm.add(target)
                    if shard_id is not None:
                        llm_shards.setdefault(target, set()).add(shard_id)
                elif is_quantized_part(target):
                    raise UnservedQuantizationError(
                        f"Pi05Model: checkpoint key {llm_name!r} is part of a quantized weight, "
                        "and none of this model's parameters loads it."
                    )

        if vit is not None:
            missing_vit = sorted(vit_params.keys() - loaded_vit)
            if missing_vit:
                raise KeyError(
                    f"Pi0.5 SigLIP: {len(missing_vit)} parameters not in the checkpoint, "
                    f"e.g. {missing_vit[:3]}"
                )

        if match_stacked is not None:
            missing_llm = sorted(llm_params.keys() - loaded_llm)
            missing_shards = sorted(
                f"{target} shard {shard!r}"
                for target, got in llm_shards.items()
                for shard in {
                    r.shard_id for r in LLAMA_STACKED_PARAMS if r.target_suffix in target
                } - got
            )
            missing_all = missing_llm + missing_shards
            if missing_all:
                raise RuntimeError(
                    f"Pi0.5 LLM/action_expert reload left {len(missing_all)} parameter(s) or "
                    f"shard(s) unloaded, e.g. {missing_all[:5]}"
                )
