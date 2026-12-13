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

import msgpack
import numpy as np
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
    RobotIO,
    TensorAndMetadata,
    WalkStep,
)
from mstar.model.loader import LLAMA_STACKED_PARAMS, load_hf_weights
from mstar.model.media_limits import read_image
from mstar.model.pi05.components.action_expert import Pi05ActionExpert, Pi05TimeMLP
from mstar.model.pi05.components.flow_matching import discretize_state, normalize_rollout_config
from mstar.model.pi05.components.normalization import Pi05NormStats, load_norm_stats
from mstar.model.pi05.components.paligemma import Pi05PaliGemmaExpert
from mstar.model.pi05.components.siglip import Pi05SiglipEncoder
from mstar.model.pi05.components.tokenization import Pi05Tokenizer, pi05_prompt
from mstar.model.pi05.config import (
    CHUNK_WALK,
    LLM_ATTN,
    LLM_KV,
    LLM_NODES,
    ROLLOUT_WALK,
    Pi05Config,
    load_pi05_config,
)
from mstar.model.pi05.submodules import Pi05ActionSubmodule, Pi05LLMSubmodule, Pi05ViTEncoderSubmodule
from mstar.model.submodule_base import NodeSubmodule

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


_ROLLOUT_MAGIC = b"MSTARR01"
_ROLLOUT_HEADER_BYTES = 48


def _pack_msgpack_numpy(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    raise TypeError(f"cannot encode {type(obj).__name__}")


def _encode_rollout_msgpack(raw: bytes) -> bytes:
    if len(raw) < _ROLLOUT_HEADER_BYTES or raw[:8] != _ROLLOUT_MAGIC:
        raise ValueError("invalid Pi0.5 rollout tensor payload")
    num_steps, horizon, action_dim, denoise_ind = np.frombuffer(
        raw, dtype="<i8", count=4, offset=8
    ).tolist()
    seed = int(np.frombuffer(raw, dtype="<u8", count=1, offset=40)[0])
    if num_steps < 1 or horizon < 1 or action_dim < 1:
        raise ValueError(
            f"invalid Pi0.5 rollout dimensions: ({num_steps}, {horizon}, {action_dim})"
        )
    chain_count = (num_steps + 1) * horizon * action_dim
    logprob_count = horizon * action_dim
    expected_bytes = _ROLLOUT_HEADER_BYTES + chain_count * 4 + logprob_count * 4 + logprob_count
    if len(raw) != expected_bytes:
        raise ValueError(
            f"invalid Pi0.5 rollout payload size {len(raw)} (expected {expected_bytes})"
        )
    offset = _ROLLOUT_HEADER_BYTES
    chain = np.asarray(
        np.frombuffer(raw, dtype="<f4", count=chain_count, offset=offset).reshape(
            num_steps + 1, horizon, action_dim
        ),
        dtype=np.float32,
    )
    offset += chain_count * 4
    logprobs = np.asarray(
        np.frombuffer(raw, dtype="<f4", count=logprob_count, offset=offset).reshape(
            horizon, action_dim
        ),
        dtype=np.float32,
    )
    offset += logprob_count * 4
    logprobs_mask = np.asarray(
        np.frombuffer(raw, dtype=np.bool_, count=logprob_count, offset=offset).reshape(
            horizon, action_dim
        ),
        dtype=np.bool_,
    )
    payload = {
        "chain": chain,
        "denoise_ind": int(denoise_ind),
        "logprobs": logprobs,
        "logprobs_mask": logprobs_mask,
        "seed": seed,
    }
    return msgpack.packb(payload, default=_pack_msgpack_numpy, use_bin_type=True)


class Pi05Model(Model):
    """Pi0.5 vision-language-action model implementation."""

    PREPROCESS_ONLY_KWARGS = (
        "robot_state",
        "camera_mask",
        "tokenized_prompt",
        "tokenized_prompt_mask",
    )
    INTERNAL_KWARGS = ("active_camera_mask",)
    # load_image and process_prompt share only the fast tokenizer, called without padding or truncation
    PREPROCESS_PARALLEL = True
    # load_image is a PNG decode per camera, and only that
    PREPROCESS_PARALLEL_IMAGES = True

    CHUNK_WALK = CHUNK_WALK
    ROLLOUT_WALK = ROLLOUT_WALK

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
            # deployment that cannot read it must not fall back to the default 50 steps
            # unless the serving config explicitly pins action_horizon.
            pinned_horizon = self._yaml_config_overrides.get("action_horizon")
            has_pinned_horizon = (
                isinstance(pinned_horizon, int)
                and not isinstance(pinned_horizon, bool)
                and pinned_horizon > 0
            )
            model_dir = Path(self.model_path_hf)
            if model_dir.is_dir():
                config_file = model_dir / "config.json"
                if config_file.is_file():
                    try:
                        with open(config_file) as f:
                            cfg = load_pi05_config(json.load(f))
                    except Exception as exc:
                        raise RuntimeError(
                            f"could not read the config.json of {self.model_path_hf}: {exc}"
                        ) from exc
                elif has_pinned_horizon:
                    logger.warning(
                        "Pi05Model._load_config: %s has no config.json; falling back to "
                        "Pi05Config() defaults with pinned action_horizon=%d",
                        self.model_path_hf,
                        pinned_horizon,
                    )
                    cfg = Pi05Config()
                else:
                    raise RuntimeError(
                        f"could not read the config.json of {self.model_path_hf}: missing {config_file}"
                    )
            else:
                from huggingface_hub import hf_hub_download, snapshot_download
                from huggingface_hub.errors import (
                    EntryNotFoundError,
                    HfHubHTTPError,
                    LocalEntryNotFoundError,
                )

                try:
                    config_path = hf_hub_download(
                        repo_id=self.model_path_hf,
                        filename="config.json",
                        cache_dir=self.cache_dir,
                    )
                    with open(config_path) as f:
                        cfg = load_pi05_config(json.load(f))
                except LocalEntryNotFoundError as exc:
                    if not has_pinned_horizon:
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
                        logger.warning(
                            "Pi05Model._load_config: cached snapshot for %s has no config.json; "
                            "falling back to Pi05Config() defaults with pinned action_horizon=%d",
                            self.model_path_hf,
                            pinned_horizon,
                        )
                        cfg = Pi05Config()
                except Exception as exc:
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    is_missing = isinstance(exc, (EntryNotFoundError, FileNotFoundError)) or (
                        isinstance(exc, HfHubHTTPError) and status_code == 404
                    )
                    if is_missing and has_pinned_horizon:
                        logger.warning(
                            "Pi05Model._load_config: %s has no config.json (%s); falling back to "
                            "Pi05Config() defaults with pinned action_horizon=%d",
                            self.model_path_hf,
                            exc,
                            pinned_horizon,
                        )
                        cfg = Pi05Config()
                    else:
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
            if not key.startswith(_PALIGEMMA_PREFIX):
                continue
            inner = key.removeprefix(_PALIGEMMA_PREFIX)
            if inner.startswith("vision_tower.vision_model."):
                out[tower_prefix + inner.removeprefix("vision_tower.vision_model.")] = tensor
            elif inner.startswith("multi_modal_projector.linear."):
                sub = inner.removeprefix("multi_modal_projector.linear.")
                out[f"connector.{sub}"] = tensor
        return out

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

    def _build_walk(self, action_outputs: list[GraphEdge]) -> GraphSection:
        return Sequential(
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
                    outputs=action_outputs,
                ),
            ]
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
        chunk = self._build_walk(
            [
                GraphEdge(
                    next_node=EMIT_TO_CLIENT,
                    name="actions",
                    output_modality="action",
                ),
            ]
        )
        rollout = self._build_walk(
            [
                GraphEdge(
                    next_node=EMIT_TO_CLIENT,
                    name="actions",
                    output_modality="action",
                ),
                GraphEdge(
                    next_node=EMIT_TO_CLIENT,
                    name="rollout",
                    output_modality="tensor",
                ),
            ]
        )

        return {
            self.CHUNK_WALK: chunk,
            self.ROLLOUT_WALK: rollout,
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
        """Tokenize the Pi0.5 prompt + robot state (or validate pre-tokenized IDs).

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
        rollout = normalize_rollout_config(kwargs.get("rollout"), self.config.num_flow_steps)
        text_ids = self._tokenized_prompt(
            kwargs.get("tokenized_prompt"), kwargs.get("tokenized_prompt_mask")
        )
        raw_camera_mask = kwargs.get("camera_mask")
        if text_ids is None and self.tokenizer is None:
            if raw_camera_mask is not None:
                images = len(kwargs.get("tensors", {}).get("image_inputs", ()))
                if not images:
                    raise ValueError("a pi0.5 request needs at least one camera image")
                self._camera_mask(raw_camera_mask, images)
            # Tokenizer-less fallback for dummy mode (skip_weight_loading), used by structural unit tests.
            if prompt is not None:
                return {
                    "text_inputs": [
                        torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long)
                    ]
                }
            return {}

        if text_ids is None:
            state_bins = None
            if robot_state is not None:
                state = robot_state
                if self.norm_stats is not None:
                    state = self.norm_stats.normalize_state(state)
                state_bins = discretize_state(state, num_bins=self.config.state_token_bins).tolist()
            text_ids = self.tokenizer.encode_prompt(pi05_prompt(prompt, state_bins))

        cfg = self.config
        # the ViT drops the tokens of empty or masked camera slots
        images = len(kwargs.get("tensors", {}).get("image_inputs", ()))
        if not images:
            raise ValueError("a pi0.5 request needs at least one camera image")
        camera_mask = self._camera_mask(raw_camera_mask, images)
        active_images = sum(camera_mask) if camera_mask is not None else images
        image_rows = active_images * (cfg.vit_image_size // cfg.vit_patch_size) ** 2
        if image_rows + text_ids.numel() > cfg.max_position_embeddings:
            raise ValueError(
                f"Pi0.5 prefix length {image_rows + text_ids.numel()} exceeds "
                f"max_position_embeddings ({cfg.max_position_embeddings})"
            )
        walk = (
            self.ROLLOUT_WALK
            if (rollout is not None and rollout["return_state"])
            else self.CHUNK_WALK
        )
        layout = Layout(
            spans=(
                Span("rows", walk, image_rows, image_rows, "img_emb"),
                Span("ids", walk, text_ids.numel(), text_ids.numel(), "text_inputs"),
            ),
            scratch=cfg.action_horizon,
        )
        metadata: dict = {"state_layout": {LLM_KV: {"main": layout}}}
        if camera_mask is not None:
            metadata["active_camera_mask"] = camera_mask
        return ProcessPromptOutput({"text_inputs": [text_ids]}, metadata)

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

    def _camera_mask(self, raw, num_images: int) -> list[bool] | None:
        if raw is None:
            return None
        if isinstance(raw, torch.Tensor):
            if raw.dim() != 1:
                raise ValueError(f"camera_mask must be 1D, got shape {tuple(raw.shape)}")
            if raw.dtype == torch.bool:
                mask = [bool(v) for v in raw.detach().cpu().tolist()]
            elif not raw.is_floating_point() and not raw.is_complex():
                vals = raw.detach().cpu().tolist()
                if not all(v in (0, 1) for v in vals):
                    raise ValueError(f"camera_mask integer values must be 0 or 1, got {vals!r}")
                mask = [bool(v) for v in vals]
            else:
                raise ValueError(f"camera_mask must be bool or 0/1 integer, got dtype {raw.dtype}")
        elif isinstance(raw, np.ndarray):
            if raw.ndim != 1:
                raise ValueError(f"camera_mask must be 1D, got shape {raw.shape}")
            if raw.dtype.kind == "b":
                mask = [bool(v) for v in raw.tolist()]
            elif raw.dtype.kind in ("i", "u"):
                vals = raw.tolist()
                if not all(v in (0, 1) for v in vals):
                    raise ValueError(f"camera_mask integer values must be 0 or 1, got {vals!r}")
                mask = [bool(v) for v in vals]
            else:
                raise ValueError(f"camera_mask must be bool or 0/1 integer, got dtype {raw.dtype}")
        elif isinstance(raw, (list, tuple)):
            mask = []
            for v in raw:
                if not isinstance(v, (bool, int, np.bool_, np.integer)) or v not in (0, 1):
                    raise ValueError(f"camera_mask elements must be bool or 0/1, got {v!r}")
                mask.append(bool(v))
        else:
            raise ValueError(f"camera_mask must be a 1D bool/01 sequence, got {type(raw).__name__}")

        if len(mask) != num_images:
            raise ValueError(f"camera_mask length {len(mask)} != num_images {num_images}")
        if not any(mask):
            raise ValueError("camera_mask must enable at least one camera")
        return mask

    def _tokenized_prompt(self, raw_ids, raw_mask) -> torch.Tensor | None:
        if raw_ids is None:
            if raw_mask is not None:
                raise ValueError("tokenized_prompt_mask requires tokenized_prompt")
            return None

        if isinstance(raw_ids, torch.Tensor):
            if raw_ids.dim() != 1 or raw_ids.numel() == 0:
                raise ValueError(
                    f"tokenized_prompt must be a non-empty 1D integer sequence, got shape {tuple(raw_ids.shape)}"
                )
            if raw_ids.dtype == torch.bool or raw_ids.is_floating_point() or raw_ids.is_complex():
                raise ValueError(f"tokenized_prompt must have integer dtype, got {raw_ids.dtype}")
            ids = raw_ids.detach().to(device="cpu", dtype=torch.long).clone()
        elif isinstance(raw_ids, np.ndarray):
            if raw_ids.ndim != 1 or raw_ids.size == 0:
                raise ValueError(
                    f"tokenized_prompt must be a non-empty 1D integer sequence, got shape {raw_ids.shape}"
                )
            if raw_ids.dtype.kind not in ("i", "u"):
                raise ValueError(f"tokenized_prompt must have integer dtype, got {raw_ids.dtype}")
            ids = torch.tensor(raw_ids.tolist(), dtype=torch.long)
        elif isinstance(raw_ids, (list, tuple)):
            if len(raw_ids) == 0:
                raise ValueError("tokenized_prompt must be non-empty")
            for v in raw_ids:
                if not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)):
                    raise ValueError(f"tokenized_prompt must contain integers (not bool), got {v!r}")
            ids = torch.tensor([int(v) for v in raw_ids], dtype=torch.long)
        else:
            raise ValueError(f"tokenized_prompt must be a 1D integer sequence, got {type(raw_ids).__name__}")

        if raw_mask is not None:
            if isinstance(raw_mask, torch.Tensor):
                if raw_mask.dim() != 1:
                    raise ValueError(f"tokenized_prompt_mask must be 1D, got shape {tuple(raw_mask.shape)}")
                if raw_mask.dtype == torch.bool:
                    mask = raw_mask.detach().to(device="cpu", dtype=torch.bool).clone()
                elif not raw_mask.is_floating_point() and not raw_mask.is_complex():
                    vals = raw_mask.detach().cpu().tolist()
                    if not all(v in (0, 1) for v in vals):
                        raise ValueError(f"tokenized_prompt_mask integer values must be 0 or 1, got {vals!r}")
                    mask = torch.tensor([bool(v) for v in vals], dtype=torch.bool)
                else:
                    raise ValueError(
                        f"tokenized_prompt_mask must be bool or 0/1 integer, got dtype {raw_mask.dtype}"
                    )
            elif isinstance(raw_mask, np.ndarray):
                if raw_mask.ndim != 1:
                    raise ValueError(f"tokenized_prompt_mask must be 1D, got shape {raw_mask.shape}")
                if raw_mask.dtype.kind == "b":
                    mask = torch.tensor(raw_mask.tolist(), dtype=torch.bool)
                elif raw_mask.dtype.kind in ("i", "u"):
                    vals = raw_mask.tolist()
                    if not all(v in (0, 1) for v in vals):
                        raise ValueError(f"tokenized_prompt_mask integer values must be 0 or 1, got {vals!r}")
                    mask = torch.tensor([bool(v) for v in vals], dtype=torch.bool)
                else:
                    raise ValueError(
                        f"tokenized_prompt_mask must be bool or 0/1 integer, got dtype {raw_mask.dtype}"
                    )
            elif isinstance(raw_mask, (list, tuple)):
                mask_list = []
                for v in raw_mask:
                    if not isinstance(v, (bool, int, np.bool_, np.integer)) or v not in (0, 1):
                        raise ValueError(f"tokenized_prompt_mask elements must be bool or 0/1, got {v!r}")
                    mask_list.append(bool(v))
                mask = torch.tensor(mask_list, dtype=torch.bool)
            else:
                raise ValueError(
                    f"tokenized_prompt_mask must be a 1D bool/01 sequence, got {type(raw_mask).__name__}"
                )

            if mask.numel() != ids.numel():
                raise ValueError(
                    f"tokenized_prompt_mask length {mask.numel()} != tokenized_prompt length {ids.numel()}"
                )
            active = int(mask.sum().item())
            if active == 0:
                raise ValueError("tokenized_prompt_mask must keep at least one token")
            if not bool(mask[:active].all().item()):
                raise ValueError("tokenized_prompt_mask must be a contiguous right-padded prefix")
            ids = ids[:active]

        if ids.numel() > self.config.max_lang_tokens:
            raise ValueError(
                f"tokenized_prompt active length {ids.numel()} exceeds max_lang_tokens ({self.config.max_lang_tokens})"
            )
        min_id = int(ids.min().item())
        max_id = int(ids.max().item())
        if min_id < 0 or max_id >= self.config.vocab_size:
            raise ValueError(
                f"tokenized_prompt token IDs must be in [0, {self.config.vocab_size - 1}], "
                f"got range [{min_id}, {max_id}]"
            )
        return ids

    def request_kwargs(self) -> frozenset[str]:
        # flow steps and the rest come from the deployment YAML, not the request
        return frozenset({
            "robot_state",
            "camera_mask",
            "tokenized_prompt",
            "tokenized_prompt_mask",
            "rollout",
        })

    def max_input_files(self) -> dict[str, int]:
        # one image per camera slot the SigLIP capture holds
        return {"image": self.config.num_cameras}

    def postprocess(self, output: torch.Tensor, modality: str, request_kwargs: dict | None = None) -> bytes:
        if modality == "action":
            actions = output.detach().cpu()
            if self.norm_stats is not None:
                actions = self.norm_stats.unnormalize_actions(actions)
            return actions.to(torch.float32).numpy().tobytes()
        if modality == "tensor":
            raw = bytes(output.detach().cpu().contiguous().to(torch.uint8).numpy().tobytes())
            return _encode_rollout_msgpack(raw)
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
        rollout = normalize_rollout_config(model_kwargs.get("rollout"), self.config.num_flow_steps)
        camera_mask = model_kwargs.get("active_camera_mask")
        step_metadata: dict = {}
        if camera_mask is not None:
            step_metadata["camera_mask"] = list(camera_mask)
        if rollout is not None:
            step_metadata["rollout"] = rollout
        walk = (
            self.ROLLOUT_WALK
            if (rollout is not None and rollout["return_state"])
            else self.CHUNK_WALK
        )
        return [WalkStep(walk, step_metadata=step_metadata)]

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
