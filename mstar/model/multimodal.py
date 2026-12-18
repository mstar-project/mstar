"""Order-preserving multimodal prompt adapter.

Intake hands models an ordered list of :class:`PromptPart` — the user's text
and attachments as written — instead of a bag of per-modality lists.
:func:`prefill_plan` turns that into the ordered sequence of text spans and
attachments to prefill.

A model renders its prompt once with the tokenizer's own placeholders where
the attachments belong, tokenizes it once, and reads the placement back with
:func:`find_media_spans` / :func:`split_around_spans`. One tokenizer call, so
no BPE merge is cut at a span boundary, and a model says only how its prompt
renders — never how to take one apart.

Prompt building and schedule building both call :func:`prefill_plan`, so they
cannot disagree about the spans; :func:`check_plan` fails the request if a
rendered prompt ever does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import torch
from jinja2 import TemplateError

from mstar.conductor.request_info import FINAL_PREFILL, WalkStep
from mstar.graph.base import GraphEdge, GraphNode, GraphSection, Loop, Parallel, Sequential
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.glm_arguments import arguments_values, json_text
from mstar.model.keys import MIXED, PREFILL_TEXT
from mstar.utils.h2d import to_device_nonblocking

if TYPE_CHECKING:
    from mstar.communication.tensors import NameToTensorList
    from mstar.graph.base import TensorPointerInfo
    from mstar.model.submodule_base import ARNodeInputs

TEXT = "text"
VIDEO = "video"
SUPPORTED_MODALITIES = frozenset({
    "text", "image", "audio", "video", "video_frame", "action", "scalar", "tensor",
})


@dataclass(frozen=True)
class PromptPart:
    """One element of a prompt, in request order.

    ``index`` is the position within its own modality's list, so a media part
    addresses ``tensors[f"{modality}_inputs"][index]``. ``role`` is the chat
    role of the message the part came from, ``None`` from entrypoints with no
    messages.
    """

    modality: str
    text: str | None = None
    index: int = 0
    role: str | None = None


@dataclass(frozen=True)
class MediaSpan:
    """A ``<|x_start|> pad* <|x_end|>`` run located in a tokenized prompt.

    Bounds are sentinel-inclusive: the modality walk emits those embeddings
    itself, alongside the encoder output.
    """

    modality: str
    index: int
    start: int
    stop: int


def parts_from_modalities(
    input_modalities: list[str],
    texts: Iterable[str] | str | None = None,
    roles: Iterable[str | None] | None = None,
) -> list[PromptPart]:
    """Rebuild the parts for a layout, filling the text slots from ``texts``.

    ``input_modalities`` is one entry per part, in order, and is the layout
    every consumer plans from. Rebuilding from it beats carrying a second copy
    of the ordering that could drift. Unfilled text slots carry ``None``, which
    is enough to plan with. ``roles`` is one per part, in the same order.
    """
    if isinstance(texts, str):
        texts = [texts]
    remaining = iter(texts or ())
    part_roles = iter(roles or ())
    parts: list[PromptPart] = []
    seen: dict[str, int] = {}
    for modality in input_modalities:
        role = next(part_roles, None)
        if modality == TEXT:
            parts.append(PromptPart(modality=TEXT, text=next(remaining, None), role=role))
        else:
            index = seen.get(modality, 0)
            parts.append(PromptPart(modality=modality, index=index, role=role))
            seen[modality] = index + 1
    return parts


class Turn(NamedTuple):
    """The parts of consecutive messages of one role."""

    role: str
    parts: list[PromptPart]


def chat_turns(parts: list[PromptPart]) -> list[Turn]:
    """Group ``parts`` into turns, starting a new one at every role change.

    A part with no role is the user's, so a request from an entrypoint with no
    messages renders as the one user turn it always did.
    """
    turns: list[Turn] = []
    for part in parts:
        role = part.role or "user"
        if not turns or turns[-1].role != role:
            turns.append(Turn(role, []))
        turns[-1].parts.append(part)
    return turns


def messages_from_parts(
    parts: list[PromptPart], default_system: str | None = None,
) -> list[dict]:
    """One OpenAI-style message per turn of ``parts``, for a chat template to take as is.

    An attachment is an empty ``{"type": modality, modality: ""}`` item: the
    template writes its placeholder there, in the turn it belongs to, and the
    tokenized prompt is scanned for it. ``default_system`` leads only when no
    part is a system message's, wherever that message sits: a template writes
    every system message it is given, so both would reach the model.
    """
    messages = [
        {"role": turn.role, "content": [
            {"type": TEXT, "text": part.text or ""} if part.modality == TEXT
            else {"type": part.modality, part.modality: ""}
            for part in turn.parts
        ]}
        for turn in chat_turns(parts)
    ]
    if default_system is not None and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": default_system})
    return messages


# What GLM-5.2's and GLM-5.3's chat templates read of ``chat_template_kwargs``; other keys
# are dropped, as some would collide with apply_chat_template's own arguments.
GLM_TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "clear_thinking")


def render_glm_chat(
    tokenizer, prompt: str, prompt_parts: list[PromptPart] | None, request_kwargs: dict,
) -> torch.Tensor:
    """`render_chat_template` for GLM-5.2 and GLM-5.3: their switches (`GLM_TEMPLATE_KWARGS`), and each past
    call's ``arguments`` as the object their template iterates (`glm_messages`)."""
    if request_kwargs.get("messages"):
        request_kwargs = {**request_kwargs, "messages": glm_messages(request_kwargs["messages"])}
    return render_chat_template(tokenizer, prompt, prompt_parts, request_kwargs, GLM_TEMPLATE_KWARGS)


def glm_messages(messages):
    """``messages`` with each past call's ``arguments`` as the object GLM's template iterates. Both chat
    frontends pass on the JSON text a client sends (checked there, ``glm_chat.template_messages``), read here
    for both by ``glm_arguments.arguments_values``: each value as the template writes the model's own text back,
    so a call sent back as it came renders as the model wrote it, every digit, level and escape of each value."""
    if not isinstance(messages, list):
        return messages
    out = []
    for m in messages:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if isinstance(calls, list):
            m = {**m, "tool_calls": [_read_call(c) for c in calls]}
        out.append(m)
    return out


def _read_call(call):
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
        return call
    text = json_text(fn["arguments"])
    if text is None or not text.startswith("{"):
        raise ValueError(f"tool call arguments must be a JSON object, got {fn['arguments']!r}")
    return {**call, "function": {**fn, "arguments": arguments_values(text)}}


def render_chat_template(
    tokenizer, prompt: str, prompt_parts: list[PromptPart] | None, request_kwargs: dict,
    switches: tuple[str, ...] = (),
) -> torch.Tensor:
    """Token ids of a chat through ``tokenizer``'s chat template, with the assistant turn
    opened: the chat API's ``messages`` and ``tools``, else the prompt's turns, each in its
    own role. ``chat_template_kwargs`` may set only ``switches``; other keys collide with
    ``apply_chat_template``'s own arguments. A tokenizer with no chat template tokenizes a
    bare ``prompt`` as it is, and refuses a chat: its roles, tools, switches and forced
    call need the template, and a reply parser would read an answer the model never
    opened as reasoning or a call. The ids of ``reply_prefix``, what the reply opens
    with (a forced tool call), follow the template's. A malformed chat, or one the
    template refuses, is a ValueError, which reaches the client as a 400."""
    if getattr(tokenizer, "chat_template", None):
        input_ids = _apply_chat_template(tokenizer, prompt, prompt_parts, request_kwargs, switches)
    elif any(request_kwargs.get(k) for k in ("messages", "tools", "chat_template_kwargs", "reply_prefix")):
        raise ValueError("this checkpoint's tokenizer has no chat template, which a chat's roles, tools "
                         "and reasoning need; send a bare prompt to /generate")
    else:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
    if prefix := request_kwargs.get("reply_prefix"):
        # no special tokens: the template's opening ones would land mid prompt
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        input_ids = torch.cat([input_ids, torch.tensor(prefix_ids, dtype=input_ids.dtype)])
    return input_ids


class GlmPrompt:
    """The prompt GLM-5.2 and GLM-5.3 render, for ``process_prompt`` (`glm_prompt_ids`) and for the agent
    routes' ``count_tokens`` (`count_prompt_tokens`), on a model with ``tokenizer``, ``_tokenizer_mode`` and
    ``config.vocab_size``."""

    def glm_prompt_ids(self, prompt: str, prompt_parts: list[PromptPart] | None, request_kwargs: dict) -> torch.Tensor:
        """The chat template's ids (`render_glm_chat`); in the reduced byte mode, which avoids the tokenizer's
        IO, the prompt's UTF-8 bytes as ids, then the reply prefix's (a forced tool call)."""
        if self._tokenizer_mode == "byte":
            vocab = self.config.vocab_size
            text = (prompt.encode("utf-8") or b"\0") + (request_kwargs.get("reply_prefix") or "").encode("utf-8")
            return torch.tensor([min(b, vocab - 1) for b in text], dtype=torch.long)
        return render_glm_chat(self.tokenizer, prompt, prompt_parts, request_kwargs)

    def count_prompt_tokens(
        self,
        prompt: str | None,
        input_modalities: list[str],  # noqa: ARG002
        output_modalities: list[str],  # noqa: ARG002
        prompt_parts: list[PromptPart] | None = None,
        **kwargs,
    ) -> int:
        """The tokens ``process_prompt`` renders a prompt to, past the serving limit too: a client counts to
        learn whether a conversation still fits."""
        return 0 if prompt is None else self.glm_prompt_ids(prompt, prompt_parts, kwargs).numel()


def _apply_chat_template(
    tokenizer, prompt: str, prompt_parts: list[PromptPart] | None, request_kwargs: dict, switches: tuple[str, ...],
) -> torch.Tensor:
    messages = request_kwargs.get("messages")
    if messages and not isinstance(messages, list):
        raise ValueError("messages must be a list of chat messages")
    if not messages:
        parts = prompt_parts or [PromptPart(modality=TEXT, text=prompt, role="user")]
        messages = [
            {"role": turn.role, "content": "\n".join(p.text or "" for p in turn.parts if p.modality == TEXT)}
            for turn in chat_turns(parts)
        ]
    template_kwargs = request_kwargs.get("chat_template_kwargs") or {}
    if not isinstance(template_kwargs, dict):
        raise ValueError(f"chat_template_kwargs must be an object; got {template_kwargs!r}")
    try:
        input_ids = tokenizer.apply_chat_template(
            messages,
            tools=request_kwargs.get("tools"),
            add_generation_prompt=True,
            return_tensors="pt",
            # transformers 5.x returns a BatchEncoding by default; [0] wants the bare tensor
            return_dict=False,
            **{k: v for k, v in template_kwargs.items() if k in switches},
        )
    except TemplateError as exc:
        raise ValueError(f"the chat template refused the chat: {exc}") from exc
    except RecursionError:
        # tojson on a value a client sent nested past Python's recursion: the client's to fix, as a 400
        raise ValueError("the chat template could not render the chat: a value nests too deeply") from None
    return input_ids[0]


def prefill_plan(
    parts: list[PromptPart], *, leading_text: bool = True
) -> list[PromptPart]:
    """Order the prefill segments for ``parts``.

    Adjacent text collapses into one segment: the rendered prompt puts it in
    one contiguous run. A trailing segment always exists — the template's turn
    close — even with no user text there. ``leading_text`` says whether the
    template opens with one too; BAGEL's generation and bare prompts do not.

    Text segments are numbered in order, so ``index`` addresses the model's own
    list of spans, and each carries its text (``None`` when only the template
    contributes it).
    """
    plan: list[PromptPart] = []
    n_text = 0
    pending = leading_text
    run: list[str] = []

    def flush() -> None:
        nonlocal n_text, pending, run
        plan.append(
            PromptPart(modality=TEXT, text="".join(run) or None, index=n_text)
        )
        n_text += 1
        pending = False
        run = []

    for part in parts:
        if part.modality == TEXT:
            pending = True
            if part.text:
                run.append(part.text)
            continue
        if pending:
            flush()
        plan.append(part)
    flush()
    return plan


def span_name(name: str, index: int) -> str:
    """The signal that carries slot ``index`` of a prompt's ``name`` list on its own: an
    entry (`split_spans`), or Qwen3-Omni's Thinker step, which holds zero to two."""
    return f"{name}.{index}"


def split_spans(
    tensors: NameToTensorList, names: Iterable[str], kv_layout: dict | None = None,
) -> tuple[NameToTensorList, dict | None]:
    """``tensors`` with each list in ``names`` split into one signal per entry,
    named by `span_name`, for a model that prefills each entry in a walk of its
    own: its plan binds the walk's input to the entry (``WalkStep.bind``). The
    list itself is left empty.

    An ids span keys the next entry of its source (``Span.source``), so in each
    label of ``kv_layout`` the ``k``-th ids span of a split list now names
    entry ``k``'s signal.
    """
    names = set(names)
    out = dict(tensors)
    for name in names & set(tensors):
        out[name] = []
        out.update({span_name(name, i): [entry] for i, entry in enumerate(tensors[name])})
    if kv_layout is None:
        return out, None

    def split(layout):
        seen: dict[str, int] = {}
        spans = []
        for span in layout.spans:
            if span.kind == "ids" and span.source in names:
                seen[span.source] = seen.get(span.source, -1) + 1
                span = span._replace(source=span_name(span.source, seen[span.source]))
            spans.append(span)
        return layout._replace(spans=tuple(spans))

    return out, {key: {label: split(layout) for label, layout in labels.items()} for key, labels in kv_layout.items()}


def find_media_spans(
    input_ids: torch.Tensor, specs: dict[str, tuple[int, int, int]]
) -> list[MediaSpan]:
    """Locate every placeholder run in ``input_ids``, in token order.

    ``specs`` maps a modality to its ``(start_id, pad_id, end_id)`` triple.
    Indices run per modality, so the nth image span addresses the nth image.
    """
    by_pad = {pad: (modality, start, end) for modality, (start, pad, end) in specs.items()}
    ids = input_ids.tolist()
    spans: list[MediaSpan] = []
    seen: dict[str, int] = {}
    i, n = 0, len(ids)
    while i < n:
        entry = by_pad.get(ids[i])
        if entry is None:
            i += 1
            continue
        modality, start_id, end_id = entry
        j = i
        while j < n and ids[j] == ids[i]:
            j += 1
        if i == 0 or ids[i - 1] != start_id or j >= n or ids[j] != end_id:
            raise ValueError(
                f"{modality} placeholder run at {i}..{j} is not wrapped in its "
                "start/end sentinels"
            )
        index = seen.get(modality, 0)
        spans.append(MediaSpan(modality=modality, index=index, start=i - 1, stop=j + 1))
        seen[modality] = index + 1
        i = j + 1
    return spans


def split_around_spans(
    input_ids: torch.Tensor, spans: list[MediaSpan]
) -> list[torch.Tensor]:
    """Return the text between the spans, in order, dropping empty pieces.

    Two adjacent attachments leave nothing between them, and a zero-length walk
    has nothing to embed. :func:`prefill_plan` drops the same pieces.
    """
    segments: list[torch.Tensor] = []
    cursor = 0
    for span in spans:
        if span.start > cursor:
            segments.append(input_ids[cursor:span.start])
        cursor = span.stop
    if cursor < len(input_ids):
        segments.append(input_ids[cursor:])
    return segments


def check_attachments(parts: list[PromptPart], counts: dict[str, int]) -> None:
    """Fail loudly when the layout and the attachments that arrived disagree.

    :func:`check_plan` compares the plan against the prompt it rendered, but
    both sides come from the same parts — a layout claiming two images renders
    two placeholders and scans two spans whatever was uploaded. Only the caller
    knows how many attachments the request actually carried, so it checks here,
    at intake, where the failure can still be answered with a 400.
    """
    declared: dict[str, int] = {}
    for part in parts:
        if part.modality != TEXT:
            declared[part.modality] = declared.get(part.modality, 0) + 1
    for modality in sorted(set(declared) | set(counts)):
        want, got = declared.get(modality, 0), counts.get(modality, 0)
        if want != got:
            raise ValueError(
                f"multimodal input mismatch: the layout declares {want} "
                f"{modality} input(s), the request carries {got}"
            )


def check_plan(plan: list[PromptPart], spans: list[MediaSpan], n_text: int) -> None:
    """Fail loudly when the rendered prompt disagrees with the plan.

    A mismatch means an attachment was dropped or reordered between intake and
    tokenization — the failure this adapter exists to prevent.
    """
    planned = [(p.modality, p.index) for p in plan if p.modality != TEXT]
    scanned = [(s.modality, s.index) for s in spans]
    if planned != scanned:
        raise ValueError(
            f"multimodal placement mismatch: planned {planned}, prompt has {scanned}"
        )
    planned_text = sum(1 for p in plan if p.modality == TEXT)
    if planned_text != n_text:
        raise ValueError(
            f"multimodal placement mismatch: planned {planned_text} text spans, "
            f"prompt has {n_text}"
        )


def as_uint8_chw(image, truncate: bool = False) -> torch.Tensor:
    """``(3, H, W)`` uint8 RGB on the CPU from what the data worker sends: a
    ``(C, H, W)`` tensor, float in [0, 1] (rounded to the nearest level, or
    floored with ``truncate``, as the Qwen3-VL ports were measured with) or
    uint8; or a PIL image or ``(H, W[, C])`` numpy array. A tensor's layout is
    taken as given, not guessed from its shape. Alpha is dropped, gray
    repeated."""
    if not torch.is_tensor(image):
        import numpy as np

        if not isinstance(image, np.ndarray):  # a PIL image
            image = np.asarray(image.convert("RGB"))
        image = torch.from_numpy(np.ascontiguousarray(image))
        if image.dim() == 2:
            image = image[..., None]
        image = image.permute(2, 0, 1)
    if image.dtype.is_floating_point:
        levels = image * 255.0
        image = (levels if truncate else levels.round()).clamp(0, 255).to(torch.uint8)
    image = image.cpu()
    if image.shape[0] == 1:
        image = image.expand(3, -1, -1)
    return image[:3].contiguous()


class BytePatchNormalizer(NamedTuple):
    """Per-column ``mean`` and ``std`` that turn byte patches, cut by a Qwen-VL-style processor with
    ``do_rescale=False, do_normalize=False``, into its normalized pixels (`normalize_byte_patches`): its fused
    rescale and normalize, ``(x - mean / rescale) / (std / rescale)``, element for element. An intake ships the
    bytes, a quarter of the floats, and the vision node normalizes them on its device."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def from_processor(cls, processor) -> BytePatchNormalizer:
        """From the checkpoint's image processor; a patch's columns are channel-major (C x T x P x P)."""
        scale = 1.0 / processor.rescale_factor
        per_channel = processor.temporal_patch_size * processor.patch_size ** 2
        return cls(
            (torch.tensor(processor.image_mean) * scale).repeat_interleave(per_channel),
            (torch.tensor(processor.image_std) * scale).repeat_interleave(per_channel),
        )

    def to(self, device: torch.device | str) -> BytePatchNormalizer:
        return BytePatchNormalizer(self.mean.to(device), self.std.to(device))


def normalize_byte_patches(pixel_values: torch.Tensor, normalizer: BytePatchNormalizer) -> torch.Tensor:
    """Byte patches to the processor's float pixels, by ``normalizer`` on their device. Eager, not in a compiled
    embed, so the arithmetic (a subtract, a true divide) is the processor's exactly."""
    if pixel_values.dtype != torch.uint8:
        # the intake ships bytes; anything else would skip normalization
        raise ValueError(f"vision patches must be uint8, got {pixel_values.dtype}")
    mean, std = normalizer
    return (pixel_values.to(torch.float32) - mean) / std


class MediaRun(NamedTuple):
    """One placeholder's run: ``tokens`` pads, read from encoder ``output``,
    with its ``grid`` (empty without one), made from the request's attachment
    ``source``, its ``(modality, index)``."""

    tokens: int
    output: str
    grid: Sequence[int] = ()
    source: tuple[str, int] | None = None


class MediaPads(NamedTuple):
    """A prompt with each media placeholder expanded to its tokens, and where
    each expanded run sits. The lists run in prompt order, one entry a run:
    the columns of its ``MEDIA_LAYOUT`` (`media_layout`), then the attachment
    each was made from."""

    ids: torch.Tensor
    # the run's first pad position in ``ids``, and its length
    offset: list[int]
    tokens: list[int]
    # the encoder output it is read from, and its grid (empty without one)
    output: list[str]
    grid: list[Sequence[int]]
    source: Sequence[tuple[str, int] | None] = ()


def expand_media_pads(
    ids: torch.Tensor,
    pad_runs: Mapping[int, Sequence[MediaRun]],
    sentinels: Mapping[int, tuple[int, int]] | None = None,
) -> MediaPads:
    """Expand the nth occurrence of each pad id in ``ids`` to its run
    ``pad_runs[pad][n]``, wrapped in ``sentinels[pad]`` when given (a
    template that writes a bare pad, as the processor's ``replace_*_token``
    then wraps it).

    Raises ``ValueError`` when a pad occurs other than once per run: user
    text that spells a placeholder token, or a layout naming an attachment
    the request did not carry. ``ids`` are host ids, straight from the
    tokenizer.
    """
    sentinels = sentinels or {}
    # a loop over the placeholders, not the tokens: a text-only prompt has none
    hits = torch.isin(ids, ids.new_tensor(list(pad_runs))).nonzero().flatten() if pad_runs else ids.new_empty(0)
    seen = dict.fromkeys(pad_runs, 0)
    pieces: list[torch.Tensor] = []
    layout = MediaPads(ids, [], [], [], [], [])
    cursor = size = 0
    for i, token in zip(hits.tolist(), ids[hits].tolist(), strict=True):
        n = seen[token]
        if n >= len(pad_runs[token]):
            raise ValueError(
                f"the prompt holds more placeholders {token} than the "
                f"{len(pad_runs[token])} attachments it has tokens for"
            )
        seen[token] = n + 1
        pieces.append(ids[cursor:i])
        size += i - cursor
        start, end = sentinels.get(token, (None, None))
        if start is not None:
            pieces.append(ids.new_tensor([start]))
            size += 1
        tokens, output, grid, source = pad_runs[token][n]
        tokens = int(tokens)
        layout.offset.append(size)
        layout.tokens.append(tokens)
        layout.output.append(output)
        layout.grid.append(grid)
        layout.source.append(source)
        pieces.append(ids.new_full((tokens,), token))
        size += tokens
        if end is not None:
            pieces.append(ids.new_tensor([end]))
            size += 1
        cursor = i + 1
    short = {pad: (seen[pad], len(r)) for pad, r in pad_runs.items() if seen[pad] != len(r)}
    if short:
        raise ValueError(f"placeholder counts in the prompt (found, expected) per pad id: {short}")
    if not pieces:
        return layout
    return layout._replace(ids=torch.cat([*pieces, ids[cursor:]]))


# ---------------------------------------------------------------------------
# The VLM walk set: `prefill_text` for a text-only prompt; for a prompt with
# media, one walk that runs the encoders of the media it holds, then the LLM
# over the whole prompt as one row; then a `decode` loop. The LLM splices
# each encoder's output in at its pads inside its forward (see
# `SampledTokenDecoder`).
# ---------------------------------------------------------------------------

# the step metadata key of a media walk's layout (`media_layout`)
MEDIA_LAYOUT = "media_layout"
# A media row's encoder rows in prompt order, and its tokens' mask of where they go (`prompt_media`), as its
# ``tensor_inputs`` and its step's packed inputs (`pack_media`) carry them to the splice (`splice_media`)
MEDIA_EMBEDS = "media_embeds"
MEDIA_MASK = "media_mask"


@dataclass(frozen=True)
class MediaEncoder:
    """An encoder node of the media walks, as data.

    ``name`` names the walks (``prefill_vision``, ``prefill_vision_audio``);
    ``node`` reads ``inputs`` and sends the LLM ``output``, one row per token
    of the ``MEDIA_LAYOUT`` runs it fills, in prompt order. The layout, not a
    placeholder id, places each row, so encoders may share a placeholder
    token. ``walk`` names the walk a prompt carrying this medium alone
    prefills on, for a model whose graph already calls it something else
    (walk names are read by configs and metrics).
    """

    name: str
    node: str
    inputs: tuple[str, ...]
    output: str
    walk: str | None = field(default=None, kw_only=True)


def splice_media(embeds: torch.Tensor, mask: torch.Tensor, media: torch.Tensor) -> torch.Tensor:
    """``embeds`` with the nth token that ``mask`` marks replaced by ``media[n]``,
    an index past the end taking the last row. Static shapes and no host sync,
    so it runs inside a captured forward."""
    index = (torch.cumsum(mask, 0) - 1).clamp_(0, media.shape[0] - 1)
    return torch.where(mask[:, None], media[index].to(embeds.dtype), embeds)


def media_rows(layout: Mapping, length: int) -> tuple[torch.Tensor, list[MediaRun]]:
    """A prompt's media placement from its ``MEDIA_LAYOUT``: a host bool mask
    of its ``length`` tokens, True on every run's tokens, and the runs in
    prompt order. The splice reads the encoders' rows in that order
    (`splice_media`)."""
    mask = torch.zeros(length, dtype=torch.bool)
    runs = []
    for offset, tokens, output, grid in zip(
        layout.get("offset", ()), layout.get("tokens", ()), layout.get("output", ()), layout.get("grid", ()),
        strict=True,
    ):
        mask[offset:offset + tokens] = True
        runs.append(MediaRun(tokens, output, grid))
    return mask, runs


def prompt_media(
    layout: Mapping, length: int, inputs: Mapping[str, Sequence[torch.Tensor]], outputs: Sequence[str],
) -> dict[str, torch.Tensor]:
    """A whole media prompt as one row: ``MEDIA_EMBEDS``, the rows of its encoders' ``outputs`` (each the first tensor
    of ``inputs`` under its name) in prompt order, and ``MEDIA_MASK``, the host mask of its ``length`` tokens they
    replace, both laid out from its ``MEDIA_LAYOUT`` (`media_rows`): slices at host offsets, so no device sync. Empty
    when no run takes a row.

    Each output's row count, none when it is missing, is checked against the tokens its runs take, and the runs
    against the tokens they mark, on host values only. A mismatch raises ``ValueError``, which fails this request
    alone: a captured replay would otherwise splice in the previous step's rows, and any step the wrong ones."""
    mask, runs = media_rows(layout, length)
    unknown = {r.output for r in runs} - set(outputs)
    if unknown:
        raise ValueError(f"the prompt's media layout names {sorted(unknown)}, which no encoder of this node sends")
    rows: dict[str, torch.Tensor] = {}
    for output in outputs:
        pads = sum(r.tokens for r in runs if r.output == output)
        found = inputs[output][0].shape[0] if inputs.get(output) else 0
        if found != pads:
            raise ValueError(f"{output} has {found} rows for the prompt's {pads} pads")
        if found:
            rows[output] = inputs[output][0]
    pads, marked = sum(r.tokens for r in runs), int(mask.sum())
    if marked != pads:
        # runs that overlap or end past the prompt: the splice would give some pads another run's rows
        raise ValueError(f"the prompt's media layout places {pads} pads on {marked} of its {length} tokens")
    if not rows:
        return {}
    if len(rows) == 1:
        # one encoder's runs read its output whole, in order
        (embeds,) = rows.values()
    else:
        # each run takes the next rows of its encoder's output, in prompt order; a run of no tokens takes none
        # (its encoder may send none)
        cursor = dict.fromkeys(rows, 0)
        pieces = []
        for r in runs:
            if r.tokens:
                at = cursor[r.output]
                pieces.append(rows[r.output][at:at + r.tokens])
                cursor[r.output] += r.tokens
        embeds = torch.cat(pieces)
    return {MEDIA_EMBEDS: embeds, MEDIA_MASK: mask}


def pack_media(inputs: Sequence[ARNodeInputs], device: torch.device) -> dict[str, torch.Tensor]:
    """A step's ``MEDIA_EMBEDS``, its rows' in row order as `splice_media`'s cumulative mask count reads them, and its
    ``MEDIA_MASK`` over the step's tokens on ``device``: one host mask and one copy. Each of the step's ``inputs``
    holds a prompt's `prompt_media` in its ``tensor_inputs``, or a chunk's part of it
    (`SampledTokenDecoder.split_inputs` cuts the embeds and the mask with the row), or none: a row without media (a
    decode or text row) masks none of its ``input_seq_len`` tokens. The mask comes back even when no row has media,
    all False, so a captured replay never splices in the rows a previous step left in its static buffer."""
    embeds: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    plain = 0
    for row in inputs:
        mask = row.tensor_inputs.get(MEDIA_MASK)
        if mask is None:
            plain += row.input_seq_len
            continue
        if plain:
            masks.append(torch.zeros(plain, dtype=torch.bool))
            plain = 0
        masks.append(mask)
        embeds.append(row.tensor_inputs[MEDIA_EMBEDS])
    if plain or not masks:
        masks.append(torch.zeros(plain, dtype=torch.bool))
    out = {MEDIA_EMBEDS: embeds[0] if len(embeds) == 1 else torch.cat(embeds)} if embeds else {}
    out[MEDIA_MASK] = to_device_nonblocking(masks[0] if len(masks) == 1 else torch.cat(masks), device)
    return out


def vision_encoder() -> MediaEncoder:
    """The ``vision_encoder`` node every VLM here declares."""
    return MediaEncoder("vision", "vision_encoder", ("pixel_values",), "vision_embeds")


def media_walk_name(encoders: Sequence[MediaEncoder]) -> str:
    if len(encoders) == 1 and encoders[0].walk is not None:
        return encoders[0].walk
    return "prefill_" + "_".join(e.name for e in encoders)


def media_walk_names(encoders: Sequence[MediaEncoder]) -> list[str]:
    """One walk per non-empty subset of ``encoders``, in declaration order."""
    return [
        media_walk_name([e for i, e in enumerate(encoders) if mask >> i & 1])
        for mask in range(1, 1 << len(encoders))
    ]


def media_layout(pads: MediaPads) -> dict[str, list]:
    """A media walk's ``MEDIA_LAYOUT`` step metadata, columnar: each run's
    ``offset`` and ``tokens``, the encoder ``output`` it is read from, and
    its ``grid`` (``PreparedMedia.grids``; ``[]`` for media without one).
    Plain lists: it rides the step's control message, so every node of the
    walk reads it on the host (`media_grids`)."""
    return {
        "offset": list(pads.offset),
        "tokens": list(pads.tokens),
        "output": list(pads.output),
        "grid": [[int(v) for v in grid] for grid in pads.grid],
    }


def media_grids(layout: Mapping, output: str) -> list[tuple[int, ...]]:
    """The grid of each run a ``MEDIA_LAYOUT`` fills from encoder output
    ``output``, in prompt order."""
    return [
        tuple(grid) for grid, out in zip(layout.get("grid", ()), layout.get("output", ()), strict=True)
        if out == output
    ]


def encoded_media(layout: Mapping, cached_prefix: int) -> Mapping:
    """``layout``, a prompt's ``MEDIA_LAYOUT``, without the runs that end within its first ``cached_prefix`` tokens,
    which the LLM's prefix cache holds: what the encoder encodes and the LLM takes rows for. A run cached in part stays,
    whole."""
    if not cached_prefix:
        return layout
    # the runs are in prompt order, so the ones left out come first
    cached = sum(
        offset + tokens <= cached_prefix for offset, tokens in zip(layout["offset"], layout["tokens"], strict=True)
    )
    return {name: column[cached:] for name, column in layout.items()}


def media_encoders(encoders: Sequence[MediaEncoder], layout: Mapping) -> list[MediaEncoder]:
    """The encoders a prompt's ``MEDIA_LAYOUT`` runs, in declaration order:
    those whose output fills one of its runs. Both the prefill walk and
    the KV layout read this, so they name the same walk."""
    outputs = set(layout.get("output", ()))
    return [e for e in encoders if e.output in outputs]


def media_walks(
    max_iters: int, encoders: Sequence[MediaEncoder] = (), text: bool = True, node: str = "LLM",
    async_scheduling: bool = True,
) -> dict[str, GraphSection]:
    """``prefill_text`` (unless ``text`` is False), one media walk per subset
    of ``encoders``, and ``decode``, over the decoder ``node`` and the
    encoders. ``max_iters`` bounds the decode loop; it is a safety bound, not
    the per-request budget. ``async_scheduling`` False plans each of ``node``'s
    steps after the last one's postprocess (`GraphNode.enable_async_scheduling`)."""

    def emit_first_token() -> GraphEdge:
        return GraphEdge(
            next_node=EMIT_TO_CLIENT, name="new_token", persist=True, output_modality="text",
        )

    walks: dict[str, GraphSection] = {}
    if text:
        walks[PREFILL_TEXT] = GraphNode(
            name=node, input_names=["text_inputs"], outputs=[emit_first_token()],
            enable_async_scheduling=async_scheduling,
        )
    for mask in range(1, 1 << len(encoders)):
        present = [e for i, e in enumerate(encoders) if mask >> i & 1]
        nodes = [
            GraphNode(
                name=e.node, input_names=list(e.inputs),
                outputs=[GraphEdge(next_node=node, name=e.output)],
            )
            for e in present
        ]
        walks[media_walk_name(present)] = Sequential([
            nodes[0] if len(nodes) == 1 else Parallel(nodes),
            GraphNode(
                name=node,
                input_names=["text_inputs", *(e.output for e in present)],
                outputs=[emit_first_token()],
                enable_async_scheduling=async_scheduling,
            ),
        ])
    walks["decode"] = Loop(
        name="decode_loop",
        section=GraphNode(
            name=node,
            input_names=["text_inputs"],
            outputs=[
                GraphEdge(next_node=node, name="text_inputs"),
                GraphEdge(next_node=EMIT_TO_CLIENT, name="text_inputs", output_modality="text"),
            ],
            enable_async_scheduling=async_scheduling,
        ),
        max_iters=max_iters,
        outputs=[],
    )
    return walks


def text_combined_walks(node: str = "LLM") -> dict[str, dict[str, set[str]]]:
    """Text prefill and decode rows of the decoder ``node`` share a step."""
    return {node: {MIXED: {PREFILL_TEXT, "decode"}}}


def media_prefill_step(
    signals: dict[str, list[TensorPointerInfo]],
    encoders: Sequence[MediaEncoder],
    layout: dict | None = None,
    *,
    model_name: str,
    text: bool = True,
) -> WalkStep:
    """The one prefill walk a request runs over its whole prompt
    (``text_inputs``, one tensor), marked `FINAL_PREFILL`: with media in its
    ``layout``, the walk over the encoders it runs (`media_encoders`), which
    carries the layout; without, ``prefill_text``, which a graph built with
    ``text`` False (`media_walks`) does not have."""
    texts = signals.get("text_inputs", [])
    if not texts:
        # the conductor answers this with a 400
        raise ValueError(
            f"{model_name} has nothing to prefill: the request carries no "
            f"{sorted(signals) or 'inputs'}. An empty prompt cannot be served."
        )
    if len(texts) != 1:
        # the model's intake renders one prompt; the conductor answers this with a 400
        raise ValueError(f"{model_name} got a prompt as {len(texts)} text tensors, not the one whole prompt")
    present = media_encoders(encoders, layout or {})
    if not present:
        sent = sorted(name for e in encoders for name in e.inputs if signals.get(name))
        if sent:
            # a text prefill would drop them
            raise ValueError(f"{model_name} got {sent} with no media layout to place them by")
        if not text:
            needs = " or ".join(e.name for e in encoders)
            raise ValueError(f"{model_name} needs {needs}; it takes no text-only prompt")
        return WalkStep(PREFILL_TEXT, step_metadata={FINAL_PREFILL: True})
    return WalkStep(media_walk_name(present), step_metadata={MEDIA_LAYOUT: layout or {}, FINAL_PREFILL: True})
