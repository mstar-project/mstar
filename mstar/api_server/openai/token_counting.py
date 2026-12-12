"""Prompt token counting for ``/v1/messages/count_tokens``."""

from __future__ import annotations

import asyncio

from mstar.utils.threads import ThreadPool

# count_tokens renders and tokenizes on these threads, matching mstar-server's
# permits (anthropic::COUNTING): a flood of counts waits here rather than
# filling the executor every to_thread call shares.
COUNT_THREADS = 8
_counting = ThreadPool(max_workers=COUNT_THREADS, thread_name_prefix="mstar-count")


async def on_counting_threads(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_counting, fn, *args)


def prompt_tokens(model, text, input_modalities, output_modalities, prompt_parts, model_kwargs) -> int:
    """The tokens ``model`` renders a submission's prompt to, as the data worker
    would, but past its serving limit too (``GlmPrompt.count_prompt_tokens``,
    as only the GLMs serve these routes): a client counts to learn whether a
    conversation still fits. ``mstar-server`` counts with this over the bridge."""
    return model.count_prompt_tokens(
        text, input_modalities, output_modalities, prompt_parts=prompt_parts,
        **(model_kwargs or {}),
    )
