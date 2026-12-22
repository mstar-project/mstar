"""How a model on the paged DSA prefills a long prompt.

A prompt longer than one step's tokens prefills in chunks, each landing its latents and index keys before the next
reads them. A chunk's rows fit one sparse plan, so a chunk is `sparse_mla.MAX_ROWS` tokens.

`DSAManager.can_replay_step` checks whether the step can use a captured prefill.
"""

from mstar.engine.resources.dsa.sparse_mla import MAX_ROWS

PREFILL_CHUNK_TOKENS = MAX_ROWS
