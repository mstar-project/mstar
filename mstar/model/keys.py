"""State names and walk names the shared model scaffolds read.

A model that builds on `SampledTokenDecoder` or `PackedBlockLoopEncoder`
declares its state under these names. Kept free of imports, so a model's
config module can name them without loading torch or the engine.
"""

KV_CACHE = "kv_cache"
ROPE = "rope"
SAMPLER = "sampler"
# a vision tower's patches, and their cacheless attention, a read of them
VISION_TOKENS = "vision_tokens"
VISION_ATTN = "vision_attn"
# a text-only prompt's prefill walk, in a `MultimodalDecoderModel`'s graph
PREFILL_TEXT = "prefill_text"
# text prefill and decode rows batched in one step (`Model.get_combined_graph_walks`)
MIXED = "mixed"
