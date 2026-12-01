"""The PersonaPlex decoder node driven outside a server, chunk by chunk, as the codec partition drives it:
admit, plan, forward and commit over a real ``mimi_state`` Value, then postprocess."""

from types import SimpleNamespace

import torch

from mstar.model.personaplex import config as cfg


def schedule_sizes(total: int) -> list[int]:
    """The chunk sizes the stream releases for ``total`` frames (the last one short), plus an empty final
    chunk when ``total`` ends on a chunk boundary."""
    sizes, done, full = [], 0, 0
    ramp = list(cfg.STREAM_CHUNK_SCHEDULE)
    while done < total:
        full = ramp.pop(0) if ramp else cfg.STREAM_CHUNK_FRAMES
        sizes.append(min(full, total - done))
        done += sizes[-1]
    if not sizes or sizes[-1] == full:  # a full last chunk leaves before the stream ends
        sizes.append(0)
    return sizes


class DecoderDriver:
    """One decoder node over its ``mimi_state`` Value, declared from the decoder's own state blocks (so a test's tiny
    codec fits), built and stepped as a worker does (`DeclaredState`)."""

    def __init__(self, decoder, max_slots: int = 16):
        from benchmark.personaplex.resources import DeclaredState
        from mstar.engine.state import Entry, TensorType, Value

        entry = Entry({name: TensorType(shape, dtype=dtype)
                       for name, (shape, dtype) in decoder.incremental.state_blocks().items()},
                      host={cfg.MIMI_EMITTED: int})
        value = Value(cfg.MIMI_STATE, nodes={cfg.MIMI_DECODER_NODE}, layers={0}, entry=entry)
        self.decoder = decoder
        self.state = DeclaredState([value], cfg.MIMI_DECODER_NODE, decoder, decoder.get_device(),
                                   kernel_settings={cfg.MIMI_STATE: {"max_slots": max_slots}})

    def add(self, rid):
        self.state.add(rid)

    def remove(self, rid):
        self.state.remove(rid)

    def prepare(self, rid, num_samples, frames, final=False):
        """``frames`` (each ``[1, 8, 1]``) as the stream hands them over; None when there is nothing to run."""
        info = SimpleNamespace(step_metadata={"num_samples": num_samples}, rid_handle=rid)
        inputs = {"agent_frame": [torch.stack(frames) if len(frames) > 1 else frames[0]]} if frames else {}
        return self.decoder.prepare_inputs(cfg.CODEC_WALK, info, inputs, is_final_stream_chunk=final)

    def step(self, rids, node_inputs, batched=None) -> dict[str, torch.Tensor]:
        """One step over ``rids`` (each already prepared), in the engine's order; each row's emitted audio."""
        rids, node_inputs = list(rids), list(node_inputs)
        step = self.state.declare(cfg.CODEC_WALK, rids, node_inputs)
        engine = self.state.engine_inputs(step)

        def forward():
            staged = self.decoder.preprocess(cfg.CODEC_WALK, engine, node_inputs)
            if batched if batched is not None else len(rids) > 1:
                rows = self.decoder.forward_batched(cfg.CODEC_WALK, engine, **staged).row_outputs["audio_output"]
                return {rid: {"audio_output": [rows[i : i + 1]]} for i, rid in enumerate(rids)}
            return {rids[0]: self.decoder.forward(cfg.CODEC_WALK, engine, **staged)}

        outputs = self.state.run(step, forward)
        for rid, node in zip(rids, node_inputs, strict=True):
            self.decoder.postprocess(rid, None, outputs[rid], inputs=node)
        return {rid: outputs[rid]["audio_output"][0] for rid in rids}


def stream_decode(decoder, frames, info, rid="decode", sizes=None, driver=None):
    """Feed ``frames`` (each ``[1, 8, 1]``) through the decoder node in chunks of ``sizes`` (default: the
    stream's schedule); the last chunk is the final one. Returns the joined PCM."""
    sizes = schedule_sizes(len(frames)) if sizes is None else sizes
    assert sum(sizes) == len(frames), (sizes, len(frames))
    driver = driver or DecoderDriver(decoder)
    driver.add(rid)
    pieces, start = [], 0
    for i, size in enumerate(sizes):
        group = frames[start : start + size]
        start += size
        node = driver.prepare(rid, int(info.step_metadata["num_samples"]), group, final=i == len(sizes) - 1)
        if node is not None:
            pieces.append(driver.step([rid], [node])[rid])
    driver.remove(rid)
    return torch.cat(pieces, -1)
