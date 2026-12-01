"""The LM's frames driven without a server: over dense attention, or over the served state (paged KV, FlashInfer
attention, RoPE, samplers and the token cache), built from the model's declarations as a worker builds them."""

import socket
from types import SimpleNamespace

import torch

from mstar.model.personaplex import config as cfg
from mstar.model.submodule_base import ARNodeInputs, ModelInputsFromEngine


class DenseFrames:
    """One request's frames over dense attention (or any backend with ``advance``), holding its cache itself."""

    def __init__(self, sub, backend):
        self.sub, self.backend, self.rows = sub, backend, None

    def conditioning(self, frames):
        (frame,) = frames
        self.sub.lm.temporal.forward_embeddings(frame.embeds, self.backend, text_logits=False)
        self.backend.advance()
        self.rows = type(frame.rows)(*(field.to(self.sub.get_device()) for field in frame.rows))

    def generate(self, user, walk=cfg.GENERATE_WALK):
        del walk
        frame = self.sub.generate_frame(
            self.rows, user, self.backend, lambda x: x.argmax(-1), lambda x, _step: x.argmax(-1)
        )
        self.backend.advance()
        self.rows = frame.rows
        return frame


class DeclaredState:
    """One node's declared state over real resources, built as a worker builds them, and its handles bound into the
    node's submodule. A step is declared by the submodule, then admitted, planned, opened, committed and closed in the
    engine's order (`run`)."""

    def __init__(self, declarations, node, sub, device, *, kernel_settings=None, request_configs=None,
                 transfer=False):
        from mstar.engine.resources.base import EngineResourceInfo, build_resource
        from mstar.engine.resources.runner import StepRunner
        from mstar.engine.state.adapters import StateSetup, build_specs, node_handles, sampling_configs
        from mstar.model.personaplex.personaplex_model import node_precision

        self.node, self.sub = node, sub
        self.setup = StateSetup()
        specs = [spec for spec in build_specs(declarations, kernel_settings=kernel_settings or {}, setup=self.setup)
                 if node in spec.nodes]
        by_key = {spec.resource_key: spec for spec in specs}
        # the node's dtype as the worker gives it, so a declaration that leaves its dtype to the node fails here too
        dtype = node_precision(node).compute_dtype
        info = {"device": torch.device(device), "compute_dtype": dtype, "node_dtypes": {node: dtype}}
        if transfer:
            from mstar.communication.tensors import LocalTransferEngine
            from mstar.engine.resources.kv.transfer import TransferEngineInfo

            host = socket.gethostname()
            info["transfer_engine_info"] = TransferEngineInfo("numerical-oracle", host, LocalTransferEngine(host))
        self.resources = {
            spec.resource_key: build_resource(
                spec, EngineResourceInfo(**info, dependencies={k: by_key[k] for k in spec.depends_on()}),
            )
            for spec in specs
        }
        for key, spec in by_key.items():
            if spec.depends_on():
                self.resources[key].bind_dependencies({dep: self.resources[dep] for dep in spec.depends_on()})
        self.runner = StepRunner(self.resources)
        self.request_configs = sampling_configs(request_configs or {}, declarations)
        self.handles = node_handles(SimpleNamespace(declare_state=lambda: declarations), node, self.resources,
                                    setup=self.setup)
        sub.bind_node_state(self.handles)
        self.request_ids: list = []

    def add(self, rid, configs=None):
        self.runner.ingest_request(rid, {**self.request_configs, **(configs or {})})
        self.setup.host_fields.open(rid)
        self.request_ids.append(rid)

    def remove(self, rid):
        self.runner.remove_request(rid)
        self.setup.host_fields.remove_request(rid)
        self.sub.cleanup_request(rid)
        self.request_ids.remove(rid)

    def close(self):
        for rid in list(self.request_ids):
            self.remove(rid)

    def declare(self, walk, rids, inputs, ctx=None):
        """The submodule's step for ``rids``, expanded as the engine expands it, admitted and planned."""
        from mstar.engine.resources.step import StepContext
        from mstar.model.submodule_base import engine_step

        step = engine_step(self.sub, walk, list(rids), list(inputs))
        step.set_ctx(ctx or StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False))
        outcome = self.runner.admit(step)
        assert outcome.ok and outcome.ready, outcome
        self.runner.plan(step)
        return step

    def run(self, step, forward):
        """``forward()`` between the step's calls opening and closing, then the commit, in the engine's order."""
        step.begin_calls()
        try:
            out = forward()
            step.check_calls()
            self.runner.commit(step)
            step.commit_calls()
        finally:
            step.end_calls()
        return out

    def engine_inputs(self, step):
        return ModelInputsFromEngine(request_ids=list(step.ctx.request_ids), per_request_info={}, resources={},
                                     step=step)


class ResourceBackend:
    """The LM over its served state, one step at a time over ``request_ids``: each step is the submodule's own
    ``preprocess`` and forward, so a parity run checks what the server runs."""

    def __init__(self, model, sub, request_ids=(), device="cuda:0"):
        from mstar.engine.resources.kv.config import KVReqConfig

        self.sub = sub
        configs = model.get_request_resource_configs(["audio"], ["audio"], {"greedy": True})
        configs[cfg.LM_KV] = KVReqConfig(needed_labels=["main"], prefix_cache=False)
        self.state = DeclaredState(model.declare_state(), cfg.LM_NODE, sub, device,
                                   kernel_settings=model.kernel_settings(), request_configs=configs, transfer=True)
        self.step_rids: list = []
        for rid in request_ids:
            self.add(rid)

    @property
    def request_ids(self):
        return self.state.request_ids

    def _run(self, walk, request_ids, inputs):
        self.step_rids = list(request_ids or self.request_ids)
        step = self.state.declare(walk, self.step_rids, inputs)
        engine = self.state.engine_inputs(step)

        def forward():
            staged = self.sub.preprocess(walk, engine, inputs)
            if len(inputs) > 1:
                return self.sub.forward_batched(walk, engine, **staged)
            return self.sub.forward(walk, engine, **staged)

        return self.state.run(step, forward)

    def conditioning(self, frames, request_ids=None):
        """One conditioning step over ``frames``, one for each of ``request_ids``."""
        inputs = [ARNodeInputs(input_embeds=f.embeds, input_seq_len=1, tensor_inputs=f.rows._asdict()) for f in frames]
        self._run(cfg.CONDITIONING_WALK, request_ids, inputs)

    def generate(self, user, walk=cfg.GENERATE_WALK, request_ids=None, sample_text=None, sample_depth=None):
        """One generate step through the submodule's forward. The frame its ``generate_frame`` returned is kept for
        the caller's diagnostics, and ``sample_text`` / ``sample_depth`` stand in for its draws (each must draw
        through `sample_text` / `sample_depth`, the handles' calls)."""
        inputs = [ARNodeInputs(input_seq_len=1, tensor_inputs={"user_frame": user[i : i + 1]})
                  for i in range(user.shape[0])]
        original, kept = self.sub.generate_frame, {}

        def observed(rows, user_frame, backend, text, depth):
            kept["frame"] = original(rows, user_frame, backend, sample_text or text, sample_depth or depth)
            return kept["frame"]

        self.sub.generate_frame = observed
        try:
            self._run(walk, request_ids, inputs)
        finally:
            del self.sub.generate_frame
        return kept["frame"]

    def add(self, rid):
        self.state.add(rid)

    def remove(self, rid):
        self.state.remove(rid)

    def close(self):
        self.state.close()

    def sample_text(self, logits):
        from mstar.engine.state import sample

        return sample(self.state.handles[cfg.TEXT_SAMPLER], logits.float())

    def sample_depth(self, logits, index):
        del index
        from mstar.engine.state import sample

        return sample(self.state.handles[cfg.DEPTH_SAMPLER], logits.float())
