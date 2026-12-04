"""Hy4-flash through the engine's per-step cycle on CPU, reduced config, fp32: the real submodule, handles and
resources (two MLA latent pools, the MLA resource on its torch fallback with the sinks from its log-sum-exp, the
window read's DSA resource, the index's DSA resource, both position resources, the Engram history's pool), against
a recompute of the whole sequence each token with the engine replaced by explicit attention and the indexer's picks
ranked one row at a time. A prompt long enough for the window (8) to cut and the indexer (top 16, groups of 4) to
select in the prefill, prefilled in one step and decoded one token a step, then two requests batched, must give the
recompute's logits (fp32 tolerance) and tokens. Two gloo ranks loading the same weights through the real loader must
give the one-rank model's logits."""
from __future__ import annotations

import contextlib
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources import StepContext
from mstar.model.hy4_flash.components import attention as hattn
from mstar.model.hy4_flash.components.engram import ngram_ids
from mstar.model.hy4_flash.components.language_model import Hy4FlashForCausalLM
from mstar.model.hy4_flash.config import (
    ENGRAM_HIST,
    INDEX,
    KV_SPARSE,
    KV_SWA,
    SAMPLER,
    SPARSE_ATTN,
    SWA_ATTN,
    Hy4FlashConfig,
)
from mstar.model.hy4_flash.hy4_flash_model import Hy4FlashModel
from mstar.model.hy4_flash.submodules import Hy4FlashLLMSubmodule
from mstar.model.submodule_base import ModelInputsFromEngine, engine_step
from mstar.model.utils import process_weights_after_loading

flashinfer_testing = pytest.importorskip("mstar.model.glm52.tests.testing")

PAGE, PAGES = 8, 32
# fp32 on both sides; the engine sums attention in another order (pages, gathered picks, the sink from the LSE)
TOL = dict(rtol=1e-4, atol=1e-4)


class _Recording(flashinfer_testing.GreedySampler):
    """Greedy, keeping the logits of each step it samples."""

    def __init__(self):
        super().__init__()
        self.logits = []

    def sample(self, request_ids, logits, **kwargs):
        self.logits.append(logits.detach().clone())
        return super().sample(request_ids, logits, **kwargs)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    flashinfer_testing.install_cpu_rope(monkeypatch)


def _cfg() -> Hy4FlashConfig:
    return Hy4FlashConfig.reduced(max_seq_len=128)


def _model(cfg: Hy4FlashConfig, raw: bool = False) -> Hy4FlashForCausalLM:
    """Every parameter randomized, then (unless ``raw``) the loader's finishing step (absorbed MLA, hash multipliers,
    router)."""
    model = Hy4FlashForCausalLM(cfg)
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        if "norm" in name or name.endswith("pre_gamma"):
            p.data.normal_(1.0, 0.02)
        elif name.endswith("hc_base") or name.endswith("hc_head_base"):
            p.data.normal_(0.0, 0.5)
        elif name.endswith(("gate.weight", "e_score_correction_bias")):
            p.data.normal_(0.0, 1.0)
        else:
            p.data.normal_(0.0, 0.08)
    for layer in model.model.layers:
        if layer.engram_layer is not None:
            layer.engram_layer.lookup_table.data = torch.randint(0, 300, (cfg.engram_lookup_table_size,),
                                                                 dtype=torch.int32)
    if not raw:
        process_weights_after_loading(model, torch.device("cpu"))
    return model.eval()


def _checkpoint_of(model: Hy4FlashForCausalLM) -> dict[str, torch.Tensor]:
    """An unprocessed TP1 model's parameters under the checkpoint's names: the gated MLPs' gate and up halves apart,
    the Engram table under its embedding's name."""
    out = {}
    for name, p in model.named_parameters():
        t = p.detach().clone()
        if name.endswith(".gate_up_proj.weight"):
            out[name.replace(".gate_up_proj.", ".gate_proj.")], out[name.replace(".gate_up_proj.", ".up_proj.")] = (
                t.chunk(2, 0))
        elif name.endswith(".multi_head_embedding.weight"):
            out[name.replace(".multi_head_embedding.weight", ".multi_head_embedding.embedding.weight")] = t
        else:
            out[name] = t
    return out


def _resources(cfg: Hy4FlashConfig, rids: list[str]):
    from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager
    from mstar.engine.resources.base import EngineResourceInfo
    from mstar.engine.resources.dsa.paged import PagedDSAManager
    from mstar.engine.resources.kv import manager as manager_mod
    from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.engine.resources.position.manager import RopeManager
    from mstar.engine.resources.recurrent.pool import RecurrentStatePool
    from mstar.engine.resources.runner import StepRunner
    from mstar.engine.state.adapters import node_resources

    model = Hy4FlashModel("", config_variant="reduced", tokenizer_mode="byte")
    model.config = cfg
    specs = {spec.resource_key: spec for spec in node_resources(model)}
    device = torch.device("cpu")

    class _Replanned(FlashInferMLAManager):
        @property
        def uses_kernel(self) -> bool:
            return True

    stub = manager_mod.KVTransferManager
    manager_mod.KVTransferManager = flashinfer_testing._StubTransferManager
    resources = {}
    try:
        for kv_name, attn_name, layers, heads in ((KV_SPARSE, SPARSE_ATTN, cfg.sparse_layers, cfg.num_attention_heads),
                                                  (KV_SWA, SWA_ATTN, cfg.swa_layers, cfg.swa_num_attention_heads)):
            kv_cfg = PagedKVConfig(
                num_layers=len(layers), num_kv_heads=1, head_dim=cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                max_seq_len=cfg.max_seq_len, max_num_pages=PAGES, page_size=PAGE, num_qo_heads=heads,
                layout=KVLayout.MLA, kv_lora_rank=cfg.kv_lora_rank, qk_rope_head_dim=cfg.qk_rope_head_dim,
            )
            resources[kv_name] = KVManager(cfg=kv_cfg, name=kv_name, joint_comm_group=None,
                                           transfer_engine_info=None, device=device, dtype=torch.float32)
            resources[attn_name] = _Replanned(kv_cache=kv_name, device=device, dtype=torch.float32,
                                              kv_config=kv_cfg, sm_scale=specs[attn_name].config.sm_scale)
    finally:
        manager_mod.KVTransferManager = stub
    for pos in ("sparse_pos", "swa_pos"):
        resources[pos] = RopeManager(config=dataclasses.replace(specs[pos].config, rope_dtype=torch.float32),
                                     device=device, max_seq_len=cfg.max_seq_len)
    for key in (f"{SWA_ATTN}.window", INDEX):
        # the paged DSA resources as the contract specifies them, over the pools above
        resources[key] = PagedDSAManager(specs[key].config, page_size=PAGE, num_pages=PAGES, max_len=cfg.max_seq_len,
                                         device=device, dtype=torch.float32)
    resources[ENGRAM_HIST] = RecurrentStatePool(device=device, config=specs[ENGRAM_HIST].config, name=ENGRAM_HIST,
                                                info=EngineResourceInfo(device=device, compute_dtype=torch.float32))
    resources[SAMPLER] = _Recording()
    runner = StepRunner(resources, node_resources={"LLM": list(resources)})
    for rid in rids:
        runner.ingest_request(rid)
    return model, resources, runner


class _Driver:
    def __init__(self, sub: Hy4FlashLLMSubmodule, cfg: Hy4FlashConfig, rids: list[str]):
        from mstar.engine.state.adapters import node_handles
        from mstar.engine.state.state_op import bind_state_ops

        self.sub = sub
        model, self.resources, self.runner = _resources(cfg, rids)
        handles = node_handles(model, "LLM", self.resources)
        bind_state_ops(handles)
        sub.bind_node_state(handles)

    def step(self, walk: str, batch: dict[str, torch.Tensor]) -> dict[str, tuple[int, torch.Tensor]]:
        """Each request's token and the logits it was drawn from."""
        rids = list(batch)
        infos = {rid: SimpleNamespace(request_id=rid, graph_walk=walk, max_tokens=64,
                                      dynamic_loop_iter_counts={}) for rid in rids}
        inputs = [self.sub.prepare_inputs(walk, infos[rid], {"text_inputs": [batch[rid]]}) for rid in rids]
        step = engine_step(self.sub, graph_walk=walk, request_ids=rids, inputs=inputs)
        ctx = StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False)
        assert flashinfer_testing.open_step(self.runner, step, ctx).ok
        engine_inputs = ModelInputsFromEngine(request_ids=rids, per_request_info=infos, resources=self.resources,
                                              step=step)
        kw = self.sub.preprocess(walk, engine_inputs, inputs)
        out = self.sub.forward_batched(walk, engine_inputs, **kw)
        flashinfer_testing.close_step(self.runner, step)
        tokens = out.row_outputs["new_token"].reshape(-1).tolist()
        logits = self.resources[SAMPLER].logits[-1]
        return {rid: (tok, logits[i]) for i, (rid, tok) in enumerate(zip(rids, tokens, strict=True))}


@contextlib.contextmanager
def _explicit_attention(cfg: Hy4FlashConfig, n: int):
    """The model's handle calls answered by explicit attention over everything written this forward: one
    prefill of the whole sequence, causal, window or selected, with the sinks; GPT-J RoPE in fp32; the indexer's
    picks ranked row by row, without the DSA resource's code."""
    rows = {}

    def rope_fn(h, q, k, at=None):
        def rot(x):
            inv = 1.0 / (h.theta ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
            f = at.float()[:, None] * inv[None]
            cos, sin = f.cos().repeat_interleave(2, -1), f.sin().repeat_interleave(2, -1)
            while cos.dim() < x.dim():
                cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            r = x[..., :16].float()
            out = x.clone()
            out[..., :16] = (r * cos + torch.stack((-r[..., 1::2], r[..., 0::2]), -1).flatten(-2) * sin).to(x.dtype)
            return out
        return rot(q), (None if k is None else rot(k))

    def add_read(h, layer, q, keep=None, ckv=None, kpe=None, q_pe=None, selected=None, sinks=None):
        lat = torch.cat([ckv, kpe], -1).float()
        query = torch.cat([q, q_pe], -1).float()
        s = torch.einsum("thd,kd->thk", query, lat) * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5
        t = torch.arange(n)
        allowed = t[None] <= t[:, None]
        if h.window:
            allowed &= t[None] > t[:, None] - cfg.sliding_window
        if selected is not None:
            picked = torch.zeros_like(allowed)
            for r in range(n):
                picked[r, selected[r][selected[r] >= 0].long()] = True
            allowed &= picked
        s = s.masked_fill(~allowed[:, None], float("-inf"))
        p = torch.cat([s, sinks.view(1, -1, 1).expand(n, -1, 1)], -1).softmax(-1)[..., :-1]
        return torch.einsum("thk,kd->thd", p, lat[:, :q.shape[-1]])

    class _Index:
        def __init__(self):
            self.keys = {}

        def add(self, layer, k, pool):
            self.keys[int(layer)], self.pool = k, pool

        def read(self, layer, q, weights):
            """Row r: its ``count/g - 1`` best complete runs before its own (a tie to the earlier run), then its own
            run up to r; a run's score is ``sum_h w[r, h] * relu(q[r, h] . pooled run)``."""
            g, count = cfg.index_group, cfg.index_topk
            runs = n // g
            pooled = self.pool(self.keys[int(layer)][:runs * g].view(runs, g, -1), torch.arange(runs) * g).float()
            picks = torch.full((n, count), -1, dtype=torch.long)
            for r in range(n):
                own = r // g
                score = [float((weights[r].float() * (q[r].float() @ pooled[j]).relu()).sum()) for j in range(own)]
                best = sorted(range(own), key=lambda j: (-score[j], j))[:count // g - 1]
                row = [j * g + o for j in best for o in range(g)] + [p for p in range(own * g, own * g + g) if p <= r]
                picks[r, :len(row)] = torch.tensor(row)
            return picks

    saved = (hattn.rope, hattn.add_read, hattn.selects)
    from mstar.model.components import mla
    saved_mla = mla.rope
    hattn.rope = mla.rope = rope_fn
    hattn.add_read = add_read
    hattn.selects = lambda h: n > cfg.index_topk
    try:
        yield SimpleNamespace(sparse=SimpleNamespace(theta=cfg.rope_theta, window=False),
                              swa=SimpleNamespace(theta=cfg.swa_rope_theta, window=True), index=_Index(), rows=rows)
    finally:
        hattn.rope, hattn.add_read, hattn.selects = saved
        mla.rope = saved_mla


def _whole_sequence(model: Hy4FlashForCausalLM, cfg: Hy4FlashConfig, seq: list[int]) -> torch.Tensor:
    """Every position's logits of ``seq`` in one forward, the engine replaced by explicit attention."""
    n = len(seq)
    with _explicit_attention(cfg, n) as fake:
        saved = []
        for layer in model.model.layers:
            attn = layer.self_attn
            saved.append((attn.state, attn.index))
            attn.state = fake.sparse if attn.kind == "sparse" else fake.swa
            attn.index = fake.index if attn.compressed_indexer is not None else None
            if attn.compressed_indexer is not None:
                attn.compressed_indexer.kv = attn.state
        try:
            ids = torch.tensor(seq)
            pos = torch.arange(n)
            ngrams = ngram_ids(ids, torch.full((1, 2), cfg.engram_pad_id), torch.zeros_like(ids), pos, pos,
                               cfg.engram_pad_id)
            with torch.no_grad():
                return model(ids, pos, ngrams, ids != cfg.engram_pad_id)
        finally:
            for layer, (state, index) in zip(model.model.layers, saved, strict=True):
                layer.self_attn.state, layer.self_attn.index = state, index
                if layer.self_attn.compressed_indexer is not None:
                    layer.self_attn.compressed_indexer.kv = state


def _recompute(model: Hy4FlashForCausalLM, cfg: Hy4FlashConfig, prompt: list[int], steps: int
               ) -> list[tuple[int, torch.Tensor]]:
    """Greedy tokens, each with its logits, by recomputing the whole sequence for each one."""
    seq = list(prompt)
    out = []
    for _ in range(steps):
        logits = _whole_sequence(model, cfg, seq)
        out.append((int(logits[-1].argmax()), logits[-1]))
        seq.append(out[-1][0])
    return out


def _engine(model, cfg, prompts: dict[str, list[int]], steps: int) -> dict[str, list[tuple[int, torch.Tensor]]]:
    sub = Hy4FlashLLMSubmodule(model, cfg)
    driver = _Driver(sub, cfg, list(prompts))
    emitted = {rid: [] for rid in prompts}
    last = driver.step("prefill", {rid: torch.tensor(p) for rid, p in prompts.items()})
    for rid, got in last.items():
        emitted[rid].append(got)
    for _ in range(steps - 1):
        last = driver.step("decode", {rid: torch.tensor([emitted[rid][-1][0]]) for rid in prompts})
        for rid, got in last.items():
            emitted[rid].append(got)
    return emitted


def _same(got: list[tuple[int, torch.Tensor]], want: list[tuple[int, torch.Tensor]]) -> None:
    assert [tok for tok, _ in got] == [tok for tok, _ in want]
    torch.testing.assert_close(torch.stack([lg for _, lg in got]), torch.stack([lg for _, lg in want]), **TOL)


def test_the_engine_gives_what_a_whole_sequence_recompute_gives():
    """A 20-token prompt decoded to 30 tokens: the window cuts from position 8, and the indexer selects from 16, in
    the prefill's rows past it and in every decode step."""
    cfg = _cfg()
    model = _model(cfg)
    prompt = (torch.arange(20) * 7 % 400 + 5).tolist()
    want = _recompute(model, cfg, prompt, 10)
    assert len({tok for tok, _ in want}) > 3, "a degenerate stream compares nothing"
    _same(_engine(model, cfg, {"r0": prompt}, 10)["r0"], want)


def test_a_batch_gives_what_each_request_gives_alone():
    """One request past the indexer's count and one short of the window, prefilled together: the short one's rows
    take the selected and gathered paths too."""
    cfg = _cfg()
    model = _model(cfg)
    prompts = {"a": (torch.arange(20) * 7 % 400 + 5).tolist(), "b": (torch.arange(5) * 11 % 400 + 9).tolist()}
    alone = {rid: _engine(model, cfg, {rid: p}, 8)[rid] for rid, p in prompts.items()}
    together = _engine(model, cfg, prompts, 8)
    for rid in prompts:
        _same(together[rid], alone[rid])


_SEQ = (torch.arange(24) * 13 % 400 + 7).tolist()


def _tp_cfg(world: int) -> Hy4FlashConfig:
    """The reduced config with a head of each kind per rank at least: at 8 ranks one sparse and one SWA head, one
    expert per rank, and the Engram tables (420 and 508 rows) in shards of 53 and 64 with a short last one."""
    cfg = _cfg()
    return dataclasses.replace(cfg, num_attention_heads=8, swa_num_attention_heads=8) if world > 2 else cfg


def _tp_worker(rank: int, world: int, store: str, ckpt: str, out_dir: str, expert_parallel: bool) -> None:
    """One TP rank: the TP1 checkpoint through the real loader, then ``_SEQ``'s logits."""
    from datetime import timedelta

    import torch.distributed as dist

    from mstar.distributed.communication import CommGroup
    from mstar.model.hy4_flash.weight_loader import STACKED_PARAMS, remapper
    from mstar.model.loader.base import load_weights_into

    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    torch.set_num_threads(1)
    try:
        group = CommGroup(rank, rank, list(range(world)))
        group.device_group = dist.group.WORLD
        cfg = dataclasses.replace(_tp_cfg(world), expert_parallel=expert_parallel)
        model = Hy4FlashForCausalLM(cfg, comm_group=group)
        load_weights_into(model, torch.load(ckpt).items(), stacked_params=STACKED_PARAMS,
                          name_remapper=remapper(cfg.num_hidden_layers), strict=True)
        process_weights_after_loading(model, torch.device("cpu"))
        with pytest.MonkeyPatch.context() as patch:
            flashinfer_testing.install_cpu_rope(patch)
            torch.save(_whole_sequence(model.eval(), cfg, _SEQ), f"{out_dir}/{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world, expert_parallel", [(2, True), (2, False), (8, True)],
                         ids=["tp2_ep", "tp2_tp_experts", "tp8_ep"])
def test_tp_ranks_give_the_tp1_logits(tmp_path, world, expert_parallel):
    """Gloo ranks: heads, sinks, the gate and o_proj split, the sandwich norms reducing the partials, the routed
    experts split by expert (EP, the default) or by intermediate slice, the shared expert and layer 0's MLP by slice,
    the Engram tables by row, the vocabulary by slice; every position's logits equal the TP1 model's, past the window
    and with the indexer selecting."""
    import torch.multiprocessing as mp

    cfg = _tp_cfg(world)
    raw = _model(cfg, raw=True)
    torch.save(_checkpoint_of(raw), tmp_path / "ckpt.pt")
    process_weights_after_loading(raw, torch.device("cpu"))
    want = _whole_sequence(raw, cfg, _SEQ)
    mp.spawn(_tp_worker, args=(world, str(tmp_path / "store"), str(tmp_path / "ckpt.pt"), str(tmp_path),
                               expert_parallel), nprocs=world)
    for rank in range(world):
        torch.testing.assert_close(torch.load(tmp_path / f"{rank}.pt"), want, **TOL)
