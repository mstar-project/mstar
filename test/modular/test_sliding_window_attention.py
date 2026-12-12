"""Window and softmax-scale plumbing on CPU, plus single-GPU numerical and replay tests that
check FlashInfer against an explicit FP32 PyTorch attention reference."""

import importlib.util
import itertools
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import torch
import yaml

from mstar.engine.resources.attn import wrappers
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    CrossAttentionConfig,
    CrossAttentionSpec,
    derive_kv_groups,
)
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.workspace import WorkspacePool
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import (
    DEFAULT_PAGE_SIZE,
    KVGroup,
    KVLayout,
    KVReqConfig,
    KVSpec,
    KVStep,
    PagedKVConfig,
    PrefixSpan,
    RetentionPolicy,
    StreamLayout,
)
from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.sequence_shard import COPIED
from mstar.engine.resources.spec import CombinedSplit, resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext, SubmoduleStep
from mstar.testing_utils.resource import StubResource

# A captured plan stages its host arrays behind a CUDA event.
CAPTURED = (False, True) if torch.cuda.is_available() else (False,)


def geometry(max_seq_len=64):
    return PagedKVConfig(num_layers=1, num_qo_heads=4, num_kv_heads=2, head_dim=128,
                         max_seq_len=max_seq_len, page_size=16, max_num_pages=6)


WINDOW = 4


def window_pool(sliding=(1, 2), **geometry):
    """By default layer 0 full, layers 1 and 2 keeping a window of 4 as an attention over the
    pool declares them: their pages hold 8 tokens."""
    cfg = PagedKVConfig(**{**dict(num_layers=3, num_qo_heads=4, num_kv_heads=2, head_dim=128,
                                  max_seq_len=64, page_size=16, max_num_pages=6), **geometry})
    resolve_spec_dependencies([
        KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg),
        AttentionSpec(resource_key="local", nodes={"LLM"},
                      config=AttentionConfig("kv", sliding_window=WINDOW, layers=sliding)),
        AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig("kv")),
    ])
    return cfg


def build_manager(window, device="cpu", backend=AttnBackend.FLASHINFER, kv_config=None, **config):
    """An attention over ``kv_config``, or over a fresh one-layer pool as long as the window,
    which then keeps every token, so the window only masks."""
    kv = KVSpec(resource_key="kv", nodes={"LLM"}, config=kv_config or geometry(window or 64))
    spec = AttentionSpec(resource_key="attn", nodes={"LLM"},
                         config=AttentionConfig("kv", backend=backend, sliding_window=window, **config))
    if kv_config is None:
        resolve_spec_dependencies([kv, spec])
    return AttentionManager.build(spec, EngineResourceInfo(
        device=torch.device(device), dependencies={"kv": kv}, compute_dtype=torch.bfloat16,
    ))


def context(lengths, query_lengths, captured=False, preplan=False):
    # Deliberately noncontiguous pages, with distinct streams for two requests.
    pages = ([3, 0], [4, 1])
    views = [SequenceView(f"r{i}", "main", list(pages[i][: (n + 15) // 16]), n, q)
             for i, (n, q) in enumerate(zip(lengths, query_lengths, strict=True))]
    plan = KVPlanOutput(build_paged_indptrs(views, 16), views)
    walk = "decode" if all(q == 1 for q in query_lengths) else "prefill"
    lease = SlotLease(0, BucketKey(walk, len(lengths), sum(query_lengths))) if captured else None
    return StepContext(tuple(v.request_id for v in views), walk, 0, False,
                       is_preplan=preplan, slot_lease=lease, plan_results={"kv": {"main": plan}})


class SlidingWindowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "1"}))
        self.fake = SimpleNamespace(
            BatchPrefillWithPagedKVCacheWrapper=MagicMock(side_effect=lambda *a, **kw: MagicMock()),
            BatchDecodeWithPagedKVCacheWrapper=MagicMock(side_effect=lambda *a, **kw: MagicMock()),
        )
        self.enterContext(patch.dict("sys.modules", {"flashinfer": self.fake}))

    def test_window_validation(self):
        for value in (0, -1, True, False, 4.0, "4"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "sliding_window"):
                AttentionConfig("kv", sliding_window=value)
        for value in (None, 1, 4):
            self.assertEqual(AttentionConfig("kv", sliding_window=value).sliding_window, value)

    def test_unsupported_backend_fails_before_dependency_access(self):
        # MLA reads sm_scale but not the window
        cases = [(AttnBackend.FLASHINFER_MLA, "sliding_window")] + [
            (backend, name)
            for backend in (AttnBackend.DENSE, AttnBackend.FLEX, AttnBackend.XPU_PAGED)
            for name in ("sliding_window", "sm_scale")
        ]
        for backend, name in cases:
            config = AttentionConfig("kv", backend=backend, **{name: 4})
            spec = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=config)
            with self.subTest(backend=backend, config=name), \
                    self.assertRaisesRegex(ValueError, f"{backend.name}.*ignores {name}"):
                AttentionManager.build(spec, EngineResourceInfo(device=torch.device("cpu")))

    def test_window_and_scale_change_the_fingerprint(self):
        plain = build_manager(None)
        keys = {m.fingerprint() for m in (plain, build_manager(4), build_manager(None, sm_scale=0.25))}
        self.assertEqual(len(keys), 3)
        # neither declared: the base's key, which every existing model already has
        self.assertEqual(plain.fingerprint(), AttentionManager.fingerprint(plain))

    def test_mixed_wrapper_hands_the_scale_to_both_halves(self):
        workspaces = WorkspacePool(torch.device("cpu"), size_mb=1)
        mixed = wrappers.FlashInferMixedWrapper(
            decode_workspace=workspaces.get("decode"), prefill_workspace=workspaces.get("prefill"),
            num_qo_heads=4, num_kv_heads=2,
            head_dim=128, page_size=16, batch_size=2, max_total_tokens=8, max_num_pages=8,
            max_prefill_rows=1, device=torch.device("cpu"), sm_scale=0.5,
        )
        for half in (mixed._decode, mixed._prefill):
            self.assertEqual(half.sm_scale, 0.5)

    def test_unbounded_dense_backend_and_fallback_are_unchanged(self):
        module = "mstar.engine.resources.attn.dense"
        with patch(f"{module}._fa3_unavailable_reason", return_value=None), \
                patch(f"{module}.DenseAttentionManager") as constructor:
            self.assertIs(build_manager(None, backend=AttnBackend.DENSE), constructor.return_value)
        with patch(f"{module}._fa3_unavailable_reason", return_value="test"), \
                patch(f"{module}._warn_dense_fallback"):
            manager = build_manager(None, backend=AttnBackend.DENSE)
        self.assertIsInstance(manager, FlashInferManager)
        self.assertEqual(manager._window_left, -1)

    def test_both_wrappers_receive_window_and_scale_and_reuse_plans(self):
        for (window, expected), scale in itertools.product(((None, -1), (1, 0), (4, 3)), (None, 0.25)):
            for captured in CAPTURED:
                for query_lengths in ([7, 5], [1, 1]):
                    with self.subTest(window=window, scale=scale, captured=captured, queries=query_lengths):
                        manager = build_manager(window, sm_scale=scale)
                        ctx = context([7, 5], query_lengths, captured)
                        manager.plan(AttentionStep(), ctx)
                        wrapper = manager._current_plan_states["main"]
                        kwargs = wrapper.attn_wrapper.plan.call_args.kwargs
                        self.assertEqual(kwargs["window_left"], expected)
                        self.assertEqual(kwargs["sm_scale"], scale)
                        self.assertEqual(wrapper.accelerator_graph, captured)
                        manager.plan(AttentionStep(), ctx)
                        self.assertIs(manager._current_plan_states["main"], wrapper)
                        self.assertEqual(wrapper.attn_wrapper.plan.call_count, 2)

    def test_noncausal_rejected_even_when_promoting_preplan(self):
        """A window FlashInfer counts back from each query would see later keys on a non-causal step: refused, ahead
        of a pending pre-plan's promotion. A draft block's window (`block_queries`) plans each query as a row."""
        for block_queries in (False, True):
            with self.subTest(block_queries=block_queries):
                manager = build_manager(4, block_queries=block_queries)
                if block_queries:
                    manager.plan(AttentionStep(causal=False), context([7, 5], [7, 5]))
                    args = manager._current_plan_states["main"].attn_wrapper.plan.call_args.kwargs
                    self.assertEqual(args["window_left"], 3)
                    continue
                ctx = context([7, 5], [1, 1], captured=True, preplan=True)
                manager.plan(AttentionStep(), ctx)
                ctx.is_preplan = False
                with self.assertRaisesRegex(ValueError, "causal"):
                    manager.plan(AttentionStep(causal=False), ctx)
                planned = manager._preplan_states["main"]
                manager.plan(AttentionStep(), ctx)
                self.assertIs(manager._current_plan_states["main"], planned)
                self.assertEqual(planned.attn_wrapper.plan.call_count, 1)

    def test_a_draft_blocks_window_plans_a_copied_step_of_a_sharded_node(self):
        """A step the node's sequence shard copies (`COPIED`) splits no label, so a draft block's window plans it."""
        manager = build_manager(4, block_queries=True)
        manager._shard_key, manager._shard = "shard", object()
        ctx = context([7, 5], [7, 5])
        ctx.plan_results["shard"] = COPIED
        manager.plan(AttentionStep(causal=False), ctx)
        self.assertIn("main", manager._current_plan_states)

    def test_unbounded_noncausal_prefill_still_supported(self):
        manager = build_manager(None)
        manager.plan(AttentionStep(causal=False), context([7, 5], [7, 5]))
        args = manager._current_plan_states["main"].attn_wrapper.plan.call_args.kwargs
        self.assertFalse(args["causal"])
        self.assertEqual(args["window_left"], -1)

    def test_two_attention_resources_plan_and_commit_one_kv_resource(self):
        ctx = context([7, 5], [7, 5])
        kv_output = ctx.plan_results.pop("kv")

        class RecordingKV(StubResource):
            plans = 0
            commits = 0

            @property
            def supports_preplan(self):
                return True

            def plan(self, step, ctx):
                self.plans += 1
                return kv_output

            def commit(self, step, ctx):
                self.commits += 1

        kv = RecordingKV()
        local, global_ = build_manager(4), build_manager(None)
        runner = StepRunner({"local": local, "global": global_, "kv": kv})
        step = SubmoduleStep(steps={"kv": KVStep(), "local": AttentionStep(), "global": AttentionStep()})
        step.set_ctx(ctx)
        runner.plan(step)
        runner.commit(step)
        self.assertEqual((kv.plans, kv.commits), (1, 1))
        for manager, expected in ((local, 3), (global_, -1)):
            args = manager._current_plan_states["main"].attn_wrapper.plan.call_args.kwargs
            self.assertEqual(args["window_left"], expected)
            self.assertIs(args["paged_kv_indices"], kv_output["main"].cpu_indptrs.paged_kv_indices)

    def test_window_pool_attention_reads_its_group(self):
        pool = window_pool()
        full_ctx, window_ctx = context([7, 5], [7, 5]), context([7, 5], [7, 5])
        plans = KVPlanOutputs(full_ctx.plan_results["kv"], later_groups=(window_ctx.plan_results["kv"],))
        for window, expected in ((None, full_ctx), (WINDOW, window_ctx)):
            with self.subTest(window=window):
                manager = build_manager(window, kv_config=pool, layers=(1, 2) if window else None)
                self.assertEqual(manager._wrapper_kv_kwargs["page_size"], 8 if window else 16)
                self.assertEqual(manager._wrapper_kv_kwargs["max_num_pages"], pool.num_units)
                manager.plan(AttentionStep(), StepContext(
                    ("r0", "r1"), "prefill", 0, False, plan_results={"kv": plans},
                ))
                args = manager._current_plan_states["main"].attn_wrapper.plan.call_args.kwargs
                self.assertIs(
                    args["paged_kv_indices"],
                    expected.plan_results["kv"]["main"].cpu_indptrs.paged_kv_indices,
                )

    def test_capture_bound_holds_a_full_pool_and_padding_rows(self):
        """The full group's capture bound covers a real row holding most of the pool plus
        padding rows naming a sink page per page of their span."""
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.engine.resources.attn.base import captured_page_capacity
        from mstar.engine.resources.kv.manager import KVManager
        from mstar.engine.resources.kv.transfer import TransferEngineInfo

        cfg = window_pool(num_qo_heads=1, num_kv_heads=1, head_dim=4, max_seq_len=1024, max_num_pages=8)
        kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None,
                       transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
                       device=torch.device("cpu"), dtype=torch.float32)
        kv.ingest_request("r")
        while kv._arena.num_free > 3:
            step, ctx = KVStep(segments=(Segment("r", "main", 16),)), StepContext(("r",), "walk", 0, False)
            self.assertTrue(kv.admit(step, ctx).ok)
            kv.plan(step, ctx)
            kv.commit(step, ctx)
        pads = ("p0", "p1", "p2")
        step = KVStep(segments=(Segment("r", "main", 1),) + tuple(Segment(p, "main", 4 * 16) for p in pads))
        ctx = StepContext(("r",), "walk", 0, False)
        ctx.set_padded_rids(("r", *pads))
        self.assertTrue(kv.admit(step, ctx).ok)
        named = sum(len(v.page_idxs) for v in kv._sequence_views(list(step.segments), ctx=ctx))
        num_tokens = sum(s.span for s in step.segments)
        self.assertLessEqual(named, captured_page_capacity(len(step.segments), num_tokens, cfg, cfg.groups[0]))

    def test_a_window_pool_allots_every_group(self):
        """A request is allotted its prompt's pages in every group, so one that fits only if the
        window's pages went uncounted waits; once the prompt is written, the window's share drops
        to the pages it holds, and the waiting request fits."""
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.engine.resources.kv import manager as manager_mod
        from mstar.engine.resources.kv.manager import KVManager, RoomMark
        from mstar.engine.resources.kv.transfer import TransferEngineInfo

        # 17 arena pages for requests; a 48-token prompt takes 3 of the full layer and 6 of the window
        cfg = window_pool(num_qo_heads=1, num_kv_heads=1, head_dim=4)
        layout = StreamLayout(spans=(PrefixSpan(48, 48, "walk"),), growth=(("loop", 1),))
        self.assertEqual(cfg.request_pages, 17)
        self.assertEqual(KVReqConfig(kv_layout={"main": layout}).pages(None, {"loop": 0}, cfg), 9)
        # the window's pages peak at the prompt's 6, all a stream of 48 tokens holds, while the full layer's grow
        self.assertEqual(KVReqConfig(kv_layout={"main": layout}).pages(None, {"loop": 32}, cfg), 5 + 6)
        self.enterContext(patch.object(manager_mod, "_DEBUG_ASSERTS", True))
        kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None,
                       transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
                       device=torch.device("cpu"), dtype=torch.float32)
        for rid in ("a", "b"):
            kv.ingest_request(rid, KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": 16}))
            kv.ask(rid, "LLM", "walk")
        self.assertIsNone(kv.reserve("a", "LLM", "walk", None))
        self.assertIsInstance(kv.reserve("b", "LLM", "walk", None), RoomMark)
        for span in (32, 16, *[1] * 16):
            step, ctx = KVStep(segments=(Segment("a", "main", span),)), StepContext(("a",), "walk", 0, False)
            self.assertTrue(kv.admit(step, ctx).ok)
            kv.plan(step, ctx)
            kv.commit(step, ctx)
            if span == 32:
                # the prompt's second chunk still needs the pages the window released
                self.assertIsInstance(kv.reserve("b", "LLM", "walk", None), RoomMark)
            elif span == 16:
                # a holds 3 pages of the full layer and 1 of the window
                self.assertIsNone(kv.reserve("b", "LLM", "walk", None))
        kv.remove_request("a")
        # an admit unwound gives back the pages it took in each group
        free = kv._arena.num_free
        step, ctx = KVStep(segments=(Segment("b", "main", 48),)), StepContext(("b",), "walk", 0, False)
        self.assertTrue(kv.admit(step, ctx).ok)
        self.assertEqual(free - kv._arena.num_free, 9)
        kv.rollback_admit(step, ctx)
        self.assertEqual(kv._arena.num_free, free)

    def test_a_chunked_window_pool_allots_its_window_and_a_chunk(self):
        """Where each step of the prompt's walk writes at most a chunk (`PagedKVConfig.max_chunk_tokens`), a window
        group holds its window and a chunk, not the whole prompt. The allotment counts that, so two requests that
        fit the pool only that way are both allotted; a chunked row reserves the rest of its walk in the full layer
        alone, each later chunk's window pages come back from the pages the window released, and once the prompt is
        written the window's share drops to the pages it holds. A pool that keeps no allotments (a follower)
        reserves the whole walk in its window too, and a refusal is sized as each pool reserves."""
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.engine.resources.kv import manager as manager_mod
        from mstar.engine.resources.kv.manager import KVManager
        from mstar.engine.resources.kv.transfer import TransferEngineInfo
        from mstar.engine.resources.step import ALL_SET, AdmitRuntimeError, AllocationFailed

        cfg = window_pool(num_qo_heads=1, num_kv_heads=1, head_dim=4)
        window = cfg.groups[1]
        layout = StreamLayout(spans=(PrefixSpan(48, 48, "walk"),), growth=(("loop", 1),))
        other = StreamLayout(spans=(PrefixSpan(48, 48, "other"),), growth=(("loop", 1),))
        cfg.max_chunk_tokens = {"walk": 16}
        kept = window.retention.max_pages(window.page_size, 16)
        self.assertLess(kept, 6)
        # 3 pages of the full layer, and the window's budget, a page of overrun and a 16-token chunk
        self.assertEqual(KVReqConfig(kv_layout={"main": layout}).pages(None, {"loop": 0}, cfg), 3 + kept)
        # a walk with no bound still writes its whole prompt in one step
        self.assertEqual(KVReqConfig(kv_layout={"main": other}).pages(None, {"loop": 0}, cfg), 9)
        self.enterContext(patch.object(manager_mod, "_DEBUG_ASSERTS", True))

        def manager(cfg, leads=True):
            return KVManager(cfg=cfg, name="kv", joint_comm_group=None, leads=leads,
                             transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
                             device=torch.device("cpu"), dtype=torch.float32)

        def chunk(rid, span, after=0):
            step, ctx = KVStep(segments=(Segment(rid, "main", span),)), StepContext((rid,), "walk", 0, False)
            ctx.chunk_tokens_after = {rid: after}
            ctx.reserve_whole_prefill = ALL_SET
            return step, ctx

        kv = manager(cfg)
        for rid in ("a", "b"):
            kv.ingest_request(rid, KVReqConfig(kv_layout={"main": layout}, loop_caps={"loop": 16}))
            kv.ask(rid, "LLM", "walk")
        self.assertIsNone(kv.reserve("a", "LLM", "walk", None))
        self.assertIsNone(kv.reserve("b", "LLM", "walk", None))
        # a step past the bound would take room no allotment holds
        with self.assertRaisesRegex(AssertionError, "past the 16-token chunk"):
            kv.admit(*chunk("a", 32, after=16))

        def run(rid, span, after=0):
            step, ctx = chunk(rid, span, after)
            self.assertTrue(kv.admit(step, ctx).ok)
            stream = kv._streams[rid]["main"]
            self.assertLessEqual(len(stream.group(1).page_indices), kept)
            kv.plan(step, ctx)
            kv.commit(step, ctx)
            return stream

        for done in (0, 16, 32):
            for rid in ("a", "b"):
                allotted = kv._allotments[rid].pages
                stream = run(rid, 16, after=32 - done)
                # the first chunk reserves the whole prompt in the full layer, and no more after
                self.assertEqual(len(stream.page_indices), 3)
                # and what the prompt holds comes out of its allotment
                self.assertLessEqual(kv._held(rid), allotted)
        for rid in ("a", "b"):
            self.assertEqual(kv._allotments[rid].pages, kv._held(rid))
        for _ in range(16):
            for rid in ("a", "b"):
                run(rid, 1)

        # A 96-token prompt's first chunk, refused: it needs 6 pages of the full layer and, in a pool that keeps
        # allotments, 2 of the window, so it is retried; a follower's window takes all 12, past the pool's 17.
        long = window_pool(num_qo_heads=1, num_kv_heads=1, head_dim=4, max_seq_len=128)
        long.max_chunk_tokens = {"walk": 16}
        for leads, refusal in ((True, AllocationFailed), (False, AdmitRuntimeError)):
            with self.subTest(leads=leads):
                pool = manager(long, leads)
                pool.ingest_request("c")
                step, ctx = chunk("c", 16, after=80)
                short = AllocationFailed(message="", pages_short=1, label="main", request_id="c")
                self.assertIsInstance(pool._sized_refusal(step, ctx, short), refusal)

    def test_the_window_models_prompts_run_within_their_allotments(self):
        """command_a_plus, glimmer and ripple at their layers, windows and pages (configs/*.yaml), and the chunk budget
        each deployment cuts prompts by (`bound_window_chunks`): none for the first two, whose prompts run whole, and
        ripple's own policy for `prefill_text` under configs/ripple_65b_tp2.yaml. As many near-context prompts as the
        pool allots, a count each model keeps, run their steps interleaved, each admitted and holding no more than its
        allotment, which is at most the whole-prompt one."""
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.engine.resources.kv import manager as manager_mod
        from mstar.engine.resources.kv.manager import KVManager
        from mstar.engine.resources.kv.transfer import TransferEngineInfo
        from mstar.engine.resources.step import ALL_SET
        from mstar.model.base import bound_window_chunks
        from mstar.model.ripple.ripple_model import RippleModel

        self.enterContext(patch.object(manager_mod, "_DEBUG_ASSERTS", True))
        # layers, of them sliding, window, max_seq_len, max_num_pages, the model and serving config that cut its
        # prompts, prompts admitted
        models = {
            "command_a_plus": (32, 24, 4096, 65536, 8192, None, 16),
            "glimmer": (52, 39, 2048, 32768, 2048, None, 8),
            "ripple": (80, 64, 1024, 131072, 2048, (RippleModel, "ripple_65b_tp2.yaml"), 9),
        }
        for name, (layers, sliding, window, max_seq_len, max_num_pages, deployment, admitted) in models.items():
            with self.subTest(name):
                cfg = PagedKVConfig(num_layers=layers, num_qo_heads=1, num_kv_heads=1, head_dim=2,
                                    max_seq_len=max_seq_len, max_num_pages=max_num_pages)
                cfg.keep_window(window, tuple(range(sliding)))
                prompt = max_seq_len - 1024
                layout = {"main": StreamLayout((PrefixSpan(prompt, prompt, "prefill_text"),),
                                               growth=(("decode", 1),))}
                request = KVReqConfig(kv_layout=layout, loop_caps={"decode": 1024})
                whole = request.pages(None, {"decode": 1024}, cfg)
                if deployment is not None:
                    model_cls, serving = deployment
                    model = model_cls.__new__(model_cls)
                    # Building the walks also reads the sampler and sliding layers from the declaration.
                    model.config = SimpleNamespace(
                        max_position_embeddings=max_seq_len, num_hidden_layers=layers,
                        is_sliding=tuple(i < sliding for i in range(layers)), sliding_window=window,
                        num_attention_heads=1, num_key_value_heads=1, head_dim=2, rope_theta=10000.0,
                        vocab_size=100352,
                    )
                    serving = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / serving).read_text())
                    bound_window_chunks(model, serving, [KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)])
                chunk = cfg.max_chunk_tokens.get("prefill_text")
                self.assertLessEqual(request.pages(None, {"decode": 1024}, cfg), whole)
                kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None,
                               transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
                               device=torch.device("cpu"), dtype=torch.bfloat16)
                rids = []
                while True:
                    rid = f"r{len(rids)}"
                    kv.ingest_request(rid, KVReqConfig(kv_layout=layout, loop_caps={"decode": 1024}))
                    kv.ask(rid, "LLM", "prefill_text")
                    if kv.reserve(rid, "LLM", "prefill_text", None) is not None:
                        break
                    rids.append(rid)
                self.assertEqual((chunk, len(rids)), (deployment and 2048, admitted))
                step = chunk or prompt
                for done in range(0, prompt, step):
                    for rid in rids:
                        kv_step = KVStep(segments=(Segment(rid, "main", min(step, prompt - done)),))
                        ctx = StepContext((rid,), "prefill_text", 0, False)
                        ctx.chunk_tokens_after = {rid: max(prompt - done - step, 0)}
                        ctx.reserve_whole_prefill = ALL_SET
                        self.assertTrue(kv.admit(kv_step, ctx).ok)
                        self.assertLessEqual(kv._held(rid), kv._allotments[rid].pages)
                        kv.plan(kv_step, ctx)
                        kv.commit(kv_step, ctx)

    def test_spans_one_chunked_step_writes_hold_what_one_span_of_their_length_does(self):
        """Text around an attachment, one step of a chunked walk, holds a 1024-token window and an 8192-token chunk of
        128-token pages as one span of its length does: a span's scratch counts with its chunk's writes, not with every
        earlier span of the step. And a scratch written early holds no more than the stream has written by then: under
        an 8192-token window, 4096 tokens of it after the first 6000 hold 79 pages, fewer than the 129 of a chunk."""
        window, chunks = RetentionPolicy(context_budget=1024), {"walk": 8192}
        for scratch, want in ((0, 73), (256, 75)):
            with self.subTest(scratch=scratch):
                one = StreamLayout(spans=(PrefixSpan(64128, 64128, "walk", scratch=scratch),))
                two = StreamLayout(spans=(
                    PrefixSpan(64000, 64000, "walk"), PrefixSpan(128, 128, "walk", scratch=scratch, opens_step=False),
                ))
                self.assertEqual(two.pages({}, 128, window, chunks), want)
                self.assertEqual(one.pages({}, 128, window, chunks), 73)
        early = StreamLayout(spans=(
            PrefixSpan(6000, 6000, "walk"), PrefixSpan(64000, 64000, "walk", scratch=4096, opens_step=False),
        ))
        self.assertEqual(early.pages({}, 128, RetentionPolicy(context_budget=8192), chunks), 129)

    def test_a_deployment_bounds_a_window_pool_s_steps_by_its_chunk_budget(self):
        """`bound_window_chunks` sets each walk's chunk budget on a window pool, as a worker cuts the walk's rows
        (`ChunkingManagement.max_chunk_tokens`): the larger of the walk's budget and that of the combined walk it
        also runs in, none where the serving config or sequence parallelism leaves its prompts whole, and none on a
        pool whose nodes don't each admit for themselves."""
        from mstar.model.base import bound_window_chunks
        from mstar.model.submodule_base import ChunkingPolicy

        graph = SimpleNamespace(get_nodes=lambda: {"LLM"})

        class Model:
            def chunking_policy_of(self):
                return {
                    ("LLM", "prefill"): ChunkingPolicy(walks=("prefill",), chunkable=True, max_batch_tokens=64),
                    ("LLM", "mixed"): ChunkingPolicy(max_batch_tokens=96),
                }

            def get_graph_walk_graphs(self):
                return {"prefill": graph, "decode": graph}

            def combined_walk_of(self):
                return {("LLM", "prefill"): "mixed", ("LLM", "decode"): "mixed"}

        group = {"node_names": ["LLM"], "ranks": [0]}
        for extra, leader, want in (
            ({}, None, {"prefill": 96}),
            ({"max_batch_tokens": {"LLM": {"mixed": 32}}}, None, {"prefill": 64}),
            ({"max_batch_tokens": {"LLM": 32}}, None, {"prefill": 32}),
            ({"max_batch_tokens": {"LLM": None}}, None, {}),
            ({"node_groups": [{**group, "ranks": [0, 1], "sp_size": 2}]}, None, {}),
            ({}, "LLM", {}),
        ):
            with self.subTest(extra=extra, leader=leader):
                spec = KVSpec(resource_key="kv", nodes={"LLM"}, config=window_pool(), leader=leader)
                bound_window_chunks(Model(), {"node_groups": [group], **extra}, [spec])
                self.assertEqual(spec.config.max_chunk_tokens, want)

    def test_capacity_benchmark_counts_what_admission_lets_in(self):
        """At one rank `benchmark/kv_capacity.py` stops at the request admission makes wait. A
        request's window gives its pages back once its prompt is written, so one rank lets in
        what the pages hold, as above one rank, where nothing allots."""
        from benchmark import kv_capacity

        def requests(shards):
            cfg = window_pool(num_qo_heads=1, num_kv_heads=1, head_dim=4)
            return kv_capacity.fill(cfg, 64, shards=shards, decode=16, device="cpu")["requests"]

        self.assertEqual([requests(1), requests(2)], [2, 2])

    def test_capacity_benchmark_finds_the_pool_a_model_declares_as_state(self):
        """Command A+ declares its KV pool through `declare_state`, and `benchmark/kv_capacity.py` once read only the
        specs a model wrote by hand, so it raised for every Command A+ config."""
        from benchmark import kv_capacity

        fixture = Path(__file__).resolve().parents[2] / "mstar/model/command_a_plus/tests/fixtures/tiny_config.json"
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(fixture.read_text())
            config = Path(directory) / "serving.yaml"
            config.write_text(yaml.safe_dump({
                "model": "command_a_plus", "model_kwargs": {"max_seq_len": 64},
                "resources": {"kv_cache": {"max_num_pages": 32}},
                "node_groups": [{"node_names": ["LLM"], "ranks": [0, 1], "tp_size": 2}],
            }))
            cfg, _, _, shards = kv_capacity.kv_configs(config, model_path=directory)
        self.assertEqual([g.layers for g in cfg.groups], [(3,), (0, 1, 2)], "layers 0 to 2 keep a window")
        self.assertEqual((cfg.max_num_pages, cfg.num_kv_heads, shards), (32, 1, 2), "the YAML's pool, one rank of two")

    def test_window_pool_refusals(self):
        # what depends on the device is refused as the attention builds: FlashInfer's fa3 is SM90's only
        with self.assertRaises(ValueError):
            build_manager(WINDOW, kv_config=window_pool(), layers=(1, 2), flashinfer_backend="trtllm-gen")
        ampere = SimpleNamespace(cuda_capability=lambda device=None: (8, 0))
        with patch("mstar.engine.resources.attn.base.current_platform", ampere), self.assertRaises(ValueError):
            build_manager(WINDOW, kv_config=window_pool(), layers=(1, 2), flashinfer_backend="fa3")
        # the backend as it resolves, whatever was declared when the pool resolved
        with self.assertRaisesRegex(ValueError, "flashinfer"):
            build_manager(None, kv_config=window_pool(), backend=AttnBackend.DENSE)
        # a window over a pool its specs never resolved would plan as if it kept every page
        with self.assertRaisesRegex(ValueError, "resolve"):
            build_manager(WINDOW, kv_config=geometry(), layers=(0,))
        # a window beside a host tier turns the prefix cache off, unless the serving config asked for it
        cfg = PagedKVConfig(num_layers=2, num_qo_heads=4, num_kv_heads=2, head_dim=128,
                            max_seq_len=64, page_size=16, max_num_pages=6, cpu_offload_pages=2)
        cfg.apply_yaml_overrides(prefix_cache=True)
        with self.assertRaisesRegex(ValueError, "prefix_cache"):
            resolve_spec_dependencies([
                KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg),
                AttentionSpec(resource_key="local", nodes={"LLM"},
                              config=AttentionConfig("kv", sliding_window=WINDOW, layers=(1,))),
                AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig("kv")),
            ])
        for layers in ((), (1, 1)):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, "layers"):
                AttentionConfig("kv", sliding_window=WINDOW, layers=layers)
        with self.assertRaisesRegex(ValueError, "layers"):
            AttentionConfig("kv", layers=(1,))

        def attn(key, **config):
            return AttentionSpec(resource_key=key, nodes={"LLM"}, config=AttentionConfig("kv", **config))

        local, full = attn("local", sliding_window=WINDOW, layers=(1, 2)), attn("full")
        # the rest, before anything builds
        for name, readers, shape in (
            ("a layer declared twice", [local, full, attn("other", sliding_window=WINDOW, layers=(2,))], {}),
            ("a layer past the pool", [attn("local", sliding_window=WINDOW, layers=(1, 3)), full], {}),
            ("two windows", [local, full, attn("other", sliding_window=16, layers=(0,))], {}),
            ("a window of every layer", [attn("local", sliding_window=WINDOW, layers=(0, 1, 2)), full], {}),
            ("a window without layers", [attn("local", sliding_window=WINDOW), full], {}),
            ("full layers no attention reads", [local], {}),
            ("another backend", [local, attn("full", backend=AttnBackend.DENSE)], {}),
            ("cross attention", [local, full, CrossAttentionSpec(resource_key="cross", nodes={"LLM"},
                                                                 config=CrossAttentionConfig("kv", "kv"))], {}),
            ("an MLA pool", [local, full], dict(layout=KVLayout.MLA, kv_lora_rank=64, qk_rope_head_dim=64)),
            ("a window alone over an MLA pool", [attn("local", sliding_window=WINDOW)],
             dict(layout=KVLayout.MLA, kv_lora_rank=64, qk_rope_head_dim=64)),
        ):
            cfg = PagedKVConfig(**{**dict(num_layers=3, num_kv_heads=2, head_dim=128, max_seq_len=64,
                                          page_size=16), **shape})
            specs = {"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)} | {r.resource_key: r for r in readers}
            with self.subTest(name):
                self.assertTrue(derive_kv_groups("kv", cfg, specs))
                self.assertEqual(len(cfg.groups), 1)

    def test_a_window_as_long_as_the_context_keeps_every_token(self):
        cfg = PagedKVConfig(num_layers=3, num_kv_heads=2, head_dim=128, max_seq_len=1024)
        self.assertEqual([], derive_kv_groups("kv", cfg, {
            "kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg),
            "local": AttentionSpec(resource_key="local", nodes={"LLM"},
                                   config=AttentionConfig("kv", sliding_window=1024)),
        }))
        self.assertEqual(cfg.groups, (KVGroup((0, 1, 2), DEFAULT_PAGE_SIZE),))

    def test_default_auto_plans_fa2_from_sm100(self):
        """From SM100 FlashInfer's auto can send short rows to cuDNN, and its fa3 is SM90's only."""
        blackwell = SimpleNamespace(cuda_capability=lambda device=None: (10, 0), is_rocm=lambda: False)
        with patch("mstar.engine.resources.attn.base.current_platform", blackwell):
            ctx = context([7, 5], [7, 5])
            plans = KVPlanOutputs(ctx.plan_results["kv"], later_groups=(ctx.plan_results["kv"],))
            for window in (None, WINDOW):
                with self.subTest(window=window):
                    manager = build_manager(window, kv_config=window_pool(), layers=(1, 2) if window else None)
                    manager.plan(AttentionStep(), StepContext(
                        ("r0", "r1"), "prefill", 0, False, plan_results={"kv": plans},
                    ))
                    self.assertEqual(self.fake.BatchPrefillWithPagedKVCacheWrapper.call_args.kwargs["backend"], "fa2")
            with self.assertRaises(ValueError):
                build_manager(WINDOW, kv_config=window_pool(), layers=(1, 2), flashinfer_backend="fa3")

    def test_a_layer_must_attend_through_its_group(self):
        """Over a pool of two groups an attention runs the layers it declares, or without layers
        the first group's: through the cursor, or `run(layer_idx=)`, which takes precedence;
        with neither it can't tell its layer."""
        q = torch.zeros(1, 4, 128)
        for window, refused in ((None, (1, 2)), (WINDOW, (0,))):
            manager = build_manager(window, kv_config=window_pool(), layers=(1, 2) if window else None)
            manager._current_plan_states["main"] = MagicMock()
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, "layer it runs"):
                manager.run(q, "main", None)
            for layer in range(3):
                with self.subTest(window=window, layer=layer):
                    if layer in refused:
                        with self.assertRaises(ValueError):
                            manager.set_default_layer_idx(layer)
                        manager.set_default_layer_idx(1 if window else 0)
                        with self.assertRaises(ValueError):
                            manager.run(q, "main", None, layer_idx=layer)
                    else:
                        manager.set_default_layer_idx(layer)
                        manager.run(q, "main", None, layer_idx=layer)
        # an explicit layer is checked without moving the stack's cursor
        manager.set_default_layer_idx(1)
        manager.run(q, "main", None, layer_idx=2)
        self.assertEqual(manager._default_layer_idx, 1)


class SlidingWindowGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or importlib.util.find_spec("flashinfer") is None:
            raise unittest.SkipTest("CUDA and FlashInfer are required")

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "32"}))
        generator = torch.Generator(device="cuda").manual_seed(7)
        self.q = torch.randn(2, 24, 4, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
        self.k = torch.randn(2, 24, 2, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
        self.v = torch.randn(2, 24, 2, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
        self.cache = torch.zeros(6, 2, 16, 2, 128, device="cuda", dtype=torch.bfloat16)
        for request, pages in enumerate(([3, 0], [4, 1])):
            for pos in range(24):
                self.cache[pages[pos // 16], 0, pos % 16] = self.k[request, pos]
                self.cache[pages[pos // 16], 1, pos % 16] = self.v[request, pos]

    def reference(self, lengths, query_lengths, window, scale=None):
        scale = 128 ** -0.5 if scale is None else scale
        results = []
        for request, (n, nq) in enumerate(zip(lengths, query_lengths, strict=True)):
            q = self.q[request, n - nq:n].float().transpose(0, 1)
            k = self.k[request, :n].float().repeat_interleave(2, dim=1).transpose(0, 1)
            v = self.v[request, :n].float().repeat_interleave(2, dim=1).transpose(0, 1)
            scores = q @ k.transpose(-1, -2) * scale
            qpos = torch.arange(n - nq, n, device="cuda")[:, None]
            kpos = torch.arange(n, device="cuda")[None, :]
            allowed = kpos <= qpos
            if window is not None:
                allowed &= kpos > qpos - window
            results.append((scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v).transpose(0, 1))
        return torch.cat(results)

    def packed_queries(self, lengths, query_lengths):
        return torch.cat([self.q[r, n - nq:n] for r, (n, nq) in enumerate(zip(lengths, query_lengths, strict=True))])

    def test_prefill_and_four_decode_steps(self):
        # The second case prompts over a cached prefix, so a window starts mid-page, under a
        # scale; its short row decodes from exactly the window's width to past it.
        cases = (([19, 9], [19, 9], None), ([19, 3], [5, 2], 3.87 / 128 ** 0.5))
        for prompt, prompt_queries, scale in cases:
            managers = {window: build_manager(window, "cuda", sm_scale=scale) for window in (None, 1, 4)}
            for increment in range(5):
                lengths = [n + increment for n in prompt]
                queries = prompt_queries if increment == 0 else [1, 1]
                ctx = context(lengths, queries)
                q = self.packed_queries(lengths, queries)
                for window, manager in managers.items():
                    with self.subTest(scale=scale, window=window, step=increment):
                        manager.plan(AttentionStep(), ctx)
                        actual = manager.run(q, "main", self.cache)
                        torch.testing.assert_close(
                            actual.float(), self.reference(lengths, queries, window, scale),
                            atol=0.015, rtol=0.015,
                        )
            # At the final decode positions, key zero is outside either local window.
            q = self.packed_queries(lengths, [1, 1])
            before = {w: m.run(q, "main", self.cache).clone() for w, m in managers.items()}
            poisoned = self.cache.clone()
            poisoned[[3, 4], :, 0] = 100
            for window in (1, 4):
                torch.testing.assert_close(managers[window].run(q, "main", poisoned), before[window], atol=0, rtol=0)
            self.assertFalse(torch.equal(managers[None].run(q, "main", poisoned), before[None]))

    def test_mixed_step_with_window_and_scale(self):
        # a decode row beside a prompt over a cached prefix, padded to a bucket's tokens
        lengths, queries, scale = [20, 13], [1, 9], 3.87 / 128 ** 0.5
        indptrs = context(lengths, queries).plan_results["kv"]["main"].cpu_indptrs
        real = sum(queries)
        workspaces = WorkspacePool(torch.device("cuda"), size_mb=32)
        mixed = wrappers.FlashInferMixedWrapper(
            decode_workspace=workspaces.get("decode"), prefill_workspace=workspaces.get("prefill"),
            num_qo_heads=4, num_kv_heads=2, head_dim=128, page_size=16, batch_size=2, max_total_tokens=real + 7,
            max_num_pages=16, max_prefill_rows=1, device=torch.device("cuda"), sm_scale=scale,
        )
        mixed.plan(
            causal=True, dtype=torch.bfloat16, window_left=3, qo_indptr=indptrs.qo_indptr,
            paged_kv_indptr=indptrs.paged_kv_indptr, paged_kv_indices=indptrs.paged_kv_indices,
            paged_kv_last_page_len=indptrs.paged_kv_last_page_len, kv_lens=indptrs.kv_lens,
        )
        q = torch.zeros(real + 7, 4, 128, device="cuda", dtype=torch.bfloat16)
        q[:real] = self.packed_queries(lengths, queries)
        torch.testing.assert_close(
            mixed.run(q, self.cache)[:real].float(), self.reference(lengths, queries, 4, scale),
            atol=0.015, rtol=0.015,
        )

    def test_cuda_graph_prefill_and_decode_replanning(self):
        manager = build_manager(4, "cuda")
        # Capture and replay both wrapper kinds; decode replans with a longer cache.
        for lengths, queries in (([19, 9], [19, 9]), ([20, 10], [1, 1])):
            ctx = context(lengths, queries, captured=True)
            manager.plan(AttentionStep(), ctx)
            q = self.packed_queries(lengths, queries)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    manager.run(q, "main", self.cache)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = manager.run(q, "main", self.cache)
            graph.replay()
            torch.testing.assert_close(output.float(), self.reference(lengths, queries, 4), atol=0.015, rtol=0.015)
            if queries == [1, 1]:
                lengths = [21, 11]
                manager.plan(AttentionStep(), context(lengths, queries, captured=True))
                q.copy_(self.packed_queries(lengths, queries))
                graph.replay()
                torch.testing.assert_close(output.float(), self.reference(lengths, queries, 4), atol=0.015, rtol=0.015)


class Pool(NamedTuple):
    num_layers: int
    page_size: int
    sliding: tuple[int, ...]
    max_num_pages: int = 16
    head_dim: int = 128
    window: int = 100

    def specs(self, grouped, backend="auto", splits=()):
        """The pool and its attentions, resolved. With `grouped` the windowed attention declares
        its window and layers, so the pool keeps only their window; without, the attentions
        declare no window, so the pool keeps every token (`_Stack` masks to the window)."""
        cfg = PagedKVConfig(num_layers=self.num_layers, num_qo_heads=4, num_kv_heads=2,
                            head_dim=self.head_dim, max_seq_len=1024, page_size=self.page_size,
                            max_num_pages=self.max_num_pages)
        return resolve_spec_dependencies([KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)] + [
            AttentionSpec(resource_key=f"attn{window}", nodes={"LLM"}, config=AttentionConfig(
                "kv", sliding_window=window if grouped else None, flashinfer_backend=backend, splits=splits,
                layers=self.sliding if grouped and window else None,
            ))
            for window in self.windows()
        ])

    def windows(self):
        return {self.window_of(layer) for layer in range(self.num_layers)}

    def window_of(self, layer):
        return self.window if layer in self.sliding else None


POOLS = {
    # layer 0 full, the rest sliding: 192-token full pages, 64-token sliding ones
    "192/64": Pool(num_layers=4, page_size=192, sliding=(1, 2, 3)),
    # 8 full and 23 sliding layers, 184/64
    "184/64": Pool(num_layers=31, page_size=184, sliding=tuple(range(8, 31))),
    # Muse Spark's shape at head_dim 64, with a window of whole 64-token sliding pages
    "184/64 hd64 w128": Pool(num_layers=31, page_size=184, sliding=tuple(range(8, 31)), head_dim=64, window=128),
}


class _Stack:
    """A KV pool and its attentions, driven through admit/plan/write/attend/commit
    the way a decoder layer stack drives them, for two requests."""

    def __init__(self, pool, grouped=True, backend="auto", splits=()):
        from mstar.communication.tensors import LocalTransferEngine
        from mstar.engine.resources.kv.manager import KVManager
        from mstar.engine.resources.kv.transfer import TransferEngineInfo

        specs = pool.specs(grouped, backend, splits)
        cfg = specs["kv"].config
        self.kv = KVManager(
            cfg=cfg, name="kv", joint_comm_group=None,
            transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
            device=torch.device("cuda"), dtype=torch.bfloat16,
        )
        info = EngineResourceInfo(
            device=torch.device("cuda"), compute_dtype=torch.bfloat16, dependencies={"kv": specs["kv"]},
        )
        self.pool = pool
        if grouped:
            self.attn = {
                spec.config.sliding_window: AttentionManager.build(spec, info)
                for spec in specs.values() if isinstance(spec, AttentionSpec)
            }
        else:
            # the window as a mask alone, over a pool that keeps every token
            self.attn = {
                window: FlashInferManager(
                    kv_cache="kv", device=info.device, dtype=info.compute_dtype, kv_config=cfg,
                    backend=backend, splits=splits, sliding_window=window,
                )
                for window in pool.windows()
            }
        self.rids = ("a", "b")
        for rid in self.rids:
            self.kv.ingest_request(rid)

    def plan(self, spans, lease=None):
        step = KVStep(segments=tuple(Segment(r, "main", n) for r, n in zip(self.rids, spans, strict=True)))
        ctx = StepContext(self.rids, lease.bucket.graph_walk if lease else "walk", 0, False, slot_lease=lease)
        assert self.kv.admit(step, ctx).ok
        ctx.plan_results["kv"] = self.kv.plan(step, ctx)
        for attn in self.attn.values():
            attn.plan(AttentionStep(), ctx)
        return step, ctx

    def forward(self, q, k, v):
        """q/k/v: [layers, tokens, heads, dim]. Returns [layers, tokens, heads, dim]."""
        out = []
        for layer in range(q.shape[0]):
            self.kv.write_kv(k[layer], v[layer], layer_idx=layer, label="main")
            attn = self.attn[self.pool.window_of(layer)]
            out.append(attn.run(q[layer], "main", self.kv.layer_view(layer), layer_idx=layer))
        return torch.stack(out)

    def released(self):
        """Per request, the tokens its window has released so far."""
        return [self.kv._streams[rid]["main"].groups[1].released for rid in self.rids]


class WindowPoolGPU(unittest.TestCase):
    """A pool that keeps only the window for its sliding layers, end to end on FlashInfer."""

    PREFILL = (300, 520)
    DECODES = 70

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or importlib.util.find_spec("flashinfer") is None:
            raise unittest.SkipTest("CUDA and FlashInfer are required")

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"MSTAR_WORKSPACE_BUFFER_MB": "128"}))

    def tokens(self, pool, total=None):
        generator = torch.Generator(device="cuda").manual_seed(11)
        total = total or max(self.PREFILL) + self.DECODES

        def randn(heads):
            return torch.randn(2, pool.num_layers, total, heads, pool.head_dim, generator=generator,
                               device="cuda", dtype=torch.bfloat16)
        return randn(4), randn(2), randn(2)

    @staticmethod
    def packed(t, starts, spans):
        return torch.cat([t[r, :, s:s + n] for r, (s, n) in enumerate(zip(starts, spans, strict=True))], dim=1)

    @staticmethod
    def reference(q, k, v, starts, spans, layer, window):
        out = []
        for r, (s, n) in enumerate(zip(starts, spans, strict=True)):
            qr = q[r, layer, s:s + n].float().transpose(0, 1)
            kr = k[r, layer, :s + n].float().repeat_interleave(2, dim=1).transpose(0, 1)
            vr = v[r, layer, :s + n].float().repeat_interleave(2, dim=1).transpose(0, 1)
            scores = qr @ kr.transpose(-1, -2) / qr.shape[-1] ** 0.5
            qpos = torch.arange(s, s + n, device="cuda")[:, None]
            kpos = torch.arange(s + n, device="cuda")[None, :]
            allowed = kpos <= qpos
            if window is not None:
                allowed &= kpos > qpos - window
            out.append((scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ vr).transpose(0, 1))
        return torch.cat(out)

    def run_eager(self, pool, grouped, backend):
        stack = _Stack(pool, grouped, backend)
        q, k, v = self.tokens(pool)
        starts, outputs, spans = [0, 0], [], list(self.PREFILL)
        for _ in range(self.DECODES + 1):
            step, ctx = stack.plan(spans)
            out = stack.forward(*(self.packed(t, starts, spans) for t in (q, k, v)))
            stack.kv.commit(step, ctx)
            outputs.append((list(starts), list(spans), out))
            starts = [s + n for s, n in zip(starts, spans, strict=True)]
            spans = [1, 1]
        return stack, (q, k, v), outputs

    def test_windowed_pool_matches_the_unwindowed_one_and_the_reference(self):
        from flashinfer.utils import determine_attention_backend

        for (name, pool), backend in itertools.product(POOLS.items(), ("auto", "fa2")):
            with self.subTest(pool=name, backend=backend):
                grouped, tensors, got = self.run_eager(pool, True, backend)
                _, _, want = self.run_eager(pool, False, backend)
                # the sliding layers hold about the window, the full ones every token
                kept = grouped.kv.config.groups[-1]
                for rid in grouped.rids:
                    stream = grouped.kv._streams[rid]["main"]
                    held = stream.groups[1]
                    self.assertEqual(stream.stored_len + stream.released, held.stored_len + held.released)
                    self.assertGreater(held.released, 0)
                    self.assertLess(held.stored_len, kept.retention.context_budget + kept.page_size)
                grouped.kv.assert_pages_conserved()
                # The window's pages hold the keys the mask lets through: bit for bit under
                # FA3, within a bf16 rounding under FA2, whose prefill splits the KV in chunks
                # of pages, so the sliding layers' smaller pages sum in another order.
                fa3 = backend == "auto" and determine_attention_backend(
                    torch.device("cuda"), 0, False, False, torch.bfloat16, torch.bfloat16,
                ) == "fa3"
                tol = 0 if fa3 else 2**-7
                for (starts, spans, a), (_, _, b) in zip(got, want, strict=True):
                    torch.testing.assert_close(a, b, atol=tol, rtol=tol)
                    for layer in (0, pool.sliding[0], pool.sliding[-1]):
                        torch.testing.assert_close(
                            a[layer].float(), self.reference(*tensors, starts, spans, layer, pool.window_of(layer)),
                            atol=2e-2, rtol=2e-2,
                        )

    def test_captured_decode_replays_over_the_window(self):
        for (name, pool), backend in itertools.product(POOLS.items(), ("auto", "fa2")):
            with self.subTest(pool=name, backend=backend):
                self.capture_and_replay(pool, backend)

    def capture_and_replay(self, pool, backend):
        stack = _Stack(pool, backend=backend)
        stack.kv.build_accelerator_graph_buffers([], 2, 64)
        q, k, v = self.tokens(pool)
        # prefill eagerly, then capture one decode step and replay it for the rest
        step, ctx = stack.plan(list(self.PREFILL))
        stack.forward(*(self.packed(t, [0, 0], self.PREFILL) for t in (q, k, v)))
        stack.kv.commit(step, ctx)
        prefilled = stack.released()
        starts = list(self.PREFILL)
        lease = SlotLease(0, BucketKey("decode", 2, 2))
        buffers = [self.packed(t, starts, [1, 1]).clone() for t in (q, k, v)]
        graph = None
        for _ in range(self.DECODES):
            step, ctx = stack.plan([1, 1], lease)
            for buf, t in zip(buffers, (q, k, v), strict=True):
                buf.copy_(self.packed(t, starts, [1, 1]))
            if graph is None:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    stack.forward(*buffers)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = stack.forward(*buffers)
            graph.replay()
            for layer in (0, pool.sliding[-1]):
                torch.testing.assert_close(
                    output[layer].float(), self.reference(q, k, v, starts, [1, 1], layer, pool.window_of(layer)),
                    atol=2e-2, rtol=2e-2,
                )
            stack.kv.commit(step, ctx)
            starts = [s + 1 for s in starts]
        # the replayed steps released pages of their own, not only the prefill's
        for after, before in zip(stack.released(), prefilled, strict=True):
            self.assertGreater(after, before)

    def test_captured_mixed_steps_match_eager_past_the_window(self):
        """Steps of a decode row and a prompt chunk, replayed on one captured mixed graph
        (`FlashInferMixedWrapper`) over the window's plans, match the same steps run eagerly."""
        self.check_captured_steps("mixed", (self.CHUNK, 1))

    def test_captured_prefill_chunks_match_eager_past_the_window(self):
        """Steps where both rows take a chunk of their prompt, replayed on one captured
        prefill graph (`FlashInferPrefillWrapper`) over the window's plans, match the same
        steps run eagerly."""
        self.check_captured_steps("prefill", (self.CHUNK // 2, 3 * self.CHUNK // 2))

    STEPS, CHUNK = 12, 16

    def check_captured_steps(self, walk, spans):
        for (name, pool), backend in itertools.product(POOLS.items(), ("auto", "fa2")):
            with self.subTest(pool=name, backend=backend):
                eager, tensors = self.run_steps(pool, backend, walk, spans, captured=False)
                captured, _ = self.run_steps(pool, backend, walk, spans, captured=True)
                for (starts, step_spans, a), (_, _, b) in zip(captured, eager, strict=True):
                    torch.testing.assert_close(a, b, atol=2e-2, rtol=2e-2)
                    for layer in (0, pool.sliding[-1]):
                        torch.testing.assert_close(
                            a[layer].float(),
                            self.reference(*tensors, starts, step_spans, layer, pool.window_of(layer)),
                            atol=2e-2, rtol=2e-2,
                        )

    def run_steps(self, pool, backend, walk, spans, captured):
        """Prefill eagerly, then STEPS steps where the rows take `spans` tokens, trading
        places each step: one bucket of sum(spans) tokens in `walk`."""
        stack = _Stack(pool, backend=backend, splits=(CombinedSplit("mixed", prefill_walks=("prefill",)),))
        stack.kv.build_accelerator_graph_buffers([], 2, 64)
        tensors = self.tokens(pool, max(self.PREFILL) + self.STEPS * max(spans))
        step, ctx = stack.plan(list(self.PREFILL))
        stack.forward(*(self.packed(t, [0, 0], self.PREFILL) for t in tensors))
        stack.kv.commit(step, ctx)
        prefilled = stack.released()
        starts, outputs, graph = list(self.PREFILL), [], None
        lease = SlotLease(0, BucketKey(walk, 2, sum(spans))) if captured else None
        for i in range(self.STEPS):
            step_spans = list(spans[::-1] if i % 2 else spans)
            # The engine replans a slot only after the step that last held it has run.
            # Replanning sooner restages host buffers that step's copies may still read.
            torch.cuda.synchronize()
            step, ctx = stack.plan(step_spans, lease)
            inputs = [self.packed(t, starts, step_spans) for t in tensors]
            if not captured:
                output = stack.forward(*inputs)
            elif graph is None:
                buffers = [x.clone() for x in inputs]
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    stack.forward(*buffers)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = stack.forward(*buffers)
            if captured:
                for buf, x in zip(buffers, inputs, strict=True):
                    buf.copy_(x)
                graph.replay()
            outputs.append((list(starts), step_spans, output.clone()))
            stack.kv.commit(step, ctx)
            starts = [s + n for s, n in zip(starts, step_spans, strict=True)]
        # the steps past the window released pages of their own, not only the prefill's
        for after, before in zip(stack.released(), prefilled, strict=True):
            self.assertGreater(after, before)
        return outputs, tensors


if __name__ == "__main__":
    unittest.main()
