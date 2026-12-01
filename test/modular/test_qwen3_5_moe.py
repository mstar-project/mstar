"""Qwen3.5 MoE (``qwen3_5_moe``): its config, its launcher names, and its MLP.

Each layer's MLP is routed experts plus a sigmoid-gated shared expert. Built the way the
language model builds it, loaded from a checkpoint's stacked expert tensors, it must
equal transformers' ``Qwen3_5MoeSparseMoeBlock``; sharded over two ranks by intermediate
slice (TP) or by whole experts (EP), the ranks' partial sums must add up to the same,
since the stack defers that sum into the next norm's all-reduce. CPU, fp32, the naive
expert loop.
"""
from __future__ import annotations

import json

import pytest
import torch

from mstar.distributed.communication import CommGroup
from mstar.model.components.moe import ParallelSparseMoeBlock
from mstar.model.components.moe_parallel import MoeParallelConfig
from mstar.model.loader.base import load_weights_into
from mstar.model.qwen3_5.components.language_model import Qwen3_5LanguageModel
from mstar.model.qwen3_5.config import FULL_ATTENTION, LINEAR_ATTENTION, Qwen3_5Config
from mstar.model.qwen3_5.weight_loader import _STACKED_PARAMS

MOE_NAMES = {
    "qwen3_5_35b_a3b": "Qwen/Qwen3.5-35B-A3B",
    "qwen3_5_122b_a10b": "Qwen/Qwen3.5-122B-A10B",
    "qwen3_6_35b_a3b": "Qwen/Qwen3.6-35B-A3B",
}
HIDDEN, EXPERTS, TOP_K, INTER, SHARED = 64, 8, 2, 32, 48


def _tiny(**overrides) -> Qwen3_5Config:
    return Qwen3_5Config(**{
        "num_hidden_layers": 4, "hidden_size": HIDDEN, "intermediate_size": 0,
        "layer_types": [LINEAR_ATTENTION] * 3 + [FULL_ATTENTION],
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
        "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
        "vocab_size": 128, "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
        "attn_output_gate": True, "partial_rotary_factor": 0.25,
        "num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "moe_intermediate_size": INTER,
        "shared_expert_intermediate_size": SHARED, **overrides,
    })


class _FakeGroup(CommGroup):
    """One rank of a two-rank group in one process. Under EP the block's one all-reduce
    syncs the routing to rank 0's: rank 0 runs first and posts its tensor to ``bus``. The
    expert sums are never all-reduced here (the stack defers them into the next norm)."""

    def __init__(self, rank: int, bus: dict):
        super().__init__(my_global_rank=rank, my_group_rank=rank, group_members=[0, 1])
        self.bus = bus

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.rank == 0:
            self.bus["routing"] = input_.clone()
            return input_
        assert (input_ == 0).all(), "only the routing sync reaches the group"
        return self.bus["routing"].clone()


def _checkpoint(seed: int = 0) -> dict[str, torch.Tensor]:
    """One layer's MLP as the released checkpoints store it, under ``mlp.``."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.1):
        return torch.randn(*shape, generator=g) * scale

    return {
        "gate.weight": rand(EXPERTS, HIDDEN, scale=1.0),
        "experts.gate_up_proj": rand(EXPERTS, 2 * INTER, HIDDEN),
        "experts.down_proj": rand(EXPERTS, HIDDEN, INTER),
        "shared_expert.gate_proj.weight": rand(SHARED, HIDDEN),
        "shared_expert.up_proj.weight": rand(SHARED, HIDDEN),
        "shared_expert.down_proj.weight": rand(HIDDEN, SHARED),
        "shared_expert_gate.weight": rand(1, HIDDEN),
    }


def _loaded_mlps(comm_group: CommGroup | None, moe_parallel: MoeParallelConfig | None) -> list[ParallelSparseMoeBlock]:
    """Every layer's MLP of a tiny stack on this rank, each loaded from ``_checkpoint``."""
    stack = Qwen3_5LanguageModel(_tiny(), comm_group, moe_parallel)
    mlps = [layer.mlp for layer in stack.layers]
    for mlp in mlps:
        loaded = load_weights_into(mlp, _checkpoint().items(), stacked_params=_STACKED_PARAMS)
        assert loaded == {name for name, _ in mlp.named_parameters()}
    return mlps


def _hf_block():
    modeling = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        hidden_size=HIDDEN, num_experts=EXPERTS, num_experts_per_tok=TOP_K, moe_intermediate_size=INTER,
        shared_expert_intermediate_size=SHARED, hidden_act="silu",
    )
    block = modeling.Qwen3_5MoeSparseMoeBlock(config)
    block.load_state_dict(_checkpoint())
    return block.eval()


def _tokens(n: int = 24) -> torch.Tensor:
    return torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(1))


def test_from_hf_reads_a_moe_config(tmp_path):
    text_config = {
        "hidden_size": 2048, "num_hidden_layers": 40, "layer_types": ([LINEAR_ATTENTION] * 3 + [FULL_ATTENTION]) * 10,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "vocab_size": 248320, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144, "num_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "mlp_only_layers": [],
        "router_aux_loss_coef": 0.001, "mtp_num_hidden_layers": 1, "model_type": "qwen3_5_moe_text",
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_theta": 10000000,
                            "partial_rotary_factor": 0.25},
    }
    raw = {"model_type": "qwen3_5_moe", "text_config": text_config, "tie_word_embeddings": False}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    config = Qwen3_5Config.from_hf(tmp_path)
    assert config.is_moe and config.intermediate_size == 0
    assert (config.num_experts, config.num_experts_per_tok) == (256, 8)
    assert (config.moe_intermediate_size, config.shared_expert_intermediate_size) == (512, 512)
    assert len(config.full_layer_indices) == 10 and config.rotary_dim == 64


def test_the_moe_names_are_wired():
    from mstar.api_server.openai.adapters import ADAPTER_REGISTRY, Qwen3_5Adapter
    from mstar.cli.main import DEFAULT_CONFIGS, _repo_root
    from mstar.model.registry import MODEL_REGISTRY, model_init_kwargs

    for name, repo in MOE_NAMES.items():
        assert MODEL_REGISTRY[name] == ("mstar.model.qwen3_5.qwen3_5_model", "Qwen3_5MoeModel")
        assert model_init_kwargs(name)["model_path_hf"] == repo
        assert isinstance(ADAPTER_REGISTRY[name], Qwen3_5Adapter)
    assert MODEL_REGISTRY["qwen3_6_27b"] == MODEL_REGISTRY["qwen3_5_27b"]
    assert model_init_kwargs("qwen3_6_27b")["model_path_hf"] == "Qwen/Qwen3.6-27B"
    for name in ("qwen3_6_27b", *MOE_NAMES):
        yaml_path = _repo_root() / "configs" / DEFAULT_CONFIGS[name]
        assert yaml_path.read_text().startswith(f'model: "{name}"\n'), yaml_path


def test_the_moe_model_takes_the_llm_nodes_ep_config():
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel, Qwen3_5MoeModel

    model = Qwen3_5MoeModel.__new__(Qwen3_5MoeModel)
    model.config = _tiny()
    assert model.get_default_sharding_config().ep_enabled_nodes == {"LLM"}
    assert Qwen3_5DenseModel.get_default_sharding_config(model).ep_enabled_nodes == set()
    with pytest.raises(ValueError, match="parallel` only"):
        model.get_submodule("LLM", moe_parallel=MoeParallelConfig(parallel="ep", mask_padding=True))


def test_every_layer_defers_its_moe_sum_into_the_next_norm():
    for mlp in _loaded_mlps(None, None):
        assert isinstance(mlp, ParallelSparseMoeBlock)
        assert not mlp.reduce_results and not mlp.shared_expert.down_proj.reduce_results
        assert mlp.gate.norm_topk_prob and mlp.gate.top_k == TOP_K


@torch.no_grad()
def test_the_moe_mlp_equals_transformers_block():
    hf = _hf_block()
    (ours, *_) = _loaded_mlps(None, None)
    x = _tokens()
    torch.testing.assert_close(ours(x), hf(x[None])[0], rtol=1e-5, atol=1e-5)


@torch.no_grad()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused Triton MoE and router run on a GPU")
@pytest.mark.parametrize("tokens", [1, 4, 24, 300])
def test_the_fused_moe_mlp_equals_transformers_block_in_bf16(tokens):
    """The served path: the fused router (``fused_softmax_topk``) and the Triton experts,
    per-pair GEMVs at a few tokens and grouped GEMMs above."""
    hf = _hf_block().to("cuda", torch.bfloat16)
    (ours, *_) = _loaded_mlps(None, None)
    ours = ours.to("cuda", torch.bfloat16)
    x = _tokens(tokens).to("cuda", torch.bfloat16)
    # two bf16 ulps near 0.5: the grouped GEMMs sum in another order than HF's per-expert loop
    torch.testing.assert_close(ours(x), hf(x[None])[0], rtol=2e-2, atol=8e-3)


@torch.no_grad()
@pytest.mark.parametrize("parallel", ["tp", "ep"])
def test_two_ranks_partial_sums_equal_one_rank(parallel):
    (whole, *_) = _loaded_mlps(None, None)
    x = _tokens()
    bus: dict = {}
    total = torch.zeros_like(x)
    for rank in (0, 1):
        moe_parallel = MoeParallelConfig(parallel=parallel) if parallel == "ep" else None
        (mlp, *_) = _loaded_mlps(_FakeGroup(rank, bus), moe_parallel)
        experts = mlp.experts
        if parallel == "ep":
            assert (experts.num_local_experts, experts.expert_start) == (EXPERTS // 2, rank * EXPERTS // 2)
            assert experts.gate_up_proj.shape == (EXPERTS // 2, 2 * INTER, HIDDEN)
        else:
            assert experts.gate_up_proj.shape == (EXPERTS, INTER, HIDDEN)
        total += mlp(x)
    torch.testing.assert_close(total, whole(x), rtol=1e-5, atol=1e-5)


def test_a_stacked_expert_tensor_of_the_wrong_shape_is_refused():
    (mlp, *_) = _loaded_mlps(None, None)
    bad = {"experts.down_proj": torch.zeros(EXPERTS, HIDDEN, INTER + 1)}
    with pytest.raises(ValueError, match="shape"):
        load_weights_into(mlp, bad.items(), stacked_params=_STACKED_PARAMS)
