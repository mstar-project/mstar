"""TLP Nemotron-H 4B LM wrapper built on :mod:`mstar.model.components.nemotron_h`.

The 8 static soft-prompt tokens (4 ``table_tokens`` + 4 ``column_tokens`` from
``tabular.safetensors``) are baked directly into ``embed_tokens`` past the
tokenizer vocabulary (IDs ``vocab_size .. vocab_size + 7``), making the entire
table/schema prefix 100% discrete token IDs for SHA-256 KV + Mamba-2 prefix
caching. Only the 8 dynamic per-row verdict tokens (at ``verdict_pad_id``) are
spliced in per query row.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mstar.model.components.nemotron_h import Mamba2Mixer, NemotronHLLM
from mstar.model.loader import CheckpointRules, iter_safetensors_file, load_weights, load_weights_into
from mstar.model.tlp.config import ATTN, KV_CACHE, MAMBA_STATE, NUM_COLUMN_TOKENS, NUM_TABLE_TOKENS, TLPConfig
from mstar.utils.mamba_ssm_kernels import resolve_mamba_chunk_scan, run_triton_mamba_chunk_scan
from mstar.utils.prefix_suffix_attn import PrefixSuffixAttnPlan, prefill_prefix_attention


class TLPNemotronHLM(nn.Module):
    """Shared Nemotron-H backbone with baked static TLP soft prompts and option-letter readout."""

    def __init__(self, config: TLPConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.total_embed_rows, config.hidden_size)
        self.embed_tokens.weight.weight_loader = self._load_vocab_embeddings
        self.llm = NemotronHLLM(config, attn_key=ATTN, kv_key=KV_CACHE, mamba_key=MAMBA_STATE)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def layers(self) -> nn.ModuleList:
        return self.llm.layers

    @property
    def norm_f(self) -> nn.Module:
        return self.llm.norm_f

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    def _load_vocab_embeddings(self, param: nn.Parameter, loaded_weight: Tensor) -> None:
        """Load the ``[vocab_size, H]`` token embeddings into the prefix of ``embed_tokens``."""
        v = self.config.vocab_size
        assert loaded_weight.shape == (v, self.config.hidden_size), (
            f"embedding shape mismatch: expected {(v, self.config.hidden_size)}, got {tuple(loaded_weight.shape)}"
        )
        with torch.no_grad():
            param.data[:v].copy_(loaded_weight.to(param.dtype))
            param.data[self.config.verdict_pad_id].zero_()

    @staticmethod
    def _remap(name: str) -> str | None:
        if name == "model.embeddings.weight":
            return "embed_tokens.weight"
        if name.startswith("model."):
            return "llm." + name[len("model."):]
        if name == "lm_head.weight":
            return name
        return None

    @classmethod
    def checkpoint_rules(cls) -> CheckpointRules:
        return CheckpointRules(remap=cls._remap)

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        """Load ``lm/model.safetensors`` through M*'s generic weight loader."""
        # Re-attach after `materialize` / `to_empty`, which replaces Parameter objects.
        self.embed_tokens.weight.weight_loader = self._load_vocab_embeddings
        return load_weights_into(
            self,
            weights,
            name_remapper=self._remap,
            strict=True,
        )

    def load_soft_prompts(self, tab_path: str | Path, device: str | torch.device) -> None:
        """Bake ``table_tokens`` and ``column_tokens`` from ``tabular.safetensors`` into ``embed_tokens``."""
        found: dict[str, Tensor] = {}
        for key, tensor in iter_safetensors_file(tab_path, device=device):
            if key in ("table_tokens", "column_tokens"):
                found[key] = tensor.to(self.embed_dtype)
        missing = {"table_tokens", "column_tokens"} - found.keys()
        if missing:
            raise RuntimeError(f"Missing soft-prompt tensors in {tab_path}: {sorted(missing)}")
        v = self.config.vocab_size
        with torch.no_grad():
            self.embed_tokens.weight[v : v + NUM_TABLE_TOKENS].copy_(found["table_tokens"])
            self.embed_tokens.weight[v + NUM_TABLE_TOKENS : v + NUM_TABLE_TOKENS + NUM_COLUMN_TOKENS].copy_(
                found["column_tokens"]
            )

    def load_from_dir(self, model_dir: str | Path, device: str | torch.device) -> None:
        """Load ``lm/model.safetensors`` via ``mstar.model.loader`` and bake static soft prompts."""
        root = Path(model_dir)
        load_weights(self, root / "lm" / "model.safetensors", device=device)
        self.load_soft_prompts(root / "tabular.safetensors", device=device)
        self.llm.consolidate_qkv_weights()
        if torch.device(device).type == "cuda":
            self.llm.warmup_kernels()

    def embed_with_verdicts(self, input_ids: Tensor, verdict_embeds: Tensor | None = None) -> Tensor:
        """Embed ``input_ids`` (``[total_tokens]``), splicing ``verdict_embeds`` (``[n_verdict, H]``)
        into every position equal to ``config.verdict_pad_id`` without host syncs."""
        embeds = self.embed_tokens(input_ids)
        if verdict_embeds is not None and verdict_embeds.shape[0] > 0:
            mask = input_ids == self.config.verdict_pad_id
            idx = (mask.cumsum(dim=0) - 1).clamp(0, verdict_embeds.shape[0] - 1)
            v = verdict_embeds.to(embeds.dtype).index_select(0, idx)
            embeds = torch.where(mask.unsqueeze(-1), v, embeds)
        return embeds

    def forward(self, input_embeds: Tensor) -> Tensor:
        return self.llm(input_embeds)

    def option_logits(self, last_hidden: Tensor, option_ids: Tensor) -> Tensor:
        """Project only the ``<= max_classes`` option-letter rows of ``lm_head`` (fp32)."""
        weight = self.lm_head.weight.index_select(0, option_ids)
        return F.linear(last_hidden.to(weight.dtype), weight).float()

    def _mamba_prefix_step(
        self,
        mixer: Mamba2Mixer,
        normed: Tensor,
        triton_scan,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run one Mamba-2 layer over the shared prefix ``[P, H]`` -> ``(out, conv_state, ssm_state)``."""
        pfx_len = int(normed.shape[0])
        z, xBC, dt = mixer._split_in_proj(mixer.in_proj(normed))
        xBC_t = xBC.transpose(0, 1).unsqueeze(0)  # [1, C, P]
        conv_out = F.conv1d(
            xBC_t, mixer.conv1d.weight, mixer.conv1d.bias,
            padding=mixer.conv_kernel - 1, groups=mixer.conv_dim,
        )[..., :pfx_len]
        raw = xBC_t.squeeze(0)
        k1 = mixer.conv_kernel - 1
        if pfx_len >= k1:
            conv_state = raw[:, -k1:].contiguous()
        else:
            conv_state = torch.cat([raw.new_zeros(mixer.conv_dim, k1 - pfx_len), raw], dim=-1)

        xBC_act = F.silu(conv_out.squeeze(0).transpose(0, 1))
        x, B_ssm, C_ssm = torch.split(
            xBC_act,
            [mixer.d_inner, mixer.n_groups * mixer.d_state, mixer.n_groups * mixer.d_state],
            dim=-1,
        )
        x = x.view(pfx_len, mixer.nheads, mixer.head_dim)
        B_ssm = B_ssm.view(pfx_len, mixer.n_groups, mixer.d_state)
        C_ssm = C_ssm.view(pfx_len, mixer.n_groups, mixer.d_state)
        A = -torch.exp(mixer.A_log.float())

        if triton_scan is not None and normed.device.type == "cuda":
            y_b, ssm_b = run_triton_mamba_chunk_scan(
                triton_scan,
                x.unsqueeze(0),
                dt.unsqueeze(0),
                A,
                B_ssm.unsqueeze(0),
                C_ssm.unsqueeze(0),
                d=mixer.D,
                dt_bias=mixer.dt_bias,
                initial_states=None,
                time_step_limit=self.config.time_step_limit,
                chunk_size=self.config.chunk_size,
                return_final_states=True,
            )
            y, ssm_state = y_b[0], ssm_b[0]
        else:
            dt_eff = F.softplus(dt.float() + mixer.dt_bias.float())
            lo, hi = self.config.time_step_limit
            if lo > 0.0 or hi < float("inf"):
                dt_eff = dt_eff.clamp(min=lo, max=hi)
            y, ssm_state = mixer._ssd_scan(x.float(), dt_eff, A, B_ssm.float(), C_ssm.float(), h0=None)

        y = mixer.norm(y.reshape(pfx_len, mixer.d_inner).to(normed.dtype), z)
        return mixer.out_proj(y), conv_state, ssm_state

    def _mamba_suffix_step(
        self,
        mixer: Mamba2Mixer,
        normed: Tensor,
        *,
        conv_pfx: Tensor | None,
        ssm_pfx: Tensor | None,
        batch_size: int,
        max_suf_len: int,
        suffix_lens: list[int],
        real_idx: Tensor,
        triton_scan,
    ) -> Tensor:
        """Run one Mamba-2 layer over a ragged microbatch of ``B`` suffixes continuing from prefix state."""
        n_tok = int(normed.shape[0])
        z, xBC, dt = mixer._split_in_proj(mixer.in_proj(normed))

        # Scatter ragged tokens into right-padded [B, S_max, C]; padding sits past S_b so
        # strictly causal conv1d + SSD outputs at 0..S_b-1 are bit-identical to unpadded runs.
        xBC_pad = xBC.new_zeros((batch_size * max_suf_len, mixer.conv_dim))
        xBC_pad.index_copy_(0, real_idx, xBC)
        xBC_pad = xBC_pad.view(batch_size, max_suf_len, mixer.conv_dim).transpose(1, 2)  # [B, C, S_max]

        k1 = mixer.conv_kernel - 1
        conv_init = (
            conv_pfx.unsqueeze(0).expand(batch_size, -1, -1)
            if conv_pfx is not None
            else xBC_pad.new_zeros((batch_size, mixer.conv_dim, k1))
        )
        window = torch.cat([conv_init, xBC_pad], dim=-1)  # [B, C, K-1 + S_max]
        conv_out = F.conv1d(
            window, mixer.conv1d.weight, mixer.conv1d.bias, padding=0, groups=mixer.conv_dim,
        )
        xBC_act = F.silu(conv_out).transpose(1, 2)  # [B, S_max, C]
        x, B_ssm, C_ssm = torch.split(
            xBC_act,
            [mixer.d_inner, mixer.n_groups * mixer.d_state, mixer.n_groups * mixer.d_state],
            dim=-1,
        )
        x = x.view(batch_size, max_suf_len, mixer.nheads, mixer.head_dim)
        B_ssm = B_ssm.view(batch_size, max_suf_len, mixer.n_groups, mixer.d_state)
        C_ssm = C_ssm.view(batch_size, max_suf_len, mixer.n_groups, mixer.d_state)

        dt_pad = dt.new_zeros((batch_size * max_suf_len, mixer.nheads))
        dt_pad.index_copy_(0, real_idx, dt)
        dt_pad = dt_pad.view(batch_size, max_suf_len, mixer.nheads)
        A = -torch.exp(mixer.A_log.float())

        if triton_scan is not None and normed.device.type == "cuda":
            init = None if ssm_pfx is None else ssm_pfx.unsqueeze(0).expand(batch_size, -1, -1, -1)
            y_pad = run_triton_mamba_chunk_scan(
                triton_scan,
                x,
                dt_pad,
                A,
                B_ssm,
                C_ssm,
                d=mixer.D,
                dt_bias=mixer.dt_bias,
                initial_states=init,
                time_step_limit=self.config.time_step_limit,
                chunk_size=self.config.chunk_size,
                return_final_states=False,
            )
            y_real = y_pad.reshape(batch_size * max_suf_len, mixer.d_inner).index_select(0, real_idx)
        else:
            lo, hi = self.config.time_step_limit
            ys: list[Tensor] = []
            for b, s_len in enumerate(suffix_lens):
                dt_eff = F.softplus(dt_pad[b, :s_len].float() + mixer.dt_bias.float())
                if lo > 0.0 or hi < float("inf"):
                    dt_eff = dt_eff.clamp(min=lo, max=hi)
                yb, _ = mixer._ssd_scan(
                    x[b, :s_len].float(),
                    dt_eff,
                    A,
                    B_ssm[b, :s_len].float(),
                    C_ssm[b, :s_len].float(),
                    h0=ssm_pfx,
                )
                ys.append(yb.reshape(s_len, mixer.d_inner))
            y_real = torch.cat(ys, dim=0)

        y_real = mixer.norm(y_real.to(normed.dtype), z)
        return mixer.out_proj(y_real).reshape(n_tok, self.config.hidden_size)

    def forward_whole_table(
        self,
        prefix_ids: Tensor,
        packed_suffix_ids: Tensor,
        suffix_lens: list[int],
        verdict_embeds: Tensor,
        option_ids: Tensor,
        *,
        max_batch_tokens: int = 32768,
        max_batch_size: int = 128,
    ) -> Tensor:
        """Score ``Q`` query rows sharing one ``prefix_ids`` in one prefix pass + microbatched suffix passes.

        Returns fp32 option logits of shape ``[Q, len(option_ids)]``.
        """
        device = self.embed_tokens.weight.device
        dtype = self.embed_dtype
        triton_scan = resolve_mamba_chunk_scan() if device.type == "cuda" else None

        # 1. Shared prefix pass (runs once for all Q query rows).
        pfx_kv: dict[int, tuple[Tensor, Tensor]] = {}
        pfx_conv: dict[int, Tensor] = {}
        pfx_ssm: dict[int, Tensor] = {}
        pfx_len = int(prefix_ids.numel())
        if pfx_len > 0:
            h = self.embed_tokens(prefix_ids)
            for idx, block in enumerate(self.layers):
                normed = block.norm(h)
                if block.kind == "attention":
                    q, k, v = block.mixer._project_qkv(normed)
                    attn_out = prefill_prefix_attention(q, k, v)
                    pfx_kv[idx] = (k.contiguous(), v.contiguous())
                    out = block.mixer.o_proj(attn_out.reshape(pfx_len, -1))
                elif block.kind == "mamba":
                    out, conv_s, ssm_s = self._mamba_prefix_step(block.mixer, normed, triton_scan)
                    pfx_conv[idx] = conv_s
                    pfx_ssm[idx] = ssm_s
                else:
                    out = block.mixer(normed)
                h = h + out

        # 2. Microbatched suffix passes over Q rows (bounded by max_batch_tokens and max_batch_size).
        n_rows = len(suffix_lens)
        logits_chunks: list[Tensor] = []
        row_start = 0
        tok_start = 0
        while row_start < n_rows:
            row_end = row_start
            max_s = 0
            mb_tok = 0
            while row_end < n_rows and (row_end - row_start) < max_batch_size:
                cand_s = suffix_lens[row_end]
                next_max = cand_s if cand_s > max_s else max_s
                next_count = row_end - row_start + 1
                if row_end > row_start and next_count * next_max > max_batch_tokens:
                    break
                max_s = next_max
                mb_tok += cand_s
                row_end += 1

            mb_lens = suffix_lens[row_start:row_end]
            mb_size = len(mb_lens)
            mb_ids = packed_suffix_ids[tok_start : tok_start + mb_tok]
            mb_verdicts = verdict_embeds[row_start:row_end].reshape(-1, self.config.hidden_size)

            # Precompute flat scatter indices into [B * S_max] and final real token index per row.
            real_positions: list[int] = []
            last_positions: list[int] = []
            tok_cursor = 0
            for b, s_len in enumerate(mb_lens):
                base = b * max_s
                real_positions.extend(range(base, base + s_len))
                tok_cursor += s_len
                last_positions.append(tok_cursor - 1)
            real_idx = torch.tensor(real_positions, dtype=torch.long, device=device)
            last_idx = torch.tensor(last_positions, dtype=torch.long, device=device)

            attn_plan = PrefixSuffixAttnPlan.prepare(
                mb_lens,
                num_qo_heads=self.config.num_attention_heads,
                num_kv_heads=self.config.num_key_value_heads,
                head_dim=self.config.head_dim,
                dtype=dtype,
                device=device,
            )

            h = self.embed_with_verdicts(mb_ids, mb_verdicts)
            for idx, block in enumerate(self.layers):
                normed = block.norm(h)
                if block.kind == "attention":
                    q, k, v = block.mixer._project_qkv(normed)
                    k_pfx, v_pfx = pfx_kv.get(idx, (None, None))
                    attn_out = attn_plan.run(q, k, v, k_pfx, v_pfx)
                    out = block.mixer.o_proj(attn_out.reshape(mb_tok, -1))
                elif block.kind == "mamba":
                    out = self._mamba_suffix_step(
                        block.mixer,
                        normed,
                        conv_pfx=pfx_conv.get(idx),
                        ssm_pfx=pfx_ssm.get(idx),
                        batch_size=mb_size,
                        max_suf_len=max_s,
                        suffix_lens=mb_lens,
                        real_idx=real_idx,
                        triton_scan=triton_scan,
                    )
                else:
                    out = block.mixer(normed)
                h = h + out

            last_hidden = self.norm_f(h.index_select(0, last_idx))
            logits_chunks.append(self.option_logits(last_hidden, option_ids))

            row_start = row_end
            tok_start += mb_tok

        return torch.cat(logits_chunks, dim=0)
