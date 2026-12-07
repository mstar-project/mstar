"""Record transformers' Inkling 2 Mini as the oracle for M*'s port.

Runs in a separate venv with transformers >= 5.24 (``inkling2_loop``), whose torch matches the serving venv's,
under one GPU of 80 GB:

  python -I test/inkling2/record.py OUT_DIR --controls --fp32

records the bf16 oracle (greedy runs and hidden states; ``--only a,b`` for some prompts, into an existing OUT_DIR),
with ``--chunk-attention`` transformers' eager attention split into blocks of query rows (`chunk_attention`; the
~10,000-token prompt needs it to fit), with ``--controls`` its greedy runs with one mechanism
off each (the loop's messages, the distance bias), the negative controls `served_checks.py` holds M* away from,
and with ``--fp32`` an fp32-compute run of the 'sky' prompt.

Experts: transformers' loader rounds each NVFP4 expert's per-expert factor (``amax``) to bf16 before it
dequantizes, and M*'s loader keeps it fp32, as the format and vLLM's reference do. So the oracle's experts are
dequantized again here with the fp32 factor, and both run one weight set; the rest of the weights are equal.

``--fp32`` runs the same bf16 weights in fp32 compute: the model doesn't fit one GPU in fp32, so each decoder
layer is upcast while it runs, and the embeddings, final norm and head stay fp32, which makes the residual
stream and every layer fp32. Both bf16 runs (this one and M*'s) are measured against it.

Saves, per prompt: the chat-templated input ids, greedy output ids and per-step logits (top-20 for the long
one), and for 'sky' every visit's hidden state (transformers' recorded outputs: the embeddings, each of the 48
visits, the last of them replaced by the final normed output).
"""

import json
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

MODEL = "thinkingmachines/Inkling-2-Mini"
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
LONG_TEXT = (
    "The history of the lighthouse at Point Arden begins in 1871, when the harbour board voted to replace "
    "the oil lamp that fishermen had kept burning on the rocks for two generations. The first keeper, a "
    "former ship's carpenter named Elias Morrow, kept a daily log that survives to this day. "
)


def prompts() -> dict[str, str]:
    """User messages: two short ones; one of 3,678 tokens, past the 1,024-token window; and one of about 10,000,
    past the 8,192-token largest captured prefill and the position where full attention's log scale starts."""
    question = "\n\nIn one sentence: who was the first keeper and what was his former job?"
    return {
        "sky": "Explain in one sentence why the sky is usually blue.",
        "math": "What is 17 times 24? Answer with the number only.",
        "long": " ".join(f"[{i}] {LONG_TEXT}" for i in range(48)) + question,
        "very_long": " ".join(f"[{i}] {LONG_TEXT}" for i in range(130)) + question,
    }


def _dequant_nvfp4(weight, scale, amax, denominator):
    values = torch.tensor(E2M1, device=weight.device)
    byte = torch.arange(256, device=weight.device)
    byte_values = torch.stack((values[byte & 0xF], values[byte >> 4]), dim=-1)
    factor = amax.float() / denominator.float()
    experts, rows = weight.shape[:2]
    out = torch.empty(experts, rows, weight.shape[2] * 2, dtype=torch.bfloat16, device=weight.device)
    for start in range(0, experts, 8):
        c = slice(start, start + 8)
        block = scale[c].float()
        vals = byte_values[weight[c].view(torch.uint8).long()].view(*block.shape, 16) * block[..., None]
        out[c] = (vals * factor[c, None, None, None]).reshape(-1, rows, weight.shape[2] * 2).bfloat16()
    return out


def redo_experts(model) -> None:
    """The NVFP4 experts again, with the fp32 factor (see the module docstring)."""
    snap = snapshot_download(MODEL)
    lm = model.model.language_model
    with safe_open(f"{snap}/model-00001-of-00001.safetensors", "pt", device="cuda") as f:
        keys = set(f.keys())
        for li, layer in enumerate(lm.layers):
            for which, param in (("w13", layer.mlp.experts.gate_up_proj), ("w2", layer.mlp.experts.down_proj)):
                p = f"model.llm.layers.{li}.mlp.experts.{which}_weight"
                if p + "_amax" not in keys:
                    continue
                w = _dequant_nvfp4(f.get_tensor(p), f.get_tensor(p + "_scale"), f.get_tensor(p + "_amax"),
                                   f.get_tensor(p + "_outer_scale_denominator"))
                if which == "w13":
                    e, r, c = w.shape
                    w = w.view(e, r // 2, 2, c).transpose(1, 2).reshape(e, r, c)
                with torch.no_grad():
                    param.copy_(w)


def chunk_attention(rows: int = 2048) -> None:
    """transformers' eager attention one block of query rows at a time, the same math per row, in the language
    model and the vision tower: its fp32 softmax over a ~10,000-token prompt's whole score matrix, or a 12 MP
    photo's 30,705 tower rows, does not fit one GPU beside the weights."""
    from transformers.models.inkling2 import modeling_inkling2
    from transformers.models.inkling2_loop import modeling_inkling2_loop

    for m in (modeling_inkling2_loop, modeling_inkling2):
        _chunk(m, rows)


def _chunk(m, rows: int) -> None:
    whole = m.eager_attention_forward

    def chunked(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None,
                **kwargs):
        if query.shape[2] <= rows:
            return whole(module, query, key, value, attention_mask, scaling, dropout, position_bias, sinks, **kwargs)
        outs = []
        for i in range(0, query.shape[2], rows):
            def cut(t, i=i):
                return t if not torch.is_tensor(t) or t.shape[-2] == 1 else t[..., i:i + rows, :]
            out, _ = whole(module, query[:, :, i:i + rows], key, value, cut(attention_mask), scaling, dropout,
                           cut(position_bias), cut(sinks), **kwargs)
            outs.append(out)
        return torch.cat(outs, dim=1), None

    m.eager_attention_forward = chunked


def _ids(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                   return_dict=True, return_tensors="pt", reasoning_effort="none")["input_ids"].cuda()


def record_bf16(model, tok, out: Path, meta: dict, only: set[str] | None = None) -> None:
    for name, text in prompts().items():
        if only and name not in only:
            continue
        ids = _ids(tok, text)
        rec = {"input_ids": ids.cpu()}
        with torch.no_grad():
            if name == "sky":
                fwd = model(input_ids=ids, output_hidden_states=True, use_cache=False)
                rec["hidden_states"] = torch.stack([h[0].cpu() for h in fwd.hidden_states])
                rec["prompt_logits"] = fwd.logits[0].float().cpu()
            gen = model.generate(input_ids=ids, max_new_tokens=48, do_sample=False, output_logits=True,
                                 return_dict_in_generate=True)
        rec["output_ids"] = gen.sequences[0, ids.shape[1]:].cpu()
        logits = torch.stack([s[0].float().cpu() for s in gen.logits])
        if ids.shape[1] > 1000:
            top = logits.topk(20, dim=-1)
            rec["step_top20_values"], rec["step_top20_indices"] = top.values, top.indices
        else:
            rec["step_logits"] = logits
        torch.save(rec, out / f"{name}.pt")
        meta["prompts"][name] = {"prompt_tokens": ids.shape[1],
                                 "text": tok.decode(rec["output_ids"], skip_special_tokens=False)}
        print(f"[{name}] {meta['prompts'][name]}", flush=True)


def record_controls(model, tok, out: Path, only: set[str] | None = None) -> None:
    """Greedy runs with the loop's messages off (each later pass without the previous pass's), and with the
    distance bias off, each prompt's ids as ``control_{mechanism}_{prompt}.pt``."""
    lm = model.model.language_model
    attns = [layer.self_attn.relative_position_bias for layer in lm.layers]
    for mechanism in ("no_messages", "no_bias"):
        if mechanism == "no_messages":
            lm.message_input.forward = lambda *args, **kwargs: None
        else:
            for rpb in attns:
                rpb.forward = lambda *args, **kwargs: 0.0
        for name, text in prompts().items():
            if only and name not in only:
                continue
            ids = _ids(tok, text)
            with torch.no_grad():
                gen = model.generate(input_ids=ids, max_new_tokens=48, do_sample=False)
            torch.save({"output_ids": gen[0, ids.shape[1]:].cpu()}, out / f"control_{mechanism}_{name}.pt")
        for module in (lm.message_input, *attns):
            module.__dict__.pop("forward", None)


def record_fp32(model, tok, out: Path) -> None:
    lm = model.model.language_model
    lm.embed_tokens.float()
    lm.norm.float()
    model.lm_head.float()
    for layer in lm.layers:
        layer.register_forward_pre_hook(lambda m, args, kwargs: m.float() and None, with_kwargs=True)
        layer.register_forward_hook(lambda m, args, output: m.bfloat16() and None)
    with torch.no_grad():
        fwd = model(input_ids=_ids(tok, prompts()["sky"]), output_hidden_states=True, use_cache=False)
    assert fwd.hidden_states[1].dtype == torch.float32
    torch.save({"hidden_states": torch.stack([h[0].float().cpu() for h in fwd.hidden_states]),
                "prompt_logits": fwd.logits[0].float().cpu()}, out / "sky_fp32.pt")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
    ).eval()
    redo_experts(model)
    if "--chunk-attention" in sys.argv:
        chunk_attention()
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if only and meta_path.exists() else {"prompts": {}}
    meta.update({"load_s": time.time() - t0, "torch": torch.__version__})
    record_bf16(model, tok, out, meta, only)
    if "--controls" in sys.argv:
        record_controls(model, tok, out, only)
    if "--fp32" in sys.argv:
        record_fp32(model, tok, out)
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
