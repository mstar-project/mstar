"""Record transformers' Inkling 2 Mini on image prompts, the oracle for M*'s vision node.

Same venv as `record.py`, on one B300: the 12 MP photo needs over 190 GiB in the reference's tower and runs out of
memory on an H200.

  python -I test/inkling2/record_vision.py OUT_DIR [--only a,b]

Saves, per prompt (`vision_prompts`): the chat-templated input ids, each image's tiles (fp32, what the
reference's processor returns) and tile grid, the tower's embeddings in bf16 and with the tower in fp32, and
the greedy output ids and per-step logits. And two negative controls, the greedy ids with the tower's 2D
rotary off and with its position table resampled with ``align_corners=True``, which `served_checks_vision.py`
holds M* away from. ``--only`` records some prompts into an existing OUT_DIR.

The two large images are made here from the repo's (`large_images`) and saved in OUT_DIR, which the served
checks send. Attention runs in blocks of query rows (`record.chunk_attention`), the same math per row: their
tower and prompt don't fit one GPU otherwise.
"""

import copy
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration
from transformers.models.inkling2 import modeling_inkling2

sys.path.insert(0, str(Path(__file__).parent))
from record import MODEL, chunk_attention, redo_experts  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


BAGEL, LOGO, SOCIAL = (REPO / "test/manual/bagel/bagel.png", REPO / "assets/mstar-logo.png",
                       REPO / "assets/mstar-social.png")
# name -> (source, size): a 12 MP phone photo's size, 7,676 tokens, whose 30,705 tower rows pass the largest
# captured tower step; and 5120 x 2560, the 8,192 tokens an image may take, whose text takes the prompt past the
# 8,192-token step budget alone
LARGE = {"photo_12mp.png": (BAGEL, (4032, 3024)), "limit_13mp.png": (SOCIAL, (5120, 2560))}


def large_images(out: Path) -> None:
    """Each large image: its source cropped to the size's shape about the centre and upscaled (Lanczos), as an RGB
    PNG."""
    for name, (source, (w, h)) in LARGE.items():
        img = Image.open(source).convert("RGB")
        sw, sh = img.size
        cw, ch = min(sw, sh * w // h), min(sh, sw * h // w)
        box = ((sw - cw) // 2, (sh - ch) // 2, (sw - cw) // 2 + cw, (sh - ch) // 2 + ch)
        img.crop(box).resize((w, h), Image.Resampling.LANCZOS).save(out / name)


def vision_prompts(oracle: Path) -> dict[str, tuple[list[Path], str]]:
    """Images (in prompt order, before the text) and the question: a photo, a transparent logo, two images in one
    prompt, and the two large images, which are in the oracle's OUT_DIR."""
    return {
        "bagel": ([BAGEL], "Describe this image in one sentence."),
        "logo": ([LOGO], "What word is written in this image? Answer with the word only."),
        "two": ([BAGEL, SOCIAL], "Describe the first image, then the second, in one short sentence each."),
        "photo": ([oracle / "photo_12mp.png"], "Describe this image in one sentence."),
        "limit": ([oracle / "limit_13mp.png"], "Describe this image in one sentence."),
    }


def _inputs(processor, images: list[Path], text: str) -> dict:
    content = [{"type": "image", "image": Image.open(p)} for p in images] + [{"type": "text", "text": text}]
    return processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True, return_dict=True,
        return_tensors="pt", reasoning_effort="none",
    ).to("cuda")


def record(model, processor, out: Path, meta: dict, only: set[str] | None) -> None:
    tower = model.model.vision_tower
    tower32 = copy.deepcopy(tower).float()
    for name, (images, text) in vision_prompts(out).items():
        if only and name not in only:
            continue
        inputs = _inputs(processor, images, text)
        grid = inputs["image_grid_thw"]
        rec = {"input_ids": inputs["input_ids"].cpu(), "pixel_values": inputs["pixel_values"].cpu(),
               "image_grid_thw": grid.cpu()}
        with torch.no_grad():
            rec["image_embeds"] = tower(pixel_values=inputs["pixel_values"], image_grid_thw=grid).pooler_output.cpu()
            rec["image_embeds_fp32"] = tower32(
                pixel_values=inputs["pixel_values"].float(), image_grid_thw=grid,
            ).pooler_output.cpu()
            gen = model.generate(**inputs, max_new_tokens=48, do_sample=False, output_logits=True,
                                 return_dict_in_generate=True)
        prompt = inputs["input_ids"].shape[1]
        rec["output_ids"] = gen.sequences[0, prompt:].cpu()
        rec["step_logits"] = torch.stack([s[0].float().cpu() for s in gen.logits])
        torch.save(rec, out / f"{name}.pt")
        meta["prompts"][name] = {"prompt_tokens": prompt, "grids": grid.tolist(),
                                 "text": processor.tokenizer.decode(rec["output_ids"])}
        print(f"[{name}] {meta['prompts'][name]}", flush=True)


def record_controls(model, processor, out: Path, only: set[str] | None) -> None:
    """Greedy runs with the tower's rotary off (cos 1, sin 0) and with its position table resampled with
    ``align_corners=True``, as ``control_{mechanism}_{prompt}.pt``."""
    rotary = model.model.vision_tower.rotary_emb
    interpolate = modeling_inkling2.get_vision_interpolation_indices_and_weights
    for mechanism in ("no_rope", "align_corners"):
        if mechanism == "no_rope":
            def no_rope(x, position_ids, _dim=rotary.inv_freq.shape[0] * 4):
                n = position_ids.shape[0]
                return torch.ones(n, _dim, device=x.device), torch.zeros(n, _dim, device=x.device)
            rotary.forward = no_rope
        else:
            modeling_inkling2.get_vision_interpolation_indices_and_weights = (
                lambda *args, **kwargs: interpolate(*args, **{**kwargs, "align_corners": True})
            )
        for name, (images, text) in vision_prompts(out).items():
            if only and name not in only:
                continue
            inputs = _inputs(processor, images, text)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            ids = gen[0, inputs["input_ids"].shape[1]:].cpu()
            torch.save({"output_ids": ids}, out / f"control_{mechanism}_{name}.pt")
            print(f"[control {mechanism} {name}] {processor.tokenizer.decode(ids)!r}", flush=True)
        rotary.__dict__.pop("forward", None)
        modeling_inkling2.get_vision_interpolation_indices_and_weights = interpolate


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    large_images(out)
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
    ).eval()
    redo_experts(model)
    chunk_attention()
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if only and meta_path.exists() else {"prompts": {}}
    meta.update({"load_s": time.time() - t0, "torch": torch.__version__})
    record(model, processor, out, meta, only)
    record_controls(model, processor, out, only)
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
