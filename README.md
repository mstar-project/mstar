<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mstar-project/mstar/main/assets/mstar-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/mstar-project/mstar/main/assets/mstar-logo.svg" alt="M-star" width="300">
  </picture>
</p>

<h3 align="center">A universal serving system for composite, any-to-any multimodal models</h3>

<p align="center">
  <em>Models are dataflow graphs &nbsp;·&nbsp; requests are <strong>Walks</strong> &nbsp;·&nbsp; one runtime serves them all</em>
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="#supported-models"><b>Models</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp;
  <a href="https://docs.m-star.org"><b>Docs</b></a> &nbsp;·&nbsp;
  <a href="https://discord.gg/9J2NgcHGPq"><b>Discord</b></a> &nbsp;·&nbsp;
  <a href="https://m-star.org/"><b>Blog</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2606.12688"><b>Paper</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-12284c.svg" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.12-12284c.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/modalities-text_image_audio_video_action-12284c.svg" alt="Modalities">
  <a href="https://docs.m-star.org"><img src="https://img.shields.io/badge/docs-online-12284c.svg" alt="Docs"></a>
  <a href="https://discord.gg/9J2NgcHGPq"><img src="https://img.shields.io/badge/Discord-join-5865f2.svg?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://arxiv.org/abs/2606.12688"><img src="https://img.shields.io/badge/paper-arXiv-b31b1b.svg" alt="Paper (arXiv)"></a>
</p>

---

## What is M*?

**M\*** (pronounced *"M-star"*) is a serving system for the new generation of **composite multimodal models** — models built from structurally distinct components (vision encoders, transformer backbones, diffusion and flow heads, audio codecs, action generators, world-model predictors) whose execution path changes with the input and the task.

LLM serving stacks assume inference is a single autoregressive loop. Composite models broke that assumption. M\*'s core idea is the **Walk Graph**: a model is a dataflow graph of its components, and every request is a *Walk* over that graph. A single runtime serves unified multimodal models, omni models, speech LMs, vision-language-action policies, and world models — at or above the performance of engines specialized for each.

**Fast** — per-component fast paths, matched to each component's bottleneck:
- Paged attention (FlashInfer) and continuous batching for autoregressive backbones
- CUDA-graph capture for encoders and decode
- Classifier-free-guidance parallelism for diffusion / flow
- Tensor parallelism and Ulysses sequence parallelism, composable as a TP × SP mesh per component
- Sliding-window chunk streaming for audio codecs
- Component-level disaggregation with pluggable tensor transport (shared memory, TCP, RDMA)

**Flexible** — the abstraction mirrors the model:
- One small Python file per model declares its component graph and its Walks
- A YAML file maps components to GPUs at per-component, per-walk granularity — arbitrary disaggregation, no code changes
- Text, image, audio, video, and robot actions, in and out
- A **Python SDK**, an **OpenAI-compatible API**, and a native streaming endpoint

> **Roadmap.** M\* is evolving toward *many-model, agentic* multimodal serving — routing requests across many models and tools within one graph-scheduled runtime.

## Quickstart

You need:

- Linux on x86-64 or aarch64, and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- An NVIDIA GPU with driver r580 or newer. BAGEL, the model below, uses about 55 GB of GPU memory with its default
  settings.
- The CUDA 13 toolkit, because M* compiles kernels on the first start. Install it
  [from NVIDIA](https://docs.m-star.org/installation#cuda-toolkit-install). Ubuntu's own `nvidia-cuda-toolkit` package is
  too old.

```bash
uv venv --managed-python --python 3.12 --seed
source .venv/bin/activate
uv pip install --torch-backend=auto "mstar-ai[bagel]"
mstar serve bagel --host 127.0.0.1
```

The first start downloads about 30 GB of weights and compiles for several minutes. The server is ready when this prints
`{"status":"healthy"}`:

```bash
curl -fsS http://127.0.0.1:8000/health
```

`--host 127.0.0.1` accepts requests from this machine only. The default is every network interface, so set `--api-key`
when you leave it out.

**Python SDK**, from a second terminal in the same environment:

```python
from mstar import MStarClient

client = MStarClient("http://localhost:8000")
print(client.chat("What is the capital of France?").text)

cat = client.generate_image("a cat in a hat")          # PNG bytes
open("cat.png", "wb").write(cat)
open("painting.png", "wb").write(client.edit_image("make it a watercolor", "cat.png"))

for event in client.chat("Tell me a story", stream=True):
    print(getattr(event, "text", ""), end="", flush=True)
```

**OpenAI-compatible API**, after `uv pip install openai`, for every model whose row in the table below lists a `/v1/`
route:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = client.chat.completions.create(model="bagel", messages=[{"role": "user", "content": "hi"}])
print(reply.choices[0].message.content)
client.images.generate(model="bagel", prompt="a cat")
```

### Other models

Each model has its own extra, listed in the [model matrix](https://docs.m-star.org/models#matrix). Install it, then start
the model by name. Kokoro, for example, turns text into speech:

```bash
uv pip install --torch-backend=auto "mstar-ai[kokoro]"
mstar serve kokoro --host 127.0.0.1
```

```python
from mstar import MStarClient

MStarClient("http://localhost:8000").tts("Hello there", voice="af_heart").to_wav("hello.wav")
```

- One GPU: `flux2_klein` · `vjepa2` · `cosmos3` · `cosmos3_droid` · `kokoro`
- Two GPUs: `qwen3_omni`
- One GPU, after you accept the model's terms on Hugging Face and run `hf auth login`:
  [`orpheus`](https://huggingface.co/canopylabs/orpheus-3b-0.1-pretrained) ·
  [`pi05`](https://huggingface.co/google/paligemma-3b-pt-224)

The PyPI package is `mstar-ai` (`mstar-project` and `mstar-serve` install the same thing). The import package and the CLI
are `mstar`. This README describes `main`, which can be ahead of the release. To run `main`, install from a checkout with
`uv pip install --torch-backend=auto -e '.[bagel]'` and build the [Rust extension and HTTP frontend](#rust-extension).
FlashAttention is recommended for BAGEL. It publishes no wheel for `main`'s torch 2.14, so
[build it from source](https://docs.m-star.org/installation#flash-attention).

Runnable scripts and `curl` examples live in [`examples/`](https://github.com/mstar-project/mstar/tree/main/examples). Power users can launch any
deployment with an explicit config: `mstar-serve --config configs/<model>.yaml`.

## Supported models

| Model | Family | Input → Output | Endpoints |
|-------|--------|----------------|-----------|
| [BAGEL](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) | Unified multimodal | text, image → text, image | `/v1/chat/completions`, `/v1/images/generations` |
| [Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | Omni | text, image, audio, video → text, speech | `/v1/chat/completions` |
| [Qwen3.5 0.8B–27B](https://huggingface.co/Qwen/Qwen3.5-4B) / [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Vision-language model | text, image → text (hybrid gated-DeltaNet attention) | `/v1/chat/completions`, `/generate` |
| [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) *(Beta)* | Vision-language model | text, image → text (sliding-window and NoPE attention layers 3:1) | `/v1/chat/completions`, `/generate` |
| [Command A+](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) *(Experimental)* | Vision-language model | text, image → text (218B MoE, 25B active) | `/generate` |
| [Phi-4-multimodal](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) *(Beta)* | Multimodal LM | text, image, audio → text | `/v1/chat/completions`, `/generate` |
| [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) *(Beta)* | Omni | text, image, audio → text, speech (half-duplex) | `/generate` |
| [Kumo-Labs TLP](https://huggingface.co/nvidia/Kumo-Labs-Tabular-Language-Predictor) *(Experimental)* | Multimodal tabular LLM | text, table → text (classification, up to 8 classes; single-row or whole-table) | `/generate` |
| [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2-FP8) / [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | Language model | text → text (fp8 MoE, TP8, MTP drafting); GLM-5.3-Flash also text, image, video → text on `/generate` (TP2 on 288 GB GPUs) | `/v1/chat/completions`, `/generate` |
| [Ripple-65B Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) *(Experimental)* | Language model | text → text (sliding-window and NoPE attention layers 4:1) | `/v1/chat/completions`, `/generate` |
| [Nemotron VoiceChat](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) *(Beta)* | Full-duplex speech LM | speech → text, speech (streamed) | `/generate` |
| [Orpheus](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) | Speech LM | text → speech | `/v1/audio/speech` |
| [Fish Audio S2-Pro](https://huggingface.co/fishaudio/s2-pro) | Speech LM | text, reference audio → speech (streamed; weights under the Fish Audio Research License, non-commercial use only) | `/v1/audio/speech` |
| [Qwen3-TTS 0.6B / 1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | Speech LM | text (+ voice instruction or reference audio) → speech (streamed; CustomVoice, VoiceDesign and Base variants) | `/v1/audio/speech` |
| [Chatterbox / Multilingual / Turbo](https://huggingface.co/ResembleAI/chatterbox) | Speech LM | text, reference audio → speech (voice cloning; 23 languages in Multilingual) | `/v1/audio/speech` |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | Masked-diffusion TTS | text, reference audio → speech (multilingual voice cloning) | `/v1/audio/speech` |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | TTS | text → speech (54 voices, sentence-streamed) | `/v1/audio/speech` |
| [CosyVoice3 0.5B](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | Speech LM | text, reference audio → speech (streamed; voice cloning) | `/v1/audio/speech` |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | TTS | text (+ voice description or reference audio) → speech (streamed, 48 kHz) | `/v1/audio/speech` |
| [Whisper large-v3 / large-v3-turbo](https://huggingface.co/openai/whisper-large-v3) | ASR | speech → text | `/v1/audio/transcriptions` |
| [Qwen3-ASR 0.6B / 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | ASR | speech → text (30 languages; live transcription on 0.6B) | `/v1/audio/transcriptions`, `/v1/realtime` |
| [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2) / [Canary-Qwen 2.5B](https://huggingface.co/nvidia/canary-qwen-2.5b) | ASR | speech → text (Canary: 25 European languages and translation; Canary-Qwen: English) | `/v1/audio/transcriptions` |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) / [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | ASR | speech → text (Parakeet: 25 European languages, detected) | `/v1/audio/transcriptions` |
| [Higgs Audio v3 STT](https://huggingface.co/bosonai/higgs-audio-v3-stt) *(Beta)* | ASR | speech → text | `/v1/audio/transcriptions` |
| [Omnilingual ASR CTC 300M–7B](https://huggingface.co/facebook/omniASR-CTC-300M) | ASR | speech → text (1,600+ languages) | `/v1/audio/transcriptions` |
| [Cosmos3 Nano / Super](https://huggingface.co/nvidia/Cosmos3-Nano) | World model | text, image, video → image, video (+ sound), robot actions | `/v1/images/generations`, `/v1/videos/generations` |
| [Cosmos3 Policy DROID](https://huggingface.co/nvidia/Cosmos3-Nano-Policy-DROID) | Robot policy | text, image, video → robot actions, video | `/generate`, `/v1/images/generations`, `/v1/videos/generations` |
| [Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) | 480p world model + VLM | text, image, video → image, video (streamed windows), robot actions, text | `/v1/chat/completions`, `/v1/images/generations`, `/v1/videos/generations`, `/generate`, `/generate/ws` |
| [Pi0.5](https://huggingface.co/lerobot/pi05_base) | Vision-language-action | text, image, state → robot actions | `/generate` |
| [V-JEPA 2 / 2-AC](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | World model | video (+ actions) → latents, rollouts | `/generate` |
| [Waypoint-1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B) | Interactive world model | controller input (mouse, buttons, scroll) → live video frames | `/generate` |
| [LingBot-World-V2 1.3B](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast) | Interactive world model | text, image, camera trajectory → video (streamed chunks; weights CC-BY-NC-SA-4.0) | `/generate` |
| [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | Video diffusion | text, image → video | `/v1/videos/generations`, `/generate` |
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) *(Beta)* | Audio-video diffusion | text → video + stereo audio (8-step distilled; gated, LTX-2.x Community License) | `/v1/videos/generations`, `/generate` |
| [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) *(Beta)* | Audio-video diffusion | text, first and last frame → video + stereo audio (33B DiT; MiniMax H3 Community License) | `/v1/videos/generations`, `/generate` |
| [FLUX.2 klein 4B / 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Image diffusion | text, image → image (4-step distilled, editing; 4B Apache-2.0, 9B under the FLUX Non-Commercial License) | `/v1/images/generations`, `/v1/images/edits` |
| [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Image diffusion | text → image (8-step distilled) | `/v1/images/generations` |

Every model is reachable through the SDK and the native `/generate` endpoint; the OpenAI-compatible
routes cover the chat, speech, transcription, image, and video models. Registry keys, configs and
per-model notes are in the [model catalog](https://docs.m-star.org/models).

## How it works

```
HTTP / SDK  →  API Server  →  Conductor  →  Workers (one per GPU)  →  streaming results
                                  │              │
                          walks the graph,   own subgraphs; route tensors
                          schedules walks    directly to one another
```

A model declares a **computation graph** of components and a set of named **Walks** (e.g.
`prefill`, `decode`, `image_gen`). The **Conductor** turns each request into a walk over that graph
and schedules it; **Workers** each own a subgraph on their GPU and stream tensors directly to one
another. Logical graph structure is decoupled from physical placement, so the same model runs
single-GPU or fully disaggregated by changing only the YAML `node_groups`. Four composable
primitives — `Sequential`, `Parallel`, `Loop`, and a cross-partition
`StreamingGraphEdge` — express every model family above. See the [paper](https://arxiv.org/abs/2606.12688) for the full design.

### Rust extension

Serving needs the `mstar_rust` extension (vendored in [`rust/`](https://github.com/mstar-project/mstar/tree/main/rust)): the graph runtime is
Rust, and every process sends its control messages on the extension's ZeroMQ transport. Each
process logs it at startup (`control mesh transport: rust <version> from <path>`).
From a checkout, build it with [maturin](https://www.maturin.rs): `uv pip install maturin && maturin develop --release -m rust/Cargo.toml`.
`mstar serve` serves HTTP from the `mstar-server` binary ([`rust/server/`](https://github.com/mstar-project/mstar/tree/main/rust/server)); from a checkout, build it too:
`cargo build --release --manifest-path rust/server/Cargo.toml`.
The Linux wheels of `mstar-ai` on PyPI carry both, the extension with libzmq 4.3.4 statically linked under
LGPL-3.0-or-later and its static-linking exception ([PACKAGING.md](https://github.com/mstar-project/mstar/blob/main/PACKAGING.md) has where its source is).
See the [installation docs](https://docs.m-star.org/installation) and
[environment variables](https://docs.m-star.org/environment_variables).

## Performance

Across every model we benchmark, M\* matches or beats the system specialized for that family — unified
models (BAGEL), omni and speech models (Qwen3-Omni, Orpheus), and world models (Cosmos3, V-JEPA 2) — by executing
only the components each request needs and giving each its own fast path: paged attention and continuous
batching for autoregressive backbones, classifier-free-guidance parallelism for diffusion, chunk streaming
for audio codecs, and persistent-cache loops for world-model rollouts.

Benchmark numbers shift as systems evolve — ours and everyone else's — so rather than freeze figures here
that go stale, we keep the current results and full methodology in the
[blog post](https://m-star.org/) and the [paper](https://arxiv.org/abs/2606.12688).

## Contributing

Issues and pull requests are welcome. Found a bug, or want a model or feature supported?
**[Open an issue](https://github.com/mstar-project/mstar/issues).** To add a model yourself,
follow the [Adding a New Model](https://docs.m-star.org/adding_models) guide.
PRs to `main` go through review and CI (`ruff`).

Questions, ideas or something you built? Come say hi on [Discord](https://discord.gg/9J2NgcHGPq).

## Citation

If you use M\* in your research, please cite:

```bibtex
@article{mstar2026,
  title  = {M*: A Modular, Extensible, Serving System for Multimodal Models},
  author = {Jha, Atindra and Sagan, Naomi and Kamahori, Keisuke and Sivgin, Irmak and
            Sanda, Rohan and Gao, Steven and Horowitz, Mark and Zettlemoyer, Luke and
            Hsu, Olivia and Leskovec, Jure and Kasikci, Baris and Wang, Stephanie},
  year   = {2026},
  eprint = {2606.12688},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

From Stanford University, the University of Washington and Carnegie Mellon University. Correspondence: `info@m-star.org`.

## Acknowledgments

M\* builds on ideas and proven primitives from the open-source community — paged attention and
continuous batching ([vLLM](https://github.com/vllm-project/vllm)),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) kernels, streaming speech serving
(VoxServe), and RDMA tensor transport ([Mooncake](https://github.com/kvcache-ai/Mooncake)).

## License

[Apache License 2.0](https://github.com/mstar-project/mstar/blob/main/LICENSE).
