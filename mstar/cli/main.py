"""The ``mstar`` command — a one-command quickstart wrapper.

    mstar serve bagel                 # defaults, port 8000
    mstar serve qwen3_omni --gpus 0,1,2
    mstar serve orpheus --port 9000

``serve <model>`` resolves a sensible default config, fills in the
plumbing that the low-level ``mstar-serve`` requires (socket/upload dirs, a
single-node-safe tensor protocol, HF cache), and then delegates to the same
server entry point. Power users can still call ``mstar-serve --config ...``
directly, or pass ``--config`` here to override the default.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

import mstar
from mstar.utils.socket_prefix import per_port_socket_prefix

# Model name -> default config (relative to the repo's configs/).
DEFAULT_CONFIGS: dict[str, str] = {
    "bagel": "bagel_single_gpu.yaml",
    "bagel_cfg_parallel": "bagel_cfg_parallel.yaml",
    "command_a_plus": "command_a_plus_tp4.yaml",
    "cosmos3": "cosmos3_nano.yaml",
    "cosmos3_droid": "cosmos3_droid.yaml",
    "cosmos3_edge": "cosmos3_edge.yaml",
    "cosmos3_edge_droid": "cosmos3_edge_droid.yaml",
    "cosmos3_super": "cosmos3_super_tp2.yaml",
    "cosmos3_super_i2v_4step": "cosmos3_super_i2v_4step_tp2.yaml",
    "cosmos3_super_t2i_4step": "cosmos3_super_t2i_4step_tp2.yaml",
    "kokoro": "kokoro.yaml",
    "chatterbox": "chatterbox.yaml",
    "chatterbox_multilingual": "chatterbox_multilingual.yaml",
    "chatterbox_turbo": "chatterbox_turbo.yaml",
    "cosyvoice3": "cosyvoice3.yaml",
    "deepseek_ocr": "deepseek_ocr.yaml",
    "voxcpm2": "voxcpm2.yaml",
    "orpheus": "orpheus_colocated.yaml",
    "personaplex": "personaplex.yaml",
    "qwen3_omni": "qwen3omni_2gpu.yaml",
    "qwen3_tts": "qwen3tts.yaml",
    "omnivoice": "omnivoice.yaml",
    "minicpm_o": "minicpm_o.yaml",
    "qwen3_tts_1p7b": "qwen3tts_1p7b.yaml",
    "qwen3_tts_voicedesign": "qwen3tts_voicedesign.yaml",
    "qwen3_tts_base": "qwen3tts_base.yaml",
    "fish_s2_pro": "fish_s2_pro.yaml",
    "pi05": "pi05.yaml",
    "vjepa2": "vjepa2.yaml",
    "vjepa2_ac": "vjepa2_ac.yaml",
    # ASR — audio in, transcript out.
    "whisper_large": "whisper_large.yaml",
    "whisper_large_v3_turbo": "whisper_large_v3_turbo.yaml",
    "qwen3_asr": "qwen3_asr.yaml",
    "qwen3_asr_realtime": "qwen3_asr_realtime.yaml",
    "higgs_audio": "higgs_audio.yaml",
    "phi4mm": "phi4mm.yaml",
    "omnilingual_asr_ctc_300m": "omnilingual_asr_ctc_300m.yaml",
    "omnilingual_asr_ctc_1b": "omnilingual_asr_ctc_1b.yaml",
    "omnilingual_asr_ctc_3b": "omnilingual_asr_ctc_3b.yaml",
    "omnilingual_asr_ctc_7b": "omnilingual_asr_ctc_7b.yaml",
    # ASR: NVIDIA's FastConformer models, batched and captured.
    "canary": "canary.yaml",
    "canary_qwen": "canary_qwen.yaml",
    "parakeet": "parakeet.yaml",
    "nemotron_asr": "nemotron_asr.yaml",
    "wan22": "wan22.yaml",
    "waypoint": "waypoint.yaml",
    "lingbot_world_1_3b": "lingbot_world_1_3b.yaml",
    # Full-duplex speech-to-speech (NemotronLabs VoiceChat-11B).
    "nemotron_duplex": "nemotron_duplex.yaml",
    "flux2_klein": "flux2_klein.yaml",
    "ltx2_5": "ltx2_5.yaml",
    "minimax_h3": "minimax_h3.yaml",
    # bf16 fits one 141 GB GPU; muse_glimmer_tp2.yaml for two 80 GB ones
    "muse_glimmer": "muse_glimmer.yaml",
    # bf16 on four 80 GB GPUs; ripple_65b_tp2.yaml for two 141 GB ones
    "ripple_65b": "ripple_65b_tp4.yaml",
    "flux2_klein_9b": "flux2_klein_9b.yaml",
    "z_image_turbo": "z_image_turbo.yaml",
    "glm52": "glm52_tp8.yaml",
    "glm5_next": "glm5_next_tp8.yaml",
}

# qwen 3.5 series (dense)
qwen_3_5_dense_sizes = ("0.8", "2", "4", "9", "27")
DEFAULT_CONFIGS.update({
    f"qwen3_5_{size}b": f"qwen3_5_{size}b.yaml" \
        for size in qwen_3_5_dense_sizes
})
# 27B has no single-GPU form
DEFAULT_CONFIGS["qwen3_5_27b"] = "qwen3_5_27b_tp4.yaml"
# Qwen3.8-27B runs on the Qwen3.5 code; TP4 like the 3.5 27B
DEFAULT_CONFIGS["qwen3_8_27b"] = "qwen3_8_27b_tp4.yaml"
# dense Qwen3: 8B; other sizes take --config
DEFAULT_CONFIGS["qwen3_8b"] = "qwen3_8b.yaml"


def _repo_root() -> Path:
    # mstar package lives at <repo>/mstar/ ; configs/ sits at <repo>/configs/.
    return Path(mstar.__file__).resolve().parent.parent


def _resolve_config(model: str, override: str | None) -> str:
    if override:
        p = Path(override)
        if not p.exists():
            sys.exit(f"error: --config path not found: {override}")
        return str(p)
    if model not in DEFAULT_CONFIGS:
        avail = ", ".join(sorted(DEFAULT_CONFIGS))
        sys.exit(f"error: unknown model {model!r}. Known models: {avail}\n"
                 f"       (or pass --config <path.yaml> for a custom deployment)")
    name = DEFAULT_CONFIGS[model]
    # A pip install ships the default configs as package data under
    # mstar/default_configs/; find them there first so `mstar serve <model>`
    # works without a checkout. (A source checkout has only the marker there
    # and falls through to the repo configs/ below.)
    try:
        from importlib.resources import files
        packaged = files("mstar.default_configs") / name
        if packaged.is_file():
            return str(packaged)
    except (ModuleNotFoundError, FileNotFoundError, TypeError):
        pass
    # Repo checkout: <repo>/configs/.
    candidate = _repo_root() / "configs" / name
    if candidate.exists():
        return str(candidate)
    # Fall back to a CWD-relative configs/ (e.g. running from a checkout).
    cwd_candidate = Path("configs") / name
    if cwd_candidate.exists():
        return str(cwd_candidate)
    sys.exit(f"error: default config for {model!r} not found at {candidate}")


def _client_host(host: str) -> str:
    """``host`` as a client puts it in a URL: a wildcard bind isn't connectable, and an IPv6 address goes in
    brackets."""
    if host in ("0.0.0.0", "", "::"):
        return "localhost"
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _adapter_supports_chat(model: str) -> bool:
    """Whether the model's OpenAI adapter serves /v1/chat/completions. Imported here, so ``mstar --help`` and
    ``--version`` don't load the adapters (and torch); ``mstar serve`` imports them right after the banner."""
    from mstar.api_server.openai.adapters import get_adapter

    adapter = get_adapter(model)
    return adapter is not None and adapter.supports_chat


def _next_steps(model: str, host: str, port: int, api_key_set: bool = False) -> str:
    base = f"http://{_client_host(host)}:{port}"
    # Never echo the key itself; the SDK reads MSTAR_API_KEY when not passed one.
    sdk_key = ", api_key=\"<your key>\"" if api_key_set else ""
    oai_key = "<your key>" if api_key_set else "none"
    # Printed at launch, before the server has bound, so it says how to tell when it serves.
    lines = [
        "",
        f"  mstar is starting '{model}' on {base}; it serves once GET {base}/health returns 200",
        "  (a first start compiles and can take several minutes).",
        "",
        "  Python SDK:",
        "    from mstar import MStarClient",
        f"    client = MStarClient(\"{base}\"{sdk_key})",
    ]
    chat = _adapter_supports_chat(model)
    # These three also chat on /generate, with no OpenAI adapter.
    if chat or model in ("bagel_cfg_parallel", "command_a_plus", "minicpm_o"):
        lines.append("    print(client.chat(\"Hello!\").text)")
    if model == "deepseek_ocr":
        lines.append("    print(client.chat(\"Free OCR.\", images=[\"page.png\"]).text)")
    if model in ("bagel", "bagel_cfg_parallel"):
        lines.append("    open(\"out.png\",\"wb\").write(client.generate_image(\"a cat in a hat\"))")
    if model in ("cosmos3", "cosmos3_super"):
        lines.append("    open(\"out.png\",\"wb\").write(client.generate_image(\"a red cube on a wooden table\"))")
    if model in ("flux2_klein", "flux2_klein_9b", "z_image_turbo"):
        lines.append("    open(\"out.png\",\"wb\").write(client.generate_image(\"a cat holding a sign\"))")
    if model in ("flux2_klein", "flux2_klein_9b"):  # Z-Image is text-to-image only
        lines.append("    open(\"edit.png\",\"wb\").write(client.edit_image(\"make it a watercolor\", \"out.png\"))")
    if model == "ltx2_5":
        lines.append("    res = client.generate(text=\"a dog barking on a beach at sunset\",")
        lines.append("                          output_modalities=(\"video\", \"audio\"),")
        lines.append("                          height=544, width=960, num_frames=121)")
    if model == "minimax_h3":
        lines.append("    res = client.generate(text=\"a dog barking on a beach at sunset\",")
        lines.append("                          output_modalities=(\"video\", \"audio\"),")
        lines.append("                          height=768, width=1344, num_frames=124)")
    if model == "cosmos3_droid":
        lines.append("    res = client.generate(text=\"pick up the banana and place it in the bowl\",")
        lines.append("                           images=[\"frame.jpg\"], output_modalities=(\"action\",),")
        lines.append("                           action_mode=\"policy\", domain_name=\"droid_lerobot\",")
        lines.append("                           raw_action_dim=10, action_chunk_size=16)")
    if model == "qwen3_omni":
        lines.append("    client.chat(\"Say hi\", output_modalities=(\"text\",\"audio\")).save_audio(\"out.wav\")")
    if model == "omnivoice":
        lines.append("    client.tts(\"Xin chào\", language=\"Vietnamese\").to_wav(\"out.wav\")")
        lines.append("    # clone a voice: reference_audio=\"ref.wav\", ref_text=\"<its transcript>\"")
    if model in ("kokoro", "orpheus", "qwen3_omni", "qwen3_tts", "qwen3_tts_1p7b"):
        voice = {
            "kokoro": "af_heart",
            "orpheus": "tara",
            "qwen3_omni": "Ethan",
            "qwen3_tts": "Vivian",
            "qwen3_tts_1p7b": "Vivian",
        }[model]
        lines.append(f"    client.tts(\"Hello there\", voice=\"{voice}\").to_wav(\"out.wav\")")
    if model in ("chatterbox", "chatterbox_multilingual", "chatterbox_turbo"):
        lines.append("    client.tts(\"Hello there\", voice=\"default\", cfg_weight=0.5).to_wav(\"out.wav\")")
        if model == "chatterbox_multilingual":
            lines.append("    client.tts(\"Bonjour\", voice=\"default\", language_id=\"fr\").to_wav(\"fr.wav\")")
        lines.append("    # clone a voice: client.generate(text=\"Hello\", audio=\"ref.wav\",")
        lines.append("    #     input_modalities=(\"text\",\"audio\"), output_modalities=(\"audio\",))")
    if model == "qwen3_tts_voicedesign":
        lines.append("    client.tts(\"Hello there\", instruct=\"A calm, warm female voice\").to_wav(\"out.wav\")")
    if model == "qwen3_tts_base":
        lines.append("    client.tts(\"Hello there\", reference_audio=\"ref.wav\", "
                     "ref_text=\"...\").to_wav(\"out.wav\")")
    if model == "fish_s2_pro":
        lines.append("    client.tts(\"Hello there\").to_wav(\"out.wav\")")
        lines.append("    # clone a voice: reference_audio=\"ref.wav\", ref_text=\"<its transcript>\"")
    if model in ("pi05", "vjepa2", "vjepa2_ac"):
        lines.append("    res = client.generate(text=\"...\", output_modalities=(\"" +
                     ("action" if model == "pi05" else "video") + "\",))")
    if model == "personaplex":
        lines.append("    res = client.generate(audio=\"user.wav\", input_modalities=(\"audio\",),")
        lines.append("                          output_modalities=(\"audio\",\"text\"), voice=\"NATF2\")")
        lines.append("    res.save_audio(\"agent.wav\")  # agent track, time-aligned to user.wav")
    if model in ("whisper_large", "whisper_large_v3_turbo", "higgs_audio", "qwen3_asr", "qwen3_asr_realtime",
                 "canary", "canary_qwen", "parakeet", "nemotron_asr"):
        lines.append("    print(client.transcribe(\"speech.wav\", language=\"en\"))")
    if model.startswith("omnilingual_asr_ctc_"):
        lines.append("    res = client.generate(text=\"\", audio=\"speech.wav\", "
                     "input_modalities=(\"audio\",\"text\"))")
        lines.append("    print(res.text)  # transcript")

    # OpenAI-compatible snippet for the models that map to OpenAI semantics.
    if chat or model in ("orpheus", "kokoro", "cosmos3", "cosmos3_super", "whisper_large", "whisper_large_v3_turbo",
                         "higgs_audio", "qwen3_asr", "qwen3_asr_realtime", "flux2_klein", "flux2_klein_9b",
                         "z_image_turbo", "ltx2_5", "minimax_h3"):
        lines += ["", "  OpenAI-compatible:",
                  "    from openai import OpenAI",
                  f"    oai = OpenAI(base_url=\"{base}/v1\", api_key=\"{oai_key}\")"]
        if chat:
            lines.append(f"    oai.chat.completions.create(model=\"{model}\", "
                         "messages=[{\"role\":\"user\",\"content\":\"hi\"}])")
        if model in ("orpheus", "qwen3_omni", "kokoro"):
            voice = {"orpheus": "tara", "qwen3_omni": "Ethan", "kokoro": "af_heart"}[model]
            lines.append(f"    oai.audio.speech.create(model=\"{model}\", input=\"hi\", voice=\"{voice}\")")
        if model == "bagel":
            lines.append("    oai.images.generate(model=\"bagel\", prompt=\"a cat\")")
        if model in ("cosmos3", "cosmos3_super"):
            lines.append(f"    oai.images.generate(model=\"{model}\", prompt=\"a red cube\", size=\"320x192\")")
        if model in ("whisper_large", "whisper_large_v3_turbo", "higgs_audio", "qwen3_asr", "qwen3_asr_realtime"):
            lines.append(f"    oai.audio.transcriptions.create(model=\"{model}\", "
                         "file=open(\"speech.wav\", \"rb\"), language=\"en\")")
        if model in ("flux2_klein", "flux2_klein_9b", "z_image_turbo"):
            lines.append(f"    oai.images.generate(model=\"{model}\", prompt=\"a cat in a hat\", size=\"1024x1024\")")
        if model == "ltx2_5":
            lines.append("    oai.post(\"/videos/generations\", cast_to=dict, body={\"model\": \"ltx2_5\",")
            lines.append("             \"prompt\": \"a dog barking on a beach\", \"size\": \"960x544\"})")
        if model == "minimax_h3":
            lines.append("    oai.post(\"/videos/generations\", cast_to=dict, body={\"model\": \"minimax_h3\",")
            lines.append("             \"prompt\": \"a dog barking on a beach\", \"size\": \"1344x768\"})")
    if model.startswith("omnilingual_asr_ctc_"):
        lines += ["", "  OpenAI-compatible:",
                  "    from openai import OpenAI",
                  f"    oai = OpenAI(base_url=\"{base}/v1\", api_key=\"none\")",
                  f"    oai.audio.transcriptions.create(model=\"{model}\", file=open(\"speech.wav\", \"rb\")).text"]
    lines.append("")
    return "\n".join(lines)


def _serve(args: argparse.Namespace) -> None:
    config = _resolve_config(args.model, args.config)
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    if args.compile_level is not None:
        os.environ["MSTAR_COMPILE_LEVEL"] = str(args.compile_level)

    who = getpass.getuser() if hasattr(getpass, "getuser") else "mstar"
    socket_prefix = args.socket_path_prefix or per_port_socket_prefix(args.port)
    upload_dir = args.upload_dir or f"/tmp/mstar_uploads_{who}/"

    argv = [
        "--config", config,
        "--host", args.host,
        "--port", str(args.port),
        "--socket-path-prefix", socket_prefix,
        "--upload-dir", upload_dir,
        "--tensor-comm-protocol", args.tensor_comm_protocol,
        "--log-level", args.log_level,
    ]
    if args.cache_dir:
        argv += ["--cache-dir", args.cache_dir]
    if args.api_key is not None:
        argv += ["--api-key", args.api_key]
    if args.log_stats:
        argv += ["--log-stats"]
    if args.log_stats_file:
        argv += ["--log-stats-file", args.log_stats_file]
    if args.enable_metrics:
        argv += ["--enable-metrics"]
    if args.enable_nvtx:
        argv += ["--enable-nvtx"]
    if args.timeout is not None:
        argv += ["--timeout", str(args.timeout)]
    if args.tcp_transfer_device:
        argv += ["--tcp-transfer-device", args.tcp_transfer_device]
    if args.python_frontend:
        if args.rust_frontend or args.rust_frontend_bin:
            raise SystemExit("mstar: --python-frontend serves without mstar-server, "
                             "so it takes no --rust-frontend(-bin)")
        argv += ["--python-frontend"]
    if args.rust_frontend_bin:
        argv += ["--rust-frontend-bin", args.rust_frontend_bin]

    from mstar.api_server.auth import resolve_api_key

    print(_next_steps(args.model, args.host, args.port,
                      api_key_set=resolve_api_key(args.api_key) is not None), file=sys.stderr)

    from mstar.api_server.entrypoint import main as serve_main

    serve_main(argv)


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("mstar-ai")
    except PackageNotFoundError:  # a checkout on sys.path, not installed
        return "(not installed)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mstar", description="mstar multimodal inference CLI")
    parser.add_argument("--version", action="version", version=f"mstar {_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="launch a server for a model (one command)")
    serve.add_argument("model", help=f"model name ({', '.join(sorted(DEFAULT_CONFIGS))}) or use --config")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--api-key", default=None,
        help="require 'Authorization: Bearer <key>' on every route except /health "
             "and /metrics (default: MSTAR_API_KEY; unset means no check)",
    )
    serve.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1,2'")
    serve.add_argument(
        # unset leaves MSTAR_COMPILE_LEVEL alone, whose own default is 1
        "-O", "--compile-level", dest="compile_level", type=int, default=None, choices=[0, 1, 2],
        help="how much captured forwards' compiles tune (sets MSTAR_COMPILE_LEVEL): -O0 no tuning, "
             "fastest start; -O1 (default) coordinate descent; -O2 full max-autotune",
    )
    serve.add_argument("--config", default=None, help="override the default config (path to YAML)")
    serve.add_argument("--cache-dir", default=None, help="HuggingFace weight cache directory")
    serve.add_argument("--socket-path-prefix", default=None, help="ZMQ IPC socket prefix")
    serve.add_argument("--upload-dir", default=None, help="temp dir for uploaded media")
    serve.add_argument(
        "--tensor-comm-protocol", default="SHM",
        help="tensor transfer protocol (SHM is the safe single-node default; also TCP/RDMA)",
    )
    serve.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    serve.add_argument(
        "--log-stats", action="store_true",
        help="print per-request profiling stats when each request finishes",
    )
    serve.add_argument(
        "--log-stats-file", default=None,
        help="append per-request profiling stats to this file (implies --log-stats)",
    )
    serve.add_argument(
        "--enable-metrics", action="store_true",
        help="serve Prometheus metrics at /metrics (needs mstar-ai[metrics])",
    )
    serve.add_argument(
        "--enable-nvtx", action="store_true",
        help="emit NVTX markers for CUDA profiling (disabled on XPU and CPU)",
    )
    serve.add_argument(
        "--timeout", type=float, default=None,
        help="per-request timeout in seconds (the server's default: 600)",
    )
    serve.add_argument(
        "--tcp-transfer-device", default=None,
        help="network device for TCP tensor transport (default: auto)",
    )
    serve.add_argument(
        "--python-frontend", action="store_true",
        help="serve HTTP from the deprecated uvicorn/FastAPI frontend instead "
             "of mstar-server, the default",
    )
    # the default since mstar-server became it; kept so existing commands run
    serve.add_argument("--rust-frontend", action="store_true", help=argparse.SUPPRESS)
    serve.add_argument(
        "--rust-frontend-bin", default=None,
        help="path to the mstar-server binary (default: MSTAR_SERVER_BIN, "
             "the environment's scripts dir, $PATH, then "
             "rust/server/target/release)",
    )
    serve.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
