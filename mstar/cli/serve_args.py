"""Command-line arguments for the direct mstar-serve launcher."""

import argparse

from mstar.api_server.auth import API_KEY_ENV
from mstar.utils.socket_prefix import per_port_socket_prefix


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="mstar — launch API server and conductor from a config file"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--api-key", type=str, default=None,
        help=f"Require 'Authorization: Bearer <key>' on every route except /health and "
             f"/metrics (default: {API_KEY_ENV}; unset means no check). Prefer the environment "
             f"variable: a flag shows in the process list",
    )
    parser.add_argument("--mooncake-port", type=int, default=8080)
    parser.add_argument(
        "--socket-path-prefix", type=str, default=None,
        help="ZMQ IPC socket path prefix (shared with conductor/workers); "
             "default /tmp/mstar_<user>_<port>/",
    )
    parser.add_argument(
        "--upload-dir", type=str, default="/tmp/mstar_uploads",
        help="Directory for temporary uploaded files",
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0,
        help="Per-request timeout in seconds",
    )
    parser.add_argument(
        "--enable-nvtx",
        action="store_true",
        help="Enable NVTX markers during CUDA execution (disabled on XPU and CPU)",
    )
    parser.add_argument(
        "--tensor-comm-protocol",
        type=str, default="RDMA",
        help="Tensor transfer protocol: RDMA, TCP, or SHM (shared memory)"
    )
    parser.add_argument(
        "--tcp-transfer-device",
        type=str, default="",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=None,
        help="Directory for caching downloaded HuggingFace model files",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--log-stats",
        action="store_true",
        help="Print per-request profiling stats when each request finishes",
    )
    parser.add_argument(
        "--log-stats-file", type=str, default=None,
        help="Append per-request profiling stats to this file (implies --log-stats)",
    )
    parser.add_argument(
        "--enable-metrics", action="store_true",
        help="Serve Prometheus metrics at /metrics (needs mstar-ai[metrics])",
    )
    parser.add_argument(
        "--python-frontend", action="store_true",
        help="Serve HTTP from the deprecated uvicorn/FastAPI frontend instead "
             "of mstar-server, the default",
    )
    # the default since mstar-server became it; kept so existing commands run
    parser.add_argument("--rust-frontend", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--rust-frontend-bin", type=str, default=None,
        help="Path to the mstar-server binary (default: MSTAR_SERVER_BIN, "
             "the environment's scripts dir, $PATH, then "
             "rust/server/target/release)",
    )
    return parser


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    args = parser.parse_args(argv)
    if args.python_frontend and (args.rust_frontend or args.rust_frontend_bin):
        parser.error("--python-frontend serves without mstar-server, so it takes no --rust-frontend(-bin)")
    if args.socket_path_prefix is None:
        args.socket_path_prefix = per_port_socket_prefix(args.port)
    return args
