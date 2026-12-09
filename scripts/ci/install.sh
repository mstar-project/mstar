#!/usr/bin/env bash
# Install one Mac check's dependencies, following .github/workflows/ci.yml.
# The caller supplies Python 3.12 and, for cpu-smoke and rust, Cargo and libzmq
# development files.
set -euo pipefail

if [[ $# != 1 || ! $1 =~ ^(lint|cpu-smoke|dynamo|rust)$ ]]; then
    echo "Usage: $0 {lint|cpu-smoke|dynamo|rust}" >&2
    exit 2
fi
job=$1
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"
python -c 'import sys; sys.version_info[:2] == (3, 12) or sys.exit("CI requires Python 3.12")'
# CI's versions, as ci.yml installs through them
export PIP_CONSTRAINT="$repo_root/scripts/ci/constraints.txt"
python -m pip install --upgrade pip

case "$job" in
    lint)
        python -m pip install -r scripts/ci/lint-requirements.txt
        ;;
    cpu-smoke|dynamo)
        python -m pip install torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cpu
        if [[ $job == cpu-smoke ]]; then
            # flex_attention imports torch._inductor, which needs Triton even on CPU.
            python -m pip install triton
            python -m pip install -e '.[dev,waypoint]'
            python -m pip install pytest
            # BAGEL's CPU graph/KV tests need these without the CUDA extras.
            python -m pip install einops regex transformers
            python -m pip check
            # The CPU suites build a graph runtime, which needs the extension.
            python -m pip install maturin
            wheel_dir=$(mktemp -d)
            (cd rust && maturin build --release --out "$wheel_dir")
            python -m pip install --no-deps "$wheel_dir"/*.whl
            rm -rf -- "$wheel_dir"
        else
            python -m pip install -e '.[dynamo]' pytest
        fi
        ;;
    rust)
        python -m pip install maturin
        # pyyaml: runtime tests import mstar.model.base.
        python -m pip install pytest msgpack numpy pyyaml
        # The tensor-transport stack imports torch and Triton, and the
        # transcription parity cases resample with torchaudio, plus a minimal
        # mstar installation.
        python -m pip install torch torchaudio \
            --index-url https://download.pytorch.org/whl/cpu
        python -m pip install triton
        python -m pip install --no-deps -e .
        ;;
esac
