#!/usr/bin/env bash
# Write scripts/ci/constraints.txt, the exact versions every install in CI takes, from
# pyproject.toml and the requirement files in scripts/ci/requirements/.
#   scripts/ci/lock.sh            after editing one of them: keeps every other version
#   scripts/ci/lock.sh --upgrade  every package to its newest release that fits
#   scripts/ci/lock.sh --check    fail if the file is out of date (CI's build job)
set -euo pipefail
# ci.yml points these at the file for every install; the file itself comes from its inputs alone
unset UV_CONSTRAINT UV_BUILD_CONSTRAINT UV_OVERRIDE

# the uv version ci.yml installs (setup-uv), so the file comes out the same everywhere
UV_VERSION=0.13.5
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
uv=(uv)
[[ $(uv --version 2>/dev/null) == "uv $UV_VERSION "* ]] || uv=(uvx --from "uv==$UV_VERSION" uv)

lock=scripts/ci/constraints.txt
compile() {
    # CI's runners: Linux x86_64, Python 3.12, PyTorch's CPU builds
    "${uv[@]}" pip compile -q pyproject.toml scripts/ci/requirements/*.in \
        --extra dev --extra waypoint --extra metrics --extra dynamo \
        --python-version 3.12 --python-platform x86_64-manylinux_2_28 --torch-backend cpu \
        --custom-compile-command scripts/ci/lock.sh "$@"
}

case "${1:-}" in
    "") compile -o "$lock" ;;
    --upgrade) compile --upgrade -o "$lock" ;;
    --check)
        # compiled against a copy of the file, so its versions stay the preferred ones
        out=$(mktemp)
        trap 'rm -f "$out"' EXIT
        cp "$lock" "$out"
        compile -o "$out"
        diff -u "$lock" "$out" || {
            echo "$lock is out of date: run scripts/ci/lock.sh and commit it" >&2
            exit 1
        }
        ;;
    *) echo "usage: $0 [--upgrade | --check]" >&2; exit 2 ;;
esac
