#!/usr/bin/env python3
"""Which of ci.yml's gated jobs a pull request can affect, as ``job=true`` or ``job=false`` lines for $GITHUB_OUTPUT.

A job is false only when every changed file matches a rule below and no matching rule names the job. Everything else
runs every job: a file no rule covers, a diff that is empty or can't be read, and any event but a pull request, so
main and the merge queue always run the full suite. The jobs read a missing answer as true.

A rule says which jobs read a path. test/ci/test_ci_affected.py checks the rules against what the jobs' tests import
and open, so a new reader of a path fails there until its rule names the job.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import PurePosixPath

CPU, TP_SIM, DYNAMO, CARGO, INTEROP = "cpu", "tp_sim", "dynamo", "rust_cargo", "rust_interop"
JOBS = (CPU, TP_SIM, DYNAMO, CARGO, INTEROP)

# (pattern, jobs), first match wins. A pattern ending in "/" covers all under it; the others are globs whose "*" stops
# at a "/". The build job is not listed: it always runs, and test/ci holds the checks of docs, workflows and the
# review bot.
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # how the jobs run
    (".github/workflows/ci.yml", JOBS),
    ("scripts/ci/", JOBS),
    # pages that CPU tests hold to the code
    ("docs/mintlify/models.mdx", (CPU,)),
    ("docs/mintlify/models/", (CPU,)),
    ("docs/mintlify/installation.mdx", (CPU,)),
    ("docs/mintlify/reference/metrics.mdx", (CPU,)),
    ("docs/", ()),
    (".github/", ()),
    (".claude/", ()),
    ("**/*.md", ()),
    ("test/ci/", ()),
    # test_launch_script_socket_prefix.py scans every shell script under test/
    ("test/**/*.sh", (CPU,)),
    # suites CI doesn't run (NOT_CPU_CORE in select_cpu_tests.py)
    ("test/integration/", ()),
    ("test/rocm/", ()),
    ("test/asr/", ()),
    # the TP lockstep simulation is a model of the protocol, which reads nothing of mstar
    ("test/modular/test_tp_async_lockstep_sim.py", (TP_SIM,)),
    ("test/modular/tp_async_sim.py", (TP_SIM,)),
    ("test/modular/tp_read_check_sim.py", (TP_SIM,)),
    ("test/modular/conftest.py", (CPU, DYNAMO)),
    ("test/modular/test_dynamo_registration_smoke.py", (CPU, DYNAMO)),
    # test/rust imports these helpers and scenarios from test/modular and benchmark
    ("test/modular/api_server_helpers.py", (CPU, INTEROP)),
    ("test/modular/rust_runtime.py", (CPU, INTEROP)),
    ("test/modular/test_conductor_input_merge.py", (CPU, INTEROP)),
    ("test/modular/test_delivery_chunk_counts.py", (CPU, INTEROP)),
    ("test/modular/test_graph_runtime.py", (CPU, INTEROP)),
    ("test/modular/test_partition_bookkeeping.py", (CPU, INTEROP)),
    ("test/modular/test_transfer_metrics.py", (CPU, INTEROP)),
    ("test/modular/", (CPU,)),
    ("test/distributed/", (CPU,)),
    ("test/chatterbox/", (CPU,)),
    ("test/kokoro/", (CPU,)),
    ("test/omnivoice/", (CPU,)),
    ("test/sampling_test/", (CPU,)),
    ("test/rust/", (INTEROP,)),
    ("mstar/model/*/tests/", (CPU,)),
    ("benchmark/__init__.py", (CPU, INTEROP)),
    ("benchmark/glm5_next/bench_vision.py", (CPU, INTEROP)),
    ("benchmark/", (CPU,)),
    ("mstar/", (CPU, DYNAMO, INTEROP)),
    ("rust/", (CPU, CARGO, INTEROP)),
)


def matches(path: str, pattern: str) -> bool:
    parts, want = PurePosixPath(path).parts, PurePosixPath(pattern).parts
    if "**" in want:
        idx = want.index("**")
        head, tail = want[:idx], want[idx + 1 :]
        if len(parts) < len(head) + len(tail):
            return False
        return all(PurePosixPath(p).match(g) for p, g in zip(parts[: len(head)], head, strict=True)) and all(
            PurePosixPath(p).match(g) for p, g in zip(parts[len(parts) - len(tail) :], tail, strict=True)
        )
    if len(parts) != len(want) and not (pattern.endswith("/") and len(parts) > len(want)):
        return False
    return all(PurePosixPath(part).match(glob) for part, glob in zip(parts, want, strict=False))


def jobs_of(path: str) -> tuple[str, ...]:
    """The jobs that ``path`` can affect: every one, unless a rule says otherwise."""
    return next((jobs for pattern, jobs in RULES if matches(path, pattern)), JOBS)


def affected(event: str, changed: list[str] | None) -> set[str]:
    """The jobs to run for ``event`` when ``changed`` files differ from the base (None: not known)."""
    if event != "pull_request" or not changed:
        return set(JOBS)
    return {job for path in changed for job in jobs_of(path)}


def changed_files() -> list[str] | None:
    """The files a pull request changes, None if git can't say. The checkout is the pull request merged into its base,
    so the base is HEAD^1. A rename counts as its old path and its new one."""
    try:
        diff = subprocess.run(["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD"],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as error:
        print(f"::warning::no diff to choose jobs by, so every job runs: {error}", file=sys.stderr)
        return None
    return [path for path in diff.split("\0") if path]


def main() -> None:
    event = os.environ.get("EVENT", "")
    changed = changed_files() if event == "pull_request" else None
    run = affected(event, changed)
    for path in changed or ():
        print(f"{path}: {', '.join(jobs_of(path)) or 'build alone'}", file=sys.stderr)
    print("\n".join(f"{job}={str(job in run).lower()}" for job in JOBS))


if __name__ == "__main__":
    main()
