"""CI cancels a pull request's older run on a new push, and a pull request skips the jobs its files can't affect.

scripts/ci/affected.py picks the jobs, and anything it can't tell runs them all. The required checks pass a skip only
where the changes job said so, never a failure, a cancellation or a job that didn't run for another reason. These tests
run the script and the workflow's own shell, and hold the script's rules to what each job's tests import and open.
"""

import functools
import os
import re
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
JOBS = WORKFLOW["jobs"]
SCRIPT = REPO_ROOT / "scripts/ci/affected.py"
NS = runpy.run_path(str(SCRIPT))
ALL, RULES, JOBS_OF = set(NS["JOBS"]), NS["RULES"], NS["jobs_of"]
CPU_TEST_DIRS = runpy.run_path(str(REPO_ROOT / "scripts/ci/select_cpu_tests.py"))["CPU_TEST_PATHS"]
# the workflow's gated jobs, by the answers they read
GATES = {"rust-wheel": {"cpu", "rust_interop"}, "cpu-tests": {"cpu"}, "tp-sim": {"tp_sim"}, "dynamo-smoke": {"dynamo"},
         "rust-cargo": {"rust_cargo"}, "rust-interop": {"rust_interop"}}


def step(job, name):
    return next(s for s in JOBS[job]["steps"] if s.get("name", "").startswith(name))


def run_bash(script, env, cwd=None):
    return subprocess.run(["bash", "-e", "-c", script], cwd=cwd, env={**os.environ, **env},
                          capture_output=True, text=True, check=False)


class TestConcurrency(unittest.TestCase):
    def test_a_new_push_cancels_the_whole_older_run_of_a_pull_request_only(self):
        concurrency = WORKFLOW["concurrency"]
        self.assertIn("github.event.pull_request.number", concurrency["group"])
        self.assertIn("github.sha", concurrency["group"], "main and queue commits need a group each")
        self.assertEqual(concurrency["cancel-in-progress"], "${{ github.event_name == 'pull_request' }}")

    def test_no_job_keeps_a_concurrency_group_of_its_own(self):
        self.assertEqual([name for name, job in JOBS.items() if "concurrency" in job], [])


class TestChoosingJobs(unittest.TestCase):
    """The changes job's step, on small git repositories."""

    def choose(self, *moves, event="pull_request", depth=2, script=SCRIPT):
        """The jobs the step picks for a merge commit of ``moves``, each a path it changes or an (old, new) pair."""
        with tempfile.TemporaryDirectory() as root:
            git = ["git", "-c", "user.name=ci", "-c", "user.email=ci@example.com", "-C", root]
            subprocess.run([*git, "init", "-q"], check=True)
            paths = [move if isinstance(move, str) else move[0] for move in moves]
            for path in ("scripts/ci/affected.py", *paths):
                (Path(root) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(root) / path).write_text(script.read_text() if path.endswith("affected.py") else "base\n" * 20)
            commits = ["base", "change"][-depth:]
            for commit in commits:
                if commit == "change":
                    for move in moves:
                        if isinstance(move, str):
                            with (Path(root) / move).open("a") as f:
                                f.write("# changed\n")
                        else:
                            (Path(root) / move[1]).parent.mkdir(parents=True, exist_ok=True)
                            (Path(root) / move[0]).rename(Path(root) / move[1])
                subprocess.run([*git, "add", "-A"], check=True)
                subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", commit], check=True)
            output = Path(root) / "output"
            result = run_bash(step("changes", "Which jobs")["run"], {"EVENT": event, "GITHUB_OUTPUT": str(output)},
                              cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr)
            answers = dict(line.split("=") for line in output.read_text().splitlines())
            self.assertEqual(set(answers), ALL)
            self.assertLessEqual(set(answers.values()), {"true", "false"})
            return {job for job, answer in answers.items() if answer == "true"}

    def test_a_pull_request_runs_what_its_files_can_affect(self):
        for changed, jobs in (
            (["docs/mintlify/index.mdx"], set()),
            (["README.md"], set()),
            (["PACKAGING.md", "benchmark/kernels/README.md", "mstar_sim/README.md", "test/e2e/README.md"], set()),
            (["docs/mintlify/index.mdx", "test/ci/test_x.py", ".github/review/bot.py", "AGENTS.md"], set()),
            (["docs/mintlify/models.mdx"], {"cpu"}),
            (["mstar/worker/worker.py"], {"cpu", "dynamo", "rust_interop"}),
            (["mstar/model/bagel/tests/test_x.py"], {"cpu"}),
            (["test/modular/test_token2wav.py"], {"cpu"}),
            (["test/modular/api_server_helpers.py"], {"cpu", "rust_interop"}),
            (["benchmark/eval/cli.py"], {"cpu"}),
            (["benchmark/__init__.py"], {"cpu", "rust_interop"}),
            (["benchmark/glm5_next/bench_vision.py"], {"cpu", "rust_interop"}),
            (["rust/src/lib.rs"], {"cpu", "rust_cargo", "rust_interop"}),
            (["rust/server/Cargo.toml", "docs/mintlify/index.mdx"], {"cpu", "rust_cargo", "rust_interop"}),
            (["test/rust/test_x.py"], {"rust_interop"}),
            (["test/modular/tp_async_sim.py"], {"tp_sim"}),
            (["test/modular/tp_async_sim.py", "test/rust/test_x.py"], {"tp_sim", "rust_interop"}),
        ):
            self.assertEqual(self.choose(*changed), jobs, changed)

    def test_what_decides_how_jobs_run_or_no_rule_covers_runs_every_job(self):
        for path in (".github/workflows/ci.yml", "scripts/ci/shard_plugin.py", "scripts/ci/affected.py",
                     "pyproject.toml", "rust-toolchain.toml", ".cargo/config.toml", "setup.py", "uv.lock",
                     "configs/bagel.yaml", "test/conftest.py", "a_new_directory/file.py",
                     "test/a_new_directory/test_x.py", "mstar.py", "docs.txt", "docs-old/page.mdx"):
            self.assertEqual(self.choose(path), ALL, path)
            self.assertEqual(self.choose(path, "docs/mintlify/index.mdx"), ALL, path)

    def test_a_file_name_git_would_quote_is_still_read(self):
        self.assertEqual(self.choose("docs/näme \"q\".mdx"), set())
        self.assertEqual(self.choose("test/rust/näme.py"), {"rust_interop"})

    def test_a_moved_file_counts_where_it_was_too(self):
        self.assertEqual(self.choose(("mstar/a.py", "docs/a.py")), {"cpu", "dynamo", "rust_interop"})
        self.assertEqual(self.choose(("configs/a.yaml", "docs/a.yaml")), ALL)

    def test_a_diff_that_cannot_be_read_or_is_empty_runs_every_job(self):
        self.assertEqual(self.choose("docs/mintlify/index.mdx", depth=1), ALL, "no base commit to compare with")
        self.assertEqual(self.choose(), ALL)

    def test_main_and_the_merge_queue_always_run_every_job(self):
        for event in ("push", "merge_group", ""):
            self.assertEqual(self.choose("docs/mintlify/index.mdx", event=event), ALL, event)


class TestGates(unittest.TestCase):
    def test_every_answer_reaches_the_jobs_and_a_missing_one_runs_them(self):
        self.assertEqual(JOBS["changes"]["outputs"],
                         {job: f"${{{{ steps.affected.outputs.{job} }}}}" for job in NS["JOBS"]})
        read = {}
        for name, job in JOBS.items():
            gate = " ".join([str(job.get("if", "")), str(job.get("env", {}).get("WANTED", ""))])
            answers = re.findall(r"needs\.changes\.outputs\.(\w+)", gate)
            if answers:
                read[name] = set(answers)
                self.assertIn("changes", job["needs"], name)
                self.assertIn("!cancelled()", job["if"], f"{name} would be skipped when the changes job fails")
                self.assertEqual(len(re.findall(r"needs\.changes\.outputs\.\w+ != 'false'", gate)), len(answers), name)
        self.assertEqual(read, GATES)
        self.assertNotIn("needs", JOBS["build"], "test/ci holds the checks of docs, workflows and the review bot")

    def test_the_wheels_jobs_wait_for_it(self):
        for name in ("cpu-tests", "rust-interop"):
            self.assertIn("rust-wheel", JOBS[name]["needs"])
            self.assertIn("needs.rust-wheel.result == 'success'", JOBS[name]["if"])

    def test_the_required_checks_report_on_every_event_under_their_names(self):
        self.assertEqual(set(WORKFLOW[True]), {"pull_request", "push", "merge_group"})  # YAML reads `on` as True
        self.assertIn("build", JOBS)
        self.assertEqual(JOBS["cpu-core"]["name"], "CPU Core")
        for name in ("cpu-core", "rust-transport"):
            self.assertEqual(JOBS[name]["if"], "always()", name)
        # no job stands behind this one, so the job itself runs, and a gate only skips its steps
        self.assertEqual(JOBS["tp-sim"]["name"], "CPU Core (TP lockstep sim)")
        self.assertEqual(JOBS["tp-sim"]["if"], "${{ !cancelled() }}")
        for s in JOBS["tp-sim"]["steps"]:
            self.assertIn("env.WANTED == 'true'", s["if"], s)


class TestRequiredChecks(unittest.TestCase):
    RESULTS = ("success", "failure", "cancelled", "skipped", "")

    def passes(self, job, **env):
        return run_bash(step(job, "")["run"], env).returncode == 0

    def test_cpu_core_passes_only_success_or_a_skip_the_changes_job_asked_for(self):
        for sim in self.RESULTS:
            for tests in self.RESULTS:
                for wanted in ("true", "false", ""):
                    want = sim == "success" and (tests == "success" or (tests == "skipped" and wanted == "false"))
                    self.assertEqual(self.passes("cpu-core", SIM=sim, TESTS=tests, WANTED=wanted), want,
                                     (sim, tests, wanted))

    def test_rust_transport_passes_only_success_or_a_skip_the_changes_job_asked_for(self):
        def fine(result, wanted):
            return result == "success" or (result == "skipped" and wanted == "false")

        for cargo in self.RESULTS:
            for interop in self.RESULTS:
                for want_cargo, want_interop in (("true", "true"), ("false", "false"), ("false", "true"),
                                                 ("true", "false"), ("", "")):
                    self.assertEqual(
                        self.passes("rust-transport", CARGO=cargo, INTEROP=interop, WANT_CARGO=want_cargo,
                                    WANT_INTEROP=want_interop),
                        fine(cargo, want_cargo) and fine(interop, want_interop),
                        (cargo, interop, want_cargo, want_interop))

    def test_the_checks_read_every_job_they_stand_for(self):
        self.assertEqual(step("cpu-core", "")["env"], {
            "WANTED": "${{ needs.changes.outputs.cpu }}", "TESTS": "${{ needs.cpu-tests.result }}",
            "SIM": "${{ needs.tp-sim.result }}"})
        self.assertEqual(set(JOBS["cpu-core"]["needs"]), {"changes", "cpu-tests", "tp-sim"})
        self.assertEqual(step("rust-transport", "")["env"], {
            "WANT_CARGO": "${{ needs.changes.outputs.rust_cargo }}", "CARGO": "${{ needs.rust-cargo.result }}",
            "WANT_INTEROP": "${{ needs.changes.outputs.rust_interop }}", "INTEROP": "${{ needs.rust-interop.result }}"})
        self.assertEqual(set(JOBS["rust-transport"]["needs"]), {"changes", "rust-cargo", "rust-interop"})


# --- the rules against what the jobs read ------------------------------------------------------------------------

IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+([.\w]+)[ \t]+import[ \t]+([^#\n]*)|import[ \t]+([^#\n]*))", re.M)
TEST_DIRS = [REPO_ROOT / "test/modular", REPO_ROOT / "test/rust"]  # pytest puts a test's directory on sys.path


@functools.cache
def imports(path):
    """The repository files ``path`` imports, in functions and subprocess scripts too, by name."""
    found = set()
    for source, names, plain in IMPORT.findall(path.read_text()):
        names = [name.split(" as ")[0].strip(" ()\\") for name in (names or plain).split(",")]
        if source.startswith("."):
            up = len(source) - len(source.lstrip("."))
            roots, source = [path.parents[up - 1]], source.lstrip(".")
        else:
            roots = [REPO_ROOT, path.parent, *TEST_DIRS]
        modules = [source, *(f"{source}.{name}" for name in names)] if source or not plain else names
        for module in modules:
            for root in roots:
                target = root.joinpath(*[part for part in module.split(".") if part])
                found.update(f for f in (target.with_suffix(".py"), target / "__init__.py") if f.is_file())
    return found


def read_by(entries):
    """Every repository file the ``entries`` import, directly or not."""
    seen, todo = set(), list(entries)
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo += imports(path)
    return {path.relative_to(REPO_ROOT).as_posix() for path in seen}


class TestRules(unittest.TestCase):
    ENTRIES = {
        "cpu": [f for pattern in CPU_TEST_DIRS for d in REPO_ROOT.glob(pattern) for f in d.rglob("*.py")
                if f.name not in ("test_tp_async_lockstep_sim.py", "tp_async_sim.py", "tp_read_check_sim.py")],
        "tp_sim": [REPO_ROOT / "test/modular/test_tp_async_lockstep_sim.py"],
        "dynamo": [REPO_ROOT / "test/conftest.py", REPO_ROOT / "test/modular/conftest.py",
                   REPO_ROOT / "test/modular/test_dynamo_registration_smoke.py"],
        "rust_interop": [REPO_ROOT / "test/conftest.py", *(REPO_ROOT / "test/rust").rglob("*.py")],
    }

    def test_a_job_runs_for_every_file_its_tests_import(self):
        for job, entries in self.ENTRIES.items():
            files = read_by(entries)
            self.assertGreaterEqual(len(files), 3 if job == "tp_sim" else 100, job)
            missed = sorted(path for path in files if job not in JOBS_OF(path))
            self.assertEqual(missed, [], f"{job} imports these, so a rule in affected.py must name it for them")

    def test_the_tp_simulation_imports_nothing_but_its_own_model(self):
        self.assertEqual(read_by(self.ENTRIES["tp_sim"]), {
            f"test/modular/{name}.py" for name in ("test_tp_async_lockstep_sim", "tp_async_sim", "tp_read_check_sim")})

    # error messages that point a human reader at a doc without opening it
    HUMAN_POINTERS = {("benchmark/kernels/sweep.py", "benchmark/kernels/README.md")}

    def test_a_job_runs_for_every_file_its_tests_name(self):
        """Paths in the tests' strings, a page of the docs or a config say, whole or joined with ``/``. One with an
        anchor (``page.mdx#section``) only points a reader there."""
        top = "docs|configs|scripts|examples|rust|test|benchmark|packaging|\\.github"
        names = re.compile(rf"[\"'/ (]((?:{top})/[\w./-]+\w)(?![\w#])")
        prose = re.compile(r"\"\"\".*?\"\"\"|^\s*#.*?$|\s# .*?$|reason=.*?$", re.S | re.M)
        for job in ("cpu", "rust_interop"):
            for entry in self.ENTRIES[job]:
                rel = entry.relative_to(REPO_ROOT).as_posix()
                for path in names.findall(re.sub(r"\" / \"", "/", prose.sub("", entry.read_text()))):
                    if (REPO_ROOT / path).is_file() and (rel, path) not in self.HUMAN_POINTERS:
                        self.assertIn(job, JOBS_OF(path), f"{rel} reads {path}")

    def test_the_cargo_tests_read_nothing_outside_rust(self):
        rust = REPO_ROOT / "rust"
        for source in rust.rglob("*.rs"):
            if "target" in source.relative_to(rust).parts:
                continue
            for path in re.findall(r"include(?:_str|_bytes)?!\(\"([^\"]+)\"", source.read_text()):
                self.assertTrue((source.parent / path).resolve().is_relative_to(rust), f"{source} reads {path}")

    def test_every_shell_script_under_test_selects_cpu(self):
        """`test_launch_script_socket_prefix.py` scans every shell script under `test/`, including `test/asr/`."""
        scripts = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "test").rglob("*.sh"))
        self.assertIn("test/asr/run_asr_node_test.sh", scripts)
        for path in scripts:
            self.assertIn("cpu", JOBS_OF(path), f"shell script {path} must trigger cpu")

    def test_every_rule_covers_something(self):
        listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=REPO_ROOT,
                                capture_output=True, text=True, check=True).stdout.split("\0")
        used = {next((pattern for pattern, _ in RULES if NS["matches"](path, pattern)), None)
                for path in listed if path}
        self.assertEqual([pattern for pattern, _ in RULES if pattern not in used], [], "stale, or behind a wider rule")


if __name__ == "__main__":
    unittest.main()
