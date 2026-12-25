"""CI cancels a pull request's older run on a new push, and a docs-only pull request skips the heavy jobs.

The changes job decides docs-only; the CPU, Rust and Dynamo jobs run unless it said so,
and the required checks "CPU Core" and "rust-transport" pass a docs-only skip and nothing
else. These tests run the workflow's own shell against small git repositories.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
JOBS = WORKFLOW["jobs"]
GATED = {"rust-wheel", "cpu-tests", "dynamo-smoke", "rust-cargo", "rust-interop"}
NEED_THE_WHEEL = {"cpu-tests", "rust-interop"}
GATE = "!cancelled() && needs.changes.outputs.docs_only != 'true'"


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


class TestDocsOnlyGate(unittest.TestCase):
    def test_only_the_heavy_jobs_are_gated_and_they_run_if_the_gate_fails(self):
        gated = {name for name, job in JOBS.items() if "docs_only" in str(job.get("if", ""))}
        self.assertEqual(gated, GATED, "build must keep running: test/ci holds the docs checks")
        for name in GATED:
            wheel = " && needs.rust-wheel.result == 'success'" if name in NEED_THE_WHEEL else ""
            self.assertEqual(JOBS[name]["if"], f"${{{{ {GATE}{wheel} }}}}", name)
            self.assertIn("changes", JOBS[name]["needs"], name)

    def test_the_tp_simulation_reports_under_its_own_name_on_every_event(self):
        # a required check with no job behind it, so the job runs and the gate skips its steps
        job = JOBS["tp-sim"]
        self.assertEqual((job["name"], job["if"]), ("CPU Core (TP lockstep sim)", "${{ !cancelled() }}"))
        self.assertEqual(job["env"]["WANTED"], "${{ needs.changes.outputs.docs_only != 'true' }}")
        for s in job["steps"]:
            self.assertIn("env.WANTED == 'true'", s["if"], s)

    def test_the_required_checks_run_on_every_event(self):
        for name in ("cpu-core", "rust-transport"):
            self.assertEqual(JOBS[name]["if"], "always()", name)
            self.assertIn("changes", JOBS[name]["needs"], name)

    def docs_only(self, changes, event="pull_request"):
        with tempfile.TemporaryDirectory() as root:
            git = ["git", "-c", "user.name=ci", "-c", "user.email=ci@example.com", "-C", root]
            subprocess.run([*git, "init", "-q"], check=True)
            for path in ("mstar/a.py", "docs/page.mdx"):
                (Path(root) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(root) / path).write_text("base\n")
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
            for path in changes:
                (Path(root) / path).write_text("changed\n")
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-a", "-m", "change"], check=True)
            output = Path(root) / "output"
            result = run_bash(step("changes", "Does the pull request")["run"],
                              {"EVENT": event, "GITHUB_OUTPUT": str(output)}, cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr)
            return output.read_text().strip()

    def test_a_pull_request_changing_only_docs_is_docs_only(self):
        self.assertEqual(self.docs_only(["docs/page.mdx"]), "docs_only=true")

    def test_any_change_outside_docs_runs_everything(self):
        self.assertEqual(self.docs_only(["docs/page.mdx", "mstar/a.py"]), "docs_only=false")
        self.assertEqual(self.docs_only([]), "docs_only=false")

    def test_main_and_the_merge_queue_always_run_everything(self):
        for event in ("push", "merge_group"):
            self.assertEqual(self.docs_only(["docs/page.mdx"], event), "docs_only=false", event)


class TestRequiredChecks(unittest.TestCase):
    def passes(self, job, **env):
        return run_bash(step(job, "")["run"], env).returncode == 0

    def test_cpu_core_passes_a_docs_only_skip_and_nothing_else(self):
        self.assertTrue(self.passes("cpu-core", SIM="success", TESTS="success", DOCS_ONLY="false"))
        self.assertTrue(self.passes("cpu-core", SIM="success", TESTS="success", DOCS_ONLY=""))
        self.assertTrue(self.passes("cpu-core", SIM="success", TESTS="skipped", DOCS_ONLY="true"))
        for sim, tests, docs_only in (("success", "skipped", "false"), ("success", "skipped", ""),
                                      ("success", "failure", "true"), ("success", "cancelled", "true"),
                                      ("success", "cancelled", "false"), ("failure", "success", "false"),
                                      ("skipped", "success", "false"), ("skipped", "skipped", "true")):
            self.assertFalse(self.passes("cpu-core", SIM=sim, TESTS=tests, DOCS_ONLY=docs_only),
                             (sim, tests, docs_only))

    def test_rust_transport_passes_a_docs_only_skip_and_nothing_else(self):
        self.assertTrue(self.passes("rust-transport", CARGO="success", INTEROP="success", DOCS_ONLY="false"))
        self.assertTrue(self.passes("rust-transport", CARGO="skipped", INTEROP="skipped", DOCS_ONLY="true"))
        for cargo, interop, docs_only in (("skipped", "skipped", "false"), ("skipped", "skipped", ""),
                                          ("success", "skipped", "true"), ("failure", "success", "false"),
                                          ("failure", "skipped", "true")):
            self.assertFalse(self.passes("rust-transport", CARGO=cargo, INTEROP=interop, DOCS_ONLY=docs_only),
                             (cargo, interop, docs_only))


if __name__ == "__main__":
    unittest.main()
