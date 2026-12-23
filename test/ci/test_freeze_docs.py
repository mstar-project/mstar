"""Freezing the docs for a release copies every page under v<version>/ and adds it to the version menu.

A frozen page that still imports a snippet from the top level, or links to a page there, would
change whenever main does, which is what freezing is for.
"""

import fnmatch
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("freeze_docs", ROOT / "scripts/freeze_docs.py")
freeze_docs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze_docs)
_pages = freeze_docs.nav_pages


class FreezeDocsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.docs = self.tmp / "mintlify"
        shutil.copytree(ROOT / "docs/mintlify", self.docs)
        self.unfrozen = freeze_docs.check(self.docs, "9.9.9")
        self.frozen = freeze_docs.freeze(self.docs, "9.9.9")
        self.config = json.loads((self.docs / "docs.json").read_text())
        self.versions = self.config["navigation"]["versions"]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_main_stays_first_and_the_banner_points_to_the_release(self):
        main = self.versions[0]
        self.assertEqual(main["version"], "main", "main is the default, so it has to come first")
        self.assertTrue(all(not freeze_docs.is_frozen(p) for p in _pages(main)), "main must keep the top-level pages")
        self.assertIn("(/v9.9.9)", self.config["banner"]["content"], "readers on the release can't find its docs")

    def test_main_is_latest_and_the_newest_release_the_latest_stable_one(self):
        freeze_docs.freeze(self.docs, "9.9.10")
        versions = json.loads((self.docs / "docs.json").read_text())["navigation"]["versions"]
        self.assertEqual([(v["version"], v.get("tag")) for v in versions[:3]],
                         [("main", "Latest"), ("9.9.10", "Latest stable release"), ("9.9.9", None)])
        self.assertEqual([v["version"] for v in versions if v.get("tag")], ["main", "9.9.10"])

    def test_each_frozen_page_is_one_path_segment_from_its_main_page(self):
        # The version menu keeps the reader on the same page only for paths like serving and v9.9.9/serving.
        release = next(v for v in self.versions if v["version"] == "9.9.9")
        self.assertEqual(list(_pages(release)), [f"v9.9.9/{p}" for p in _pages(self.versions[0])])

    def test_every_frozen_page_in_the_navigation_exists(self):
        release = next(v for v in self.versions if v["version"] == "9.9.9")
        missing = [p for p in _pages(release) if not (self.docs / f"{p}.mdx").exists()]
        self.assertEqual(missing, [], "the frozen navigation names pages that were not copied")

    def test_frozen_pages_import_and_link_only_frozen_copies(self):
        pages = {p.relative_to(self.frozen).with_suffix("").as_posix() for p in self.frozen.rglob("*.mdx")}
        unfrozen = []
        for path in self.frozen.rglob("*"):
            if path.is_file():
                text = path.read_text()
                unfrozen += re.findall(r'from "(/snippets/[^"]+)"', text)
                unfrozen += [m for m in re.findall(r'(?:\]\(|")/([^)"\s#]*)', text) if m.rstrip("/") in pages]
        self.assertEqual(unfrozen, [], "a frozen page would follow main through these")

    def test_frozen_pages_clone_and_link_the_release_tag(self):
        main_refs = []
        for path in self.frozen.rglob("*"):
            if path.is_file():
                text = path.read_text()
                main_refs += freeze_docs.MAIN_REF.findall(text)
                if f"git clone {freeze_docs.REPO_URL}" in text:
                    main_refs.append(path.name)
        self.assertEqual(main_refs, [], "a frozen page would install or link main instead of its release")
        self.assertIn("git clone --branch v9.9.9 ", (self.frozen / "installation.mdx").read_text())

    def test_frozen_install_commands_name_the_release(self):
        for name in ("install-command.jsx", "deploy-command.jsx"):
            main = (self.docs / "snippets" / name).read_text()
            self.assertIn(freeze_docs.RELEASE, main, "main must install the checkout")
            self.assertIn('const release = "9.9.9";', (self.frozen / "snippets" / name).read_text(),
                          "a frozen copy would install main instead of its release's wheel")

    def test_deploy_commands_find_the_selected_config(self):
        def commands(docs):
            # Run the picker up to its copy button, before the JSX, with each config selected.
            source = (docs / "snippets/deploy-command.jsx").read_text()
            picker = source.split("export const DeployCommand = ", 1)[1].split("  const copy = ", 1)[0]
            js = """
                let selected;
                const useEffect = () => {};
                const useState = initial => [initial === null ? selected : initial];
                const deploy = """ + picker + """return lines; };
                const configs = [{file: "plain.yaml"}, {file: "draft.yaml"}];
                const options = {extra: "qwen3", checkpoints: [{key: "model", configs}]};
                const commands = configs.map(({file}) => { selected = file; return deploy(options).at(-1); });
                console.log(JSON.stringify(commands));
            """
            return json.loads(subprocess.check_output(["node", "-e", js], text=True))

        default, other = commands(self.docs)
        self.assertEqual(default, "mstar serve model")
        self.assertEqual(other, "mstar serve model \\\n  --config configs/draft.yaml")
        frozen_default, frozen_other = commands(self.frozen)
        self.assertEqual(frozen_default, default)

        # Run only the serve line with a stand-in for the CLI. A space catches an unquoted path.
        site = self.tmp / "wheel install"
        configs = site / "mstar/default_configs"
        configs.mkdir(parents=True)
        for package in (configs.parent, configs):
            (package / "__init__.py").touch()
        script = 'python() { "$PYTHON" -B -S "$@"; }\nmstar() { printf "%s\\n" "$@"; }\n' + frozen_other
        args = subprocess.check_output(["sh", "-c", script], cwd=self.tmp, text=True,
                                       env={"PYTHON": sys.executable, "PYTHONPATH": str(site)})
        self.assertEqual(args.splitlines(), ["serve", "model", "--config", str(configs / "draft.yaml")])

    def test_a_frozen_version_is_never_rewritten(self):
        with self.assertRaises(AssertionError):
            freeze_docs.freeze(self.docs, "9.9.9")

    def test_a_version_is_given_without_the_v(self):
        with self.assertRaises(AssertionError):
            freeze_docs.freeze(self.docs, "v9.9.10")

    def test_the_release_check(self):
        # The release workflow runs the check, so a release can't publish without its frozen docs.
        self.assertIn("freeze_docs.py 9.9.9", self.unfrozen)
        self.assertIsNone(freeze_docs.check(self.docs, "9.9.9"))
        self.assertIn("0 entries", freeze_docs.check(self.docs, "9.9.10"))
        (self.frozen / "serving.mdx").unlink()
        self.assertIn("v9.9.9/serving", freeze_docs.check(self.docs, "9.9.9"))

    def test_search_skips_the_frozen_copies(self):
        # ripgrep reads docs/mintlify/.ignore, so an agent's search finds main's page to edit.
        patterns = [line for line in (ROOT / "docs/mintlify/.ignore").read_text().splitlines()
                    if line and not line.startswith("#")]
        self.assertTrue(any(fnmatch.fnmatch(f"/{self.frozen.name}/", p) for p in patterns), patterns)
        self.assertFalse(any(fnmatch.fnmatch(f"/{p}/", pattern) for p in ("models", "reference", "snippets")
                             for pattern in patterns), patterns)

    def test_the_release_workflow_runs_the_check(self):
        release = (ROOT / ".github/workflows/release.yml").read_text()
        self.assertIn('python scripts/freeze_docs.py --check "$tag"', release)


if __name__ == "__main__":
    unittest.main()
