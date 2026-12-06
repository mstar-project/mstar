"""Freezing the docs for a release copies every page under v/<version>/ and adds it to the version menu.

A frozen page that still imports a snippet from the top level, or links to a page there, would
change whenever main does, which is what freezing is for.
"""

import importlib.util
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("freeze_docs", ROOT / "scripts/freeze_docs.py")
freeze_docs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze_docs)


def _pages(nav):
    if isinstance(nav, str):
        yield nav
    elif isinstance(nav, list):
        for item in nav:
            yield from _pages(item)
    elif isinstance(nav, dict):
        for key in ("pages", "groups"):
            yield from _pages(nav.get(key, []))


class FreezeDocsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.docs = self.tmp / "mintlify"
        shutil.copytree(ROOT / "docs/mintlify", self.docs)
        self.frozen = freeze_docs.freeze(self.docs, "9.9.9")
        self.config = json.loads((self.docs / "docs.json").read_text())
        self.versions = self.config["navigation"]["versions"]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_main_stays_first_and_the_banner_points_to_the_release(self):
        main = self.versions[0]
        self.assertEqual(main["version"], "main", "main is the default, so it has to come first")
        self.assertTrue(all(not p.startswith("v/") for p in _pages(main)), "main must keep the top-level pages")
        self.assertIn("(/v/9.9.9)", self.config["banner"]["content"], "readers on the release can't find its docs")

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

    def test_a_frozen_version_is_never_rewritten(self):
        with self.assertRaises(AssertionError):
            freeze_docs.freeze(self.docs, "9.9.9")


if __name__ == "__main__":
    unittest.main()
