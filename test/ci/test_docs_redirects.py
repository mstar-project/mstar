"""Old Sphinx URLs and guide links must also work before the Mintlify site goes live."""

import re
import runpy
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parents[2] / "docs"
SITE = DOCS / "mintlify"
BLOB = "https://github.com/mstar-project/mstar/blob/main/docs"
GUIDE_LINK = re.compile(r'(?:\]\(|href=")([^\s)"]+)')


def mdx_anchors(path):
    source = path.read_text()
    github = set(re.findall(r'<a\b[^>]*\bname="([\w-]+)"', source))
    mint = set(re.findall(r'^#+ .+ \{#([\w-]+)\}$', source, re.M))
    mint.update(re.findall(r'<\w+\b[^>]*\bid="([\w-]+)"', source))
    return github & mint


class RedirectTests(unittest.TestCase):
    def test_sphinx_destinations(self):
        for url in ("", "https://docs.example.org/"):
            with patch.dict("os.environ", MINTLIFY_URL=url), patch("importlib.metadata.version", return_value="0"):
                config = runpy.run_path(str(DOCS / "conf.py"))
            targets = config["html_context"]["redirects"]
            self.assertEqual(config["html_additional_pages"].keys(), targets.keys())
            for page, target in targets.items():
                with self.subTest(page=page, url=url):
                    if page.startswith("design/"):
                        self.assertEqual(target, f"{BLOB}/{page}.md")
                        self.assertTrue((DOCS / f"{page}.md").is_file())
                    elif page == "index" and not url:
                        self.assertEqual(target, "https://github.com/mstar-project/mstar/tree/main/docs/mintlify")
                    else:
                        self.assertTrue((SITE / f"{page}.mdx").is_file())
                        live = url if page == "index" else url + page
                        self.assertEqual(target, live if url else f"{BLOB}/mintlify/{page}.mdx")

    def test_old_fragments(self):
        aliases = tomllib.loads((DOCS / "redirect_fragments.toml").read_text())
        self.assertEqual(aliases["clients"]["websocket-generate-ws"], "websocket-generatews")
        self.assertEqual(aliases["adding_models"]["step-6-write-a-config-yaml"], "config-yaml")
        for page, changes in aliases.items():
            if page.startswith("design/"):
                # The design notes use GitHub's automatic heading anchors.
                headings = re.findall(r"^#{1,6} (.+)$", (DOCS / f"{page}.md").read_text(), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
            else:
                anchors = mdx_anchors(SITE / f"{page}.mdx")
            with self.subTest(page=page):
                self.assertLessEqual(set(changes.values()) - {""}, anchors)

    def test_links_on_github(self):
        pages = {path.resolve(): mdx_anchors(path) for path in SITE.rglob("*.mdx")}
        for source in pages:
            for href in GUIDE_LINK.findall(source.read_text()):
                link = urlsplit(href)
                if link.scheme or link.netloc:
                    continue
                with self.subTest(page=source.relative_to(SITE), href=href):
                    if link.path.endswith(".mdx"):
                        # Mint strips the MDX suffix when resolving ./ and ../.
                        self.assertTrue(link.path.startswith(("./", "../")))
                    target = (source.parent / link.path).resolve() if link.path else source
                    self.assertFalse(link.path.startswith("/"))
                    self.assertTrue(target.is_file(), href)
                    if target in pages and link.fragment:
                        self.assertIn(link.fragment, pages[target])

    def test_pypi_readme_links(self):
        for href in GUIDE_LINK.findall((DOCS.parent / "README.md").read_text()):
            if "docs/mintlify/" in href:
                self.assertTrue(href.startswith(BLOB + "/mintlify/"), href)
                path, _, fragment = href.removeprefix(BLOB + "/mintlify/").partition("#")
                self.assertTrue((SITE / path).is_file(), href)
                if fragment:
                    self.assertIn(fragment, mdx_anchors(SITE / path))
