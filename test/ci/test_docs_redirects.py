"""The old documentation URLs redirect to the Mintlify site, and its guide links resolve."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parents[2] / "docs"
SITE = DOCS / "mintlify"
BLOB = "https://github.com/mstar-project/mstar/blob/main/docs"
LIVE = "https://docs.m-star.org"
GUIDE_LINK = re.compile(r'(?:\]\(|href=")([^\s)"]+)')


def mdx_anchors(path):
    source = path.read_text()
    anchors = set(re.findall(r'^#+ .+ \{#([\w-]+)\}$', source, re.M))
    anchors.update(re.findall(r'<\w+\b[^>]*\bid="([\w-]+)"', source))
    return anchors


def guide_file(path):
    """The file a site path (``/models/glm``, ``/images/logo.svg``) is served from."""
    target = SITE / (path.strip("/") or "index")
    return target if target.suffix and target.is_file() else Path(f"{target}.mdx")


class RedirectPage(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.canonical = self.refresh = self.link = self.script = None
        self.feed(path.read_text())
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonical = attrs["href"]
        elif tag == "meta" and attrs.get("http-equiv") == "refresh":
            self.refresh = attrs["content"]
        elif tag == "a":
            self.link = attrs["href"]

    def handle_data(self, data):
        if self.lasttag == "script" and data.strip():
            self.script = data


class RedirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = (DOCS / "old_site_paths.txt").read_text().splitlines()
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.sites = {}
        for folder, base in (("default", ""), ("override", "https://docs.example.org/mstar/")):
            out = tmp / folder
            env = os.environ.copy()
            env.pop("MINTLIFY_URL", None)
            if base:
                env["MINTLIFY_URL"] = base
            subprocess.run([sys.executable, DOCS.parent / "scripts/docs/redirect_site.py", out], env=env, check=True)
            cls.sites[base or LIVE + "/"] = out

    def test_published_inventory(self):
        # Digest of the 503 content paths in gh-pages at 04f999e26b1b. This
        # catches a dropped URL even in shallow CI checkouts without that ref.
        snapshot = "\n".join(sorted(set(self.paths))) + "\n"
        self.assertEqual(hashlib.sha256(snapshot.encode()).hexdigest(),
                         "ac17e7d70f0e700cada91d2b65b3479d159216240972375b9a81a820865b07ce",
                         "published paths changed (see docs/mintlify/CONTRIBUTING.md)")

    def test_redirect_site(self):
        repo = "https://github.com/mstar-project/mstar"
        revision = "a3cf9cf4048500ea85dcf6a731ec411d85089ebf"
        for base, out in self.sites.items():
            files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
            self.assertSetEqual(files, {*self.paths, "404.html", ".nojekyll"})
            self.assertEqual((out / ".nojekyll").read_bytes(), b"")
            home = base
            sdk = f"{base}api"
            for path in sorted(files - {".nojekyll"}):
                with self.subTest(path=path, base=base):
                    page = RedirectPage(out / path)
                    stem = path.removesuffix(".html")
                    if stem in {"index", "404", "search"}:
                        target = home
                    elif stem in {"api", "genindex", "py-modindex"} or stem.startswith("_autosummary/"):
                        target = sdk
                    elif stem == "_modules/index":
                        target = f"{repo}/tree/{revision}/mstar"
                    elif stem.startswith("_modules/"):
                        module = stem.split("/", 1)[1]
                        file = module + ("/__init__.py" if module == "mstar/engine" else ".py")
                        target = f"{repo}/blob/{revision}/{file}"
                    elif stem.startswith("design/"):
                        self.assertTrue((DOCS / f"{stem}.md").is_file())
                        target = f"{BLOB}/{stem}.md"
                    else:
                        self.assertTrue((SITE / f"{stem}.mdx").is_file())
                        target = f"{base}{stem}"
                    self.assertEqual(page.canonical, target)
                    self.assertEqual(page.refresh, f"0; url={target}")
                    self.assertEqual(page.link, target)

    def test_old_fragments(self):
        aliases = tomllib.loads((DOCS / "redirect_fragments.toml").read_text())
        self.assertEqual(sum(map(len, aliases.values())), 71)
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

        # Execute the generated inline scripts with the same URL API as a browser.
        cases = []
        for out in self.sites.values():
            for path in self.paths:
                stem = path.removesuffix(".html")
                if not (stem.startswith("design/") or (stem != "api" and (SITE / f"{stem}.mdx").is_file())):
                    continue
                page = RedirectPage(out / path)
                for old, new in {"": "", "unchanged": "unchanged", **aliases.get(stem, {})}.items():
                    cases.append([path, page.canonical, page.script, old, new])
        js = """
            const assert = require("node:assert/strict");
            const vm = require("node:vm");
            for (const [path, href, script, old, next] of JSON.parse(require("node:fs").readFileSync(0))) {
                const expected = href + "?from=old" + (next ? "#" + next : "");
                let redirected;
                const location = {hash: "#" + old, search: "?from=old", replace: url => redirected = url};
                const document = {querySelector: s => s === "link[rel=canonical]" ? {href} : null};
                vm.runInNewContext(script, {URL, document, location});
                assert.equal(redirected, expected, path + "#" + old);
            }
        """
        subprocess.run(["node", "-e", js], input=json.dumps(cases), text=True, check=True)

    def test_guide_links(self):
        pages = {path.resolve(): mdx_anchors(path) for path in SITE.rglob("*.mdx")}
        for source in pages:
            for href in GUIDE_LINK.findall(source.read_text()):
                link = urlsplit(href)
                if link.scheme or link.netloc:
                    continue
                with self.subTest(page=source.relative_to(SITE), href=href):
                    # Mintlify serves pages at site paths: /page, not a relative ./page.mdx
                    self.assertTrue(not link.path or link.path.startswith("/"), href)
                    target = guide_file(link.path).resolve() if link.path else source
                    self.assertTrue(target.is_file(), href)
                    if target in pages and link.fragment:
                        self.assertIn(link.fragment, pages[target])

    def test_readme_links(self):
        # README.md is also the PyPI description, so its guide links name the live site.
        for href in GUIDE_LINK.findall((DOCS.parent / "README.md").read_text()):
            with self.subTest(href=href):
                self.assertNotIn("docs/mintlify/", href)
                link = urlsplit(href)
                if f"{link.scheme}://{link.netloc}" != LIVE:
                    continue
                target = guide_file(link.path)
                self.assertTrue(target.is_file(), href)
                if link.fragment:
                    self.assertIn(link.fragment, mdx_anchors(target))
