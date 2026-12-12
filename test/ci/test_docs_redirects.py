"""The old documentation URLs redirect to the Mintlify site, and links into the site resolve."""

import hashlib
import importlib.util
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

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SITE = DOCS / "mintlify"
BLOB = "https://github.com/mstar-project/mstar/blob/main/docs"
LIVE = "https://docs.m-star.org"
GUIDE_LINK = re.compile(r'(?:\]\(|href=")([^\s)"]+)')
# How code comments, configs, errors and contributor notes cite a docs file or page.
REPO_REFERENCE = re.compile(r"docs/mintlify/([\w./-]+\.\w+)(?:#([\w-]+))?")
LIVE_REFERENCE = re.compile(r"https://docs\.m-star\.org(/[\w./-]*)?(?:#([\w-]+))?")
SPHINX_SOURCE = re.compile(r"(?<![\w/.-])docs/[\w./-]+\.rst\b")
_SPEC = importlib.util.spec_from_file_location("freeze_docs", ROOT / "scripts/freeze_docs.py")
freeze_docs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(freeze_docs)


def mdx_anchors(path):
    source = path.read_text()
    anchors = set(re.findall(r'^#+ .+ \{#([\w-]+)\}$', source, re.M))
    anchors.update(re.findall(r'<\w+\b[^>]*\bid="([\w-]+)"', source))
    return anchors


def github_anchors(path):
    """GitHub's automatic heading anchors in a Markdown file."""
    headings = re.findall(r"^#{1,6} (.+)$", path.read_text(), re.M)
    return {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}


def guide_file(path):
    """The file a site path (``/models/glm``, ``/images/logo.svg``) is served from."""
    target = SITE / (path.strip("/") or "index")
    return target if target.suffix and target.is_file() else Path(f"{target}.mdx")


def main_pages():
    """Every page except the release copies scripts/freeze_docs.py writes under v<version>/.
    A frozen copy is not edited afterwards, so these checks leave it alone."""
    return {path.resolve() for path in SITE.rglob("*.mdx") if not freeze_docs.is_frozen(path.relative_to(SITE))}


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
        cls.added = (DOCS / "old_site_paths_added.txt").read_text().splitlines()
        cls.sections = tomllib.loads((DOCS / "redirect_fragments.toml").read_text())
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.sites = {}
        for folder, base in (("default", ""), ("override", "https://docs.example.org/mstar/")):
            out = tmp / folder
            env = os.environ.copy()
            env.pop("MINTLIFY_URL", None)
            if base:
                env["MINTLIFY_URL"] = base
            subprocess.run([sys.executable, ROOT / "scripts/docs/redirect_site.py", out], env=env, check=True)
            cls.sites[base or LIVE + "/"] = out

    def test_published_inventory(self):
        # Digest of the 503 content paths in gh-pages at 04f999e26b1b. This
        # catches a dropped URL even in shallow CI checkouts without that ref.
        snapshot = "\n".join(sorted(set(self.paths))) + "\n"
        self.assertEqual(hashlib.sha256(snapshot.encode()).hexdigest(),
                         "ac17e7d70f0e700cada91d2b65b3479d159216240972375b9a81a820865b07ce",
                         "published paths changed (see docs/mintlify/CONTRIBUTING.md)")
        # The pages later publishes (through f3b0a5efb1) added to that snapshot, all API reference and module source.
        self.assertEqual(len(self.added), 10)
        self.assertFalse(set(self.added) & set(self.paths))
        self.assertTrue(all(path.startswith(("_autosummary/", "_modules/")) for path in self.added))

    def test_old_section_inventory(self):
        # Digest of the 262 fragment IDs the old guides and design notes had in the gh-pages
        # publishes 04f999e26b1b through f3b0a5efb1, so a dropped entry fails.
        keys = "\n".join(sorted(f"{page}#{old}" for page, ids in self.sections.items() for old in ids)) + "\n"
        self.assertEqual(hashlib.sha256(keys.encode()).hexdigest(),
                         "0923703f8c853cf94b626944f14f9f666389a7fcd6f4736d2804d0e3351ab9b5",
                         "an old section link lost its entry in docs/redirect_fragments.toml")

    def test_redirect_site(self):
        repo = "https://github.com/mstar-project/mstar"
        for base, out in self.sites.items():
            files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
            self.assertSetEqual(files, {*self.paths, *self.added, "404.html", ".nojekyll"})
            self.assertEqual((out / ".nojekyll").read_bytes(), b"")
            home = base
            sdk = f"{base}api"
            for path in sorted(files - {".nojekyll"}):
                with self.subTest(path=path, base=base):
                    page = RedirectPage(out / path)
                    stem = path.removesuffix(".html")
                    # Module pages open the source revision their gh-pages snapshot rendered.
                    revision = ("8d1b0ad7b16d31116418ea0ca1186fa7100b5fa7" if path in self.added
                                else "a3cf9cf4048500ea85dcf6a731ec411d85089ebf")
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
                        self.assertIn(guide_file(stem).resolve(), main_pages())
                        target = f"{base}{stem}"
                    self.assertEqual(page.canonical, target)
                    self.assertEqual(page.refresh, f"0; url={target}")
                    self.assertEqual(page.link, target)

    def test_old_sections_land_on_existing_ids(self):
        self.assertEqual(self.sections["clients"]["websocket-generate-ws"], "websocket-generatews")
        self.assertEqual(self.sections["metrics"]["conductor"], "/reference/metrics#conductor")
        pages = main_pages()
        for page, sections in self.sections.items():
            self.assertIn(f"{page}.html", self.paths, "a section table for a page the old site didn't have")
            for old, new in sections.items():
                with self.subTest(page=page, old=old, new=new):
                    if page.startswith("design/"):
                        # Design notes open on GitHub, which serves no other page of the site.
                        self.assertFalse(new.startswith("/"))
                        if new:
                            self.assertIn(new, github_anchors(DOCS / f"{page}.md"))
                        continue
                    if new.startswith("/"):
                        link = urlsplit(new)
                        target, anchor = guide_file(link.path).resolve(), link.fragment
                    else:
                        target, anchor = guide_file(page).resolve(), new
                    self.assertIn(target, pages, "the destination page does not exist on main")
                    if anchor:
                        self.assertIn(anchor, mdx_anchors(target), f"no ID {anchor} on {target.relative_to(SITE)}")

    def test_mintlify_ids_from_before_the_rewrite_resolve(self):
        # The 577 heading and element IDs the Mintlify pages had at 8d1b0ad7b1, before the docs rewrite (#1629)
        # moved sections between pages. Each still opens on its page, where a moved section leaves an
        # <a id> beside the link to its new page, or through a page redirect in docs.json.
        listing = (DOCS / "old_mintlify_ids.txt").read_text()
        self.assertEqual(hashlib.sha256(listing.encode()).hexdigest(),
                         "f1d5394afcf7d21dff93ddc80f36fba988aeb02ca78131a90a316dc3f36b14d3",
                         "an ID was dropped from docs/old_mintlify_ids.txt")
        redirects = {r["source"]: r["destination"]
                     for r in json.loads((SITE / "docs.json").read_text()).get("redirects", [])}
        pages = main_pages()
        for old in [*listing.splitlines(), *(source.lstrip("/") for source in redirects)]:
            page, _, anchor = old.partition("#")
            with self.subTest(old=old):
                target = guide_file(page).resolve()
                if target not in pages:
                    self.assertIn(f"/{page}", redirects, "the page is gone and docs.json does not redirect it")
                    link = urlsplit(redirects[f"/{page}"])
                    # a browser keeps the old fragment through a redirect that names none
                    target, anchor = guide_file(link.path).resolve(), link.fragment or anchor
                    self.assertIn(target, pages, "the redirect's destination page does not exist")
                if anchor:
                    self.assertIn(anchor, mdx_anchors(target), f"no ID {anchor} on {target.relative_to(SITE)}")

    def test_old_sections_in_a_browser(self):
        # Run each generated script with the same URL API as a browser.
        cases = []
        for base, out in self.sites.items():
            for page, sections in self.sections.items():
                redirect = RedirectPage(out / f"{page}.html")
                self.assertIsNotNone(redirect.script, page)
                for old, new in {"": "", **sections, "unlisted": "unlisted"}.items():
                    if new.startswith("/"):
                        path, _, anchor = new.partition("#")
                        expected = f"{base.rstrip('/')}{path}?from=old" + (f"#{anchor}" if anchor else "")
                    else:
                        expected = f"{redirect.canonical}?from=old" + (f"#{new}" if new else "")
                    cases.append([page, redirect.canonical, redirect.script, old, expected])
        js = """
            const assert = require("node:assert/strict");
            const vm = require("node:vm");
            for (const [page, href, script, old, expected] of JSON.parse(require("node:fs").readFileSync(0))) {
                let redirected;
                const location = {hash: old ? "#" + old : "", search: "?from=old", replace: url => redirected = url};
                const document = {querySelector: s => s === "link[rel=canonical]" ? {href} : null};
                vm.runInNewContext(script, {URL, document, location});
                assert.equal(redirected, expected, page + "#" + old);
            }
        """
        subprocess.run(["node", "-e", js], input=json.dumps(cases), text=True, check=True)

    def test_site_links(self):
        pages = {path: mdx_anchors(path) for path in main_pages()}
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
        for href in GUIDE_LINK.findall((ROOT / "README.md").read_text()):
            with self.subTest(href=href):
                self.assertNotIn("docs/mintlify/", href)
                link = urlsplit(href)
                if f"{link.scheme}://{link.netloc}" != LIVE:
                    continue
                target = guide_file(link.path)
                self.assertTrue(target.is_file(), href)
                if link.fragment:
                    self.assertIn(link.fragment, mdx_anchors(target))

    def test_repository_references(self):
        # Tests are left out: some name made-up docs paths as data.
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False)
        if listed.returncode:
            self.skipTest("needs a git checkout")
        pages = main_pages()
        for name in listed.stdout.decode().split("\0"):
            if not name or name.startswith(("docs/mintlify/", "test/")) or not (ROOT / name).is_file():
                continue
            try:
                text = (ROOT / name).read_text()
            except UnicodeDecodeError:
                continue
            with self.subTest(file=name):
                self.assertEqual(SPHINX_SOURCE.findall(text), [], "the Sphinx guides are gone; cite the Mintlify page")
            references = [(SITE / path, anchor) for path, anchor in REPO_REFERENCE.findall(text)]
            references += [(guide_file(path or "/"), anchor) for path, anchor in LIVE_REFERENCE.findall(text)]
            for target, anchor in references:
                with self.subTest(file=name, target=target.relative_to(SITE).as_posix(), anchor=anchor):
                    self.assertTrue(target.is_file())
                    if target.suffix == ".mdx":
                        self.assertIn(target.resolve(), pages, "a frozen copy or a missing page")
                    if anchor:
                        anchors = mdx_anchors(target) if target.suffix == ".mdx" else github_anchors(target)
                        self.assertIn(anchor, anchors)


if __name__ == "__main__":
    unittest.main()
