"""Write the redirects for the original M* documentation site to an output directory."""

import argparse
import html
import json
import os
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parents[2] / "docs"
REPO = "https://github.com/mstar-project/mstar"
# The published Mintlify site; the MINTLIFY_URL environment variable overrides it.
SITE = "https://docs.m-star.org"
# Source revision rendered by the gh-pages snapshot in old_site_paths.txt.
SOURCE_REV = "a3cf9cf4048500ea85dcf6a731ec411d85089ebf"
# Source revision rendered by gh-pages d6d74813b6, the first to serve the pages in old_site_paths_added.txt.
ADDED_SOURCE_REV = "8d1b0ad7b16d31116418ea0ca1186fa7100b5fa7"


def redirect_html(url, sections=None):
    target = html.escape(url, quote=True)
    refresh = f'<meta http-equiv="refresh" content="0; url={target}">'
    if sections is not None:
        # A browser never sends the fragment to the server. Look it up before
        # navigating, and leave the refresh as a fallback for script-free clients.
        # A fragment the old page didn't have stays on the new page.
        mapping = json.dumps(sections).replace("<", "\\u003c")
        refresh = f"""<script>
const sections = {mapping};
const fragment = location.hash.slice(1);
const known = Object.hasOwn(sections, fragment);
const target = new URL(known ? sections[fragment] : document.querySelector('link[rel=canonical]').href);
if (!known) target.hash = fragment;
target.search = location.search;
location.replace(target.href);
</script>
<noscript>{refresh}</noscript>"""
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<title>M* documentation has moved</title>
<link rel="canonical" href="{target}">
{refresh}
</head><body><p><a href="{target}">Open the documentation</a></p></body></html>
"""


def section_urls(url, base, destinations):
    """Where each old section link of the page at ``url`` opens. A destination is an ID on
    that page, empty for its top, or a site path such as ``/reference/metrics#conductor``."""
    return {old: base + new if new.startswith("/") else url + (f"#{new}" if new else "")
            for old, new in destinations.items()}


def redirect_page(page, base, destinations, source_rev=SOURCE_REV):
    if page == "_modules/index":
        return redirect_html(f"{REPO}/tree/{source_rev}/mstar")
    if page.startswith("_modules/"):
        module = page.removeprefix("_modules/")
        if module == "mstar/engine":  # The published module was a package.
            module += "/__init__"
        return redirect_html(f"{REPO}/blob/{source_rev}/{module}.py")
    if page in {"404", "search"}:
        return redirect_html(f"{base}/")
    if page in {"api", "genindex", "py-modindex"} or page.startswith("_autosummary/"):
        return redirect_html(f"{base}/api")
    if page.startswith("design/"):
        url = f"{REPO}/blob/main/docs/{page}.md"
    else:
        url = f"{base}/" if page == "index" else f"{base}/{page}"
    return redirect_html(url, section_urls(url, base, destinations))


def build(output, base):
    base = base.rstrip("/")
    url = urlsplit(base)
    if url.scheme not in {"http", "https"} or not url.netloc or url.query or url.fragment:
        raise ValueError("MINTLIFY_URL must be an absolute HTTP(S) site URL")
    sections = tomllib.loads((DOCS / "redirect_fragments.toml").read_text())
    paths = {path: SOURCE_REV for path in [*(DOCS / "old_site_paths.txt").read_text().splitlines(), "404.html"]}
    paths.update((path, ADDED_SOURCE_REV) for path in (DOCS / "old_site_paths_added.txt").read_text().splitlines())
    for path, source_rev in paths.items():
        page = path.removesuffix(".html")
        out = output / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(redirect_page(page, base, sections.get(page, {}), source_rev), encoding="utf-8")
    (output / ".nojekyll").write_bytes(b"")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory to publish")
    build(parser.parse_args().output, os.environ.get("MINTLIFY_URL") or SITE)
