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
# Source revision rendered by the gh-pages snapshot in old_site_paths.txt.
SOURCE_REV = "a3cf9cf4048500ea85dcf6a731ec411d85089ebf"


def redirect_html(url, aliases=None):
    target = html.escape(url, quote=True)
    refresh = f'<meta http-equiv="refresh" content="0; url={target}">'
    if aliases is not None:
        # A browser never sends the fragment to the server. Translate it before
        # navigating, and leave the refresh as a fallback for script-free clients.
        mapping = json.dumps(aliases).replace("<", "\\u003c")
        refresh = f"""<script>
const target = new URL(document.querySelector('link[rel=canonical]').href);
const aliases = {mapping};
const fragment = location.hash.slice(1);
target.search = location.search;
target.hash = Object.hasOwn(aliases, fragment) ? aliases[fragment] : fragment;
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


def redirect_page(page, base, aliases):
    if page == "_modules/index":
        return redirect_html(f"{REPO}/tree/{SOURCE_REV}/mstar")
    if page.startswith("_modules/"):
        module = page.removeprefix("_modules/")
        if module == "mstar/engine":  # The published module was a package.
            module += "/__init__"
        return redirect_html(f"{REPO}/blob/{SOURCE_REV}/{module}.py")
    if page.startswith("design/"):
        return redirect_html(f"{REPO}/blob/main/docs/{page}.md", aliases)
    if page in {"index", "404", "search"}:
        home = f"{base}/" if base else f"{REPO}/tree/main/docs/mintlify"
        return redirect_html(home, aliases if page == "index" else None)
    if page in {"api", "genindex", "py-modindex"} or page.startswith("_autosummary/"):
        return redirect_html(f"{base}/api" if base else f"{REPO}/blob/main/docs/mintlify/api.mdx")
    return redirect_html(f"{base}/{page}" if base else f"{REPO}/blob/main/docs/mintlify/{page}.mdx", aliases)


def build(output, base):
    base = base.rstrip("/")
    if base:
        url = urlsplit(base)
        if url.scheme not in {"http", "https"} or not url.netloc or url.query or url.fragment:
            raise ValueError("MINTLIFY_URL must be an absolute HTTP(S) site URL")
    aliases = tomllib.loads((DOCS / "redirect_fragments.toml").read_text())
    paths = (DOCS / "old_site_paths.txt").read_text().splitlines()
    for path in [*paths, "404.html"]:
        page = path.removesuffix(".html")
        out = output / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(redirect_page(page, base, aliases.get(page, {})), encoding="utf-8")
    (output / ".nojekyll").write_bytes(b"")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory to publish")
    build(parser.parse_args().output, os.environ.get("MINTLIFY_URL", ""))
