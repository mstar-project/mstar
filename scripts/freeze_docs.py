"""Freeze the Mintlify docs for a release.

Run from the repo root on the release commit, before tagging:

    python scripts/freeze_docs.py <version>

Copies every page and snippet under docs/mintlify/v/<version>/ and points the copies' snippet
imports and links to each other. It sets `release` in the install snippets, so the copies install
that release's wheel, and points clone commands and GitHub links at the tag v<version>. Then it
adds the version to the version menu in docs.json. The pages at the top level keep describing
main and stay the default, as vLLM's docs do.
"""

import argparse
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs/mintlify"
NAV_KEYS = ("pages", "groups", "tabs", "anchors", "root")
# A link to a page, in Markdown, an href or a string in a snippet.
LINK = re.compile(r'(\]\(|")/([^)"\s#]*)')
REPO_URL = "https://github.com/mstar-project/mstar.git"
# On main, each install snippet has this line and installs the source checkout.
RELEASE = "const release = null;"
# A link to a file on main, which a frozen copy points at the release's tag instead.
MAIN_REF = re.compile(
    r"(github\.com/mstar-project/mstar/(?:blob|tree)/|raw\.githubusercontent\.com/mstar-project/mstar/)main/"
)


def _page_paths(docs):
    return {
        p.relative_to(docs).with_suffix("").as_posix()
        for p in docs.rglob("*.mdx")
        if p.relative_to(docs).parts[0] not in ("v", "snippets")
    }


def _prefix_pages(nav, prefix):
    if isinstance(nav, str):
        return prefix + nav
    if isinstance(nav, list):
        return [_prefix_pages(item, prefix) for item in nav]
    if isinstance(nav, dict):
        return {k: _prefix_pages(v, prefix) if k in NAV_KEYS else v for k, v in nav.items()}
    return nav


def freeze(docs, version):
    frozen = docs / "v" / version
    assert not frozen.exists(), f"{frozen} already exists; a frozen version is never rewritten"
    pages = _page_paths(docs)
    base = f"/v/{version}/"
    tag = f"v{version}"

    def relink(match):
        lead, path = match.groups()
        return f"{lead}{base}{path}" if path.rstrip("/") in pages else match.group(0)

    sources = [docs / f"{page}.mdx" for page in pages] + sorted((docs / "snippets").iterdir())
    for src in sources:
        text = src.read_text().replace('from "/snippets/', f'from "{base}snippets/')
        text = text.replace(RELEASE, f'const release = "{version}";')
        text = text.replace(f"git clone {REPO_URL}", f"git clone --branch {tag} {REPO_URL}")
        text = MAIN_REF.sub(rf"\g<1>{tag}/", text)
        dst = frozen / src.relative_to(docs)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(LINK.sub(relink, text))

    config_path = docs / "docs.json"
    config = json.loads(config_path.read_text())
    nav = config["navigation"]
    if "versions" not in nav:
        nav = config["navigation"] = {"versions": [{"version": "main", "tag": "Unreleased", **nav}]}
    main = next(v for v in nav["versions"] if v["version"] == "main")
    release = {"version": version, "tag": "Latest release"}
    release.update({k: _prefix_pages(v, f"v/{version}/") for k, v in main.items() if k in NAV_KEYS})
    for v in nav["versions"]:
        if v.get("tag") == "Latest release":
            del v["tag"]
    nav["versions"].insert(nav["versions"].index(main) + 1, release)
    # Mintlify shows one banner on every version, so it says nothing a frozen page would contradict.
    config["banner"] = {"content": f"The latest release is [{version}]({base.rstrip('/')}).", "dismissible": False}
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return frozen


def main():
    parser = argparse.ArgumentParser(description="Freeze the Mintlify docs for a release.")
    parser.add_argument("version", help="the version in pyproject.toml, without the v")
    frozen = freeze(DOCS, parser.parse_args().version)
    print(f"Froze {sum(1 for _ in frozen.rglob('*.mdx'))} pages under {frozen.relative_to(DOCS.parents[1])}")


if __name__ == "__main__":
    main()
