"""Freeze the Mintlify docs for a release.

Run from the repo root on the release commit, before tagging:

    python scripts/freeze_docs.py <version>

Copies every page and snippet under docs/mintlify/v<version>/ and points the copies' snippet
imports and links to each other. It sets `release` in the install snippets, so the copies install
that release's wheel, and points clone commands and GitHub links at the tag v<version>. Then it
adds the version to the version menu in docs.json, tagged as the latest stable release. The pages
at the top level keep describing main, the version tagged latest, and stay the default.

    python scripts/freeze_docs.py --check <version>

fails unless the version menu has <version> and every page it lists exists. The release workflow
runs it before publishing, so a release can't ship without its frozen docs.
"""

import argparse
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs/mintlify"
NAV_KEYS = ("pages", "groups", "tabs", "anchors", "root")
MAIN_TAG = "Latest"
RELEASE_TAG = "Latest stable release"
# A frozen version's folder is one path segment, v0.3.1/serving next to serving: the version menu
# keeps the reader on the same page only when the two paths differ by one leading segment.
FROZEN = re.compile(r"v\d+\.\d+\.\d+\S*")
# A link to a page, in Markdown, an href or a string in a snippet.
LINK = re.compile(r'(\]\(|")/([^)"\s#]*)')
REPO_URL = "https://github.com/mstar-project/mstar.git"
# On main, each install snippet has this line and installs the source checkout.
RELEASE = "const release = null;"
# A link to a file on main, which a frozen copy points at the release's tag instead.
MAIN_REF = re.compile(
    r"(github\.com/mstar-project/mstar/(?:blob|tree)/|raw\.githubusercontent\.com/mstar-project/mstar/)main/"
)


def is_frozen(path):
    """Whether ``path``, relative to docs/mintlify, is in a frozen copy."""
    parts = Path(path).parts
    return bool(parts) and FROZEN.fullmatch(parts[0]) is not None


def _page_paths(docs):
    return {
        p.relative_to(docs).with_suffix("").as_posix()
        for p in docs.rglob("*.mdx")
        if p.relative_to(docs).parts[0] != "snippets" and not is_frozen(p.relative_to(docs))
    }


def _prefix_pages(nav, prefix):
    if isinstance(nav, str):
        return prefix + nav
    if isinstance(nav, list):
        return [_prefix_pages(item, prefix) for item in nav]
    if isinstance(nav, dict):
        return {k: _prefix_pages(v, prefix) if k in NAV_KEYS else v for k, v in nav.items()}
    return nav


def nav_pages(nav):
    """Every page path a navigation entry lists."""
    if isinstance(nav, str):
        yield nav
    elif isinstance(nav, list):
        for item in nav:
            yield from nav_pages(item)
    elif isinstance(nav, dict):
        for key in NAV_KEYS:
            yield from nav_pages(nav.get(key, []))


def freeze(docs, version):
    frozen = docs / f"v{version}"
    assert FROZEN.fullmatch(frozen.name), f"{version} is not a version like 0.3.1"
    assert not frozen.exists(), f"{frozen} already exists; a frozen version is never rewritten"
    pages = _page_paths(docs)
    base = f"/v{version}/"
    tag = f"v{version}"

    def relink(match):
        lead, path = match.groups()
        return f"{lead}{base}{path}" if path.rstrip("/") in pages else match.group(0)

    snippets = sorted(p for p in (docs / "snippets").rglob("*") if p.is_file())
    for src in [docs / f"{page}.mdx" for page in pages] + snippets:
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
        nav = config["navigation"] = {"versions": [{"version": "main", "tag": MAIN_TAG, **nav}]}
    main = next(v for v in nav["versions"] if v["version"] == "main")
    release = {"version": version, "tag": RELEASE_TAG}
    release.update({k: _prefix_pages(v, f"v{version}/") for k, v in main.items() if k in NAV_KEYS})
    for v in nav["versions"]:
        if v.get("tag") == RELEASE_TAG:
            del v["tag"]
    nav["versions"].insert(nav["versions"].index(main) + 1, release)
    # Mintlify shows one banner on every version, so it says nothing a frozen page would contradict.
    config["banner"] = {
        "content": f"The latest stable release is [{version}]({base.rstrip('/')}).", "dismissible": False,
    }
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return frozen


def check(docs, version):
    """Why ``version``'s frozen docs are missing from ``docs``, or None when the version menu lists
    them and every page they list exists."""
    nav = json.loads((docs / "docs.json").read_text())["navigation"]
    entries = [v for v in nav.get("versions", []) if v["version"] == version]
    fix = f"run python scripts/freeze_docs.py {version} on the release commit"
    if len(entries) != 1:
        return f"the version menu in docs.json has {len(entries)} entries for {version}; {fix}"
    pages = list(nav_pages(entries[0]))
    missing = [p for p in pages if not (docs / f"{p}.mdx").is_file()]
    if not pages or missing:
        return f"the frozen docs for {version} list no pages or pages that don't exist: {missing[:5]}; {fix}"
    return None


def main():
    parser = argparse.ArgumentParser(description="Freeze the Mintlify docs for a release.")
    parser.add_argument("version", help="the version in pyproject.toml, without the v")
    parser.add_argument("--check", action="store_true", help="only check that the version is frozen")
    args = parser.parse_args()
    if args.check:
        problem = check(DOCS, args.version)
        if problem:
            sys.exit(problem)
        print(f"The docs for {args.version} are frozen")
        return
    frozen = freeze(DOCS, args.version)
    print(f"Froze {sum(1 for _ in frozen.rglob('*.mdx'))} pages under {frozen.relative_to(DOCS.parents[1])}")


if __name__ == "__main__":
    main()
