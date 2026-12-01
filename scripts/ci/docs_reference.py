"""Tables in the Mintlify CLI and HTTP reference."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs/mintlify/reference"


def table_rows(page, anchor):
    section = page.split("{#" + anchor + "}", 1)[1].split("\n## ", 1)[0]
    lines = iter(section.splitlines())
    next(line for line in lines if line.startswith("|"))
    next(lines)  # header separator
    for line in lines:
        if not line.startswith("|"):
            break
        yield [cell.strip() for cell in line.strip("|").split("|")]


def documented_routes():
    rows = table_rows((REFERENCE / "http-api.mdx").read_text(), "routes")
    return {(method.strip("`"), path.strip("`")) for method, path, *_ in rows}
