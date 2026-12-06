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
    # The first cell names one route, as `POST /generate`.
    rows = table_rows((REFERENCE / "http-api.mdx").read_text(), "routes")
    routes = [route.strip("`").split(" ") for route, *_ in rows]
    assert all(len(route) == 2 for route in routes), routes
    return {(method, path) for method, path in routes}
