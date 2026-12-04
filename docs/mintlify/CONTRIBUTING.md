# Mintlify documentation

The MDX files in this directory are the canonical M* guides and SDK reference.

## Preview and validate

Install Node.js 22 LTS, then run from this directory:

```bash
npx --yes mint@4.2.1184 dev
```

The preview opens at `http://localhost:3000`. Before submitting changes, run:

```bash
npx --yes mint@4.2.1184 validate
npx --yes mint@4.2.1184 broken-links --check-anchors
```

The pinned CLI is a documentation tool only; it is not a Python runtime dependency.

## Publishing

Mintlify's GitHub App publishes https://docs.m-star.org from `main`.

## Redirects for old URLs

On each push to `main`, the Docs workflow publishes redirect pages to `gh-pages`,
so links to the previous documentation site open their pages on
https://docs.m-star.org. If the docs move, set the Actions repository variable
`MINTLIFY_URL` to the new site and rerun the workflow on `main`. Old guide pages
open their Mintlify pages, and old API pages open the SDK reference. Design notes
and module source views open their files on GitHub.

The redirect manifest, `docs/old_site_paths.txt`, lists the content pages from
`gh-pages` commit `04f999e26b1b`. The two HTML templates under `_static/`
were build assets. Unlisted URLs reach the home page through the Pages 404.
Run these commands from the repository root to check the inventory and
generate a local copy.

```bash
git ls-tree -r --name-only 04f999e26b1b | grep '\.html$' | grep -v '^_static/' | diff - docs/old_site_paths.txt
python3 scripts/docs/redirect_site.py /tmp/redirect-site
```

## Maintaining guides

Update the relevant guide with the code change. From the repository root, run
`python -m pip install -r scripts/ci/lint-requirements.txt`, then
`python -m unittest discover -s test/ci` to check CLI defaults, environment variables,
Axum routes, SDK methods, links and model recipes. The redirect tests also
use Node.js to follow old fragment links. The CPU Core test in
`test/modular/test_http_route_docs.py` checks the assembled FastAPI routes.
For catalog edits, check launch keys against `DEFAULT_CONFIGS`, placement against
the shipped YAML, extras against `pyproject.toml`, and maturity against the
README. Follow links to renamed sections in the preview.

Use an explicit ID for a heading that other pages link to, as in `## Model matrix {#matrix}`.
Keep an ID stable when editing a heading so incoming section links continue to
work. Link to other pages by their site path, such as `/models/glm#options` or
`/installation`.
