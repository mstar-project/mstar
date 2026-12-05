# Mintlify documentation

This directory contains the M* Mintlify site. The existing
Sphinx source and publishing workflow remain active during migration.

## Preview and validate

Install Node.js 22 LTS, then run from this directory:

```bash
npx --yes mint@4.2.1184 dev
```

The preview opens at `http://localhost:3000`. Before submitting changes, run:

```bash
npx --yes mint@4.2.1184 validate
npx --yes mint@4.2.1184 broken-links
```

The pinned CLI is a documentation tool only; it is not a Python runtime dependency.

## Publishing

Mintlify's GitHub App publishes this directory to https://docs.m-star.org from the
configured branch. The Sphinx workflow publishes the existing site independently.

## Versions

The pages at the top level describe `main`. At each release, on the release commit, run:

```bash
python scripts/freeze_docs.py <version>
```

`<version>` is the version in `pyproject.toml`, without the v. The script copies every page and
snippet under `v/<version>/`, adds the version to the version menu in `docs.json`, and links it
from the banner. A frozen copy is not edited afterwards, except to fix an error in it.

## Migration status

- Installation, quickstart, architecture, serving, clients, models, speech
  recognition, metrics, environment variables, evaluation, and model authoring
  are converted from the corresponding `.rst` guides. The introduction and
  `reference.mdx` provide the landing page and guide navigation.
- The generated Python API reference continues to use Sphinx. Migrating narrative
  pages does not replace the docstring generation pipeline. `api.mdx` links to
  that reference; Python symbol links in the guides open their source on GitHub.
- Both copies are maintained manually during migration. There is no automatic
  RST-to-MDX synchronization.

The `.rst` files remain the canonical sources during this transition. Update a
guide's `.rst` and `.mdx` files in the same PR when changing overlapping content;
this rule also appears in the [root contributor guide](../../CONTRIBUTING.md#documentation)
and [AGENTS.md invariant 9](../../AGENTS.md#9-update-the-documentation). Check code blocks,
tables, callouts, internal links, and section anchors in the local preview.

When editing a reference, compare CLI flags and defaults with the parsers in
`mstar/cli/main.py` and `mstar/api_server/entrypoint.py`. Check environment
variables at their read sites and HTTP routes in `rust/server/src/main.rs`.
For catalog edits, check launch keys against `DEFAULT_CONFIGS`, placement against
the shipped YAML, extras against `pyproject.toml`, and maturity against the
README. Follow links to renamed sections in the preview.

Converted headings have explicit IDs, such as `## Metrics {#serving-metrics}`.
Keep an ID stable when editing a heading so incoming section links continue to
work. For links within Mintlify, use `/page` or `/page#section-id`.

