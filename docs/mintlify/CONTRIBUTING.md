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

## Connect to Mintlify

1. Create a project at https://www.mintlify.com/start or open an existing project.
2. Connect the existing GitHub repository `mstar-project/mstar`. Install the Mintlify
   GitHub App with access to this repository. An organization owner or repository
   administrator may need to approve the installation.
3. In Git Settings, choose the production branch (`main` after these files merge).
4. Enable **docs.json is in a subdirectory** and enter `/docs/mintlify` without a
   trailing slash. Save the settings.
5. Check deployment status and open the site's URL from the Mintlify dashboard.
   The project name determines its `*.mintlify.site` URL; availability is checked
   during setup.
6. Add a custom domain in Mintlify when ready. Use the DNS records supplied by the
   dashboard, then verify the domain and HTTPS before changing public links.

Mintlify documents the [initial setup](https://www.mintlify.com/docs/quickstart),
[GitHub integration](https://www.mintlify.com/docs/deploy/github), and
[subdirectory settings](https://www.mintlify.com/docs/deploy/monorepo).

## Redirects from GitHub Pages

Mintlify's GitHub App publishes updates from the configured branch. The Docs
workflow publishes redirects for [the previous site](https://mstar.stanford.edu/mstar/)
on each push to `main`, to https://m-star-labs.mintlify.site. If the docs move
to a custom domain, set the Actions repository variable `MINTLIFY_URL` to it
and rerun the workflow on `main`. Old guide pages open their Mintlify pages,
and old API pages open the SDK reference. Design notes and module source views
open their files on GitHub. The old `_sources/`, `_downloads/` and
`objects.inv` files are retired.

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
work. For sections with incoming links, add `<a name="section-id"></a>` before
the heading so GitHub can find it too. Use relative links such as
`./page.mdx#section-id` or `../models.mdx` on both sites.
