# Mintlify documentation

The MDX files in this directory are the canonical M* guides. Sphinx builds the
[Python API reference](https://m-star.org/mstar/api.html) from docstrings.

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

Mintlify's GitHub App publishes updates from the configured branch. The Sphinx
workflow publishes the API reference and redirects the old guide URLs. Set the
GitHub Actions repository variable `MINTLIFY_URL` to the published site URL.
Until it is set, the old home page opens the guide folder on GitHub and each
guide opens its MDX file. Old `design/*.html` links open their design notes
in the repository.

Official instructions: [quickstart](https://www.mintlify.com/docs/quickstart),
[GitHub](https://www.mintlify.com/docs/deploy/github), and
[subdirectory setup](https://www.mintlify.com/docs/deploy/monorepo).

## Maintaining guides

Update the relevant guide with the code change. From the repository root, run
`python -m pip install -r scripts/ci/lint-requirements.txt`, then
`python -m unittest discover -s test/ci` to check CLI defaults, environment variables,
Axum routes, links and model recipes. The CPU Core test in
`test/modular/test_http_route_docs.py` checks the assembled FastAPI routes.
For catalog edits, check launch keys against `DEFAULT_CONFIGS`, placement against
the shipped YAML, extras against `pyproject.toml`, and maturity against the
README. Follow links to renamed sections in the preview.

Use an explicit ID for a heading that other pages link to, as in `## Model matrix {#matrix}`.
Keep an ID stable when editing a heading so incoming section links continue to
work. For sections with incoming links, add `<a name="section-id"></a>` before
the heading so GitHub can find it too. Use relative links such as
`./page.mdx#section-id` or `../models.mdx` on both sites.
