# Mintlify documentation

The MDX pages in this directory are the M* documentation, the SDK reference included.
There is no other copy to keep in step.

## Writing

Every page follows these rules, whoever writes the change. The writing-docs skill in
`.claude/skills/` and `.mintlify/AGENTS.md` point coding agents and Mintlify's agent here.

### Voice

Write for someone who knows Python and GPUs and has never used M*.

- Lead with the fact. Give a reason only where it changes what the reader does.
- Explain a term on the page before using it, or link to the page that does. A reader
  who lands on any page from a search should not meet a word it hasn't explained.
- Keep sentences short, one idea each, in plain words. No semicolons, em dashes, idioms
  or selling words such as "simply", "seamless" or "powerful".
- Use "we" only for where the project stands, as in "we test on H100 and H200".
- Describe `main` as it is. "New", "now supports" and "recently" go stale.
- Write install commands with `<InstallCommand>` (`snippets/install-command.jsx`) or the recipe
  picker, not a code block. On `main` they install the source checkout, and in a frozen copy
  they install that release's wheel.

### What stays out

- Benchmark numbers and charts. They change with every release, and nobody notices a
  stale one. Results go in the paper, on m-star.org and in blog posts, and pages link
  to the paper and to the evaluation tools.
- Arguments for switching from vLLM or SGLang. When to use M* (`why-mstar.mdx`) says
  which models M* fits and where it falls short.
- Plans for features that aren't built.
- A license line on every recipe. A recipe names its license only when the license
  limits use, such as non-commercial weights. The Supported models table lists every
  license.

### Facts

Check every fact against the code at your commit. Compare CLI flags and defaults with
the parsers in `mstar/cli/main.py` and `mstar/cli/serve_args.py`. Check
environment variables at their read sites and HTTP routes in `rust/server/src/main.rs`.
For catalog edits, check launch keys against `DEFAULT_CONFIGS`, placement against the
shipped YAML and extras against `pyproject.toml`. A fact you can't find in the code
stays out, and so does a number nobody measured.

### Page types

The site follows [Diátaxis](https://diataxis.fr), which sorts pages by what the reader
is doing:

- **Tutorial**, for learning by doing. Quickstart takes a new user from install to a
  first reply.
- **How-to guide**, for a task the reader already has in mind. The Run a deployment
  pages, the model recipes and Port a model are how-to guides.
- **Reference**, for looking up a fact. The Reference group holds the flags, config
  keys, environment variables, routes and metrics, and Supported models lists every
  launch key.
- **Explanation**, for understanding why. When to use M* and How a request runs are
  explanations.

Keep each page to one type. A guide that needs a table of keys links to the reference
page, and one that needs the background links to the explanation.

### Page layout

- A page's title matches its sidebar label. Headings name the task or the idea, such as
  "Split a model across GPUs".
- Every heading has an explicit ID, such as `## Metrics {#serving-metrics}`. Keep the ID
  when you edit the heading. When a section moves or becomes an accordion, leave
  `<a id="old-id"></a>` where it was, so old links still land.
- Keep the path most readers follow open. Put details only some readers need in an
  `<Accordion>` whose title says what's inside, and related accordions in an
  `<AccordionGroup>`. Accordion titles show backticks literally, so leave them out. A
  warning the reader must not miss goes in a `<Warning>` or `<Note>`, never in an
  accordion.
- Each fact lives on one page, and other pages link to it.
- Link within the site as `/page` or `/page#section-id`.
- No table scrolls sideways in a 1280 px window.

### Recipes

Every page under Models, except Command A+, follows one template:

1. A `<RecipeSummary>` line under the title, with the vendor, inputs and outputs.
2. An intro that names the model's stages in plain words, with its `<ModelGraphFigure>`.
3. `## Deploy {#serve}` with the `<DeployCommand>` picker. Its checkpoint list is JSON, as
   the comment at the top of `snippets/deploy-command.jsx` describes, and the page has an
   `<a id>` for each checkpoint's anchor.
4. Send a request. Each request section has one Python SDK example and one curl example.
5. Settings and defaults, then Limits.

A new launch key also needs a card in `snippets/model-cards-data.jsx` and a row in
`models.mdx`. `test/ci/test_model_recipes.py` checks the pickers, cards, rows and
examples against `DEFAULT_CONFIGS`, the shipped configs, the extras and the API routes.

### Figures

Draw a figure only for an idea that rarely changes, such as a model's graph, a placement
or a state contract concept. A figure of numbers or of behavior that will change goes
stale without anyone noticing. Figures are JSX components in `snippets/fig-*.jsx` that use
the `.mfig` styles in `style.css`, so they share one look and follow dark mode. Make a
figure interactive only when the interaction shows something a static figure can't. A
caption is one line that says what the figure shows.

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

From the repository root, also run `python -m pip install -r scripts/ci/lint-requirements.txt`
once, then `python -m unittest discover -s test/ci`. It checks the CLI, environment variable,
HTTP, SDK and hook reference pages, the model recipes and their graph figures against the code. A
figure's `keeps` needs an entry for its node's arrays, one for its samplers and one per other
value the node declares. It also checks the
links into the site, from its pages, the code and the old site's redirects. The redirect
tests need Node.js. The CPU Core test `test/modular/test_http_route_docs.py` checks the HTTP
reference against the Python frontend's routes. Read each page you changed in the preview,
with its accordions open, and check any figure you changed in light and dark mode.

The pinned CLI is a documentation tool only; it is not a Python runtime dependency.

## Publishing

Mintlify's GitHub App publishes this directory to https://docs.m-star.org from `main`.

## Versions

The pages at the top level describe `main`, the default version, tagged Latest in the version
menu. At each release, on the release commit, run:

```bash
python scripts/freeze_docs.py <version>
```

`<version>` is the version in `pyproject.toml`, without the v. The script copies every page and
snippet under `v<version>/`, so `/v0.3.1/serving` is the frozen `/serving` and switching versions
keeps the reader on the same page. It sets `release` in the copied install snippets so they install the
wheel, points clone commands and GitHub links at the tag `v<version>`, adds the version to the version
menu in `docs.json` tagged Latest stable release, and links it from the banner. A frozen copy is not
edited afterwards, except to fix an error in it. The checks in `test/ci` skip the frozen copies, and
so does a search with ripgrep, which reads `.ignore`.

The release workflow runs `python scripts/freeze_docs.py --check <version>` before it publishes, and
fails when the version menu has no entry for the release or names a page that doesn't exist.

## Redirects for old URLs

The previous documentation site was built with Sphinx. On each push to `main`, the Docs
workflow replaces it on `gh-pages` with redirect pages, so its links open their pages on
https://docs.m-star.org. If the docs move, set the Actions repository variable
`MINTLIFY_URL` to the new site and rerun the workflow on `main`. Old guide pages open
their pages here, and old API pages open the SDK reference. Design notes and module
source views open their files on GitHub. Unlisted URLs reach the home page through the
Pages 404.

`docs/old_site_paths.txt` lists the pages from `gh-pages` commit `04f999e26b1b`, and
`docs/old_site_paths_added.txt` the pages later publishes added, up to `f3b0a5efb1`.
`docs/redirect_fragments.toml` sends every section link of the old guides to a heading
ID here, on the same page or on the page its content moved to. When you remove or
rename an ID it names, update its entry. `test/ci/test_docs_redirects.py` fails if a
redirect's page or ID is missing. To check the page list and build a local copy, run
from the repository root:

```bash
git ls-tree -r --name-only 04f999e26b1b | grep '\.html$' | grep -v '^_static/' | diff - docs/old_site_paths.txt
git ls-tree -r --name-only f3b0a5efb1 | grep '\.html$' | grep -v '^_static/' | sort | comm -23 - <(sort docs/old_site_paths.txt) | diff - <(sort docs/old_site_paths_added.txt)
python3 scripts/docs/redirect_site.py /tmp/redirect-site
```

Links to these pages from before the rewrite keep working too. `docs/old_mintlify_ids.txt`
lists every heading and element ID the pages had at `8d1b0ad7b1`, and the same test fails
unless each still opens. When a section moves to another page, leave an `<a id>` with its
old ID next to the link to its new home. When a page goes, add a redirect to `docs.json`.
