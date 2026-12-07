---
name: writing-docs
description: Writing or editing the Mintlify docs in docs/mintlify, including the docs part of a model or feature PR. Covers where a fact goes, the voice and page rules, the recipe template, figures, frozen versions and the checks to run. Use whenever a change adds or edits a docs page, a model recipe, a figure or docs.json.
---

# Writing the docs

The rules are in the Writing section of [docs/mintlify/CONTRIBUTING.md](../../../docs/mintlify/CONTRIBUTING.md#writing). Read that section before editing a page. The steps below are how to apply it to a change.

## Find where the fact goes

- Search `docs/mintlify` for the term first. Edit the page that already owns the fact, and link to it from other pages rather than repeating it.
- Decide which Diátaxis type the content is, as the Page types rules describe: a task goes in a how-to guide, a fact to look up on a reference page, and the reason behind a design on an explanation page. A flag, config key, environment variable, route or metric goes on its reference page under `reference/`, and guides link there.
- A change to what a model declares goes in `contributing/state-contract.mdx`, and in the "Common needs" table in `adding_models.mdx` when it gives a model author a new option.
- A new model gets a recipe page from the template, a card in `snippets/model-cards-data.jsx`, a row in `models.mdx` and an entry under Models in `docs.json`. Start from a recipe of the same shape: `models/qwen.mdx` for an LLM with several checkpoints, `models/lingbot-world.mdx` for a streaming world model.
- Pages under `v<version>/` (`v0.3.1/serving.mdx`) are frozen copies of a release. Leave them alone unless the fix is for an error in that release's docs. A ripgrep search skips them, through `docs/mintlify/.ignore`; `grep -r` and `git grep` don't.

## Write it

- Check each fact against the code at your commit, in the places the Facts rules list. A fact you can't find in the code stays out.
- When you rename or move a heading, keep its ID or leave an `<a id>` at the old spot.

## Before you finish

1. Read every sentence you added against the Voice rules. The usual misses are a semicolon or em dash, a term the page hasn't explained, a sentence that only announces the next one, and a selling word.
2. From the repository root, run `python -m unittest discover -s test/ci`. It checks the reference pages and recipes against the code, and that every link into the site, from a page, the code or an old-site redirect, lands on a page and heading ID that exist. When it reports an ID you removed or renamed, keep the ID or leave an `<a id>`, or update the entry in `docs/redirect_fragments.toml`.
3. From `docs/mintlify`, run `npx --yes mint@4.2.1184 validate` and `npx --yes mint@4.2.1184 broken-links --check-anchors`.
4. Run `npx --yes mint@4.2.1184 dev` and read each page you changed as rendered, at a 1280 px window, with the accordions you changed open. Check a changed figure in light and dark mode.
