---
name: writing-prs
description: Preparing an M* pull request for review — splitting the work into a stack, what the description must contain (tests run and their results, evidence for performance and correctness claims), and how to write it so a reviewer can read it. Use when opening or updating a PR, writing or revising a PR description, or splitting a branch into stacked PRs.
---

# Writing a PR for review

A PR description is for a reviewer who has not seen the branch's history, the plan, or the debugging that produced it. It describes the final code and why it is that way. The rules it must meet are in [AGENTS.md](../../../AGENTS.md): the preamble (tests run and their results, evidence for mechanisms), "Splitting work across PRs", the rebase check under "Testing", invariants 9 and 10, and S2, which applies to descriptions as much as to comments.

## Before writing

- **Split first**, as "Splitting work across PRs" says. Each PR in a stack builds, passes its tests and makes sense on its own, and its description says what it is stacked on.
- **Run what the description will claim**, on the commit being pushed, on every layer of a stack. The test commands are in AGENTS.md "Testing".

## What goes in the description

- **What changed and why, organized by concern**, not by commit. For a model: the graph and nodes, resources, correctness, performance, API, other changes, tests, follow-ups.
- **Tests: the commands and their pass/skip counts**, the new test files and what they cover, and the GPU and live checks with their hardware.
- **Evidence for every correctness or performance claim**. For parity, give the yardstick (the reference against itself) next to the result.
- **What the PR does not do**, as follow-ups, so a reviewer doesn't ask.
- **New dependencies and environment variables**, with the reason.
- **AI assistance**, in one line, as [CONTRIBUTING.md](../../../CONTRIBUTING.md) requires.

## What stays out

- **Fixes to the PR's own intermediate states.** A bug introduced and fixed on the branch isn't news to a reviewer of the final diff, unless it changes something on `main` or the lesson generalizes (a buffer-zeroing rule every capture author will hit, say).
- **The development environment.** Slurm node names, scheduler details, local toolchain workarounds, a box's load average. If a condition affects how a number should be read, state it in a reviewer's terms ("the node's CPU was shared with other jobs"). Do state the hardware (e.g., 2 x H100, 4 x B200).
- **Debugging narratives.** State the rationale, not the sequence of failed runs that revealed it.

## Formatting

- **One line per paragraph or list item; no hard wrapping.** GitHub renders a single newline in a PR body as a line break, so text wrapped at a fixed width looks ragged on any narrower screen.
- Tables for results; numbers with units; a code-path reference (`path:line`) where a mechanism is claimed.
- Keep it as short as the change allows. A description that restates the diff line by line is skipped.

## Updating a PR

When the code changes under review, update the description to match the final state rather than appending a changelog; review threads already record the history. Recheck every number and test count the description quotes.
