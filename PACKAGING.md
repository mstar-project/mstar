# Packaging and releases

## Install names

The engine is published as **`mstar-ai`** on PyPI. The bare `mstar` name is
taken by an unrelated project, and PyPI's similarity rule (separators are
dropped before names are compared) refuses `m-star` while that project
exists. The import package and console scripts are unchanged:

```
pip install mstar-ai
python -c "import mstar"
mstar --help
```

`mstar-project` and `mstar-serve` are alias packages (under
`packaging/aliases/`) that carry no code and just depend on `mstar-ai` of
their own version (from the alias release after 0.3.0; 0.3.0's and earlier
require any `mstar-ai`), so `pip install mstar-project` resolves to the same thing
and `pip install -U mstar-project` upgrades the engine too (with the extras a
user installed, `pip install -U "mstar-project[all]"`, or a new release's new
optional dependencies are left out; with both aliases installed, upgrade both
in one command, or the one left behind holds the engine back). They mirror mstar-ai's
extras, so `pip install "mstar-project[all]"` forwards to `mstar-ai[all]`. Keep
their `[project.optional-dependencies]` in sync when mstar-ai's extras change.
PyPI treats `mstar-ai`, `mstar_ai`, `mstar.ai` and `MSTAR-AI` as one name.

## Default configs

`configs/` stays the single source of truth at the repo root (unchanged for
checkouts). At build time `setup.py` copies `configs/*.yaml` into the
`mstar/default_configs/` package, so the wheel ships them under the `mstar`
namespace (not as a top-level `configs` package, which would clash with any
other distribution shipping one). `MANIFEST.in` grafts `configs/` into the
sdist so a wheel built from the sdist copies them too. Nothing is duplicated
in git. The CLI resolves via `importlib.resources.files("mstar.default_configs")`
for a pip install and falls back to the repo `configs/` for checkouts.

## Rust extension and frontend in the Linux wheels

Besides the sdist and a pure-Python `py3-none-any` wheel, each release builds
a manylinux wheel per CPython version (3.12, 3.13, 3.14) and architecture
(x86_64, aarch64) with cibuildwheel. Those wheels also carry the `mstar_rust`
extension (`rust/`) and the `mstar-server` HTTP frontend binary
(`rust/server/`, installed into the environment's `bin/`). `setup.py` compiles
both with setuptools-rust only when `CIBUILDWHEEL=1`; every other build,
including `pip install -e .`, is pure Python, and a checkout builds the Rust
parts with maturin and cargo (docs/installation.rst). pip picks the matching
manylinux wheel and falls back to the pure one elsewhere, which can import
mstar but cannot serve until the extension and `mstar-server` are built
(docs/installation.rst).

- **Compiler.** `rust-toolchain.toml` at the repo root pins the Rust version
  for CI, the release wheels and local builds. Bump it there.
- **Third-party licenses.** Before building, the workflow runs
  [cargo-about](https://github.com/EmbarkStudios/cargo-about) with
  `rust/about.toml` over `rust/` and over `rust/server` and writes
  `LICENSES-THIRD-PARTY-mstar_rust.txt` and
  `LICENSES-THIRD-PARTY-mstar-server.txt`, which ship in each Rust wheel's
  `dist-info/licenses/`. A crate under a license not in `accepted`
  fails the `wheels` job. The C/C++ that crates vendor is declared there by
  hand (libzmq via zeromq-src, Oniguruma via onig_sys, esaxx via esaxx-rs);
  check those entries when bumping those crates.
- **libzmq.** libzmq 4.3.4, statically linked into both binaries, is
  LGPL-3.0-or-later with its own static-linking exception (the end of its
  `COPYING.LESSER`, which the notices carry in full). Its source is the
  unmodified upstream release that the zeromq-src 0.2.6+4.3.4 crate vendors:
  <https://github.com/zeromq/libzmq/releases/tag/v4.3.4>. The build only adds
  defines (`.cargo/config.toml`).
- **The torch ABI shim.** The extension embeds a small C++ library built against
  torch's headers (`rust/build.rs`) and dlopens it after torch is imported, so
  `import mstar_rust` and `rust/server` need no torch. Wheels build it against
  the oldest supported torch (`MSTAR_TORCH_DIR`, see `.github/workflows/release.yml`).
- **Two copies of `mstar_rust`.** `maturin develop` (or `pip install ./rust`)
  installs `rust/` as a separate `mstar-rust` distribution, a `mstar_rust/`
  package directory. In an environment that also has a Rust wheel's top-level
  `mstar_rust.*.so`, the package directory wins (Python's path finder takes a
  package directory over a same-named module), so the maturin build is what
  loads; the startup line `control mesh transport: rust <version> from
  <path>` names it. The two own different files, so uninstalling one never
  deletes the other's: `pip uninstall mstar-rust` goes back to the wheel's
  copy.
- **Checks.** Each wheel is installed without dependencies into a clean venv
  outside the build container and must import `mstar_rust` at the version
  `EXPECTED_MSTAR_RUST_VERSION` names, list both license notices, and have an
  `mstar-server` that links no libpython and runs `--help` without
  `LD_LIBRARY_PATH`. Then each is installed with its dependencies (CPU torch)
  and runs `test/rust` from a copy of `test/`, so `mstar` imports from the
  wheel. A failure in either keeps the Rust wheels off PyPI.

## Cutting a release

Version lives in `pyproject.toml` (`[project] version`), and the alias
packages carry the same version in `packaging/aliases/*/pyproject.toml`. To
release:

1. Bump the version in all three pyproject files, and the aliases' `mstar-ai==` pin with it
   (test/ci/test_alias_packages.py checks both). Freeze the docs for the release with
   `python scripts/freeze_docs.py <version>` (docs/mintlify/CONTRIBUTING.md, Versions), and land
   both on `main`.
2. Publish a GitHub Release with a matching tag (e.g. `v0.3.0`). The workflow
   refuses a tag that does not match the version.
3. The `Publish to PyPI` workflow builds the engine and the alias packages
   and uploads them over Trusted Publishing (OIDC, no token stored in the
   repo), in one `pypi` job that one reviewer of the `pypi` environment
   approves: the Linux Rust wheels above first, then the sdist and the pure
   wheel, then the aliases.

One-time PyPI setup: each project needs a pending Trusted Publisher (owner
`mstar-project`, repo `mstar`, workflow `release.yml`, environment `pypi`).
PyPI allows only one pending publisher per configuration at a time and turns
it into a real one at the first upload, so the three projects are bootstrapped
in turn: add the publisher for `mstar-ai` and publish the release (the alias
steps fail as not authorized), add the one for `mstar-project` and re-run the
failed job, then the same for `mstar-serve`. The uploads skip files that
already exist, so re-runs are safe. Once all three projects exist, a single run
publishes all of them.

## Local build / dry run

```
pip install build twine
python -m build                                        # -> dist/mstar_ai-<ver>.tar.gz + .whl
python -m build --outdir dist packaging/aliases/mstar-project
python -m build --outdir dist packaging/aliases/mstar-serve
twine check dist/*
twine upload --repository testpypi dist/*              # optional TestPyPI dry run
```

The alias packages are published by the release workflow together with the
engine, so they need no separate upload.

`python -m build` makes only the pure-Python wheel. The Linux Rust wheels need
cibuildwheel (Docker) with the workflow's `CIBW_*` settings. The workflow
builds and checks them without publishing, for CPython 3.12 only, on any pull
request that touches `rust/`, the build files or the workflow, and from the
Actions tab on any branch (`Run workflow`); only a published Release builds
all three versions and runs the publishing job.
