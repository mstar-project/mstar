// The commands that install M* with some extras, then any commands to run after them:
//
//   <InstallCommand extras="bagel" setup then={["mstar serve bagel"]} />
//
// On main, release is null and the commands install the source checkout. setup adds the clone,
// the virtual environment and the two Rust builds. scripts/freeze_docs.py sets release in a
// frozen copy, which then installs that release's wheel from PyPI. DeployCommand reads release
// the same way. The terminal's styles are the picker's, in style.css.

export const InstallCommand = ({ extras, setup = false, then = [] }) => {
  const release = null;
  const [copied, setCopied] = useState(false);
  const venv = ["uv venv --python 3.12 --seed", "source .venv/bin/activate"];
  const lines = release
    ? [...(setup ? venv : []), `uv pip install --torch-backend=auto 'mstar-ai[${extras}]==${release}'`, ...then]
    : [
        ...(setup ? ["git clone https://github.com/mstar-project/mstar.git", "cd mstar", ...venv] : []),
        `uv pip install --torch-backend=auto -e '.[${extras}]'`,
        ...(setup
          ? [
              "uv pip install maturin",
              "maturin develop --release -m rust/Cargo.toml",
              "cargo build --release --manifest-path rust/server/Cargo.toml",
            ]
          : []),
        ...then,
      ];

  const copy = () => {
    navigator.clipboard.writeText(lines.join("\n")).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="not-prose mstar-install">
      <div className="mstar-deploy-code">
        <div className="mstar-deploy-code-bar">
          <span>Terminal</span>
          <button type="button" className="mstar-deploy-copy" onClick={copy}>
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
        <pre>
          <code>{lines.join("\n")}</code>
        </pre>
      </div>
      {release && setup && (
        <p className="mstar-deploy-own">This installs the {release} wheel from PyPI, the release these pages describe.</p>
      )}
      {!release && setup && (
        <p className="mstar-deploy-own">
          These pages describe main, so this builds it from a clone. <a href="/installation#install-from-source">Build
          from source</a> explains the two Rust builds, and <a href="/installation#install-from-pypi">Install the Linux
          wheel</a> installs the latest release, which can be behind these pages.
        </p>
      )}
      {!release && !setup && (
        <p className="mstar-deploy-own">
          Run this in your M* checkout, set up as in <a href="/installation#install-from-source">Build from
          source</a>.
        </p>
      )}
    </div>
  );
};
