// The commands that install M* with some extras, then any commands to run after them:
//
//   <InstallCommand extras="asr" then={["mstar serve whisper_large_v3_turbo"]} />
//   <InstallCommand extras="bagel" setup />
//
// On main, release is null and the commands install the source checkout. setup adds the clone,
// the virtual environment and the two Rust builds, each in its own box with a line saying what
// it does. scripts/freeze_docs.py sets release in a frozen copy, which then installs that
// release's wheel from PyPI. DeployCommand reads release the same way. The boxes take the
// picker's styles, in style.css.

export const InstallCommand = ({ extras, setup = false, then = [] }) => {
  const release = null;
  const [copied, setCopied] = useState(null);
  const venv = ["uv venv --managed-python --python 3.12 --seed", "source .venv/bin/activate"];
  const extra = <code>{extras}</code>;
  const steps = !setup
    ? [{ lines: [
        release
          ? `uv pip install --torch-backend=auto 'mstar-ai[${extras}]==${release}'`
          : `uv pip install --torch-backend=auto -e '.[${extras}]'`,
        ...then,
      ] }]
    : release
    ? [{
        label: <>Create a virtual environment and install the {release} wheel with the {extra} extra:</>,
        lines: [...venv, `uv pip install --torch-backend=auto 'mstar-ai[${extras}]==${release}'`, ...then],
      }]
    : [
        { label: "Clone the repository:", lines: ["git clone https://github.com/mstar-project/mstar.git", "cd mstar"] },
        {
          label: <>Create a virtual environment and install M* with the {extra} extra:</>,
          lines: [...venv, `uv pip install --torch-backend=auto -e '.[${extras}]'`],
        },
        {
          label: "Build the two Rust components, the Python extension and the HTTP server:",
          lines: [
            "uv pip install maturin",
            "maturin develop --release -m rust/Cargo.toml",
            "cargo build --release --manifest-path rust/server/Cargo.toml",
            ...then,
          ],
        },
      ];

  const copy = (i) => {
    navigator.clipboard.writeText(steps[i].lines.join("\n")).then(() => {
      setCopied(i);
      setTimeout(() => setCopied(null), 1500);
    });
  };

  return (
    <div className="mstar-install">
      {steps.map((step, i) => (
        <div key={i}>
          {step.label && <p>{step.label}</p>}
          <div className="not-prose mstar-deploy-code">
            <div className="mstar-deploy-code-bar">
              <span>Terminal</span>
              <button type="button" className="mstar-deploy-copy" onClick={() => copy(i)}>
                {copied === i ? "Copied" : "Copy"}
              </button>
            </div>
            <pre>
              <code>{step.lines.join("\n")}</code>
            </pre>
          </div>
        </div>
      ))}
      {release && setup && (
        <p className="not-prose mstar-deploy-own">This installs the {release} wheel from PyPI, the release these pages describe.</p>
      )}
      {!release && setup && (
        <p className="not-prose mstar-deploy-own">
          These pages describe main, so this builds it from a clone. <a href="/installation#install-from-source">Build
          from source</a> explains the two Rust builds, and <a href="/installation#install-from-pypi">Install the Linux
          wheel</a> installs the latest release, which can be behind these pages.
        </p>
      )}
      {!release && !setup && (
        <p className="not-prose mstar-deploy-own">
          Run this in your M* checkout, set up as in <a href="/installation#install-from-source">Build from
          source</a>.
        </p>
      )}
    </div>
  );
};
