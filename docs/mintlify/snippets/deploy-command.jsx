// Pick a checkpoint and a config, and get the commands that install M* and serve it:
//
//   <DeployCommand extra="bagel" request="describe-image" checkpoints={[...]} />
//
// Each checkpoint is {key, label, anchor, weights, configs, extras?, setup?, request?,
// note?}. weights is its Hugging Face URL. extras and request override the page's for
// one checkpoint, setup lists commands that run between the install and the serve, and
// note is a line to read before serving it. configs[0] is the one
// `mstar serve <key>` loads. Each config is {file, gpus, name, layout?, use?, tested?,
// weights?}: name labels its button, layout says where the parts run, use says when to
// pick it, tested names the hardware and month it last ran on, and weights replaces the
// checkpoint's link when the config loads other weights. Write the list as JSON,
// because test/ci/test_model_recipes.py reads it to check the keys, configs and GPU
// counts.
// A page lists an <a id> for each anchor so links to a checkpoint resolve, and this
// component selects the checkpoint the URL names. release is null on main, where the
// commands install the source checkout. scripts/freeze_docs.py sets it in a frozen copy, which
// then installs that release's wheel. Styles are in style.css.

export const DeployCommand = ({ extra, request, checkpoints = [] }) => {
  const release = null;
  const [key, setKey] = useState(checkpoints[0] ? checkpoints[0].key : null);
  const [file, setFile] = useState(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const pick = () => {
      const hit = checkpoints.find((c) => "#" + c.anchor === window.location.hash);
      if (hit) {
        setKey(hit.key);
        setFile(null);
      }
    };
    pick();
    window.addEventListener("hashchange", pick);
    return () => window.removeEventListener("hashchange", pick);
  }, []);

  const checkpoint = checkpoints.find((c) => c.key === key);
  if (!checkpoint) return null;
  const config = checkpoint.configs.find((c) => c.file === file) || checkpoint.configs[0];
  const isDefault = config === checkpoint.configs[0];
  const weights = config.weights || checkpoint.weights;
  const hf = "https://huggingface.co/";
  const gpus = (n) => (n === 1 ? "1 GPU" : n + " GPUs");
  const counts = [...new Set(checkpoint.configs.map((c) => c.gpus))].sort((a, b) => a - b);
  const extras = (checkpoint.extras || [extra]).join(",");
  const configPath = release
    ? `"$(python -c 'from importlib.resources import files; print(files("mstar.default_configs") / "${config.file}")')"`
    : `configs/${config.file}`;
  const lines = [
    release
      ? `uv pip install --torch-backend=auto 'mstar-ai[${extras}]==${release}'`
      : `uv pip install --torch-backend=auto -e '.[${extras}]'`,
    ...(checkpoint.setup || []),
    isDefault ? `mstar serve ${checkpoint.key}` : `mstar serve ${checkpoint.key} \\\n  --config ${configPath}`,
  ];

  const copy = () => {
    navigator.clipboard.writeText(lines.join("\n")).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="not-prose mstar-deploy">
      {checkpoints.length > 1 && (
      <div className="mstar-deploy-row" role="group" aria-label="Checkpoint">
        <span className="mstar-deploy-label">Checkpoint</span>
        <div className="mstar-deploy-options">
          {checkpoints.map((c) => (
            <button
              key={c.key}
              type="button"
              className="mstar-cards-filter"
              aria-pressed={c.key === checkpoint.key}
              onClick={() => {
                setKey(c.key);
                setFile(null);
              }}
            >
              {c.label}
            </button>
          ))}
        </div>
      </div>
      )}
      <div className="mstar-deploy-row" role="group" aria-label="Config">
        <span className="mstar-deploy-label">Config</span>
        <div className="mstar-deploy-gpus">
          {counts.map((n) => (
            <div key={n} className="mstar-deploy-gpu-row">
              <span className="mstar-deploy-gpu-count">{gpus(n)}</span>
              <div className="mstar-deploy-options">
                {checkpoint.configs.filter((c) => c.gpus === n).map((c) => (
                  <button
                    key={c.file}
                    type="button"
                    className="mstar-cards-filter"
                    aria-pressed={c === config}
                    onClick={() => setFile(c.file)}
                  >
                    {c.name}
                    {c === checkpoint.configs[0] && checkpoint.configs.length > 1 && c.name !== "Default" && (
                      <span className="mstar-cards-count">default</span>
                    )}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="mstar-deploy-use">
        {config.layout && <p className="mstar-deploy-layout">{config.layout}</p>}
        {config.use && <p>{config.use}</p>}
        {checkpoint.note && <p className="mstar-deploy-layout">{checkpoint.note}</p>}
      </div>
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
      <p className="mstar-deploy-meta">
        <code>{config.file}</code>
        <a href={weights}>{weights.startsWith(hf) ? weights.slice(hf.length) : "Weights"}</a>
        {config.tested && <span>Ran on {config.tested}</span>}
        <a href={"#" + (checkpoint.request || request)}>Send a request</a>
      </p>
      {release ? (
        <p className="mstar-deploy-own">
          The configs ship in the wheel. To copy one out or write your own, see{" "}
          <a href="/serving#custom-configs">Use your own config</a>.
        </p>
      ) : (
        <p className="mstar-deploy-own">
          Run these in your M* checkout, set up as in <a href="/installation#install-from-source">Build from
          source</a>. The configs are in its configs folder, and <a href="/serving#custom-configs">Use your own
          config</a> shows how to write one.
        </p>
      )}
    </div>
  );
};
