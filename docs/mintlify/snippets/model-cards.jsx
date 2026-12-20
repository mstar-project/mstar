// A grid of model cards with a filter by output, for the Supported models page:
//
//   <ModelCards models={modelCards} />
//
// The list comes from /snippets/model-cards-data.jsx as a prop, because Mintlify
// evaluates each snippet on its own and snippets cannot import each other. For the
// same reason the vocabulary below sits inside the component. Styles are in style.css.

export const ModelCards = ({ models = [] }) => {
  const [output, setOutput] = useState("all");
  const vocab = [
    ["text", "Text"],
    ["image", "Image"],
    ["video", "Video"],
    ["audio", "Audio"],
    ["action", "Robot actions"],
    ["embedding", "Embeddings"],
  ];
  const tagLabel = {
    text: "text", image: "image", video: "video", audio: "audio", action: "action",
    embedding: "embedding", state: "robot state", camera: "camera poses", table: "table",
  };
  const filters = [["all", "All", models.length]].concat(
    vocab
      .map(([key, label]) => [key, label, models.filter((m) => m.outputs.includes(key)).length])
      .filter(([, , n]) => n > 0)
  );
  const shown = output === "all" ? models : models.filter((m) => m.outputs.includes(output));

  return (
    <div className="not-prose mstar-cards">
      <div className="mstar-cards-filters" role="group" aria-label="Filter models by output">
        <span className="mstar-cards-filters-label">Output</span>
        {filters.map(([key, label, n]) => (
          <button
            key={key}
            type="button"
            className="mstar-cards-filter"
            aria-pressed={output === key}
            onClick={() => setOutput(key)}
          >
            {label}
            <span className="mstar-cards-count">{n}</span>
          </button>
        ))}
      </div>
      <div className="mstar-cards-grid" role="list">
        {shown.map((m) => (
          <a key={m.href} className="mstar-card" href={m.href} role="listitem">
            <span className="mstar-card-vendor">
              {m.logo && (
                <span className="mstar-card-logo" data-dark={m.logoDark ? "true" : undefined}>
                  <img src={m.logo} alt="" loading="lazy" width="18" height="18" />
                </span>
              )}
              {m.vendor}
            </span>
            <span className="mstar-card-name">{m.name}</span>
            <span className="mstar-card-blurb">{m.blurb}</span>
            <span className="mstar-card-io">
              {m.inputs.map((t) => (
                <span key={"i" + t} className="mstar-card-tag">{tagLabel[t] || t}</span>
              ))}
              <span className="mstar-card-out">
                <span className="mstar-card-arrow" aria-label="to">→</span>
                {m.outputs.map((t) => (
                  <span
                    key={"o" + t}
                    className="mstar-card-tag mstar-card-tag--out"
                    data-current={t === output ? "true" : undefined}
                  >
                    {tagLabel[t] || t}
                  </span>
                ))}
              </span>
            </span>
          </a>
        ))}
      </div>
    </div>
  );
};
