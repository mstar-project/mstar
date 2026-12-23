// One line under a recipe's title: who made the model, and what goes in and out.
//
//   <RecipeSummary models={modelCards} page="/models/qwen" />
//
// It reads the same list as the Supported models page, so the two can't disagree.
// Mintlify evaluates each snippet on its own, so the list comes in as a prop.

export const RecipeSummary = ({ models = [], page }) => {
  const tagLabel = {
    text: "text", image: "image", video: "video", audio: "audio", action: "action",
    embedding: "embedding", state: "robot state", camera: "camera poses", table: "table",
  };
  const mine = models.filter((m) => m.href.split("#")[0] === page);
  if (!mine.length) return null;
  const union = (field) => [...new Set(mine.flatMap((m) => m[field]))];
  const vendors = mine.filter((m, i) => mine.findIndex((n) => n.vendor === m.vendor) === i);
  return (
    <div className="not-prose mstar-recipe-summary">
      {vendors.map((m) => (
        <span key={m.vendor} className="mstar-card-vendor">
          {m.logo && (
            <span className="mstar-card-logo" data-dark={m.logoDark ? "true" : undefined}>
              <img src={m.logo} alt="" loading="lazy" width="18" height="18" />
            </span>
          )}
          {m.vendor}
        </span>
      ))}
      <span className="mstar-card-io">
        {union("inputs").map((t) => (
          <span key={"i" + t} className="mstar-card-tag">{tagLabel[t] || t}</span>
        ))}
        <span className="mstar-card-out">
          <span className="mstar-card-arrow" aria-label="to">→</span>
          {union("outputs").map((t) => (
            <span key={"o" + t} className="mstar-card-tag mstar-card-tag--out">{tagLabel[t] || t}</span>
          ))}
        </span>
      </span>
    </div>
  );
};
