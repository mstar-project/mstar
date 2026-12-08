// One request's array on one label, for the state contract page:
//
//   <ArrayFigure caption="..." />
//
// Each decode step adds one entry to every layer, so all layers have the same length
// at the end of every step. One entry is outlined, not recoloured, since it is the same
// kind as the rest. Mintlify evaluates each snippet on its own, so the pieces sit
// inside the component. Styles are in style.css (.mfig).

export const ArrayFigure = ({ caption }) => {
  const LAYERS = 3, MAX = 10, START = 5;
  const CELL = 30, GAP = 6;
  const [n, setN] = useState(START);
  const cols = `80px repeat(${MAX}, ${CELL}px)`;
  const pick = { layer: 1, pos: 2 };
  const ring = { outline: "1.5px solid var(--fig-ink)", outlineOffset: 1.5 };

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div style={{ width: "max-content", margin: "0 auto" }}>
          <div className="mfig-controls" style={{ alignItems: "center", gap: 12 }}>
            <button type="button" className="mfig-button" disabled={n >= MAX} onClick={() => setN(Math.min(MAX, n + 1))}>
              Run a decode step
            </button>
            <button type="button" className="mfig-button" disabled={n === START} onClick={() => setN(START)}>
              Reset
            </button>
            <span className="mfig-muted" style={{ fontSize: 12.5, fontVariantNumeric: "tabular-nums" }}>n = {n}</span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: cols, columnGap: GAP, rowGap: 8, alignItems: "center" }}>
            <div className="mfig-muted" style={{ fontSize: 12.5 }}>log position</div>
            {Array.from({ length: MAX }, (_, i) => (
              <div key={i} className="mfig-muted" style={{ textAlign: "center", fontSize: 12.5, fontVariantNumeric: "tabular-nums" }}>
                {i < n ? i : ""}
              </div>
            ))}
            {Array.from({ length: LAYERS }, (_, layer) => [
              <div key={`l${layer}`} className="mfig-muted" style={{ fontSize: 13 }}>layer {layer}</div>,
              ...Array.from({ length: MAX }, (_, i) => {
                const hi = layer === pick.layer && i === pick.pos;
                return (
                  <div
                    key={`${layer}-${i}`}
                    style={{
                      height: 26,
                      borderRadius: 4,
                      border: i < n ? "1px solid var(--fig-llm)" : "1px dashed var(--fig-rule)",
                      background: i < n ? "var(--fig-llm-tint)" : "transparent",
                      transition: "background-color 0.15s ease, border-color 0.15s ease",
                      ...(hi ? ring : {}),
                    }}
                  />
                );
              }),
            ]).flat()}
            <div />
            <div style={{ gridColumn: `2 / span ${MAX}` }}>
              <div style={{ height: 5, borderLeft: "1px solid var(--fig-muted)", borderRight: "1px solid var(--fig-muted)", borderBottom: "1px solid var(--fig-muted)" }} />
              <div className="mfig-muted" style={{ fontSize: 12.5, textAlign: "center", marginTop: 4 }}>up to max_len</div>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 14, fontSize: 12.5 }}>
            <span style={{ width: 14, height: 14, borderRadius: 3, border: "1px solid var(--fig-llm)", background: "var(--fig-llm-tint)", ...ring }} />
            <span>one entry: one token’s keys and values at one layer</span>
          </div>
        </div>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
