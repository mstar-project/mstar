// Which entries a query sees under each mask, for the state contract page:
//
//   <MasksFigure caption="..." />
//
// Entries 0 to 4 were kept by earlier steps and 5 to 7 are this step's adds, so a
// query sits at 5, 6 or 7. Mask names are right-aligned so each sits the same distance
// from the first cell. Mintlify evaluates each snippet on its own, so the pieces sit
// inside the component. Styles are in style.css (.mfig).

export const MasksFigure = ({ caption }) => {
  const N = 8, KEPT = 5, WINDOW = 3;
  const CELL = 20, GAP = 3, PAD = 8;
  const [q, setQ] = useState(6);
  const all = Array.from({ length: N }, (_, k) => k);
  const rows = [
    ["Causal()", (k) => k <= q, () => false, "k ≤ q"],
    [`Window(${WINDOW})`, (k) => k > q - WINDOW && k <= q, () => false, `q − ${WINDOW} < k ≤ q`],
    ["Bidirectional()", () => true, () => false, "every entry this request has"],
    ["Block()", (k) => k >= KEPT, (k) => k < KEPT, "this step’s segment"],
  ];
  const cols = `max-content repeat(${N}, ${CELL}px) max-content`;
  const span = (a, b) => (b - a + 1) * CELL + (b - a) * GAP;

  return (
    <figure className="mfig-wrap">
      <div className="mfig">
        <div style={{ width: "max-content", margin: "0 auto" }}>
          <div className="mfig-controls" role="group" aria-label="Query position">
            {[5, 6, 7].map((v) => (
              <button key={v} type="button" className="mfig-button mfig-mono" aria-pressed={v === q} onClick={() => setQ(v)}>
                q = {v}
              </button>
            ))}
          </div>
          <div style={{ display: "grid", gridTemplateColumns: cols, columnGap: GAP, rowGap: 8, alignItems: "center" }}>
            <div />
            <div style={{ gridColumn: `2 / span ${N}`, display: "flex", gap: GAP }}>
              {[[0, KEPT - 1, "earlier steps"], [KEPT, N - 1, "this step"]].map(([a, b, label]) => (
                <div key={label} style={{ width: span(a, b) }}>
                  <div className="mfig-muted" style={{ fontSize: 12, textAlign: "center", whiteSpace: "nowrap" }}>{label}</div>
                  <div style={{ height: 5, marginTop: 2, borderTop: "1px solid var(--fig-rule)", borderLeft: "1px solid var(--fig-rule)", borderRight: "1px solid var(--fig-rule)" }} />
                </div>
              ))}
            </div>
            <div />
            <div />
            {all.map((k) => (
              <div
                key={k}
                className={k === q ? "mfig-wire" : "mfig-muted"}
                style={{ textAlign: "center", fontSize: 12.5, fontWeight: k === q ? 600 : 400, fontVariantNumeric: "tabular-nums" }}
              >
                {k === q ? "q" : k}
              </div>
            ))}
            <div />
            {rows.flatMap(([name, sees, absent, rule]) => [
              <div key={name} className="mfig-mono" style={{ fontSize: 12, textAlign: "right", paddingRight: PAD, whiteSpace: "nowrap" }}>{name}</div>,
              ...all.map((k) => (
                <div
                  key={name + k}
                  style={{
                    height: CELL,
                    borderRadius: 4,
                    border: absent(k) ? "1px dashed var(--fig-rule)" : sees(k) ? "1px solid var(--fig-wire)" : "1px solid var(--fig-rule)",
                    background: absent(k) ? "transparent" : sees(k) ? "color-mix(in srgb, var(--fig-wire) 16%, transparent)" : "var(--fig-ctl-tint)",
                    transition: "background-color 0.15s ease, border-color 0.15s ease",
                  }}
                />
              )),
              <div key={name + "-rule"} className="mfig-muted" style={{ fontSize: 12, paddingLeft: PAD, whiteSpace: "nowrap" }}>{rule}</div>,
            ])}
          </div>
        </div>
      </div>
      {caption && <figcaption className="mfig-caption">{caption}</figcaption>}
    </figure>
  );
};
